"""What BAS.MY Kota Bharu's buses were seen to do (plan.md 19.3 offer 1, T-D2 / T-P3): from the GPS log (gps.py) and the
official timetable, per route and hour: trips run against trips scheduled, punctuality, speed, buses arriving together,
and where the log itself is blind. Report only: no rider model, nothing changes in LAJU.

    python service.py                          -> ../results/basmy-service/report.html and trips.csv (every trip judged)
    python service.py --trip 2026-11-22 ID     -> one trip's raw positions beside its timetable, to check it by hand
    python service.py --test                   -> self-check: "ok ..."

Trip ids carry the day type: _WD_ Monday to Friday, _WE_ Saturday and Sunday. cache/basmy_gtfs_full.zip is the official
file of 2026-11-30, with both. The engine keeps its own older file (weekend trips only, the same ones): do not swap them,
exam.py would count every trip twice.
"""
import csv
import datetime as dt
import html
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import basmy_map
import gps

HERE = Path(__file__).resolve().parent
GTFS = HERE / "cache" / "basmy_gtfs_full.zip"
OUT = HERE.parent / "results" / "basmy-service"
GAP_S = 300          # no row from any bus for this long: the log is blind (the PC slept, the connection or feed stopped)
NEAR_M = 300         # a position this near the line through the route's stops can be on it
BACK_M = 300         # a bus may seem to move this far back along its route (GPS noise)
TOP_MS = 30          # no bus covers its route faster than this
END_M = 250          # departure and arrival are timed this far in from the first and last stop (buses wait at the ends)
EARLY, LATE = -1, 5  # on time: from 1 min early to 5 min late (our choice; the contract's own rule is not known)
TOGETHER_MIN = 3     # a bus this soon behind the one ahead, same route and direction, half way along: arriving together
BEFORE_MIN, AFTER_MIN = 20, 90  # a timetabled trip is looked for from this long before its start to this long after its end
NO_ID_MIN = 10       # a bus with no trip number counts for a trip if it left this near the timetabled start
STATES = ("run", "partly", "not moving", "not seen")


def seconds(t):
    return sum(int(x) * m for x, m in zip(t.split(":"), (3600, 60, 1)))


def clock(s):
    return "" if s is None else f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"


class Line:
    """A route in one direction: the straight line through its stops, and how far along it each stop is."""

    def __init__(self, xy):
        self.xy = np.asarray(xy, float)
        d = np.diff(self.xy, axis=0)
        self.seg = np.hypot(*d.T)
        self.d = d
        self.at = np.r_[0, self.seg.cumsum()]
        self.length = float(self.at[-1])

    def place(self, pts):
        """(distance off, distance along) of each point to every segment: two arrays (points, segments)."""
        rel = np.asarray(pts, float)[:, None] - self.xy[:-1]
        f = np.clip((rel * self.d).sum(2) / np.maximum(self.seg ** 2, 1e-9), 0, 1)
        return np.linalg.norm(rel - f[..., None] * self.d, axis=2), self.at[:-1] + f * self.seg

    def follow(self, t, pts):
        """Each position's distance along the route (nan: off it), going forward only: a bus passes a stop once. The walk
        starts at each time the bus leaves the first stop (and at its first position); the walk that gets furthest wins."""
        off, along = self.place(pts)
        near = np.linalg.norm(np.asarray(pts, float) - self.xy[0], axis=1) < NEAR_M
        starts = [0] + [i for i in range(len(t) - 1) if near[i] and not near[i + 1]]
        best, score = np.full(len(t), np.nan), (-1.0, -1)
        for s in starts:
            got, last = np.full(len(t), np.nan), None
            for i in range(s, len(t)):
                ok = off[i] < NEAR_M
                if last is not None:
                    ok &= (along[i] >= last[1] - BACK_M) & (along[i] <= last[1] + TOP_MS * (t[i] - last[0]) + 500)
                if not ok.any():
                    continue
                if last is None:  # the earliest pass of the road the position fits about as well as the best one
                    j = np.flatnonzero(ok & (off[i] <= off[i][ok].min() + 50))[0]
                else:
                    j = np.flatnonzero(ok)[off[i][ok].argmin()]
                got[i] = along[i][j]
                last = t[i], got[i]
            seen = got[~np.isnan(got)]
            new = (float(seen.max() - seen.min()) if len(seen) else 0.0, len(seen))
            if new > score:
                best, score = got, new
        return best


def crossing(t, along, d):
    """When the bus last went past distance d before getting further (interpolated between two positions at most GAP_S
    apart), or None."""
    k = ~np.isnan(along)
    t, a = np.asarray(t, float)[k], along[k]
    for i in range(len(a) - 1):
        if a[i] <= d < a[i + 1] and t[i + 1] - t[i] <= GAP_S and not (a[i + 1:] <= d).any():
            return float(t[i] + (d - a[i]) / (a[i + 1] - a[i]) * (t[i + 1] - t[i]))
    return None


def judge(line, t, pts):
    """One bus's positions on one trip -> dict: state (STATES but "not seen"), departed / arrived (seconds after
    midnight, or None), mid (past half way), along."""
    along = line.follow(t, pts)
    a = along[~np.isnan(along)]
    L = line.length
    lo, hi = (a.min(), a.max()) if len(a) else (0, 0)
    state = "run" if lo <= 0.2 * L and hi >= 0.8 * L else "partly" if hi - lo > 500 else "not moving"
    return {"state": state, "departed": crossing(t, along, min(END_M, 0.1 * L)),
            "arrived": crossing(t, along, max(L - END_M, 0.9 * L)), "mid": crossing(t, along, 0.5 * L), "along": along}


def window(t, pts, sched):
    """Only the positions near a timetabled trip's time. A bus can show a trip number long before it drives that trip
    (seen 2026-11-25: 76 min early, waiting 470 m past the first stop), which made it look as if it left an hour early."""
    if not sched:
        return t, pts
    lo, hi = sched[1][0] - BEFORE_MIN * 60, sched[1][-1] + AFTER_MIN * 60
    k = [i for i, s in enumerate(t) if lo <= s <= hi]
    return [t[i] for i in k], [pts[i] for i in k]


def blind(times):
    """The stretches of a day with no row from any bus (seconds after midnight), over GAP_S, the day's ends included."""
    t = np.r_[0, np.sort(times), 86400]
    return [(float(a), float(b)) for a, b in zip(t, t[1:]) if b - a > GAP_S]


def timetable():
    """Official GTFS -> ({trip id: (stops' xy, seconds due at each)}, {trip prefix "249_1": (route code, direction, stops'
    xy)} of its longest trip)."""
    z = zipfile.ZipFile(GTFS)
    read = lambda n: basmy_map.read(z, n)
    stop = {s["stop_id"]: gps._xy(float(s["stop_lat"]), float(s["stop_lon"])) for s in read("stops.txt")}
    code = {r["route_id"]: r["route_short_name"] for r in read("routes.txt")}
    times = defaultdict(list)
    for s in read("stop_times.txt"):
        times[s["trip_id"]].append((int(s["stop_sequence"]), seconds(s["arrival_time"]), s["stop_id"]))
    trips, ways = {}, {}
    for r in read("trips.txt"):
        seq = sorted(times[r["trip_id"]])
        trips[r["trip_id"]] = [stop[s] for _, _, s in seq], [a for _, a, _ in seq]
        pre = r["trip_id"].rsplit("_", 2)[0]
        if pre not in ways or len(seq) > len(ways[pre][2]):
            ways[pre] = code[r["route_id"]], r["direction_id"], [stop[s] for _, _, s in seq]
    return trips, ways


def positions(f):
    """A day's log -> {trip id: (seconds after midnight, xy) of the bus that reported it most}, all the rows' times,
    {bus: {seconds: xy}} of the rows with no trip number."""
    day, seen, every, free = f.stem, defaultdict(lambda: defaultdict(dict)), [], defaultdict(dict)
    with open(f, newline="") as h:
        for r in csv.DictReader(h):
            if not r["time"] or r["time"][:10] != day:  # a bus's stale report from another day
                continue
            s = seconds(r["time"][11:])
            every.append(s)
            xy = gps._xy(float(r["lat"]), float(r["lng"]))
            (seen[r["trip"]][r["bus"]] if r["trip"] else free[r["bus"]])[s] = xy
    out = {}
    for trip, buses in seen.items():
        fix = max(buses.values(), key=len)
        t = sorted(fix)
        out[trip] = t, [fix[s] for s in t]
    return out, every, free


def unlabelled(rows, free, trips, lines):
    """For each watchable trip not seen moving under its number: the bus with no trip number that drove its whole route
    from about its start -> row["no_number"]. One drive counts for one trip (the nearest start wins)."""
    found = []
    for n, r in enumerate(rows):
        if not r["watchable"] or r["state"] not in ("not moving", "not seen"):
            continue
        start, end = r["scheduled"], trips[r["trip"]][1][-1]
        for bus, fix in free.items():
            t = [s for s in sorted(fix) if start - 900 <= s <= end + 1800]
            if len(t) < 2:
                continue
            j = judge(lines[r["trip"]], t, [fix[s] for s in t])
            if j["state"] == "run" and j["departed"] is not None and abs(j["departed"] - start) <= NO_ID_MIN * 60:
                found.append((abs(j["departed"] - start), n, bus, j["departed"]))
    used = defaultdict(list)
    for _, n, bus, left in sorted(found):
        if not rows[n]["no_number"] and all(abs(left - x) > NO_ID_MIN * 60 for x in used[bus]):
            rows[n]["no_number"] = bus
            used[bus].append(left)


def day_report(f, trips, ways, lines):
    """-> (rows: one per trip scheduled that day or seen, speed {(route, hour): [metres, seconds]}, blind stretches)"""
    date = dt.date.fromisoformat(f.stem)
    kind = "_WE_" if date.weekday() >= 5 else "_WD_"
    seen, every, free = positions(f)
    gaps = blind(every)
    rows, speed = [], defaultdict(lambda: [0.0, 0.0])
    due = {i for i in trips if kind in i}
    for trip in sorted(due | set(seen)):
        pre = trip.rsplit("_", 2)[0]
        if pre not in ways:
            continue
        sched = trips[trip] if trip in due else None
        key = trip if sched else pre
        if key not in lines:
            lines[key] = Line(sched[0] if sched else ways[pre][2])
        line = lines[key]
        r = {"date": f.stem, "day": date.strftime("%a"), "route": ways[pre][0], "direction": ways[pre][1], "trip": trip,
             "state": "not seen", "scheduled": None, "departed": None, "arrived": None, "mid": None,
             "late_start": None, "late_end": None, "watchable": None, "no_number": ""}
        if sched:
            start, end = sched[1][0], sched[1][-1]
            r["scheduled"] = start
            r["watchable"] = not any(a < end + GAP_S and b > start - GAP_S for a, b in gaps)
        t, pts = window(*seen[trip], sched) if trip in seen else ([], [])
        if t:
            j = judge(line, t, pts)
            r |= {k: j[k] for k in ("state", "departed", "arrived", "mid")}
            for k, d, name in (("departed", min(END_M, 0.1 * line.length), "late_start"),
                               ("arrived", max(line.length - END_M, 0.9 * line.length), "late_end")):
                if sched and r[k] is not None:
                    r[name] = (r[k] - float(np.interp(d, line.at, sched[1]))) / 60
            a, tt = j["along"], np.asarray(t, float)
            k = ~np.isnan(a)
            a, tt = a[k], tt[k]
            for i in range(len(a) - 1):  # moving along the route, standing at stops included; not the wait at either end
                if tt[i + 1] - tt[i] <= 120 and END_M < a[i] and a[i + 1] < line.length - END_M and a[i + 1] >= a[i]:
                    cell = speed[r["route"], int(tt[i] // 3600)]
                    cell[0] += a[i + 1] - a[i]
                    cell[1] += tt[i + 1] - tt[i]
        rows.append(r)
    unlabelled(rows, free, trips, lines)
    return rows, speed, gaps


def together(rows):
    """Rows whose bus passed half way within TOGETHER_MIN of the bus ahead (same date, route, direction); and the rows
    that had a bus ahead to compare."""
    by = defaultdict(list)
    for r in rows:
        if r["mid"] is not None:
            by[r["date"], r["route"], r["direction"]].append(r)
    close, pairs = [], []
    for g in by.values():
        g.sort(key=lambda r: r["mid"])
        for a, b in zip(g, g[1:]):
            pairs.append(b)
            if b["mid"] - a["mid"] <= TOGETHER_MIN * 60:
                close.append(b)
    return close, pairs


def share(n, d):
    return "-" if not d else f"{n / d:.0%} ({n}/{d})"


def summary(rows, close, pairs, speed):
    """The columns of a table row for a group of trips; speed: [metres, seconds]."""
    due = [r for r in rows if r["watchable"]]
    state = Counter(r["state"] for r in due)
    dep = [r["late_start"] for r in rows if r["late_start"] is not None]
    arr = [r["late_end"] for r in rows if r["late_end"] is not None]
    on = lambda x: sum(EARLY <= v <= LATE for v in x)
    return [len(due), share(state["run"], len(due)), share(state["partly"], len(due)),
            share(state["not moving"] + state["not seen"], len(due)),
            share(sum(bool(r["no_number"]) for r in due), len(due)),
            share(on(dep), len(dep)), f"{np.median(dep):+.1f}" if dep else "-",
            share(on(arr), len(arr)), f"{np.median(arr):+.1f}" if arr else "-",
            f"{speed[0] / speed[1] * 3.6:.1f}" if speed[1] else "-", share(len(close), len(pairs))]


HEAD = ["trips we could watch", "run", "partly", "not seen moving",
        "of all trips: not seen, but a bus with no trip number drove it", "left on time", "median min late leaving",
        "arrived on time", "median min late arriving", "km/h", "arriving together"]


def table(head, body):
    row = lambda tag, r: "<tr>" + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in r) + "</tr>"
    return "<div class=w><table>" + row("th", head) + "".join(row("td", r) for r in body) + "</table></div>"


def report(rows, speed, days):
    """The report page. rows: every trip; speed: {(route, hour): [m, s]}; days: [(date, rows logged, gaps, trips seen)]"""
    close, pairs = together(rows)
    ids = {id(r) for r in close}, {id(r) for r in pairs}

    def group(g, cells):
        s = [sum(speed[c][k] for c in cells) for k in (0, 1)]
        return summary(g, [r for r in g if id(r) in ids[0]], [r for r in g if id(r) in ids[1]], s)

    def hour(r):
        s = r["scheduled"] if r["scheduled"] is not None else r["departed"]
        return None if s is None else int(s // 3600)

    routes = sorted({r["route"] for r in rows})
    hours = sorted({h for r in rows if (h := hour(r)) is not None})
    by_route = [[x] + group([r for r in rows if r["route"] == x], [c for c in speed if c[0] == x]) for x in routes]
    by_hour = [[f"{h:02d}:00"] + group([r for r in rows if hour(r) == h], [c for c in speed if c[1] == h]) for h in hours]
    both = [[x, f"{h:02d}:00"] + group(g, [(x, h)] if (x, h) in speed else [])
            for x in routes for h in hours if (g := [r for r in rows if r["route"] == x and hour(r) == h])]
    log = []
    for date, n, gaps, seen in days:
        day = [(a, b) for a, b in gaps if a < 21 * 3600 and b > 6 * 3600]
        lost = sum(min(b, 21 * 3600) - max(a, 6 * 3600) for a, b in day) / 3600
        log.append([date, dt.date.fromisoformat(date).strftime("%a"), f"{n:,}", seen, f"{lost:.1f}",
                    ", ".join(f"{clock(max(a, 6 * 3600))[:5]}-{clock(min(b, 21 * 3600))[:5]}" for a, b in day) or "none"])
    return f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BAS.MY Kota Bharu service report</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;margin:24px 16px;color:#111;background:#fff}}h1{{font-size:20px}}
h2{{font-size:16px;margin-top:28px}}.w{{overflow-x:auto}}table{{border-collapse:collapse;white-space:nowrap}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}th{{background:#f2f2f2;white-space:normal;vertical-align:bottom}}
td:first-child{{text-align:left}}</style>
<h1>BAS.MY Kota Bharu: what the buses were seen to do, {days[0][0]} to {days[-1][0]}</h1>
<p><b>Private draft. Not checked with the operator. Do not share without the owner's approval.</b></p>
<h2>How to read this</h2>
<ul>
<li>Source: the public live bus positions (data.gov.my), logged about every 30 s, and the official timetable file.</li>
<li>The weekday timetable is used Monday to Friday and the weekend one Saturday and Sunday: the file says so, and the
buses report trip numbers that way. The file has no list of public holidays.</li>
<li>A trip is counted only if the log has no gap over {GAP_S // 60} min during its timetabled time.</li>
<li><b>Run</b>: the bus was seen from the first fifth to the last fifth of its route. <b>Partly</b>: seen moving, but not
that far. <b>Not seen moving</b>: no position under that trip number, or the bus stayed put. A missing signal looks the
same as a missing bus: this is not proof that a trip was cancelled.</li>
<li><b>No trip number</b>: a trip counted "not seen moving" where a bus reporting no trip number drove the whole route,
leaving within {NO_ID_MIN} min of the timetable. It probably ran. Buses reporting a <i>wrong</i> trip number are not
counted here, so some other "not seen" trips may have run too.</li>
<li>A trip's own positions are used from {BEFORE_MIN} min before its timetabled start to {AFTER_MIN} min after its end:
buses often show a trip number long before they drive that trip.</li>
<li>Times are taken {END_M} m in from the first and last stop. <b>On time</b>: {-EARLY} min early to {LATE} min late (our
rule, not the contract's).</li>
<li><b>Arrival times: read per route, not as driver punctuality.</b> On some routes nearly every trip arrives early, or
nearly every trip late, although most leave on time. That points to the running time in the published timetable.</li>
<li>km/h: distance along the straight lines between stops over time, stops included: a little under the road speed.</li>
<li><b>Arriving together</b>: half way along, within {TOGETHER_MIN} min of the bus ahead on the same route and direction. Most routes are timetabled
60 min or more apart (D32: 30 min), so this is expected to be near zero.</li>
</ul>
<h2>All routes</h2>{table(HEAD, [group(rows, list(speed))])}
<h2>By route</h2>{table(["route"] + HEAD, by_route)}
<h2>By hour (timetabled start; trips not in the timetable: seen start)</h2>{table(["hour"] + HEAD, by_hour)}
<h2>By route and hour</h2>{table(["route", "hour"] + HEAD, both)}
<h2>Where the log is blind (06:00-21:00)</h2>
{table(["date", "day", "rows", "trip numbers seen", "hours blind", "when"], log)}
"""


def build():
    trips, ways = timetable()
    lines, rows, days = {}, [], []
    speed = defaultdict(lambda: [0.0, 0.0])
    for f in sorted(gps.OUT.glob("*.csv")):
        got, s, gaps = day_report(f, trips, ways, lines)
        with open(f) as h:
            n = sum(1 for _ in h) - 1
        rows += got
        for k, (m, sec) in s.items():
            speed[k][0] += m
            speed[k][1] += sec
        days.append((f.stem, n, gaps, sum(r["state"] != "not seen" for r in got)))
        print(f.stem, len(got), "trips", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.html").write_text(report(rows, speed, days), encoding="utf-8")
    with open(OUT / "trips.csv", "w", newline="", encoding="utf-8-sig") as h:
        w = csv.DictWriter(h, list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(r | {k: clock(r[k]) for k in ("scheduled", "departed", "arrived", "mid")}
                       | {k: "" if r[k] is None else round(r[k], 1) for k in ("late_start", "late_end")})
    close, pairs = together(rows)
    total = [sum(v[k] for v in speed.values()) for k in (0, 1)]
    for name, value in zip(HEAD, summary(rows, close, pairs, total)):
        print(f"{name:>32}: {value}")
    print("report:", OUT / "report.html")


def show(date, trip):
    """One trip for a hand check: its timetable's ends, then every position with how far along the route it was put."""
    trips, ways = timetable()
    seen, _, _ = positions(gps.OUT / f"{date}.csv")
    sched = trips.get(trip)
    line = Line(sched[0] if sched else ways[trip.rsplit("_", 2)[0]][2])
    t, pts = window(*seen[trip], sched) if trip in seen else ([], [])
    if not t:
        if sched:
            print(f"timetable: leaves {clock(sched[1][0])}, ends {clock(sched[1][-1])}")
        print(f"{trip}: not in the log near its time on {date}")
        return
    j = judge(line, t, pts)
    if sched:
        print(f"timetable: leaves {clock(sched[1][0])}, ends {clock(sched[1][-1])}")
    print(f"route {line.length / 1000:.1f} km, state {j['state']}, departed {clock(j['departed'])}, "
          f"arrived {clock(j['arrived'])}")
    first, last = line.xy[0], line.xy[-1]
    for s, p, a in zip(t, pts, j["along"]):
        print(f"{clock(s)}  to first stop {np.linalg.norm(first - p):6.0f} m  to last {np.linalg.norm(last - p):6.0f} m"
              f"  along {'off route' if np.isnan(a) else f'{a:6.0f} m'}")


def test():
    line = Line([(0, 0), (1000, 0), (2000, 0)])
    t = list(range(0, 400, 30))  # stands at the start 60 s, then 6 m/s = 180 m a step to the end, 20 m off the line
    pts = [(max(0, min(2000, 6 * (s - 60))), 20) for s in t]
    j = judge(line, t, pts)
    assert j["state"] == "run" and abs(j["departed"] - (60 + 200 / 6)) < 1, j  # 10% of 2 km, nearer than END_M
    assert abs(j["arrived"] - (60 + 1800 / 6)) < 1 and abs(j["mid"] - (60 + 1000 / 6)) < 1, j
    assert judge(line, t[:6], pts[:6])["state"] == "partly" and judge(line, t[:3], pts[:3])["state"] == "not moving"
    assert judge(line, t, [(0, 5000)] * len(t))["state"] == "not moving"
    loop = Line([(0, 0), (1000, 0), (1000, 20), (0, 20)])  # out and back past the start: one pass each, in order
    lt = list(range(0, 330, 30))
    lp = [(x, 0) for x in range(0, 1001, 200)] + [(x, 20) for x in range(800, -1, -200)]
    back = judge(loop, lt, lp)
    assert back["state"] == "run" and np.all(np.diff(back["along"]) >= 0) and back["along"][-1] > 2000, back
    assert blind([21600, 21700, 22500]) == [(0.0, 21600.0), (21700.0, 22500.0), (22500.0, 86400.0)]
    row = lambda mid: {"date": "d", "route": "D", "direction": "0", "mid": mid}
    close, pairs = together([row(0), row(100), row(2000), row(None)])
    assert len(close) == 1 and close[0]["mid"] == 100 and len(pairs) == 2
    t2, p2 = window(t + [x + 3000 for x in t], pts + pts, ([], [3000, 3400]))  # the same number an hour before
    assert len(t2) == len(t) and abs(judge(line, t2, p2)["departed"] - (3060 + 200 / 6)) < 1
    due = {"watchable": True, "state": "not seen", "scheduled": 60, "no_number": ""}
    two = [due | {"trip": "a"}, due | {"trip": "b", "scheduled": 300}]  # one drive, two trips: the nearer start gets it
    unlabelled(two, {"B": dict(zip(t, pts))}, {x: ([], [60, 400]) for x in "ab"}, {"a": line, "b": line})
    assert [r["no_number"] for r in two] == ["B", ""], two
    assert clock(3725) == "01:02:05" and seconds("01:02:05") == 3725 and share(1, 4) == "25% (1/4)" and share(0, 0) == "-"
    print("ok", {k: j[k] for k in ("state", "departed", "arrived")})


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        test()
    elif sys.argv[1:2] == ["--trip"] and len(sys.argv) == 4:
        show(*sys.argv[2:])
    elif not sys.argv[1:]:
        build()
    else:
        sys.exit(__doc__)
