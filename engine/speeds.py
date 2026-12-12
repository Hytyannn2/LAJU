"""Bus speeds by road class and period from the GPS log (plan.md section 15.2 steps 1-4; T-D1 part 1: observe and fit, nothing
applied then; since 2026-12-12 kelantan.ROADS holds the all-day medians of 36 days, score v4.2).

    python speeds.py --test                          -> self-check: "ok ..."
    python speeds.py [--days 2026-12-01,...] [--out ..\\results\\speeds]
                                                     -> speeds.npz and table.txt there, and the table printed

observe: per day, per (bus, trip), the pings snapped to trace road nodes (basmy_map._match). Each pair of consecutive matched
pings under GAP_S seconds apart gives the directed links of its hop (node order = direction of travel); each link gets its
metres and its share of the pair's seconds. Pairs with a stopped ping (gps.fill's rule: dwell) are dropped.
fit: per OSM road class, per kelantan.PERIODS period and all day: the median km/h weighted by metres (a plain weighted median;
the WLS of section 15.2 comes later) and the mean (metres over seconds). Under MIN_N observations the class keeps its
kelantan.ROADS constant. Reads cache/gps, cache/trace_roads.npz and the OSM extract; writes nothing in engine/cache/.
"""
import argparse
import csv
import datetime as dt
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import basmy_map
import gps

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "speeds"
GAP_S = 120     # consecutive matched pings this many seconds apart or more make no pair
FROZEN_S = 600  # no bus time for this long in service hours (SERVICE): a frozen feed, or the logger off
SERVICE = (6, 22)
MIN_N = 30      # observations a class needs before its observed speed replaces the kelantan.ROADS constant
VERSION = "speeds.py 2 (T-D1 part 1, 2026-12-09; fixes 2026-12-10: stale rows, stopped pings, table column)"
FIELDS = ("day", "u", "v", "cls", "metres", "seconds", "hour")


def _classes(u, v):
    """OSM highway class of each trace link (u, v), in their order. basmy_map._roads() numbered nodes and links from one OSM
    read, but cached no class: the same read is repeated here and checked against u, v."""
    import kelantan

    g = kelantan._osm("lines", "highway IN (%s)" % ",".join(f"'{k}'" for k in (*kelantan.ROADS, *basmy_map.SMALL_ROADS)))
    xy = [np.asarray(line.coords)[:, :2] for line in g.geometry]
    _, node = np.unique(np.vstack(xy).round(7), axis=0, return_inverse=True)
    node, way = node.ravel(), np.repeat(np.arange(len(xy)), [len(c) for c in xy])
    a = np.flatnonzero((way[:-1] == way[1:]) & (node[:-1] != node[1:]))
    pair, first = np.unique(np.sort(np.column_stack([node[a], node[a + 1]]), 1), axis=0, return_index=True)
    assert np.array_equal(pair, np.column_stack([u, v])), "OSM read differs from basmy_map's trace roads: rebuild them"
    return g["highway"].to_numpy().astype(str)[way[a][first]]


def net():
    """(P, K, near, keys, classes) of the trace roads: nodes in metres, km both ways, a cKDTree of P, and per link (sorted by
    key = smaller node * N + larger node) its OSM class. Read only."""
    from scipy.spatial import cKDTree

    P, K = basmy_map._roads()
    d = np.load(basmy_map.TRACE_ROADS)
    u, v, N = d["u"], d["v"], len(P)
    keys = np.minimum(u, v) * N + np.maximum(u, v)
    o = np.argsort(keys)
    return P, K, cKDTree(P), keys[o], _classes(u, v)[o]


def frozen_gaps(rows):
    """Stretches in service hours with no bus time for over FROZEN_S: a frozen feed or the logger off. The CSV has no logger
    clock, so the two cannot be told apart here; pairs across a stretch are dropped by GAP_S anyway."""
    t = sorted({dt.datetime.fromisoformat(r["time"]) for r in rows})
    return [f"{a:%H:%M}-{b:%H:%M}" for a, b in zip(t, t[1:])
            if (b - a).total_seconds() > FROZEN_S and SERVICE[0] <= a.hour and b.hour < SERVICE[1]]


def observe(day, rows, net, ways):
    """One day's log rows (dicts) -> (links, counts). links: (day, u, v, class, metres, seconds, hour) per directed link a bus
    travelled. counts: pings, repeated timestamps dropped, dots off the road, pairs, pairs 120 s or more apart, pairs with
    a stopped ping, links kept."""
    P, K, near, keys, cls = net
    N = len(P)
    rows = list(gps.fill(sorted(rows, key=lambda r: r["time"]), ways))  # sets "status" (STOPPED_AT) as the logger's fill does
    c = dict.fromkeys(("pings", "repeated", "raw", "pairs", "long", "stopped", "links"), 0)
    trips = defaultdict(list)
    for r in rows:
        if r["trip"]:
            trips[r["bus"], r["trip"]].append(r)
    out = []
    for rs in trips.values():
        pings, seen = [], set()
        for r in rs:
            if r["time"] in seen:
                c["repeated"] += 1
                continue
            seen.add(r["time"])
            pings.append(r)
        c["pings"] += len(pings)
        if len(pings) < 2:
            continue
        xy = [gps._xy(float(r["lat"]), float(r["lng"])) for r in pings]
        t = [dt.datetime.fromisoformat(r["time"]) for r in pings]
        _, raw, hops = basmy_map._match(xy, K, P, near)
        c["raw"] += raw
        for (k1, h1), (k2, h2) in zip(hops, hops[1:]):
            c["pairs"] += 1
            sec = (t[k2] - t[k1]).total_seconds()
            if not 0 < sec < GAP_S:
                c["long"] += 1
                continue
            if any(r.get("status") == "STOPPED_AT" for r in pings[k1:k2 + 1]):  # dwell at either end or in between (dots
                # within basmy_map.JITTER_M of the last are not matched, so a bus standing at a stop sits inside a pair)
                c["stopped"] += 1
                continue
            if len(h2) < 2 or h2[0] != h1[-1]:  # no road between the two dots (one-node hop: the trace starts or stands)
                continue
            legs = list(zip(h2, h2[1:]))
            m = [math.hypot(*(P[b] - P[a])) for a, b in legs]
            total, hour = sum(m), t[k1].hour
            for (a, b), mi in zip(legs, m):
                i = np.searchsorted(keys, min(a, b) * N + max(a, b))
                out.append((day, a, b, cls[i], mi, sec * mi / total, hour))
            c["links"] += len(legs)
    return out, c


def wmedian(x, w):
    """Weighted median: the first value where the cumulative weight reaches half."""
    o = np.argsort(x)
    cum = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cum, cum[-1] / 2)])


def fit(cls, metres, seconds, hour):
    """Arrays of observations -> ({class: {column: (n, median km/h, mean km/h)}}, classes in table order). Columns: "all" and
    the period names of kelantan.PERIODS. Mean = metres over seconds (distance-weighted)."""
    import kelantan

    cols = [("all", np.ones(len(cls), bool))] + [(name, (hour >= s) & (hour < e)) for name, s, e in kelantan.PERIODS]
    present = set(cls.tolist())
    order = [c for c in kelantan.ROADS if c in present] + sorted(present - set(kelantan.ROADS))
    kmh = metres / seconds * 3.6
    res = {}
    for c in order:
        res[c] = {}
        for name, sel in cols:
            k = (cls == c) & sel
            n = int(k.sum())
            res[c][name] = (n, wmedian(kmh[k], metres[k]) if n else None,
                            metres[k].sum() / seconds[k].sum() * 3.6 if n else None)
    return res, order


def table(res, order, days, nobs, report):
    """The printed and saved table: road class, constant today, observed median and mean, observations, the one used, and
    each period's median (observations)."""
    import kelantan

    fmt = lambda x: "-" if x is None else f"{x:.1f}"
    names = [name for name, _, _ in kelantan.PERIODS]
    lines = [f"speeds.py: observed bus speeds, km/h. Days {days}, {nobs} link observations. {VERSION}.",
             "median: weighted by metres; mean: metres over seconds. used = median if n >= %d, else the constant." % MIN_N,
             "", f"{'road class':<15}{'today':>6}{'median':>8}{'mean':>8}{'n':>9}{'used':>7}  "
             + "  ".join(f"{name} {s}-{e} (median n)" for name, s, e in kelantan.PERIODS)]
    for c in order:
        n, med, mean = res[c]["all"]
        const = kelantan.ROADS[c][0] if c in kelantan.ROADS else None
        used = med if n >= MIN_N else const
        cells = ["%s (%d)" % (fmt(res[c][p][1]) if res[c][p][0] >= MIN_N else "-", res[c][p][0]) for p in names]
        note = "" if n >= MIN_N else "  <- under %d: constant kept" % MIN_N
        lines.append(f"{c:<15}{fmt(const):>6}{fmt(med):>8}{fmt(mean):>8}{n:>9}{fmt(used):>7}  " + "  ".join(cells) + note)
    return "\n".join(lines + [""] + report) + "\n"


def build(days=None):
    """Observe every day file (all, or the days named) -> (arrays of the links, report lines, first and last day)."""
    files = [f for f in sorted(gps.OUT.glob("*.csv")) if not days or f.stem in days]
    if not files:
        raise SystemExit("no day file matches")
    nt, ways = net(), gps.timetable()
    links, report = [], []
    for f in files:
        with open(f, newline="", encoding="utf-8") as h:
            rows = [r for r in csv.DictReader(h) if r["time"].startswith(f.stem)]  # the feed re-sends a sleeping bus's
            # last dot from the day before: logged again in this day's file, it made false overnight "frozen" stretches
        gaps = frozen_gaps(rows)  # before observe: fill changes the rows
        got, c = observe(f.stem, rows, nt, ways)
        links += got
        report.append(f"{f.stem}: {len(rows)} rows, {c['pings']} pings ({c['repeated']} repeated times dropped, {c['raw']} dots "
                      f"off the road), {c['pairs']} pairs ({c['long']} 120 s or more apart, {c['stopped']} with a stopped ping), "
                      f"{c['links']} links kept; frozen stretches: {', '.join(gaps) or 'none'}")
        print(report[-1], flush=True)
    a = {k: np.array(x) for k, x in zip(FIELDS, zip(*links))}
    return a, report, files[0].stem, files[-1].stem


def test():
    """Synthetic: 40 km/h along 10 nodes 333.33 m apart, a dot every 30 s on each node (one dot repeated): observe and fit
    recover 40 km/h within 5%."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    n = 10
    P = np.column_stack([np.arange(n) * 333.33, np.zeros(n)])
    u, v = np.arange(n - 1), np.arange(1, n)
    K = csr_matrix((np.full(n - 1, 0.33333), (u, v)), shape=(n, n))
    K = K.maximum(K.T)
    nt = (P, K, cKDTree(P), u * n + v, np.array(["trunk"] * (n - 1)))
    base = dt.datetime(2026, 12, 1, 8)
    rows = [{"bus": "B1", "trip": "249_1_WD_2", "lat": "0", "lng": str(i * 333.33 / 110_800),
             "time": (base + dt.timedelta(seconds=30 * i)).isoformat()} for i in range(n)]
    rows.append(dict(rows[3]))  # a repeated timestamp: dropped
    links, c = observe("2026-12-01", rows, nt, {})
    assert c["repeated"] == 1 and c["links"] == n - 1 and c["stopped"] == 0, c
    a = {k: np.array(x) for k, x in zip(FIELDS, zip(*links))}
    res, _ = fit(a["cls"], a["metres"].astype(float), a["seconds"].astype(float), a["hour"].astype(int))
    n_all, med, mean = res["trunk"]["all"]
    assert n_all == n - 1 and abs(med - 40) < 2 and abs(mean - 40) < 2, res
    print(f"ok synthetic 40 km/h: {c['links']} links kept, {c['repeated']} repeated dot dropped, median {med:.2f} "
          f"and mean {mean:.2f} km/h (within 5%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", help="day files to use, comma separated (default: all in cache/gps)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        test()
        raise SystemExit
    a, report, first, last = build(set(args.days.split(",")) if args.days else None)
    res, order = fit(a["cls"], a["metres"].astype(float), a["seconds"].astype(float), a["hour"].astype(int))
    text = table(res, order, f"{first} to {last} ({len(report)} day files)", len(a["cls"]), report)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "speeds.npz", days=np.array([first, last]), rows=np.array(len(a["cls"])),
                        version=np.array(VERSION), **a)
    (args.out / "table.txt").write_text(text, encoding="utf-8")
    print(text)
    print("wrote", args.out / "speeds.npz", "and", args.out / "table.txt")
