"""Scores every small plan of made-up maps of 4-6 stops with the real score (sim.py), in every order and direction and with every
budget, and reports each rule that breaks. No real data. The other checkers: check_orders.py (Train and Move stops), check_ai.py.

    python check_score.py          the real code must break no rule, and every planted bug must be caught (exit code 1 if not)
    python check_score.py turn     only the parts with "turn" in their name

The model is Slow: a second, plain scorer that knows only the published rules (vault: Score.md) and shares no code with sim.py
but its constants. Where the two differ, one of them is wrong.

The rules, "must never happen" (approved by the owner 2026-12-26):
 1 the same routes in another order get another score               6 buses, bus-hours or bus-km over budget, and the score says nothing
 2 a route written from its other end gets another score            7 a bus must carry more people than it holds in the busiest hour
 3 a score depends on what was scored before it                     8 a bus skips stops, people walk further, and no rider gets the time
 4 riders counted twice or from nowhere, or parts that do not       9 a trick pays: a route listed twice, or a stop passed twice, makes
   add up to the whole                                                a "hub" with quick changes or wins riders
 5 one more bus in the budget means fewer riders                   10 a plan that breaks a road rule ranks above one that breaks none
"""
import math
import random
from collections import Counter
from dataclasses import fields, replace
from itertools import combinations, permutations, product

import numpy as np
from scipy.sparse import csr_matrix

import check_orders as c
import routes
import sim

inf, at = np.inf, lambda n, *on: np.isin(np.arange(n), on)


def city(n, links, trips=30, per_km=0.4, mids=0, **kw):
    """A toy map with everything score v3 reads. links: (a, b, minutes there, minutes back); per_km: km a minute covers."""
    p = c.toy(n, links)
    on = np.isfinite(p.time)
    ends = [(a, b) for a, b in combinations(range(n), 2) if on[a, b]]
    od = p.od * trips
    hours = kw.pop("period_h", (4.0, 14.0))
    parts = np.array([0.6, 0.4]) if len(hours) == 2 else np.ones(1)
    cells = kw.pop("cells", None)
    return replace(p, **{**dict(
        od=od, km=np.where(on, (p.time + p.time.T) / 2 * per_km, inf), max_len=4, headways=sim.HEADWAYS, mids=np.where(on, mids, 0),
        walk=np.full(n, 10.0), walk_save=np.where(on, 2.0, 0), walk_weight=2.0, transfer_min=10.0, max_transfers=2,
        drive=0.8 * sim.quickest(p)[0] + 4, asc=20.0, budget=6.0, od_captive=od * 0.2, period_h=hours,
        od_k=np.stack([od * x for x in parts]), captive_k=np.stack([od * 0.2 * x for x in parts]),
        cover_cells=csr_matrix(np.eye(n + len(ends))), cover_pop=np.r_[np.full(n, 100.0), np.full(len(ends), 60.0)],
        cover_links=np.array(ends)), **kw})


RING = [(0, 1, 7.1, 7.1), (1, 2, 8.3, 9.2), (2, 3, 6.7, 6.7), (3, 4, 11.9, 7.3), (4, 0, 7.7, 7.7), (2, 5, 8.9, 8.9)]
LINE = [(0, 1, 17.3, 17.3), (1, 2, 18.1, 18.1), (2, 3, 19.7, 19.7), (3, 4, 16.9, 16.9), (1, 4, 21.1, 21.1)]


def maps():
    return {
        "ring": city(6, RING),
        "turn": city(6, RING, uturn={(1, 2, 3): 10.0, (3, 2, 1): 6.3, (0, 1, 2): 0.0, (2, 1, 0): 4.1}, rest_min=np.array([0, 9, 0, 0, 14, 0.0])),
        "express": city(5, LINE, per_km=0.8, mids=12, budget=12.0, min_cover=500.0),
        "stations": city(6, RING, hubs=at(6, 1, 2), budget=10.0),
        "limits": city(6, RING, budget=9.0, budget_vh=70.0, budget_km=1400.0, must_run=(True, False)),
        "rules": city(6, RING, max_route_min=25, min_route_min=12, rest_end=at(6, 0, 2, 3, 5), towns=((0,), (5,)), min_cover=420.0,
                      dead=frozenset({(1, 2, 3), (3, 2, 1)}), max_detour=1.5, budget=26.0),
        "crowd": city(5, RING[:5], trips=400, period_h=(18.0,), budget=30.0),
        "price": city(6, RING, budget=0.0, rider_value=25.0),
        "cost": replace(city(5, LINE, per_km=0.8, mids=12), drive=None, od_k=None, captive_k=None, od_captive=None, period_h=(), budget=0.0),
    }


def plans(p, k, most):
    """Every plan of k routes of the map, or `most` of them drawn with fixed dice."""
    every = [list(x) for x in combinations(c.all_routes(p), k)]
    return every if len(every) <= most else random.Random(k).sample(every, most)


near = lambda a, b: abs(a - b) <= 1e-7 * max(1, abs(a), abs(b))
show = lambda a, b: f"{a:.6g} against {b:.6g}"


# --- The model -----------------------------------------------------------------------------------------------------------------

def slow(p, rs, m, gives=True):
    """The riders of a plan at the headways, hubs' rule and skipped stops of its metrics m, by trying every change by hand.
    gives: whether a bus that skips stops is quicker for its riders. -> riders, boardings, shares by changes, loads per link"""
    n, wait = len(p.od), sim.WAIT_WEIGHT
    lines = Counter(s for r in {c.same(r) for r in rs} for s in set(r))
    hubs = {s for s, k in lines.items() if k >= 3 or k >= 2 and p.hubs is not None and p.hubs[s]}
    walk = p.walk.copy()
    for a, b in {x for r, e in zip(rs, m["express"]) for (u, v), skip in zip(zip(r, r[1:]), e) if not skip for x in ((u, v), (v, u))}:
        walk[a] -= p.walk_save[a, b]
    legs = {}  # (route, from, to) -> minutes on the bus, links driven
    for i, (r, e) in enumerate(zip(rs, m["express"])):
        for q, skips in ((r, e), (r[::-1], e[::-1])):
            for x in range(len(q)):
                t, used = 0.0, []
                for y in range(x + 1, len(q)):
                    a, b = q[y - 1], q[y]
                    t += p.time[a, b] - (sim.DWELL_MIN * p.mids[a, b] if skips[y - 1] and gives else 0)
                    if y >= 2:
                        t += p.uturn.get((q[y - 2], a, b), 0)
                    used.append((i, a, b))
                    legs[i, q[x], b] = t, tuple(used)
    out = {"riders": 0.0, "boardings": 0.0, "by": np.zeros(3), "chose": 0.0, "loads": Counter(), "on": Counter(), "tie": False}
    for k in range(len(p.period_h or (0,))):
        head = [row[k] for row in m["periods"]]
        od, cap = p.od_k[k], p.captive_k[k]
        for o in range(n):
            best, level, now = {}, set(), {o: (0.0, ())}  # after b boardings: stop -> (felt minutes, links driven)
            for b in range(1, 6):
                nxt = {}
                for s, (t, used) in now.items():
                    for (i, a, z), (ride, over) in legs.items():
                        if a != s or not head[i] or z == o:
                            continue
                        w = head[i] / 2 if b == 1 or s not in hubs else min(sim.TIMED_MIN, head[i] / 2)
                        t2 = t + wait * w + ride + (p.transfer_min if b > 1 else 0)
                        if z in nxt and abs(t2 - nxt[z][0]) < 1e-6 and nxt[z][1] != used + over:
                            level.add((b, z))  # two ways as quick: either may carry them
                        if z not in nxt or t2 < nxt[z][0] - 1e-6:
                            level.discard((b, z))
                            nxt[z] = t2, used + over
                now = nxt
                for z, (t, used) in now.items():
                    best.setdefault(z, []).append((t, b, used))
            for d, ways in best.items():
                ways.sort(key=lambda w: w[:2])
                t, b, used = ways[0]
                if len(ways) > 1 and ways[1][0] - t < 1e-6 or level:
                    out["tie"] = True
                gap = t + p.walk_weight * (walk[o] + walk[d]) + p.asc - p.drive[o, d]
                go = (od[o, d] - cap[o, d]) / (1 + math.exp(sim.THETA * gap)) + cap[o, d] / (1 + math.exp(sim.THETA * (gap - sim.LIFT_MIN)))
                out["chose"] += go
                if b <= p.max_transfers + 1:
                    out["riders"] += go
                    out["boardings"] += go * b
                    out["by"][b - 1] += go
                    for i, *x in used:
                        out["loads"][tuple(x)] += go
                        out["on"][i, tuple(x)] += go
    return out


def check_sum(rep, name):
    """Rules 4, 6 and 8: every plan scored a second time by hand."""
    p = maps()[name]
    hours = np.array(p.period_h)
    for rs in plans(p, 1, 200) + plans(p, 2, 160) + plans(p, 3, 60):
        m = sim.evaluate(p, rs, detail=True)
        s = slow(p, rs, m)
        if any(map(any, m["express"])):
            free = slow(p, rs, m, gives=False)["riders"]
            rep.check("the time saved goes to the riders", 8, near(m["riders"], s["riders"]) or not near(m["riders"], free),
                      lambda: f"{rs}, skipping {m['express']}: {show(m['riders'], s['riders'])} riders")
        rep.check("riders", 4, near(m["riders"], s["riders"]), lambda: f"{rs}: {show(m['riders'], s['riders'])} by hand")
        if not s["tie"]:
            rep.check("boardings", 4, near(m["boardings"], s["boardings"]), lambda: f"{rs}: {show(m['boardings'], s['boardings'])}")
            for k in range(3):
                rep.check("shares by changes", 4, near(m[f"d{k}"], s["by"][k] / s["chose"] if s["chose"] else 0), lambda: f"{rs}: d{k}")
            for (a, b) in {x for r in rs for x in zip(r, r[1:])}:
                on = sum(y for r, load in zip(rs, m["loads"]) for x, y in zip(zip(r, r[1:]), load) if x in ((a, b), (b, a)))
                want = max(s["loads"][a, b], s["loads"][b, a])
                rep.check("loads", 4, on >= want - 0.2 and on <= s["loads"][a, b] + s["loads"][b, a] + 0.2, lambda: f"{rs}: link {a}-{b} {show(on, want)}")
        rep.check("the routes add up", 4, abs(sum(m["route_boardings"]) - m["boardings"]) < 0.1 * len(rs) and all(
            abs(d + ch - b) < 0.2 for d, ch, b in zip(m["route_direct"], m["route_change"], m["route_boardings"])), lambda: f"{rs}")
        rep.check("no more riders than people who travel", 4, 0 <= m["riders"] <= p.od.sum() and m["riders"] <= m["boardings"] + 1e-6, lambda: f"{rs}")
        # rule 6: what the headways really take
        fleet, vh, km = np.zeros(len(hours)), 0.0, 0.0
        for r, e, row in zip(rs, m["express"], m["periods"]):
            trip = sim.LAYOVER_MIN + (0 if p.rest_min is None else p.rest_min[r[0]] + p.rest_min[r[-1]])
            for q, skips in ((r, e), (r[::-1], e[::-1])):
                trip += sum(p.time[a, b] - sim.DWELL_MIN * p.mids[a, b] * x for a, b, x in zip(q, q[1:], skips))
                trip += sum(p.uturn.get(t, 0) for t in zip(q, q[1:], q[2:]))
            for k, h in enumerate(row):
                if h:
                    b = max(1, math.ceil(trip / h - 1e-9))
                    fleet[k] += b
                    vh += b * hours[k]
                    km += 2 * sum(p.km[a, b] for a, b in zip(r, r[1:])) * hours[k] * 60 / h
        rep.check("buses, hours and km as run", 6, near(m["fleet"], fleet.max()) and near(m["vh_day"], vh) and near(m["bus_km_day"], km),
                  lambda: f"{rs}: {m['fleet']}, {show(m['vh_day'], vh)}, {show(m['bus_km_day'], km)}")
        for what, used, limit in (("fleet", fleet.max(), 0 if p.rider_value else p.budget), ("vh", vh, p.budget_vh), ("km", km, p.budget_km)):
            over = bool(limit) and used > limit + 1e-6
            rep.check("over budget is said", 6, not over or m["violations"][what] > 0 and math.prod(m["penalties"].values()) > 1,
                      lambda: f"{rs}: {what} {used:.0f} of {limit:.0f}, violations {m['violations']}")
            if over:
                rep.tried["over budget: " + what] += 1


ROUTE = {"route_min", "route_min_back", "route_km", "peak_hour_load", "category", "periods", "headway", "buses", "electric",
         "route_boardings", "route_direct", "route_change"}


def differ(a, b, order, flips):
    """What of the metrics b, of the plan of a with its routes in another order and some turned round, does not fit a."""
    bad = []
    for x in a:
        u, v = a[x], b[x]
        if x in ROUTE | {"loads", "express"}:
            y = {"route_min": "route_min_back", "route_min_back": "route_min"}.get(x, x)
            u = [a[y][i] if f else a[x][i] for i, f in zip(order, flips)]
            if x in ("loads", "express"):
                u = [w[::-1] if f else w for w, f in zip(u, flips)]
        elif x == "pairs":
            continue
        if x in ("violations", "penalties"):
            u, v = sorted(u.items()), sorted(v.items())
        ok = repr(u) == repr(v) if not isinstance(u, float) else near(u, v)
        if not ok and x in ROUTE | {"loads", "violations", "penalties"}:
            ok = np.array_equal(np.array(u, object).shape, np.array(v, object).shape) and all(
                near(i, j) if isinstance(i, float) and isinstance(j, float) else i == j for i, j in zip(flat(u), flat(v)))
        if not ok:
            bad.append(x)
    return bad


def flat(x):
    return [z for y in x for z in flat(y)] if isinstance(x, (list, tuple)) else [x]


def check_order(rep, name):
    """Rules 1 and 2: every order of the routes, every choice of their first end."""
    p = maps()[name]
    for rs in plans(p, 1, 200) + plans(p, 2, 120) + plans(p, 3, 25):
        m = sim.evaluate(p, rs)
        for order, flips in product(permutations(range(len(rs))), product((False, True), repeat=len(rs))):
            if any(flips) and len(rs) == 3 and sum(flips) > 1:
                continue
            other = [rs[i][::-1] if f else rs[i] for i, f in zip(order, flips)]
            bad = differ(m, sim.evaluate(p, other), order, flips)
            rule = 2 if any(flips) else 1
            rep.check("another order" if rule == 1 else "from the other end", rule, not bad, lambda: f"{rs} as {other}: other {', '.join(bad)}")


def check_before(rep, name):
    """Rule 3: every plan after every other plan, after a changed setting, and the map itself left as it was."""
    p = maps()[name]
    some = plans(p, 1, 12) + plans(p, 2, 14) + plans(p, 3, 10)
    first = [repr(sim.evaluate(replace(p), rs)) for rs in some]
    frozen = lambda q: {f.name: repr(getattr(q, f.name).toarray().tobytes() if hasattr(getattr(q, f.name), "toarray") else
                                     getattr(q, f.name).tobytes() if isinstance(getattr(q, f.name), np.ndarray) else getattr(q, f.name)) for f in fields(q)}
    was = frozen(p)
    for a in some:
        for b, want in zip(some, first):
            q = replace(p)
            sim.evaluate(q, a)
            rep.check("after another plan", 3, repr(sim.evaluate(q, b)) == want, lambda: f"{b} after {a}")
    for rs in some:
        kept = [list(r) for r in rs]
        for what, value in (("keep", (some[0][0],)), ("asc", 35.0), ("budget", 5.0)):
            q = replace(p)
            sim.evaluate(q, rs)
            setattr(q, what, value)
            rep.check("after a changed setting", 3, repr(sim.evaluate(q, rs)) == repr(sim.evaluate(replace(p, **{what: value}), rs)), lambda: f"{rs}, {what}")
        rep.check("the plan is left alone", 3, rs == kept, lambda: f"{kept}")
    rep.check("the map is left alone", 3, frozen(p) == was, lambda: str([x for x, y in frozen(p).items() if y != was[x]]))


def check_budget(rep, name, buses=16):
    """Rule 5: every plan with 1, 2, 3 ... buses. A plan over its budget may carry more riders than with a bus more: it breaks a rule
    by more, so it ranks below; and one with more riders may be fuller (rule 7). Known limit: buses are shared one step at a time and in whole numbers, and more buses win riders who
    need more buses, so 1 step in 200 may still rank a little below the one before (Score.md); more, or a deep fall, is a bug."""
    p = maps()[name]
    falls, steps, deep, worst = [], 0, 0.0, ""
    for rs in plans(p, 1, 60) + plans(p, 2, 100) + plans(p, 3, 60):
        last = None
        for b in range(1, buses + 1):
            m = sim.evaluate(replace(p, budget=float(b)), rs)
            if last:
                steps += 1
                if m["riders"] < last["riders"] - 1e-6 and sim.key(m) >= sim.key(last):
                    falls.append(f"{rs}: {b - 1} buses {last['riders']:.1f} riders {last['periods']}, {b} buses {m['riders']:.1f} {m['periods']}")
                    if 1 - m["riders"] / last["riders"] > deep:
                        deep, worst = 1 - m["riders"] / last["riders"], falls[-1]
            last = m
    rep.tried["one more bus"], rep.tried["fewer riders with it"] = steps, len(falls)
    rep.check("few steps are worse", 5, len(falls) <= steps / 200, lambda: f"{len(falls)} of {steps}, such as {falls[0]}")
    rep.check("none is much worse", 5, deep < 0.03, lambda: f"{deep:.1%}: {worst}")


def check_full(rep, name):
    """Rule 7: seats against riders in the busiest hour, on a map with one period."""
    p = maps()[name]
    for rs in plans(p, 1, 60) + plans(p, 2, 200) + plans(p, 3, 100):
        for b in (6, 12, 30, 60):
            m = sim.evaluate(replace(p, budget=float(b)), rs)
            for r, load, cat, h in zip(rs, m["peak_hour_load"], m["category"], m["headway"]):
                room = {x[0]: x[2] for x in sim.CATEGORIES}[cat] * 60 / h
                rep.check("room on the bus", 7, load <= room + 1 or m["violation"] > 0,
                          lambda: f"{rs} on {b} buses: route {r} carries {load} an hour in {room:.0f} seats, a bus every {h:.0f} min")
                rep.tried["more than half full"] += load > room / 2


rank = lambda rs, m: (routes.twice(rs), *sim.key(m))  # as rl._rank does (not imported: it needs torch)


def check_trick(rep, name):
    """Rule 9: a route added a second time, either way round; and a route that comes past a stop twice."""
    p = maps()[name]
    for rs in plans(p, 1, 60) + plans(p, 2, 120):
        m = sim.evaluate(p, rs)
        for r in rs:
            for again in (r, r[::-1]):
                x = sim.evaluate(p, rs + [again])
                rep.check("a route twice makes no hub", 9, x["hubs"] == m["hubs"], lambda: f"{rs} and {again} again: hubs {x['hubs']}, was {m['hubs']}")
                rep.check("a route twice never ranks better", 9, rank(rs + [again], x) > rank(rs, m),
                          lambda: f"{rs} and {again} again: {x['riders']:.1f} riders, was {m['riders']:.1f}; hubs {x['hubs']}, was {m['hubs']}")
    for a, b in {x for r in c.all_routes(p) for x in zip(r, r[1:])}:
        x = sim.evaluate(p, [[a, b, a]])
        rep.check("a stop passed twice is no hub", 9, not x["hubs"], lambda: f"{[a, b, a]}: hubs {x['hubs']}")


def broken(p, rs, m):
    """The road rules a plan breaks, by hand."""
    out = set()
    for r in rs:
        go, back = (sum(p.time[a, b] for a, b in zip(q, q[1:])) for q in (r, r[::-1]))
        turn = [sum(p.uturn.get(t, 0) for t in zip(q, q[1:], q[2:])) for q in (r, r[::-1])]
        out |= {"short"} if go < p.min_route_min else set()
        out |= {"cap"} if p.max_route_min and max(go + turn[0], back + turn[1]) > p.max_route_min else set()
        out |= {"ends"} if p.rest_end is not None and not (p.rest_end[r[0]] and p.rest_end[r[-1]]) else set()
    for a, b in combinations(p.towns, 2):
        seen, now = set(), {i for i, r in enumerate(rs) if set(r) & set(a)}
        for _ in range(p.max_transfers):
            seen |= now
            now = {i for i, r in enumerate(rs) if any(set(r) & set(rs[j]) for j in seen)}
        out |= set() if any(set(rs[i]) & set(b) for i in now | seen) else {"towns"}
    stops = {s for r in rs for s in r}
    links = {frozenset(x) for r, e in zip(rs, m["express"]) for x, skip in zip(zip(r, r[1:]), e) if not skip}
    people = p.cover_pop @ np.r_[[s in stops for s in range(len(p.od))], [frozenset(x) in links for x in p.cover_links.tolist()]]
    out |= {"cover"} if people < p.min_cover else set()
    for k, h in enumerate(p.period_h):
        one = slow(replace(p, period_h=(h,), od_k=p.od_k[k:k + 1], captive_k=p.captive_k[k:k + 1]), rs, {**m, "periods": [[x[k]] for x in m["periods"]]})
        if one["tie"]:
            return None
        for i, (r, cat, row) in enumerate(zip(rs, m["category"], m["periods"])):
            seats = {x[0]: x[2] for x in sim.CATEGORIES}[cat] * 60 / row[k] if row[k] else inf
            out |= {"full"} if any(one["on"][i, x] / h * sim.PEAK_HOUR > seats for q in (r, r[::-1]) for x in zip(q, q[1:])) else set()
    return out | ({"fleet"} if m["fleet"] > p.budget else set())


def check_rank(rep, name):
    """Rule 10: every plan that breaks a road rule against every one that breaks none."""
    p = maps()[name]
    good, bad = [], []
    for rs in plans(p, 1, 200) + plans(p, 2, 900) + plans(p, 3, 600):
        m = sim.evaluate(p, rs)
        why = broken(p, rs, m)
        if why is None:
            continue  # two buses as quick: who rides which is not settled by the rules
        forks = m["violations"]["forks"] > 0
        rep.check("the score knows the rules broken", 10, why == {k for k, v in m["violations"].items() if v > 0} - {"forks"},
                  lambda: f"{rs}: by hand {why}, the score {m['violations']}")
        for x in why:
            rep.tried["breaks " + x] += 1
        (bad if why or forks else good).append((sim.key(m), rs))
    rep.check("some plans are legal, some are not", 10, good and bad)
    if good and bad:
        worst, best = max(good), min(bad)
        rep.check("legal plans first", 10, worst[0] < best[0], lambda: f"{best} beats {worst}")
        rep.tried["legal plans"] += len(good)


V3 = [x for x, p in maps().items() if p.drive is not None]
PARTS = [*((check_sum, x) for x in V3), *((check_order, x) for x in maps()), *((check_before, x) for x in maps()),
         *((check_budget, x) for x in V3 if x != "price"), (check_full, "crowd"), *((check_trick, x) for x in V3), (check_rank, "rules")]
PLANTED = [  # the bugs found on 2026-12-26 put back (sim v4.5), and others like them
    (1, (sim, "evaluate", "order = sorted(range(len(one)), key=one.__getitem__)", "order = list(range(len(one)))"), (check_order, "ring")),
    (2, (sim, "evaluate", "flip = [r[::-1] < r for r in routes]", "flip = [False] * len(routes)"), (check_order, "rules")),
    (2, (sim, "evaluate", "v[::-1] if flip[i] and x in", "v if flip[i] and x in"), (check_order, "ring")),
    (3, (sim, "_v3", "paths_at = {}", "paths_at = p.__dict__.setdefault('_paths', {})"), (check_before, "ring")),
    (4, (sim, "_assign", "back = p.uturn.get((r[k + 1], s, a), 0) if k + 1 < len(r) else 0", "back = turn"), (check_sum, "turn")),
    (4, (sim, "_assign", "G.data[row] = G.data[row].copy(), np.inf", "G.data[row] = G.data[row].copy(), G.data[row]"), (check_sum, "express")),
    (4, (sim, "_v3", "riders, chose = riders + float(R.sum())", "riders, chose = riders + float(R.sum()) + float(R[1:].sum())"), (check_sum, "ring")),
    (5, (sim, "_share", "short = max(short, -v)", "short = max(short, -v) if used > nb[:, k].sum() else 0.0"), (check_budget, "ring")),
    (6, (sim, "_v3", 'pen = m["penalties"] = {"fleet": 1 + OVER_BUDGET * over / p.budget} if over else {}', 'over, pen = 0, m.setdefault("penalties", {})'),
     (check_sum, "ring")),
    (6, (sim, "_share", "max(0.0, float(vh))", "0.0"), (check_sum, "limits")),
    (7, (sim, "_violations", 'm.get("full", 0.0) / nr', "0.0"), (check_full, "crowd")),
    (8, (sim, "_assign", "skip = DWELL_MIN * p.mids[a, s] if express and express[i][k - 1] else 0.0", "skip = 0.0"), (check_sum, "express")),
    (9, (sim, "_v3", "for r in {min(tuple(r), tuple(r[::-1])) for r in routes} for s in set(r)", "for r in routes for s in r"), (check_trick, "ring")),
    (10, (sim, "_violations", "_stubs(p, routes, m) / nr if p.min_route_min else 0.0", "0.0"), (check_rank, "rules")),
    (10, (sim, "key", 'round(m["violation"], 6)', "0"), (check_rank, "rules"))]


def run(number):
    return c.work((PARTS + PLANTED)[number])


if __name__ == "__main__":
    c.main(PARTS + PLANTED, run, processes=8)
