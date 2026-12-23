"""The Budget page's numbers: riders a day at each number of buses and bus-km a day, for (1) a LAJU network and (2) BAS.MY's
own routes with more trips. Slow, so it is done beforehand; the website only reads results/budget.json (server /budget).
Everything it makes sits in results/budget/<score version>: a new score starts an empty folder, so versions never mix.
Each command goes on where it stopped; "i/n" is worker i of n (0/3, 1/3, 2/3), each doing its share of the list.

    python budget.py                 -> self-check: "ok ..."
    python budget.py run [i/n]       -> the designs: every JOBS entry not done yet, SECONDS each
    python budget.py basmy [i/n]     -> BAS.MY's routes with more trips, on up to each of CAPS buses
    python budget.py grid [i/n]      -> every design's timetable set anew at every budget of BUSES x KMS
    python budget.py build           -> the graphs' file, results/budget.json, and a table
"""
import dataclasses
import heapq
import json
import math
import os
import pickle
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import sim

OUT = Path(__file__).resolve().parent.parent / "results" / "budget.json"
WORK = OUT.parent / "budget" / sim.SCORE_VERSION
SECONDS = 300.0  # search time of one design, as the website's button
ANY = 1_000_000  # bus-km a day no fleet here can drive. Not 0: without a limit sim._share stops adding trips earlier, so a
#                  bigger budget would show fewer riders
OWNED, KM = 64, 16_087  # BAS.MY today: buses owned, bus-km a day of its timetable (rounded up)
# (buses, km): runs
POINTS = {(OWNED, KM): 10, (OWNED, 17_000): 5, (OWNED, 18_000): 5, (OWNED, 20_000): 5, (OWNED, 24_000): 5,
          (OWNED, 28_000): 5, (OWNED, ANY): 5, (50, ANY): 5, (80, ANY): 5, (100, ANY): 5, (150, ANY): 5,
          (OWNED, 14_000): 3, (40, ANY): 3}
AGAIN = ((OWNED, 18_000, 100), (OWNED, 24_000, 100), (100, ANY, 100))  # run again from zero: must land in the range shown
JOBS = [(b, km, s) for s in range(max(POINTS.values())) for (b, km), n in POINTS.items() if s < n] + list(AGAIN)
BUSES = (40, 45, 50, 55, 60, 64, 70, 80, 90, 100, 110, 125, 150, 175, 200)
KMS = (14_000, 15_000, KM, 17_000, 18_000, 19_000, 20_000, 22_000, 24_000, 26_000, 28_000, 30_000, 33_000, 36_000, 40_000,
       45_000, 50_000, 55_000, 60_000, 70_000, 80_000, 90_000)
CAPS = (64, 80, 100, 125, 150, 200, 52)  # BAS.MY's routes: most buses on the road at once


def _kept(name, make):
    """make()'s answer, kept in WORK so that every worker reads the same map."""
    f = WORK / name
    if not f.exists():
        WORK.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}")
        tmp.write_bytes(pickle.dumps(make()))
        tmp.replace(f)
    return pickle.loads(f.read_bytes())


def _map():
    """(Problem, drawing data, routes to design, locked routes) of the whole state with today's key stops, the map of the fair
    result (1.80x). Not rl.target()'s: that request keeps the stop spots of before score v4.3."""
    import server

    return _kept("state.pkl", lambda: server._problem(server.DesignRequest(bbox=server.KELANTAN, n_stops=150, n_routes=16,
                                                                           max_buses=OWNED)))


def _basmy():
    """(Problem, routes, headways per period) of BAS.MY's real timetable."""
    import exam

    def make():
        p, _, rs, heads, *_ = exam.load("BAS.MY today")
        return p, rs, heads

    return _kept("basmy.pkl", make)


def _at(p, buses, km):
    """p with this budget: vehicle-hours are left free (more km need more hours) and reported."""
    return dataclasses.replace(p, budget=buses, budget_km=float(km), budget_vh=0.0)


def _low():
    """Below normal priority: the owner keeps using the laptop."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    else:
        os.nice(10)


def run(i=0, n=1, seconds=SECONDS):
    """search.design (the website's own) for every job of this worker's share without a file yet."""
    import torch

    import routes
    import search
    import server

    torch.set_num_threads(2)
    p, _, k, lk = _map()
    for b, km, seed in JOBS[i::n]:
        f = WORK / f"run-{b}-{km}-{seed}.json"
        if f.exists():
            continue
        q, t0 = _at(p, b, km), time.time()
        routes._joiners(q)
        rs = search.design(q, k, lk, seconds, seed)
        m = sim.evaluate(q, rs)
        server._save(f, {"buses": b, "km": km, "seed": seed, "seconds": seconds, "riders": m["riders"],
                         "violation": m["violation"], "routes": [list(map(int, r)) for r in rs]})
        print(f"{time.strftime('%H:%M')} {f.stem}: {m['riders']:,.0f} riders, {m['bus_km_day']:,.0f} km, {m['fleet']} buses, "
              f"broken {m['violation']:.3f}, {time.time() - t0:.0f} s", flush=True)


def _cell(m):
    """What the graphs need of an evaluation: riders (0 = a rule is broken), km, buses out at the busiest time,
    vehicle-hours, people near a stop, RM a day."""
    legal = round(m["violation"], 6) == 0
    return [round(m["riders"] if legal else 0.0, 1), round(m["bus_km_day"]), int(m["fleet"]), round(m["vh_day"]),
            round(m["covered"]), round(m["cost_day"])]


def retime(p, rs, buses=BUSES, kms=KMS):
    """One design at every budget: its timetable set anew (sim.evaluate). -> cells[bus][km]. A km limit it no longer
    reaches changes nothing, so the rest of that row is the same."""
    rows = []
    for b in buses:
        row = []
        for km in kms:
            free = len(row) > 1 and row[-1] == row[-2] and row[-1][1] < 0.97 * kms[len(row) - 2]
            row.append(row[-1] if free else _cell(sim.evaluate(_at(p, b, km), rs)))
        rows.append(row)
    return rows


def grid(i=0, n=1):
    import server

    p = _map()[0]
    for f in sorted(WORK.glob("run-*.json"))[i::n]:
        g = WORK / f"grid-{f.stem[4:]}.json"
        if not g.exists():
            t0 = time.time()
            server._save(g, retime(p, json.loads(f.read_text())["routes"]))
            print(f"{time.strftime('%H:%M')} {g.stem}: {time.time() - t0:.0f} s", flush=True)


def more_trips(p, rs, heads, cap, seconds=600.0):
    """BAS.MY's routes as they are, trips added one step at a time: always the route and period (its next faster clock-face
    headway, sim.CLOCK) that wins the most riders per extra bus-km, on at most `cap` buses at once. Lazy greedy: a stale
    gain is worked out again before it is used. -> the _cell after each step, the real timetable first"""
    ev = lambda H: sim.evaluate(p, rs, fixed=H.tolist())
    H, end, step = np.array(heads, float), time.time() + seconds, 1
    m = ev(H)
    cell = lambda m: [round(m["riders"], 1), *_cell(m)[1:]]  # the real timetable breaks LAJU's rules: riders count all the same
    out, fresh = [cell(m)], {}
    heap = [(-math.inf, 0, r, k) for r in range(H.shape[0]) for k in range(H.shape[1])]
    while heap and time.time() < end:
        v, seen, r, k = heapq.heappop(heap)
        if seen == step:
            H, m = fresh[r, k]
            step += 1
            out.append(cell(m))
        faster = [c for c in sim.CLOCK if c < H[r, k] - 1e-9]
        if not faster:
            continue
        G = H.copy()
        G[r, k] = max(faster)
        g = ev(G)
        gain = (g["riders"] - m["riders"]) / max(g["bus_km_day"] - m["bus_km_day"], 1e-9)
        if g["fleet"] <= cap and gain > 0:
            fresh[r, k] = G, g
            heapq.heappush(heap, (-gain, step, r, k))
    return out


def basmy(i=0, n=1):
    import server

    p, rs, heads = _basmy()
    for cap in CAPS[i::n]:
        f = WORK / f"basmy-{cap}.json"
        if not f.exists():
            t0, out = time.time(), more_trips(p, rs, heads, cap)
            server._save(f, out)
            print(f"{time.strftime('%H:%M')} {f.stem}: {len(out)} steps to {out[-1][0]:,.0f} riders, {out[-1][1]:,.0f} km, "
                  f"{out[-1][2]} buses, {time.time() - t0:.0f} s", flush=True)


def best_below(cells):
    """cells[bus][km] (None = cannot be run) -> each the most riders of itself and every smaller budget: whoever has more buses
    or km can still run the smaller timetable, so more never shows fewer riders."""
    out = [[None] * len(cells[0]) for _ in cells]
    for i, row in enumerate(cells):
        for j, c in enumerate(row):
            near = [c, out[i - 1][j] if i else None, out[i][j - 1] if j else None]
            out[i][j] = max((x for x in near if x and x[0] > 0), key=lambda x: x[0], default=None)
    return out


def _middle(cells):
    """The middle run: each number's median over the runs of one point (a run that breaks a rule counts as 0 riders)."""
    return [statistics.median(c) for c in zip(*cells)]


def spread(runs):
    """How far one run lands from its point's median, as factors [low, high] that hold 19 of 20 runs: all points pooled,
    since 5 runs alone are too few. sqrt(n/(n-1)) undoes the pull of a run on its own median. runs: riders per point."""
    off = [math.log(r / statistics.median(x)) * math.sqrt(len(x) / (len(x) - 1)) for x in runs if min(x) > 0 for r in x]
    return [round(float(v), 4) for v in np.exp(np.quantile(off, (0.025, 0.975)))]


def build():
    """Every saved run -> OUT, the only file the website reads, and one drawing per designed point (net-*.json). A cell of
    the LAJU grid is the best point's middle run at that budget; BAS.MY's is the best step more_trips found within it."""
    import experiments
    import server

    t0 = time.time()
    p, net, *_ = _map()
    runs = {(b, km): [s for s in range(n) if (WORK / f"grid-{b}-{km}-{s}.json").exists()] for (b, km), n in POINTS.items()}
    grids = {k: [json.loads((WORK / f"grid-{k[0]}-{k[1]}-{s}.json").read_text()) for s in v] for k, v in runs.items() if v}
    own = {k: [json.loads((WORK / f"run-{k[0]}-{k[1]}-{s}.json").read_text()) for s in runs[k]] for k in grids}
    legal = {k: [d["riders"] if round(d["violation"], 6) == 0 else 0.0 for d in v] for k, v in own.items()}
    keys = [k for k in grids if statistics.median(legal[k]) > 0]
    top = max(b for b, _ in keys)
    laju = best_below([[max((_middle([g[i][j] for g in grids[k]]) + [n] for n, k in enumerate(keys)), key=lambda c: c[0])
                        if b <= top else None for j in range(len(KMS))] for i, b in enumerate(BUSES)])
    laju = [row if b <= top else [None] * len(KMS) for b, row in zip(BUSES, laju)]  # never past the most buses designed for
    steps = [c for cap in CAPS if (WORK / f"basmy-{cap}.json").exists() for c in json.loads((WORK / f"basmy-{cap}.json").read_text())]
    basmy_ = [[max((c for c in steps if c[2] <= b and c[1] <= km), key=lambda c: c[0], default=None) for km in KMS] for b in BUSES]
    low, high = spread([v for k, v in legal.items() if k in keys and len(v) >= 5])
    for n, k in enumerate(keys):  # the map's picture: the run nearest its point's median
        mid = statistics.median(legal[k])
        rs = min(zip(own[k], legal[k]), key=lambda x: abs(x[1] - mid))[0]["routes"]
        q = _at(p, *k)
        out = server._output(q, net, rs, server.DesignRequest(bbox=server.KELANTAN, n_stops=150, n_routes=16, max_buses=k[0]), why=False)
        out.pop("model")
        server._save(WORK / f"net-{n}.json", out)
    again = []
    for b, km, seed in AGAIN:
        f = WORK / f"run-{b}-{km}-{seed}.json"
        if f.exists() and (b, km) in keys:
            r, mid = json.loads(f.read_text())["riders"], statistics.median(legal[b, km])
            again.append({"buses": b, "km": km, "riders": r, "low": mid * low, "high": mid * high, "in": mid * low <= r <= mid * high})
    out = {"score_version": sim.SCORE_VERSION, "made": time.strftime("%Y-%m-%d"), "seconds": SECONDS,
           "runs": sum(map(len, own.values())), "people": round(net["people"]), "rm_km": sim.C_KM, "owned": OWNED,
           "today": steps[0] if steps else None, "buses": BUSES, "kms": KMS, "laju": laju, "basmy": basmy_, "range": [low, high],
           "points": [{"buses": b, "km": km, "riders": sorted(legal[b, km])} for b, km in keys], "again": again}
    server._save(OUT, out)
    experiments.record("budget", {"seconds": SECONDS, "points": [[*k, len(v)] for k, v in own.items()]},
                       {k: out[k] for k in ("points", "range", "again", "today")}, start=t0)
    base = steps[0][0] if steps else math.nan
    for (b, km), v in legal.items():
        print(f"{b:>4} buses {km:>9,} km: {len(v)} runs, {sum(x == 0 for x in v)} break a rule, median {statistics.median(v):,.0f} "
              f"({statistics.median(v) / base:.2f}x), {min(v):,.0f} to {max(v):,.0f}")
    print("19 of 20 runs land within", low, "to", high, "of the median;", [(a["buses"], a["km"], round(a["riders"]), a["in"]) for a in again])


if __name__ == "__main__" and len(sys.argv) > 1:
    _low()
    share = tuple(map(int, sys.argv[2].split("/"))) if len(sys.argv) > 2 else (0, 1)
    {"run": run, "basmy": basmy, "grid": grid, "build": lambda *_: build()}[sys.argv[1]](*share)
    sys.exit()
if __name__ == "__main__":
    a, b = [10, 1, 1, 1, 1, 1], [8, 2, 1, 1, 1, 1]
    assert best_below([[None, a], [[0, 9, 9, 9, 9, 9], b]]) == [[None, a], [None, a]]  # the smaller budget's timetable is kept
    assert spread([[90.0, 100.0, 110.0]] * 9) == [round((0.9) ** 1.5 ** 0.5, 4), round(1.1 ** 1.5 ** 0.5, 4)]
    assert len(set(JOBS)) == len(JOBS) == sum(POINTS.values()) + len(AGAIN)
    print("ok", len(JOBS), "designs,", len(BUSES) * len(KMS), "budgets")
