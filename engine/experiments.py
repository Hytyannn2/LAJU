"""Experiment records, health and benchmarks (plan.md T-A1, T-A4). Every training run and every design leaves one JSON
record in results/, with what it takes to repeat and compare it: seeds, configuration, code and score version, machine,
search effort, result. The commands below leave records too.

    python experiments.py                         -> self-check: "ok ..."
    python experiments.py health [run name]       -> the trained policy's health on the state map (plan.md 8.2), ~6 min:
                                                     how random it still is, how alike its designs are, where the score's
                                                     spread comes from, how much its training signal agrees with itself
    python experiments.py bench --methods rl+ga,sample --seeds 10 --seconds 300 [--generations 84] [--maps state,val]
                                                  -> each method from each seed on the maps, a table with intervals
                                                     (methods: baseline, ga, rl+ga, sample, stage2, lns, ga64, ga64-policy, ga64-serial, candidates)
    python experiments.py speed [generations]     -> the GA serial vs on the worker pool (plan.md T-B3): same best
                                                     score every generation, and the speed-up
    python experiments.py sweep [--routes 12,16,20,24,32] [--buses 64,100,200] [--seconds 300]
                                                  -> today's design per route count x fleet, one exam row each
    python experiments.py compare A.json B.json   -> is B better than A: paired Wilcoxon and a 95% bootstrap interval
    python experiments.py robust "Stage 1: E2 64 buses" ... | results/exp-A.json ...
                                                  -> riders of saved designs (or the 20 best networks of bench records, state
                                                     map) in 27 demand scenarios, each recalibrated to BAS.MY (T-O4)
    python experiments.py fair "Phase 5: 64 buses" ...  -> BAS.MY's timetable beside saved designs: riders, vehicle-hours,
                                                     bus-km, riders per bus-km (plan.md 6.5; E1 / E2 resources)
"""
import contextlib
import dataclasses
import importlib.metadata
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import sim

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
# plan.md 16.5 (T-O4): THETA x WAIT_WEIGHT x a factor on the trips of people without a vehicle
SCENARIOS = tuple(itertools.product((0.010, 0.015, 0.030), (1.5, 2.0, 2.5), (0.5, 1.0, 1.5)))
BRACKETS = ((100.0, 600.0), (0.0, 3000.0))  # asc: calib.fit's own first, so the default scenario fits exactly as it does
FIELDS = ("kind", "start", "end", "seconds", "git", "dirty", "score_version", "python", "torch", "cpu", "cores", "config",
          "seeds", "evals", "result")


def _git(*args):
    """git's answer in this repository, or None (no git on the path, not a repository)."""
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, cwd=HERE, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _cpu():
    """The processor's name as Windows shows it (platform.processor() gives only its family), else platform's."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or None


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def record(kind, config, result, seeds=None, evals=None, start=None, folder=RESULTS):
    """One experiment record, results/exp-<time>.json (FIELDS). config: every argument of the run; start: its
    time.time() at the start; evals: sim.evaluate calls it made (default: this process's sim.EVALS; worker processes
    count their own and the caller adds them up). -> the record's path"""
    import server  # its retrying all-or-nothing writer: OneDrive holds a file for a moment

    now, status = time.time(), _git("status", "--porcelain")
    d = {"kind": kind, "start": datetime.fromtimestamp(start or now).isoformat(timespec="seconds"),
         "end": datetime.fromtimestamp(now).isoformat(timespec="seconds"), "seconds": round(now - (start or now), 1),
         "git": _git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status),
         "score_version": sim.SCORE_VERSION, "python": platform.python_version(), "torch": _version("torch"),
         "cpu": _cpu(), "cores": os.cpu_count(), "config": config, "seeds": seeds,
         "evals": sim.EVALS if evals is None else int(evals), "result": result}
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"exp-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    server._save(f, json.loads(json.dumps(d, default=str)))  # paths and numpy numbers as text
    print("record:", f, flush=True)
    return f


def iqm(x):
    """Interquartile mean: the mean of the middle half (Agarwal et al. 2021), robust to one lucky or unlucky seed."""
    x = np.sort(np.asarray(x, float))
    q = len(x) // 4
    return float(x[q: len(x) - q].mean()) if len(x) else math.nan


def interval(groups, f=iqm, n=2000, seed=0):
    """95% stratified bootstrap interval of f over all groups' values, each group (a map's seeds) resampled within
    itself."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(g, float) for g in groups if len(g)]
    stats = [f(np.concatenate([g[rng.integers(len(g), size=len(g))] for g in groups])) for _ in range(n)]
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def _links(rs):
    return {(min(a, b), max(a, b)) for r in rs for a, b in zip(r, r[1:])}


def jaccard(sets):
    """Mean pairwise Jaccard similarity of route sets' undirected links: 1 = every set the same network."""
    links = {x: i for i, x in enumerate(sorted(set().union(*(_links(rs) for rs in sets))))}
    A = np.zeros((len(sets), len(links)))
    for i, rs in enumerate(sets):
        A[i, [links[x] for x in _links(rs)]] = 1
    both = A @ A.T
    J = both / np.maximum(A.sum(1)[:, None] + A.sum(1)[None] - both, 1e-9)
    return float(J[np.triu_indices(len(sets), 1)].mean())


def _state(name=None):
    """(Problem, routes to design, locked routes) of a saved run's map: rl.TARGET's (the state map) by default."""
    import rl
    import server

    d = server._run_named(name) if name else None
    if name and d is None:
        raise SystemExit(f"no saved run named {name!r}")
    p, _, k, lk = server._problem(server.DesignRequest(**d["input"]) if d else rl.target())
    return p, k, lk


def health(name=None, weights=None, n=512, grads=6):
    """The policy's health on a map (plan.md 8.2 and 20.7). Per decision of 64 designs: how sure it is (entropy, the top
    action's probability, allowed actions). Over n sampled designs: how alike they are (link Jaccard); where the spread
    of their log score comes from (riders, or the penalty multipliers); how many run over the bus budget or miss the
    coverage floor; the expected best of 8, 64 and 256. Over `grads` independent training batches: the cosine between
    their gradients (how much the training signal agrees with itself) and their norm before clipping. -> dict, recorded"""
    import types

    import torch

    import rl

    t0, e0 = time.time(), sim.EVALS
    p, k, lk = _state(name)
    net, G = rl._load(weights), rl.Graph(p, k, lk)
    sets, ent, top, allowed = [], [], [], []
    with torch.no_grad():
        H = net.encode(G)
        for b in range(n // 64):
            got, trace = rl.rollout(net, G, 64, gen=torch.Generator().manual_seed(b), H=H)
            sets += got
            for x, end, m, a, live in trace if b == 0 else ():
                logp = torch.log_softmax(net(H, G, x, end).masked_fill(~m, -1e9), -1)[live]
                ent += (-(logp.exp() * logp).sum(-1)).tolist()
                top += logp.exp().max(-1).values.tolist()
                allowed += m[live].sum(-1).tolist()
    ms = [sim.evaluate(p, rs) for rs in sets]
    score = np.array([m["score"] for m in ms])
    mult = np.array([math.prod(m["penalties"].values()) for m in ms])
    rng = np.random.default_rng(0)
    real, norms, g = torch.nn.utils.clip_grad_norm_, [], []
    torch.nn.utils.clip_grad_norm_ = lambda ps, mx: norms.append(float(real(ps, math.inf)))  # measure only, never clip
    try:
        for i in range(grads):  # rl.learn's own loss, without the optimiser step
            rl.learn(net, types.SimpleNamespace(zero_grad=net.zero_grad, step=lambda: None), G, 16,
                     torch.Generator().manual_seed(100 + i))
            g.append(torch.cat([q.grad.flatten() for q in net.parameters() if q.grad is not None]).clone())
    finally:
        torch.nn.utils.clip_grad_norm_ = real
    cos = [float(torch.nn.functional.cosine_similarity(a, b, 0)) for i, a in enumerate(g) for b in g[i + 1:]]
    best = int(score.argmin())
    out = {"map": name or rl.TARGET, "weights": str(weights or rl.MODEL), "samples": len(sets),
           "decisions": len(ent) / 64, "allowed": float(np.mean(allowed)), "entropy": float(np.mean(ent)),
           "entropy_median": float(np.median(ent)), "choices": float(np.exp(np.mean(ent))), "top": float(np.mean(top)),
           "top_over_0.9": float(np.mean(np.array(top) > 0.9)), "jaccard": jaccard(sets),
           "log_score_sd": float(np.log(score).std()), "riders_sd": float(np.log(score / mult).std()),
           "penalties_sd": float(np.log(mult).std()), "over_budget": float(np.mean([m["over"] > 0 for m in ms])),
           "under_floor": float(np.mean([m["covered"] < p.min_cover for m in ms])) if p.min_cover else 0.0,
           "best": float(score[best]), "mean": float(score.mean()),
           "best_of": {N: float(np.mean([score[rng.integers(len(score), size=N)].min() for _ in range(2000)]))
                       for N in (8, 64, 256)},
           "penalties_of_best": ms[best]["penalties"], "riders_of_best": ms[best]["riders"],
           "grad_cos": float(np.mean(cos)), "grad_cos_range": [min(cos), max(cos)], "grad_norm": float(np.mean(norms))}
    # plan.md T-O1: how the feasibility-first order agrees with the score's
    from scipy.stats import spearmanr

    order = sorted(range(len(ms)), key=lambda i: sim.key(ms[i]))
    rank = np.empty(len(ms))
    rank[order] = np.arange(len(ms))
    top_key = ms[order[0]]
    out |= {"feasible": float(np.mean([m["violation"] == 0 for m in ms])),
            "key_vs_score_spearman": float(spearmanr(rank, score).statistic),
            "best_by_key": {"score": top_key["score"], "riders": top_key["riders"], "violation": top_key["violation"],
                            "violations": top_key["violations"]}}
    record("health", {"name": name, "weights": weights, "n": n, "grads": grads}, out,
           seeds={"samples": list(range(n // 64)), "grads": [100 + i for i in range(grads)], "best_of": 0},
           evals=sim.EVALS - e0, start=t0)
    return out


def _sample(p, k, lk, seed, seconds, generations=0, t0=None):
    """The trained policy's best design of everything it draws for `seconds` (or `generations` batches of 16), the
    first one greedy. -> (routes, curve [[s, batch, best score]], batches)"""
    import torch

    import rl

    t0, net, G, curve, b = t0 or time.time(), rl._load(), rl.Graph(p, k, lk), [], 0
    with torch.no_grad():
        H = net.encode(G)
        while True:
            sets = rl.rollout(net, G, 1, greedy=True, H=H)[0] if b == 0 else []
            sets += rl.rollout(net, G, 16 - len(sets), gen=torch.Generator().manual_seed(1000 * seed + b), H=H)[0]
            for rs in sets:
                s = sim.evaluate(p, rs)["score"]
                if not curve or s < curve[-1][2]:
                    curve.append([round(time.time() - t0, 1), b, s, rs])
            b += 1
            if (b >= generations) if generations else (time.time() - t0 >= seconds):
                return curve[-1].pop(), [c[:3] for c in curve], b


def _ga(p, k, lk, seed, seconds, generations=0, t0=None, seeds=(), pool=None, propose=None):
    """routes.evolve from `seeds` for `seconds` (or `generations`). -> (routes, curve, generations)"""
    import routes

    t0, curve, best = t0 or time.time(), [], None
    for g, scored in enumerate(routes.evolve(p, k, lk, seed=seed, seeds=seeds, pool=pool, propose=propose)):
        if not curve or scored[0][0] < best:
            best = scored[0][0]  # routes.rank: rules first, then the score
            curve.append([round(time.time() - t0, 1), g, best[-1]])
        if (g >= generations) if generations else (time.time() - t0 >= seconds):
            return [list(r) for r in lk] + scored[0][1], curve, g


def _rlga(p, k, lk, seed, seconds, generations=0):
    """The path before T-B1: 8 policy samples, the first greedy, seed the GA, on the worker pool like stage2 so the two
    differ in the search only. The pool's start and the samples' drawing count in the time."""
    import rl
    import routes

    t0, pl = time.time(), routes.pool(p, lk)
    try:
        return _ga(p, k, lk, seed, seconds, generations, t0, seeds=rl.samples(p, k, 8, lk, seed), pool=pl)
    finally:
        if pl:
            pl.terminate()


def _stage2(p, k, lk, seed, seconds, generations=0):
    """search.design, today's product: best of 64 samples, then lns; the sampling counts in the time."""
    import search

    return search.design(p, k, lk, seconds, seed), [], 0


def _lns(p, k, lk, seed, seconds, generations=0):
    """The best of 64 policy samples, then search.lns from it for `seconds` (the sampling is not counted)."""
    import search

    start = search.sample(p, k, n=64, locked=lk, seed=seed)[0][1]
    return [list(r) for r in lk] + search.lns(p, k, start, seconds, lk, seed=seed), [], 0


def _proposer(p, k, lk, seed):
    """T-B4: the policy draws one route given the others (search.lns's pattern: one Graph, encoded once)."""
    import rl
    import torch

    net, G = rl._load(), rl.Graph(p, k, lk)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        H = net.encode(G)

    @torch.no_grad()
    def propose(rs, i):
        G.locked = [list(r) for r in lk] + [r for j, r in enumerate(rs) if j != i]  # k - 1 routes: the rollout adds one
        return [int(s) for s in rl.rollout(net, G, 1, gen=gen, H=H)[0][0][-1]]

    return propose


def _ga64(p, k, lk, seed, seconds, generations=0, pooled=True, policy=False):
    """_ga from the best of 64 policy samples, on the worker pool (closed after), or on one core with pooled=False;
    time from after sampling, like _lns. policy=True: the policy draws the GA's new routes (T-B4)."""
    import routes
    import search

    start = search.sample(p, k, n=64, locked=lk, seed=seed)[0][1]
    pl = routes.pool(p, lk) if pooled else None
    try:
        t0 = time.time()  # the policy's Graph counts in the time, as in search.lns
        propose = _proposer(p, k, lk, seed) if policy else None
        return _ga(p, k, lk, seed, seconds, generations, t0=t0, seeds=[start], pool=pl, propose=propose)
    finally:
        if pl:
            pl.terminate()


METHODS = {  # name: f(p, n_routes, locked, seed, seconds, generations) -> (routes, curve, generations)
    "baseline": lambda p, k, lk, seed, seconds, generations=0: (__import__("routes").baseline(p, k, lk), [], 0),
    "ga": _ga,          # the GA from scratch
    "rl+ga": _rlga,     # the path before T-B1
    "sample": _sample,  # the policy alone, best of everything drawn in the time
    "stage2": _stage2,  # search.design, today's product: best of 64, then lns (T-B1, T-B2)
    "lns": _lns,        # the best of 64 samples, then destroy-and-repair (T-B2)
    "ga64": _ga64,      # the GA from the best of 64 samples, on the pool
    # the same on one core: equal compute with lns (T-B2)
    "ga64-serial": lambda p, k, lk, seed, seconds, generations=0: _ga64(p, k, lk, seed, seconds, generations, pooled=False),
    "candidates": lambda p, k, lk, seed, seconds, generations=0: (__import__("routes").select(p, k, lk, seconds, seed), [], 0),  # T-R2: pool, greedy, swaps
    "ga64-policy": lambda p, k, lk, seed, seconds, generations=0: _ga64(p, k, lk, seed, seconds, generations, policy=True),  # T-B4
}


def bench(methods, seeds=10, seconds=300.0, generations=0, maps=("state",)):
    """Every method from every seed on every map ("state": rl.TARGET's; "val": rl.train's 6 held-out Kelantan views), at
    the same wall-clock (or the same generations), on this machine. -> runs, recorded with a table: per method and map
    the interquartile mean score over the seeds and its 95% bootstrap interval."""
    if not set(methods) <= set(METHODS) or not set(maps) <= {"state", "val"}:  # a typo stops here, not hours into the runs
        raise SystemExit(f"methods: {', '.join(METHODS)}; maps: state, val")
    import rl

    t0, e0, todo = time.time(), sim.EVALS, []
    for name in maps:
        todo += [("state", _state())] if name == "state" else [
            (f"val{i}", (p, k, [])) for i, (p, k) in enumerate(rl.kelantan_cities(6, seed=999))]
    runs = []
    for where, (p, k, lk) in todo:
        for method in methods:
            for seed in range(seeds):
                s0, c0 = time.time(), sim.EVALS
                rs, curve, gens = METHODS[method](p, k, lk, seed, seconds, generations)
                m = sim.evaluate(p, rs)
                # evals of pool methods undercount: the workers count their own sim.EVALS, this process does not see them
                runs.append({"method": method, "map": where, "seed": seed, "score": m["score"], "riders": m["riders"],
                             "covered": m["covered"], "fleet": m["fleet"], "over": m["over"], "violation": m["violation"],
                             "evals": sim.EVALS - c0,
                             "seconds": round(time.time() - s0, 1), "generations": gens, "curve": curve, "routes": rs})
                print(f"{where} {method} seed {seed}: score {m['score']:.4f}, {m['riders']:,.0f} riders, "
                      f"{gens} generations, {runs[-1]['seconds']:.0f} s, {runs[-1]['evals']} evaluations", flush=True)
    table = {}
    for method in methods:
        mine = [r for r in runs if r["method"] == method]
        by_map = [[r["score"] for r in mine if r["map"] == w] for w, _ in todo]
        table[method] = {"score_iqm": iqm(sum(by_map, [])), "score_95": interval(by_map), "best": min(sum(by_map, [])),
                         "riders_iqm": iqm([r["riders"] for r in mine]),
                         "evals_per_s": sum(r["evals"] for r in mine) / max(sum(r["seconds"] for r in mine), 1e-9)}
        t = table[method]
        print(f"{method:>10}: score IQM {t['score_iqm']:.4f} [{t['score_95'][0]:.4f}, {t['score_95'][1]:.4f}], best "
              f"{t['best']:.4f}, riders IQM {t['riders_iqm']:,.0f}, {t['evals_per_s']:.1f} evaluations/s", flush=True)
    record("bench", {"methods": list(methods), "seeds": seeds, "seconds": seconds, "generations": generations,
                     "maps": list(maps)}, {"runs": runs, "table": table}, seeds=list(range(seeds)),
           evals=sim.EVALS - e0, start=t0)
    return runs


def _summary(e):
    """An exam's district means, its 3 worst districts (and as text) and the SK Kota -> KB Mall trip as text."""
    means = {d: float(np.mean(list(v.values()))) for d, v in e["districts"].items()}
    worst = sorted(means.items(), key=lambda kv: kv[1])[:3]
    mins, changes = e["trips"]["SK Kota -> KB Mall"]
    return means, worst, ", ".join(f"{d} {v:.0%}" for d, v in worst), "no bus" if not math.isfinite(mins) else f"{mins:.0f} min, {changes} chg"


def sweep(routes=(12, 16, 20, 24, 32), buses=(64, 100, 200), seconds=300):
    """Today's design (server.design, rl+ga) of the state map at each route count x fleet, each judged by the exam
    (exam.exam): a row printed as it lands, and all of them recorded. -> rows"""
    import exam
    import rl
    import server

    t0, e0, rows = time.time(), sim.EVALS, []
    print(f"{'routes':>6} {'fleet':>5} {'used':>5} {'riders':>8} {'cover':>6} {'rural':>6} {'access':>6}  "
          f"{'worst 3 districts, access':<44} {'SK Kota -> KB Mall':>18} {'RM a day':>9} {'RM/rider':>8} {'shortest':>8}",
          flush=True)
    for R in routes:
        for B in buses:
            name = f"Routes {R or 'free'}: {B} buses"
            server.design(rl.target().model_copy(update={"name": name, "optimizer": "rl+ga", "seconds": seconds,
                                                         "n_routes": R, "max_buses": B}))
            e = exam.exam(*exam.load(name))
            means, worst, worst_txt, trip = _summary(e)
            row = {"name": name, "routes": R, "max_buses": B, "routes_run": e["routes"], "buses": e["buses"],
                   "riders": e["riders"], "covered_all": e["coverage"]["all"], "covered_rural": e["coverage"]["rural"],
                   "access": float(np.mean(list(e["access"].values()))), "worst": worst, "cost_day": e["cost_day"],
                   "rm_per_rider": e["cost_day"] / max(e["riders"], 1),
                   "shortest_route": min(e["route_minutes"], default=math.nan), "districts": means, "trips": e["trips"]}
            rows.append(row)
            print(f"{R:>6} {B:>5} {row['buses']:>5} {row['riders']:>8,.0f} {row['covered_all']:>6.0%} "
                  f"{row['covered_rural']:>6.0%} {row['access']:>6.0%}  {worst_txt:<44} {trip:>18} "
                  f"{row['cost_day']:>9,.0f} {row['rm_per_rider']:>8.1f} {row['shortest_route']:>4.0f} min", flush=True)
    record("sweep", {"routes": list(routes), "buses": list(buses), "seconds": seconds}, rows, start=t0,
           evals=sim.EVALS - e0)
    return rows


def price(values=(10, 25, 50), routes=(16, 32), seconds=300):
    """Price mode (T-F1 step 3): today's design (server.design, rl+ga) of the state map at each route count x rider value
    (Problem.rider_value: no fleet cap, bus-km at C_KM, net value a day ranks), each judged by the exam (exam.exam): a row
    printed as it lands, and all of them recorded. -> rows"""
    import exam
    import rl
    import server

    t0, e0, rows = time.time(), sim.EVALS, []
    print(f"{'routes':>6} {'value':>6} {'run':>4} {'buses':>5} {'riders':>8} {'cover':>6} {'rural':>6} {'RM a day':>9} "
          f"{'net RM':>9} {'RM/rider':>8} {'shortest':>8}  {'worst 3 districts, access':<44} {'SK Kota -> KB Mall':>18}", flush=True)
    for R in routes:
        for V in values:
            name = f"Price RM {V:g}: {R or 'free'} routes"
            server.design(rl.target().model_copy(update={"name": name, "optimizer": "rl+ga", "seconds": seconds,
                                                         "n_routes": R, "max_buses": 0, "max_vh": 0, "max_bus_km": 0,
                                                         "rider_value": V}))
            e = exam.exam(*exam.load(name))
            means, worst, worst_txt, trip = _summary(e)
            row = {"name": name, "rider_value": V, "routes": R, "routes_run": e["routes"], "buses": e["buses"],
                   "riders": e["riders"], "covered_all": e["coverage"]["all"], "covered_rural": e["coverage"]["rural"],
                   "cost_day": e["cost_day"], "rm_per_rider": e["cost_day"] / max(e["riders"], 1),
                   "net_day": e["riders"] * V - e["cost_day"], "shortest_route": min(e["route_minutes"], default=math.nan),
                   "worst": worst, "districts": means, "trips": e["trips"]}
            rows.append(row)
            print(f"{R:>6} {V:>6g} {row['routes_run']:>4} {row['buses']:>5} {row['riders']:>8,.0f} {row['covered_all']:>6.0%} "
                  f"{row['covered_rural']:>6.0%} {row['cost_day']:>9,.0f} {row['net_day']:>9,.0f} {row['rm_per_rider']:>8.1f} "
                  f"{row['shortest_route']:>4.0f} min  {worst_txt:<44} {trip:>18}", flush=True)
    record("price", {"routes": list(routes), "values": list(values), "seconds": seconds}, rows, start=t0,
           evals=sim.EVALS - e0)
    return rows


def speed(generations=20, seed=0):
    """routes.evolve on the state map, serial and on routes.pool: the best score of every generation must match exactly
    (T-B3), and the pooled run's speed-up. Both are timed after their first population, so the pool's workers are warm
    and their start-up is not counted. -> the two score lists and the times, recorded"""
    import routes

    p, k, lk = _state()
    pl = routes.pool(p, lk)
    if pl is None:
        raise SystemExit("speed needs the worker pool: under 3 GB free memory")
    t0e, e0 = time.time(), sim.EVALS

    def run(pool):
        gen = routes.evolve(p, k, lk, seed=seed, pool=pool)
        best = [next(gen)[0][0][-1]]  # the first population: warms the workers, not timed
        t0 = time.time()
        for _ in range(generations):
            best.append(next(gen)[0][0][-1])
        return best, round(time.time() - t0, 2)

    try:
        ser, ts = run(None)
        par, tp = run(pl)
    finally:
        pl.terminate()
    same = ser == par
    print(f"identical best score every generation: {'yes' if same else 'no'} ({len(ser)} generations)")
    print(f"serial {ts:.1f} s, pool {tp:.1f} s, speed-up {ts / tp:.2f}x", flush=True)
    record("speed", {"generations": generations, "seed": seed, "pool_workers": 4}, {
        "identical": same, "serial_s": ts, "pool_s": tp, "speedup": ts / tp, "serial": ser, "pool": par},
        seeds=[seed], evals=sim.EVALS - e0, start=t0e)  # evals: the pool's workers are not counted
    return same, ts / tp


def compare(a, b, metric="score"):
    """Is B better than A? Each a bench record, "file.json" or "file.json:method". Runs pair by map and seed. d is the
    ratio B / A - 1, or the difference B - A when some A is zero. -> (IQM of d over the pairs, its 95% stratified
    bootstrap interval, Wilcoxon signed-rank p, pairs where B is lower, pairs)"""
    from scipy.stats import wilcoxon

    def runs(x):
        f, _, method = str(x).partition(".json:")
        f = f if f.endswith(".json") else f + ".json"
        rs = json.loads(Path(f).read_text())["result"]["runs"]
        ms = sorted({r["method"] for r in rs})
        if not method and len(ms) > 1:  # else one method's run would silently stand in for another's
            raise SystemExit(f"{f} holds several methods ({', '.join(ms)}): name one, as {f}:<method>")
        return {(r["map"], r["seed"]): r[metric] for r in rs if not method or r["method"] == method}

    A, B = runs(a), runs(b)
    both = sorted(set(A) & set(B))
    if not both:
        raise SystemExit(f"no runs in common (the same map and seed) in {a} and {b}")
    rel = all(A[x] for x in both)  # ratios unless some A is zero (a violation of 0 is feasible)
    val = (lambda x: B[x] / A[x] - 1) if rel else (lambda x: B[x] - A[x])
    d = np.array([val(x) for x in both])
    try:
        p = float(wilcoxon(d).pvalue)
    except ValueError:  # every pair the same
        p = 1.0
    ci = interval([[val(x) for x in both if x[0] == w] for w in sorted({x[0] for x in both})])
    word, fmt = ("change", "+.2%") if rel else ("difference", "+.4g")
    print(f"B vs A, {metric}: IQM {word} {iqm(d):{fmt}} [{ci[0]:{fmt}}, {ci[1]:{fmt}}], Wilcoxon p = {p:.3g}, "
          f"B lower in {int((d < 0).sum())}, higher in {int((d > 0).sum())} of {len(d)} pairs", flush=True)
    return iqm(d), ci, p, int((d < 0).sum()), len(d)


def fair(names):
    """The resources table (plan.md 6.5, 16.3): BAS.MY at its official timetable beside saved LAJU designs, each
    evaluated by today's rules with its own request's budgets: mode E1 (the same 64 buses) or E2 (also no more
    vehicle-hours and bus-km a day than BAS.MY's timetable). -> columns, recorded and printed"""
    import exam

    t0, e0, cols = time.time(), sim.EVALS, []
    for name in ["BAS.MY today"] + list(names):
        p, net, rs, heads, _, tt, _ = exam.load(name)
        m = sim.evaluate(p, rs, fixed=heads if tt else None)
        cols.append({"name": name, "mode": "timetable" if tt else "E2" if p.budget_vh or p.budget_km else "E1",
                     "riders": m["riders"], "boardings": m["boardings"], "fleet_k": m["fleet_k"], "vh_day": m["vh_day"],
                     "bus_km_day": m["bus_km_day"], "riders_per_km": m["riders"] / max(m["bus_km_day"], 1e-9),
                     "riders_per_vh": m["riders"] / max(m["vh_day"], 1e-9), "covered": m["covered"] / net["people"],
                     "violation": m["violation"], "violations": {k: v for k, v in m["violations"].items() if v},
                     "score": m["score"], "budget_vh": p.budget_vh, "budget_km": p.budget_km, "asc": p.asc})
    w = 26
    row = lambda label, f: print(f"{label:<30}" + "".join(f"{f(c):>{w}}" for c in cols))
    row("", lambda c: c["name"])
    row("mode", lambda c: c["mode"])
    row("riders a day", lambda c: f"{c['riders']:,.0f}")
    row("boardings a day", lambda c: f"{c['boardings']:,.0f}")
    row("buses: peak / day / eve / night", lambda c: " / ".join(map(str, c["fleet_k"])))
    row("vehicle-hours a day", lambda c: f"{c['vh_day']:,.0f}")
    row("bus-km a day", lambda c: f"{c['bus_km_day']:,.0f}")
    row("riders per bus-km", lambda c: f"{c['riders_per_km']:.3f}")
    row("riders per vehicle-hour", lambda c: f"{c['riders_per_vh']:.2f}")
    row("people near a served stop", lambda c: f"{c['covered']:.1%}")
    row("rules broken (share of limit)", lambda c: ", ".join(f"{k} {v:.3f}" for k, v in c["violations"].items()) or "none")
    record("fair", {"names": list(names)}, {"columns": cols}, evals=sim.EVALS - e0, start=t0)
    return cols


@contextlib.contextmanager
def _demand(theta, wait):
    """sim's two demand constants set to a scenario's, and put back."""
    was = sim.THETA, sim.WAIT_WEIGHT
    sim.THETA, sim.WAIT_WEIGHT = theta, wait
    try:
        yield
    finally:
        sim.THETA, sim.WAIT_WEIGHT = was


def _captive(p, factor, asc):
    """p with the trips of people without a vehicle x factor (never more than all trips) and this asc."""
    cut = lambda x, most: None if x is None else np.minimum(x * factor, most)
    return dataclasses.replace(p, asc=asc, od_captive=cut(p.od_captive, p.od),
                               captive_k=cut(p.captive_k, p.od if p.od_k is None else p.od_k))


def scenarios(base, cands, grid=SCENARIOS, target=None):
    """Every candidate network in every demand scenario (plan.md 16.5). base: (Problem, routes, headways) of the real
    service, whose boardings at its timetable each scenario's asc is fitted to (calib.fit); cands: [(name, Problem,
    routes)], their frequencies set anew in each scenario, as sim.evaluate does. -> dict: scenarios, asc, base_riders,
    riders and violation (candidate x scenario), worst_rank (1 = best: least violation, then most riders), robust (best worst rank, then mean rank),
    tau (Kendall's tau of the candidates' riders between every two scenarios)"""
    from scipy.stats import kendalltau

    import calib

    bp, brs, heads = base
    target = calib.TARGET if target is None else target
    ascs, base_riders, riders, viol = [], [], np.zeros((len(cands), len(grid))), np.zeros((len(cands), len(grid)))
    for j, (theta, wait, factor) in enumerate(grid):
        with _demand(theta, wait):
            q = _captive(bp, factor, bp.asc)
            for i, (lo, hi) in enumerate(BRACKETS):
                try:
                    a, m = calib.fit(q, brs, heads, target, lo, hi)
                    break
                except ValueError as err:
                    if i == len(BRACKETS) - 1:
                        raise
                    print(f"{err}; trying asc {BRACKETS[i + 1]}")
            ascs.append(a)
            base_riders.append(m["riders"])
            for i, (_, p, rs) in enumerate(cands):
                m = sim.evaluate(_captive(p, factor, a), rs)
                riders[i, j], viol[i, j] = m["riders"], m["violation"]
        print(f"theta {theta:.3f}, wait x{wait:g}, captive x{factor:g}: asc {a:.1f}, base {base_riders[-1]:,.0f} riders",
              flush=True)
    # per scenario, ranked as sim.key does: less violation first, then more riders; equal designs share a rank
    keys = [[(round(v, 6), -r) for v, r in zip(viol[:, j], riders[:, j])] for j in range(len(grid))]
    rank = np.array([[1 + sum(other < k for other in col) for k in col] for col in keys]).T
    worst = rank.max(1)
    tau = [float(kendalltau(riders[:, i], riders[:, j]).statistic)
           for i, j in itertools.combinations(range(len(grid)), 2)] if len(cands) > 1 else []
    return {"scenarios": [list(x) for x in grid], "names": [c[0] for c in cands], "asc": ascs, "base_riders": base_riders,
            "riders": riders.tolist(), "violation": viol.tolist(), "worst_rank": worst.tolist(),
            "robust": cands[int(np.lexsort((rank.mean(1), worst))[0])][0], "tau": tau}


def _same_budget(cands):
    """A ranking is fair only between designs with the same resources: stop if their buses, vehicle-hours or bus-km
    budgets differ by more than 0.1% (a recalibration moves BAS.MY's bus-km by a km)."""
    got = [(name, (p.budget, p.budget_vh, p.budget_km)) for name, p, _ in cands]
    if any(not math.isclose(x, y, rel_tol=1e-3) for _, b in got for x, y in zip(b, got[0][1])):
        raise SystemExit("these designs have different budgets, compare each group on its own:\n" + "\n".join(
            f"  {name}: {b:g} buses, {vh or 'any'} vehicle-hours, {km or 'any'} bus-km" for name, (b, vh, km) in got))


def _candidates(args, top=20):
    """[(name, Problem, routes)] to compare: saved runs by name, and from bench records (*.json) the `top` different
    networks of the state map that sim.key puts first today."""
    import exam

    out, found = [], {}
    for x in args:
        if not x.endswith(".json"):
            p, _, rs, _, _, timetable, _ = exam.load(x)
            if timetable:
                raise SystemExit(f"{x!r} is a fixed timetable: BAS.MY is already the base of every scenario")
            out.append((x, p, rs))
            continue
        for r in json.loads(Path(x).read_text())["result"]["runs"]:
            if r["map"] == "state":
                found.setdefault(frozenset(tuple(min(t, t[::-1])) for t in map(list, r["routes"])),
                                 (f"{Path(x).stem[4:19]} {r['method']} seed {r['seed']}", r["routes"]))
    if found:
        p = _state()[0]
        best = sorted(found.values(), key=lambda c: sim.key(sim.evaluate(p, c[1])))[:top]
        out += [(name, p, rs) for name, rs in best]
    if not out:
        raise SystemExit("robust needs saved run names or bench records with state-map runs")
    _same_budget(out)
    return out


def robust(args):
    """plan.md T-O4: is a design's gain over BAS.MY, and its place among others, the same under other guesses of the
    demand model? Prints one row per design and records the whole matrix. -> scenarios()'s dict"""
    import exam

    t0, e0 = time.time(), sim.EVALS
    default = (sim.THETA, sim.WAIT_WEIGHT, 1.0)
    if default not in SCENARIOS:  # before any scoring: a changed default must not lose a whole run
        raise SystemExit(f"sim's demand defaults {default} are not in SCENARIOS: add them there")
    d = SCENARIOS.index(default)
    cands = _candidates(args)
    bp, _, brs, heads, _, _, _ = exam.load("BAS.MY today")
    t1 = time.time()
    plain = [sim.evaluate(p, rs)["riders"] for _, p, rs in cands]
    out = scenarios((bp, brs, heads), cands)
    out["seconds_matrix"] = round(time.time() - t1, 1)
    R, base = np.array(out["riders"]), np.array(out["base_riders"])
    out["default_gap"] = float(np.max(np.abs(R[:, d] - plain)))  # 0 unless calibration.json is older than the graph
    out["plain"] = plain
    gain = R / base
    print(f"\n{'design':<44}{'riders':>8}{'lowest':>8}{'highest':>8}{'x BAS.MY':>10}{'range':>13}{'worst rank':>12}")
    for i, name in enumerate(out["names"]):
        print(f"{name:<44}{R[i, d]:>8,.0f}{R[i].min():>8,.0f}{R[i].max():>8,.0f}{gain[i, d]:>9.2f}x"
              f"{gain[i].min():>7.2f}-{gain[i].max():<5.2f}{out['worst_rank'][i]:>8}")
    if out["tau"]:
        print(f"Kendall's tau between scenarios: lowest {min(out['tau']):.2f}, median {np.median(out['tau']):.2f}")
    print(f"best worst-case rank: {out['robust']}")
    print(f"default scenario against plain evaluation: largest gap {out['default_gap']:.3g} riders; "
          f"{len(cands)} designs x {len(SCENARIOS)} scenarios in {out['seconds_matrix']:.0f} s")
    record("robust", {"args": list(args)}, out, evals=sim.EVALS - e0, start=t0)
    return out


if __name__ == "__main__" and sys.argv[1:2] == ["robust"]:
    robust(sys.argv[2:])
    sys.exit()
if __name__ == "__main__" and sys.argv[1:2] == ["fair"]:
    fair(sys.argv[2:])
    sys.exit()
if __name__ == "__main__" and sys.argv[1:2] == ["health"]:
    r = health(" ".join(sys.argv[2:]) or None)
    for x, v in r.items():
        print(f"{x:>18}: {v}")
    sys.exit()
if __name__ == "__main__" and sys.argv[1:2] == ["bench"]:
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("bench")
    a.add_argument("--methods", default="rl+ga,sample")
    a.add_argument("--seeds", type=int, default=10)
    a.add_argument("--seconds", type=float, default=300.0)
    a.add_argument("--generations", type=int, default=0)
    a.add_argument("--maps", default="state")
    x = a.parse_args()
    bench(x.methods.split(","), x.seeds, x.seconds, x.generations, x.maps.split(","))
    sys.exit()
if __name__ == "__main__" and sys.argv[1:2] == ["sweep"]:
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("sweep")
    a.add_argument("--routes", default="12,16,20,24,32")
    a.add_argument("--buses", default="64,100,200")
    a.add_argument("--seconds", type=float, default=300.0)
    x = a.parse_args()
    sweep(tuple(map(int, x.routes.split(","))), tuple(map(int, x.buses.split(","))), x.seconds)
    sys.exit()
if __name__ == "__main__" and sys.argv[1:2] == ["price"]:
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("price")
    a.add_argument("--routes", default="16,32")
    a.add_argument("--values", default="10,25,50")
    a.add_argument("--seconds", type=float, default=300.0)
    x = a.parse_args()
    price(tuple(map(float, x.values.split(","))), tuple(map(int, x.routes.split(","))), x.seconds)
    sys.exit()
if __name__ == "__main__" and sys.argv[1:2] == ["speed"]:
    speed(*(int(x) for x in sys.argv[2:3]))
    sys.exit()
if __name__ == "__main__" and sys.argv[1:2] == ["compare"]:
    compare(*sys.argv[2:4], *sys.argv[4:5])
    sys.exit()
if __name__ == "__main__":
    import tempfile

    line = np.full((3, 3), np.inf)
    line[0, 1] = line[1, 0] = line[1, 2] = line[2, 1] = 2.0
    p = sim.Problem(time=line, od=np.ones((3, 3)) - np.eye(3), xy=np.zeros((3, 2)))
    before = sim.EVALS
    for _ in range(3):
        sim.evaluate(p, [[0, 1, 2]])
    assert sim.EVALS - before == 3, sim.EVALS
    with tempfile.TemporaryDirectory() as tmp:
        f = record("self-check", {"routes": [[0, 1, 2]], "out": Path(tmp)}, {"score": 1.5}, seeds=[0],
                   evals=sim.EVALS - before, start=time.time() - 2, folder=Path(tmp))
        d = json.loads(f.read_text())
        for name, scores, viols in (("a", [0.2] * 3, [0.0] * 3), ("b", [0.1, 0.2, 0.3], [0.0, 1.0, 0.0])):
            Path(tmp, f"{name}.json").write_text(json.dumps({"result": {"runs": [
                {"method": "x", "map": "state", "seed": s, "score": scores[s], "violation": viols[s]} for s in range(3)]}}))
        A, B = f"{tmp}/a.json", f"{tmp}/b.json"
        assert compare(A, B, "violation")[3:] == (0, 3) and compare(A, B, "score")[3:] == (1, 3)
        Path(tmp, "c.json").write_text(json.dumps({"result": {"runs": [{"method": m, "map": "state", "seed": 0, "score": 1.0}
                                                                     for m in ("x", "y")]}}))
        # refused: two methods and none named; no runs in common; a typo in a method or a map (before any run)
        for fn, args in ((compare, (A, f"{tmp}/c.json")), (compare, (A, f"{tmp}/b.json:y")), (bench, (["nope"],)),
                         (bench, (["ga"], 1, 1.0, 0, ["stat"]))):
            try:
                fn(*args)
                raise AssertionError(args)
            except SystemExit:
                pass
    assert tuple(d) == FIELDS and d["evals"] == 3 and d["seconds"] >= 2 and d["score_version"] == sim.SCORE_VERSION, d
    assert d["git"] and d["dirty"] is not None and d["cores"] and d["cpu"] and d["torch"] and d["config"]["out"] == tmp, d
    assert iqm([1, 2, 3, 100]) == 2.5 and iqm([5]) == 5.0  # one wild seed does not move it
    lo, hi = interval([[1, 2, 3, 4], [10, 11, 12, 13]])
    assert lo <= iqm([1, 2, 3, 4, 10, 11, 12, 13]) <= hi and lo < hi
    assert abs(jaccard([[[0, 1, 2]], [[2, 1, 0]], [[0, 1]]]) - 2 / 3) < 1e-12  # the same links either way; half of them
    # T-O4: the default scenario is the plain evaluation; the constants come back; a second scenario changes riders
    line = np.full((4, 4), np.inf)
    for i in range(3):
        line[i, i + 1] = line[i + 1, i] = 2.0
    od = np.ones((4, 4)) - np.eye(4)
    q = sim.Problem(time=line, od=od * 100, xy=np.zeros((4, 2)), km=np.where(np.isfinite(line), 3.0, np.inf),
                    headways=(30, 30, 60), drive=np.full((4, 4), 10.0), od_captive=od * 20, asc=200.0, budget=4)
    rs, was = [[0, 1, 2, 3]], (sim.THETA, sim.WAIT_WEIGHT)
    got = scenarios((q, rs, [30]), [("a", q, rs), ("b", q, [[0, 1]])], grid=((*was, 1.0), (0.03, 2.5, 1.5)),
                    target=sim.evaluate(q, rs, fixed=[30])["boardings"])
    assert abs(got["asc"][0] - 200) < 0.01 and abs(got["riders"][0][0] - sim.evaluate(q, rs)["riders"]) < 0.01, got
    assert got["riders"][0][0] != got["riders"][0][1] and (sim.THETA, sim.WAIT_WEIGHT) == was and q.asc == 200
    assert got["worst_rank"] == [1, 2] and got["robust"] == "a" and len(got["tau"]) == 1, got
    over = dataclasses.replace(q, budget_km=1.0)  # the longer route breaks its budget: more riders must not win
    bad = scenarios((q, rs, [30]), [("fits", q, [[0, 1]]), ("over", over, rs)], grid=((*was, 1.0),),
                    target=sim.evaluate(q, rs, fixed=[30])["boardings"])
    assert bad["violation"][1][0] > 0 and bad["riders"][1][0] > bad["riders"][0][0], bad
    assert bad["worst_rank"] == [1, 2] and bad["robust"] == "fits", bad
    _same_budget([("a", dataclasses.replace(q, budget_km=16765.0), rs), ("b", dataclasses.replace(q, budget_km=16766.0), rs)])
    try:
        _same_budget([("a", q, rs), ("over", over, rs)])
    except SystemExit as err:
        assert "different budgets" in str(err)
    else:
        raise AssertionError("designs with different budgets were ranked together")
    print("ok", {k: d[k] for k in ("git", "dirty", "score_version", "python", "torch", "cpu", "cores")})
