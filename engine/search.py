"""Design-time search on top of the trained policy (plan.md stage 2). Lazy imports keep torch out of plain GA runs."""
import time

import numpy as np
import torch

import routes
import sim

FREE = (8, 40)  # T-F1 step 4: total route counts the AI may pick when n_routes is 0


@torch.no_grad()
def sample(p, n_routes, n=64, seconds=None, locked=(), seed=0, k=16, net=None):
    """Up to `n` distinct route sets from the policy, drawn k at a time (the very first one greedy), for at most
    `seconds` if given (one batch always runs); a map with fewer plans ends after 20 batches without a new one. Returns
    [(rl._rank, free routes)], best first; locked routes left out."""
    import rl

    if n_routes <= len(locked):
        return []
    net = net or rl._load()
    G, gen = rl.Graph(p, n_routes, locked), torch.Generator().manual_seed(seed)
    H, end, seen, out = net.encode(G), time.time() + (seconds if seconds is not None else 1e9), set(), []
    first, stale = True, 0
    while first or (len(seen) < n and stale < 20 and time.time() < end):
        sets = rl.rollout(net, G, 1, greedy=True, H=H)[0] if first else []
        sets += rl.rollout(net, G, k - len(sets), gen=gen, H=H)[0]
        first, stale = False, stale + 1
        for rs in sets:
            sig = tuple(sorted(tuple(r) for r in rs))
            if sig not in seen:
                seen.add(sig)
                stale = 0
                out.append((rl._rank(p, rs), [list(r) for r in rs[len(locked):]]))
    return sorted(out, key=lambda t: t[0])[:n]  # ponytail: ranks on rl._rank only; add planner pools if a task needs them


def least(p, rs):
    """The violation rs has whatever its riders do, never above sim.evaluate's: towns apart, stubs, forks, ends, and the bus-km
    of its minimum services in the periods they must run. Milliseconds cheaper than a simulation: lns skips a try that already
    breaks more than the design it must beat. Keep in step with sim._violations."""
    n = len(rs)
    mins = [sum(p.time[a, b] for a, b in zip(r, r[1:])) for r in rs]
    v = sim.apart(p, rs) if len(p.towns) > 1 else 0.0
    v += (sum(t < p.min_route_min for t in mins) + sum(sim._forks(p, r) for r in rs)) / n
    if p.rest_end is not None:
        v += sum((not p.rest_end[r[0]]) + (not p.rest_end[r[-1]]) for r in rs) / (2 * n)
    if p.budget_km and p.headways:
        hours = p.period_h or (p.service_hours,)
        must = sum(h for k, h in enumerate(hours) if k >= len(p.must_run) or p.must_run[k])
        km, need = p.time if p.km is None else p.km, 0.0
        for r, t in zip(rs, mins):
            d = sum(km[a, b] for a, b in zip(r, r[1:]))
            stops = len(r) + (0 if p.mids is None else int(sum(p.mids[a, b] for a, b in zip(r, r[1:]))))
            h = p.headways[sim.category(d, stops)]
            if len(p.towns) > 1 and p.max_route_min and t > p.max_route_min:
                h = max(h, sim.FAR_HEADWAY)
            need += 2 * d * must * 60 / sim._clock(h)
        v += max(0.0, need - p.budget_km) / p.budget_km
    return v


@torch.no_grad()
def lns(p, n_routes, start, seconds, locked=(), seed=0, k=16, net=None, counts=None):
    """Destroy and repair (plan.md T-B2): drop 1-3 free routes (half the time the least-used per bus), let the policy redraw
    them around the rest, keep the best repair if it beats the incumbent. counts=(lo, hi) (totals): a move may also add or
    drop a route within them. Returns the incumbent's free routes."""
    import random

    import rl

    free, locked = [list(r) for r in start], [list(r) for r in locked]
    if not free:
        return free
    net, rng = net or rl._load(), random.Random(seed)
    graphs, gen = {}, torch.Generator().manual_seed(seed)

    def graph(R):  # the city as the policy sees it at R routes (its features read the count), built once per count
        if R not in graphs:
            g = rl.Graph(p, R, locked)
            graphs[R] = g, net.encode(g)
        return graphs[R]

    G, H = graph(n_routes)
    end = time.time() + seconds
    best_m = sim.evaluate(p, locked + free)
    best = rl._rank(p, locked + free, best_m)
    while time.time() < end:
        q = rng.randint(1, min(3, len(free)))
        use = best_m.get("route_boardings")
        if use and rng.random() < 0.5:
            per = [use[len(locked) + i] / max(1, best_m["buses"][len(locked) + i]) for i in range(len(free))]
            drop = set(sorted(range(len(free)), key=per.__getitem__)[:q])
        else:
            drop = set(rng.sample(range(len(free)), q))
        kept = [r for i, r in enumerate(free) if i not in drop]
        t = n_routes - len(locked)
        if counts:
            t = min(max(len(free) + rng.choice((-1, 0, 1)), max(1, counts[0] - len(locked))), counts[1] - len(locked))
            G, H = graph(len(locked) + t)
        G.lock(locked + kept, np.random.default_rng(rng.randrange(1 << 32)))  # and joins the towns a dropped route joined
        sets = rl.rollout(net, G, 1 if len(G.locked) == G.R else k, gen=gen, H=H)[0]
        cand = min(((rl._rank(p, rs, m), rs, m) for rs in sets if (routes.twice(rs), round(least(p, rs), 6)) <= best[:2]  # the rest cannot win
                    for m in [sim.evaluate(p, rs)]), key=lambda c: c[0], default=None)
        if cand and cand[0] < best:
            best, free, best_m = cand[0], cand[1][len(locked):], cand[2]
    return free


def design(p, n_routes, locked=(), seconds=300.0, seed=0, free=FREE):
    """Today's design (server.design, rl+ga): best of 64 samples, then destroy-and-repair for the rest of the time.
    n_routes 0: the AI picks the total within `free` (64 samples over its counts, lns then moves it along them).
    The GA was dropped after the Stage 2 benchmark (LNS beat it in 10 of 10 seeds); T-B4 may bring it back only if it wins. -> locked + free routes."""
    t0 = time.time()
    if n_routes:
        res = sample(p, n_routes, n=64, seconds=seconds / 4, locked=locked, seed=seed)  # 64 distinct, at most a quarter of the time
        counts = None
    else:
        cs = [c for c in range(free[0], free[1] + 1, 4) if c > len(locked)]
        pool = sum((sample(p, c, n=64 // len(cs) + 1, seconds=seconds / 4 / len(cs), locked=locked, seed=seed) for c in cs), [])
        res, counts = sorted(pool, key=lambda c: c[0]), free
    if not res:
        return [list(r) for r in locked]
    n_routes = len(locked) + len(res[0][1])
    return [list(r) for r in locked] + lns(p, n_routes, res[0][1], max(1.0, seconds - (time.time() - t0)), locked, seed=seed,
                                            counts=counts)


if __name__ == "__main__":  # self-check on Mandl: valid sets, sorted by key, best no worse than the greedy first draw
    from dataclasses import replace

    import bench

    p = bench.problem()
    res = sample(p, 6, n=32)
    assert 0 < len(res) <= 32 and all(routes.valid(p, rs) and len(rs) == 6 for _, rs in res)
    assert [k for k, _ in res] == sorted(k for k, _ in res)
    import rl

    greedy = rl._rank(p, rl.rollout(rl._load(), rl.Graph(p, 6), 1, greedy=True)[0][0])
    assert res[0][0] <= greedy
    out = lns(p, 6, res[0][1], 5)
    assert routes.valid(p, out) and len(out) == 6 and rl._rank(p, out) <= res[0][0], "lns got worse"
    t = time.time()
    d = design(p, 6, seconds=6, seed=1)
    assert time.time() - t < 9, "design over budget"
    assert len(d) == 6 and routes.valid(p, d), d
    assert design(p, 2, d[:2], seconds=2) == [list(r) for r in d[:2]]  # all routes locked -> returned as-is
    d2 = design(p, 6, d[:1], seconds=6, seed=1)  # a locked route stays first
    assert len(d2) == 6 and d2[0] == d[0] and routes.valid(p, d2), d2
    fc = lns(p, 6, res[0][1], 5, counts=(4, 8))  # the count may move within 4-8
    assert 4 <= len(fc) <= 8 and routes.valid(p, fc) and rl._rank(p, fc) <= res[0][0], "lns with counts got worse"
    t = time.time()
    d0 = design(p, 0, seconds=6, seed=1, free=(4, 8))  # the AI picks the count
    assert time.time() - t < 9, "free-count design over budget"
    assert 4 <= len(d0) <= 8 and routes.valid(p, d0), d0
    q = replace(p, towns=((0,), (4,), (8,), (12,)), max_transfers=0)  # towns to join without a change: half the pairs miss it
    dt = design(q, 4, seconds=4, seed=1)  # where nothing asks for it
    assert len(dt) == 4 and routes.valid(q, dt) and not sim.apart(q, dt), dt
    # least() never claims more than sim.evaluate finds, on a timetabled map (score v3) with and without a km budget
    v3 = replace(q, headways=(30, 30, 60), drive=routes.quickest(p)[0], budget=20.0, min_route_min=15.0,
                 rest_end=np.arange(len(p.od)) % 2 == 0)
    tight = replace(v3, budget_km=500.0)
    for _, rs in res[:8]:
        for x in (v3, tight):
            assert least(x, rs) <= sim.evaluate(x, rs)["violation"] + 1e-6, (least(x, rs), rs)
        assert least(tight, rs) > least(v3, rs), rs
    print("search ok:", len(res), "distinct sets, best key", res[0][0], "-> lns", rl._rank(p, out),
          "| free count:", len(fc), "then", len(d0), "routes")
