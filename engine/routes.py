"""Route-set generators on a stop graph (sim.Problem). Routes are lists of stop indices along adjacent stops.

baseline(): busiest unserved trip first, served by its quickest path. The benchmark everything else must beat.
evolve():   genetic algorithm over whole route sets (Phase 4), operators after Mumford (2013):
            crossover alternates routes between parents favouring new stops, mutation grows/shrinks route ends;
            where the problem says where routes may end (p.rest_end), new routes run between such stops and a route
            grows to one along the quickest road or shrinks back to one.
            Runs until the caller stops asking: ga() gives it a time limit, server.py trains until the planner pauses.
"""
import random
import time
from itertools import accumulate, combinations, permutations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from sim import _forks, _late, _turns, apart, evaluate, key, quickest


def path(pred, i, j):
    out = [int(j)]
    while out[-1] != i:
        out.append(int(pred[i, out[-1]]))
    return out[::-1]


def unturn(p, r):
    """Skip any stop the bus could only serve by U-turning, where a direct link around it exists."""
    k = 1
    while k < len(r) - 1:
        if (r[k - 1], r[k], r[k + 1]) in p.uturn and np.isfinite(p.time[r[k - 1], r[k + 1]]):
            r = r[:k] + r[k + 1:]
            k = max(1, k - 1)
        else:
            k += 1
    return r


def trim(p, r):
    """The start of route r that fits max_len stops and max_route_min minutes (but never under min_len stops)."""
    if p.max_route_min:
        t = np.cumsum([0.0] + [p.time[a, b] for a, b in zip(r, r[1:])])
        r = r[: max(p.min_len, int((t <= p.max_route_min).sum()))]
    return r[: p.max_len]


def settle(p, r):
    """Route r cut back at both ends to stops where a route may end (p.rest_end), if at least min_len stops remain."""
    k = [i for i, s in enumerate(r) if p.rest_end is None or p.rest_end[s]]
    return r[k[0]: k[-1] + 1] if k and k[-1] - k[0] + 1 >= p.min_len else r


def baseline(p, n_routes, locked=()):
    D, pred = quickest(p)
    left = (p.od + p.od.T) * np.isfinite(D)
    rs = [list(r) for r in locked]
    for r in rs:
        left[np.ix_(r, r)] = 0
    while len(rs) < n_routes and left.max() > 0:
        i, j = np.unravel_index(left.argmax(), left.shape)
        r = settle(p, trim(p, unturn(p, path(pred, i, j))))
        rs.append(r)
        left[np.ix_(r, r)] = left[i, j] = left[j, i] = 0
    return rs


def candidates(p):
    """Every route a route may run (T-R2): quickest paths between places a route may end (p.rest_end) within min and
    max_route_min, plus up to 2 detours through one stop each, within max_detour x the quickest drive and max_route_min.
    Each route once."""
    D, pred = quickest(p)
    n = len(p.od)
    ends = range(n) if p.rest_end is None else [int(i) for i in np.flatnonzero(p.rest_end)]
    lo, hi, f = p.min_route_min, p.max_route_min or np.inf, p.max_detour or 1.5
    out, seen = [], set()

    def keep(r):
        sig = min(tuple(r), tuple(r[::-1]))
        if p.min_len <= len(r) <= p.max_len and len(set(r)) == len(r) and sig not in seen:
            seen.add(sig)
            out.append(r)
            return True
        return False

    for u in ends:
        for v in ends:
            if u == v or not np.isfinite(D[u, v]) or not lo <= D[u, v] <= hi:
                continue
            raw = path(pred, u, v)
            keep(unturn(p, raw))
            # ponytail: one via stop only; k-shortest paths if alternatives turn out to matter
            via = D[u] + D[:, v]
            ok = (via <= min(f * D[u, v], hi)) & ~np.isin(np.arange(n), raw)  # a detour over max_route_min breaks a rule
            kept = 0
            for w in np.argsort(np.where(ok, via, np.inf), kind="stable")[:10]:
                if ok[w] and keep(unturn(p, path(pred, u, w) + path(pred, w, v)[1:])):
                    kept += 1
                    if kept == 2:
                        break
    return out


def _ways(p, src):
    """Quickest ways from each stop in src, U-turn minutes counted (sim.quickest leaves them out): a search over the links
    instead of the stops. -> (minutes, src x stop; way(k, j): the stops from src[k] to j)."""
    t = np.where(np.isfinite(p.time), p.time, 0)
    A, B = np.nonzero(t)
    m = len(A)
    i, j = np.nonzero((B[:, None] == A) & (A[:, None] != B))  # link i, then link j
    turn = [p.uturn.get(x, 0) for x in zip(A[i].tolist(), B[i].tolist(), B[j].tolist())]
    k, first = np.nonzero(np.asarray(src)[:, None] == A)
    net = csr_matrix((np.r_[t[A[j], B[j]] + np.array(turn, float), t[A[first], B[first]]],
                      (np.r_[i, m + k], np.r_[j, first])), shape=(m + len(src),) * 2)
    mins, pred = dijkstra(net, indices=np.arange(m, m + len(src)), return_predecessors=True)
    best, last = np.full((len(src), len(t)), np.inf), np.full((len(src), len(t)), -1)
    best[np.arange(len(src)), src] = 0
    for q in range(m):
        x = np.flatnonzero(mins[:, q] < best[:, B[q]])
        best[x, B[q]], last[x, B[q]] = mins[x, q], q

    def way(k, j):
        r, q = [], last[k, j]
        while 0 <= q < m:
            r.append(int(B[q]))
            q = pred[k, q]
        return [int(src[k])] + r[::-1]

    return best, way


def _joiners(p):
    """The legal routes through two main towns or more (p.towns), once per problem: the quickest way from a place a route may
    end, by a key stop of one town and one of another, to a place it may end: the town itself or a third one, else the next
    place beyond it. Every one that ends in towns, and the three shortest others for each two stops. Keeps every hard rule:
    short, cap, ends, max_len. -> (routes, minutes, town x route, stop x route)"""
    if "_join" in p.__dict__:
        return p._join
    n, D, crooked = len(p.od), quickest(p)[0], p.max_detour or np.inf
    ends = list(range(n)) if p.rest_end is None else np.flatnonzero(p.rest_end).tolist()
    gates = {g: i for i, t in enumerate(p.towns) for g in t}
    src = sorted({*ends, *gates})
    at = {s: k for k, s in enumerate(src)}
    T, way = _ways(p, src)
    to = {g: sorted((T[at[e], g], way(at[e], g)[:-1]) for e in ends if np.isfinite(T[at[e], g])) for g in gates}
    on = {g: sorted((T[at[g], e], way(at[g], e)[1:]) for e in ends if np.isfinite(T[at[g], e])) for g in gates}
    found = {}
    for a, b in permutations(gates, 2):
        if gates[a] == gates[b] or not np.isfinite(T[at[a], b]):
            continue
        mid = way(at[a], b)
        us, vs = ([(t, w) for t, w in legs if not set(w) & set(mid)] for legs in (to[a], on[b]))
        us = [(t, w) for t, w in us if a not in ends or not w or w[0] in gates]
        vs = [(t, w) for t, w in vs if b not in ends or not w or w[-1] in gates]
        left = 3
        for _, r in sorted((t + x, tuple(u + mid + v)) for t, u in us for x, v in vs):
            if r in found or r[::-1] in found:
                left -= 1
            elif (left > 0 or {r[0], r[-1]} <= set(gates)) and len(set(r)) == len(r) and p.min_len <= len(r) <= p.max_len:
                turn = [_turns(p, q) for q in (r, r[::-1])]
                f, c = (sum(p.time[x, y] for x, y in zip(q, q[1:])) + t for q, t in zip((r, r[::-1]), turn))
                if min(f - turn[0], c - turn[1]) >= p.min_route_min and f <= crooked * D[r[0], r[-1]] and c <= crooked * D[r[-1], r[0]] \
                        and not _forks(p, r) and not (p.max_route_min and _late(p, [r], {"route_min": [f], "route_min_back": [c]})):
                    found[r] = max(f, c)
                    left -= 1
    rs = [list(r) for r in sorted(found)]
    stops = np.zeros((n, len(rs)), np.float32)
    for k, r in enumerate(rs):
        stops[r, k] = 1
    p._join = rs, np.array([found[tuple(r)] for r in rs]), np.array([stops[list(t)].any(0) for t in p.towns]), stops
    return p._join


def backbone(p, have=(), rng=None):
    """The shortest legal routes that, with the routes in `have`, join every pair of main towns within max_transfers changes
    (sim.apart); [] when those already do. It starts from all of them, drops the longest ones the rest can do without, then
    takes out one or two routes and puts at most one back while that is shorter. rng: each route's minutes count up to half
    more, at random, so that a search meets other ways to join the towns."""
    if len(p.towns) < 2 or not apart(p, have) or not _joiners(p)[0]:
        return []
    rs, mins, at, on = _joiners(p)
    H, K = np.zeros((len(p.od), len(have)), np.float32), 2 if p.max_transfers is None else p.max_transfers
    for k, r in enumerate(have):
        H[r, k] = 1
    on = np.c_[on, H]
    at = np.c_[at, np.array([H[list(t)].any(0) for t in p.towns])].astype(bool)
    mins = np.r_[mins if rng is None else mins * rng.uniform(1, 1.5, len(mins)), np.zeros(len(have))]  # routes there are free
    there = list(range(len(rs), len(mins)))
    meet, go = (on.T @ on > 0).astype(np.float32), at.astype(np.float32)  # routes with a stop in common
    for _ in range(K):
        go = (go @ meet > 0).astype(np.float32)
    pairs = np.nonzero(np.triu(go @ at.T > 0, 1))  # the pairs that some legal routes can join: a small map may hold others

    def joins(P, X):
        """Per route: does adding it to the routes P join every pair? (and True when they all are without it)"""
        M, go, y = X[:, P], at[:, P].astype(np.float32), [at]
        for _ in range(K):
            y.append(y[-1] | (go @ X > 0))  # towns that reach each route after one more ride
            go = (go @ M > 0).astype(np.float32)
        a, b = (x[~(go @ at[:, P].T > 0)[pairs]] for x in pairs)
        return np.logical_or.reduce([y[i][a] & y[K - i][b] for i in range(K + 1)]).all(0), not len(a)

    S = list(range(len(rs)))
    for k in np.argsort(-mins[:len(rs)], kind="stable").tolist():
        P = [i for i in S if i != k] + there
        if joins(P, meet[P])[1]:
            S.remove(k)
    while S:
        P = S + there
        X, new = meet[P], (1e-9, None)
        for out in [(k,) for k in range(len(S))] + list(combinations(range(len(S)), 2)):
            keep = [k for k in range(len(P)) if k not in out]
            ok, done = joins([P[k] for k in keep], X[keep])
            x = np.where(ok, mins, np.inf)
            won = mins[[S[k] for k in out]].sum() - (0 if done else x.min())
            if won > new[0]:
                new = won, [S[k] for k in keep if k < len(S)] + ([] if done else [int(x.argmin())])
        if new[1] is None:
            break
        S = new[1]
    return [list(rs[k]) for k in S]


def select(p, n_routes, locked=(), seconds=60.0, seed=0, short=50):
    """T-R2 (plan.md 11.3 step 4): list routes between rest-place stops, add the best of the `short` (50) with the most
    unmet trips per route-minute, n_routes times, then swap routes while that improves. Building the candidates counts
    in `seconds`; the greedy part always finishes (shortlist 1 once the time is up)."""
    end = time.time() + seconds
    cands = candidates(p)
    locked = [list(r) for r in locked]
    net = []
    mins = np.array([sum(p.time[a, b] for a, b in zip(r, r[1:])) for r in cands])

    def shortlist(rs, n):
        left = p.od + p.od.T
        for x in locked + rs:
            left[np.ix_(x, x)] = 0
        need = np.array([left[np.ix_(r, r)].sum() for r in cands]) / mins
        taken = {tuple(r) for r in rs}
        return [cands[k] for k in np.argsort(-need, kind="stable") if tuple(cands[k]) not in taken][:n]

    def best(rs, i, n):
        others = [x for j, x in enumerate(rs) if j != i]
        opts = []
        for c in shortlist(others, n):
            routes = others[:i] + [c] + others[i:]
            opts.append((key(evaluate(p, locked + routes)), routes))
        return min(opts, key=lambda t: t[0], default=None)

    while len(locked) + len(net) < n_routes:
        b = best(net, len(net), short if time.time() < end else 1)
        if b is None:
            break
        net = b[1]

    rng = random.Random(seed)
    now = key(evaluate(p, locked + net))
    improved = True
    while improved and time.time() < end:
        improved = False
        for i in rng.sample(range(len(net)), len(net)):
            if time.time() >= end:
                break
            b = best(net, i, short)
            if b and b[0] < now:
                now, net, improved = b[0], b[1], True
    return locked + net


_P = _LOCKED = None


def _init(p, locked):
    global _P, _LOCKED
    _P, _LOCKED = p, [list(r) for r in locked]


def twice(rs):
    """How many routes of a plan are there already, either way round."""
    return len(rs) - len({min(tuple(r), tuple(r[::-1])) for r in rs})


def rank(p, locked, rs):
    """How good a plan is, smaller is better: (routes held twice, either way round; road rules broken; score)."""
    rs = locked + rs
    m = evaluate(p, rs)
    return twice(rs), round(m["violation"], 6), m["score"]


def _fit(rs):
    return rank(_P, _LOCKED, rs)


def free_gb():
    """Free physical memory in GB (Windows; elsewhere infinite)."""
    import ctypes

    class M(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f, ctypes.c_ulonglong) for f in
                    ("total", "avail", "ptotal", "pavail", "vtotal", "vavail", "xavail")]
    try:
        m = M(len=ctypes.sizeof(M))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.avail / 2**30
    except AttributeError:
        return float("inf")


def pool(p, locked=(), n=4):
    """Worker processes that score route sets for evolve (plan.md T-B3), or None under 3 GB free memory.
    The caller closes it (pool.terminate()) in a finally."""
    if free_gb() < 3:
        return None
    import multiprocessing

    return multiprocessing.Pool(n, initializer=_init, initargs=(p, locked))


def ga(p, n_routes, locked=(), seconds=20.0, pop=40, seed=0, seeds=(), pool=None):
    """Best route set found within `seconds`. Locked routes are kept as-is; `seeds` are extra starting route sets."""
    if n_routes <= len(locked):
        return [list(r) for r in locked]
    deadline = time.time() + seconds
    for scored in evolve(p, n_routes, locked, pop, seed, seeds, pool):
        if time.time() >= deadline:
            return [list(r) for r in locked] + scored[0][1]


def evolve(p, n_routes, locked=(), pop=40, seed=0, seeds=(), pool=None, propose=None):
    """Yields the population after every generation, forever: [(rank(), free routes)], best first.
    Needs at least one route that is not locked; ValueError on a map without two joined stops. With a pool (routes.pool, same p and locked) children are scored in
    parallel; results match the serial run for a seed.
    `propose(rs, k)` (T-B4): if given, a "new route" mutation takes its route from it instead of `new_route()`; rs = the child's free routes, k = the one replaced."""
    rng = random.Random(seed)
    n = len(p.od)
    locked = [list(r) for r in locked]
    free = n_routes - len(locked)
    D, pred = quickest(p)
    nb = [[int(j) for j in np.flatnonzero(np.isfinite(p.time[i])) if j != i] for i in range(n)]
    weight = (p.od.sum(0) + p.od.sum(1) + 1e-9).tolist()
    rest = [] if p.rest_end is None else [int(i) for i in np.flatnonzero(p.rest_end)]
    joined = lambda ends: [(i, j) for i in ends for j in ends if i != j and np.isfinite(D[i, j])]
    pairs = joined(rest) or joined(range(n))  # the ends of a new route: rest places where two of them are joined
    if not pairs:
        raise ValueError("no two stops on this map are joined by road")
    odds = list(accumulate(weight[i] * weight[j] for i, j in pairs))

    def new_route():
        i, j = rng.choices(pairs, cum_weights=odds)[0]
        r = unturn(p, path(pred, i, j))
        k = rng.randrange(len(r) - p.max_len + 1) if len(r) > p.max_len else 0
        return settle(p, trim(p, r[k:]))

    def fill(rs):
        rs = [list(r) for r in rs][:free]
        return rs + [new_route() for _ in range(free - len(rs))]

    def cross(a, b):
        child, seen, pools = [], set(), [list(a), list(b)]
        for k in range(free):
            pool = pools[k % 2] or pools[(k + 1) % 2]
            best = max(pool, key=lambda r: len(set(r) - seen) / len(r))
            pool.remove(best)
            child.append(best)
            seen |= set(best)
        return child

    def mutate(rs):
        rs = [list(r) for r in rs]
        k = rng.randrange(free)
        r, roll = rs[k], rng.random()
        if roll < 0.2:
            rs[k] = propose(rs, k) if propose else new_route()
        elif roll < 0.6 and len(r) < p.max_len:
            if rng.random() < 0.5:
                r.reverse()
            if rest:  # on to a nearby stop where a route may end (the nearest of 3 picked at random), by the quickest road
                opts = [s for s in rest if s not in r and np.isfinite(D[r[-1], s])]
                ext = path(pred, r[-1], min(rng.sample(opts, min(3, len(opts))), key=lambda s: D[r[-1], s]))[1:] if opts else r
                if not set(ext) & set(r):
                    rs[k] = settle(p, trim(p, unturn(p, r + ext)))
            else:
                opts = [s for s in nb[r[-1]] if s not in r and (len(r) < 2 or (r[-2], r[-1], s) not in p.uturn)]
                covered = {s for x in locked + rs for s in x}
                if opts:
                    r.append(rng.choice([s for s in opts if s not in covered] or opts))
        elif len(r) > p.min_len:
            r.pop(0 if rng.random() < 0.5 else -1)
            rs[k] = settle(p, r)
        return rs

    def fit(xs):  # chunksize 1: the default (3 for 38 children on 4 workers) left one worker alone at the end (T-B3)
        return list(zip(pool.map(_fit, xs, chunksize=1) if pool else [rank(p, locked, rs) for rs in xs], xs))

    start = [fill(baseline(p, n_routes, locked)[len(locked):])] + [fill(s) for s in seeds]
    start += [fill([]) for _ in range(pop - len(start))]
    scored = sorted(fit(start), key=lambda t: t[0])

    def pick():
        return min(rng.sample(scored, 2), key=lambda t: t[0])[1]

    while True:
        yield scored
        kids = [mutate(cross(pick(), pick())) for _ in range(pop - 2)]
        scored = sorted(scored[:2] + fit(kids), key=lambda t: t[0])


def valid(p, rs):
    return all(
        p.min_len <= len(r) <= p.max_len and len(set(r)) == len(r) and all(np.isfinite(p.time[a, b]) for a, b in zip(r, r[1:]))
        for r in rs
    )


if __name__ == "__main__":
    from dataclasses import replace

    from sim import Problem

    side = 5  # 5x5 grid, 3-minute links, demand towards the centre
    n = side * side
    t = np.full((n, n), np.inf)
    for i in range(n):
        for j in (i + 1, i + side):
            if j < n and (j == i + side or j % side):
                t[i, j] = t[j, i] = 3.0
    xy = np.array([(i % side, i // side) for i in range(n)], float)
    pop = 1 + 10 * np.exp(-((xy - 2) ** 2).sum(1))
    od = np.outer(pop, pop)
    np.fill_diagonal(od, 0)
    p = Problem(time=t, od=od, xy=xy, max_len=7)

    b = baseline(p, 4)
    assert len(b) == 4 and valid(p, b), b
    lock = [[0, 1, 2]]
    g = ga(p, 4, locked=lock, seconds=3)
    assert g[0] == lock[0] and len(g) == 4 and valid(p, g), g
    sb, sg = evaluate(p, b)["score"], evaluate(p, ga(p, 4, seconds=3))["score"]  # neither breaks a rule here
    assert sg <= sb, (sg, sb)
    gen = evolve(p, 4, seeds=[next(evolve(p, 4))[5][1]])  # resuming from a saved population member works
    best = [next(gen)[0][0] for _ in range(50)]
    assert best == sorted(best, reverse=True), best  # the best design never gets worse while training

    p.max_route_min = 9  # three 3-minute links
    assert trim(p, [0, 1, 2, 3, 4]) == [0, 1, 2, 3] and all(len(r) <= 4 for r in baseline(p, 4))
    p.max_route_min, p.rest_end = 0, np.isin(np.arange(n), [0, 4, 12, 20, 24])  # routes may end at the corners, centre
    assert settle(p, [1, 0, 5, 10, 11, 12, 13]) == [0, 5, 10, 11, 12]
    gen = evolve(p, 4)
    rest = [next(gen)[0][1] for _ in range(30)][-1]
    assert all(p.rest_end[r[0]] and p.rest_end[r[-1]] for r in rest), rest
    cs = candidates(p)  # T-R2: routes between places a route may end, each once either way
    assert cs and valid(p, cs) and all(p.rest_end[r[0]] and p.rest_end[r[-1]] for r in cs), cs
    assert len({min(tuple(r), tuple(r[::-1])) for r in cs}) == len(cs)
    s = select(p, 4, lock, seconds=2)
    assert s[0] == lock[0] and len(s) == 4 and valid(p, s), s
    q = replace(p, towns=((0,), (4,), (20,), (24,)))  # towns at the corners: three sides of the square join them all
    b = backbone(q)
    assert len(b) == 3 and all(len(r) == 5 and q.rest_end[r[0]] and q.rest_end[r[-1]] for r in b) and not apart(q, b), b
    assert backbone(q, b) == [] and len(backbone(q, b[:1])) == 2 and not apart(q, b[:1] + backbone(q, b[:1]))
    assert not apart(q, backbone(q, rng=np.random.default_rng(1))) and backbone(replace(q, towns=((0,), (4, 24)), max_len=3)) == []
    calls = []  # T-B4: a proposer's route goes in when the GA draws a new route
    gen = evolve(p, 4, lock, seed=1, propose=lambda rs, k: calls.append(len(rs)) or [6, 7, 8])
    last = [next(gen)[0][1] for _ in range(10)][-1]
    assert calls and set(calls) == {3} and valid(p, lock + last), calls
    import multiprocessing  # T-B3: a pool gives the serial run's result for the same seed

    with multiprocessing.Pool(2, initializer=_init, initargs=(p, lock)) as pl:
        a, b = evolve(p, 4, lock, seed=3), evolve(p, 4, lock, seed=3, pool=pl)
        sa, sb2 = [next(a)[0][0] for _ in range(20)], [next(b)[0][0] for _ in range(20)]
    assert sa == sb2, (sa, sb2)
    print("ok baseline", round(sb, 3), "ga", round(sg, 3), "training", round(best[0][-1], 3), "->", round(best[-1][-1], 3))
