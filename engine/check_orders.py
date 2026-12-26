"""Tries every order and every dice roll of the loop that keeps improving a saved network (Train, Move stops, Pause and the
buttons around them) on made-up maps of 4-6 stops, and reports each rule that breaks. No real data, no saved run is touched.

    python check_orders.py          the real code must break no rule, and every planted bug must be caught (exit code 1 if not)
    python check_orders.py town     only the parts with "town" in their name

Part A: the real GA (routes.evolve) with loaded dice: Dice stands in for its random numbers and hands out every roll in turn.
Part B: the real map building and stop moving (kelantan.build, _repair, improve_stops) on a made-up road network.
Part C: a small model of server.py's buttons, threads and files, searched in every order (test_orders.py replays the orders on
        the real server.py).

The rules, "must never happen" (approved by the owner 2026-12-23):
 1 a plan that breaks more road rules beats one that breaks fewer    6 stop numbers of one map are read on another map
 2 a saved plan is replaced by a worse one                           7 the same saved stops rebuild into another map
 3 a locked route or a planner's stop is changed, dropped, copied    8 a road rule disappears because a stop moved
 4 a plan loses a route or holds the same route twice                9 a legal request hangs or crashes
 5 a route uses a link that is not there or has no way back,        10 an order of buttons loses saved work, or scores a plan
   or visits a stop twice                                              with another job's temporary settings
"""
import inspect
import sys
import textwrap
import time
from collections import Counter, deque, namedtuple
from contextlib import contextmanager, nullcontext
from functools import cache
from itertools import combinations, permutations, product
from multiprocessing import Pool
from unittest.mock import patch

import numpy as np

import kelantan
import routes
import sim
from sim import Problem

inf = np.inf


class Caught(BaseException):
    """The planted bug broke its rule: no need to look on. Not an Exception, so that no `except` on the way takes it."""


class Report:
    """The rules found broken: how often, and the first example of each. until: stop at the first break of this rule."""

    def __init__(self, until=None):
        self.n, self.first, self.tried, self.until = Counter(), {}, Counter(), until

    def check(self, what, rule, ok, example=""):
        self.tried[what] += 1
        if not ok:
            self.n[rule, what] += 1
            self.first.setdefault((rule, what), str(example() if callable(example) else example))
            if rule == self.until:
                raise Caught


# --- Part A: the GA, every dice roll --------------------------------------------------------------------------------------

class Stuck(Exception):
    """A run that rolls again for the same thing. The state is what it was, so the other rolls cover it; only when every run
    ends like this can the loop never end."""


class Dice:
    """Stands in for random.Random: every() replays a function once for each possible run of rolls."""
    COINS = (0.1, 0.3, 0.55, 0.8)  # one value on each side of every threshold in evolve (0.2, 0.5, 0.6)

    def __init__(self, seed=None):
        self.todo, self.log, self.again = [], [], False

    def roll(self, n):
        k = len(self.log)
        self.log.append((self.todo[k] if k < len(self.todo) else 0, n))
        return self.log[-1][0]

    def random(self):
        return self.COINS[self.roll(len(self.COINS))]

    def randrange(self, n):
        return self.roll(n)

    def choice(self, xs):
        return xs[self.roll(len(xs))]

    def choices(self, xs, weights=None, *, cum_weights=None, k=1):  # every weight evolve gives is above 0
        if self.again:
            raise Stuck
        self.again = True
        return [self.choice(xs) for _ in range(k)]

    def sample(self, xs, k):
        xs = list(xs)
        return [xs.pop(self.roll(len(xs))) for _ in range(k)]

    def every(self, f):
        """f() for every run of rolls; Stuck if no run ends."""
        self.todo, ended = [], False
        while True:
            self.log, self.again = [], False
            try:
                out = f()
                ended = True
                yield out
            except Stuck:
                pass
            while self.log and self.log[-1][0] == self.log[-1][1] - 1:
                self.log.pop()
            if not self.log:
                if not ended:
                    yield Stuck
                return
            self.todo = [x for x, _ in self.log[:-1]] + [self.log[-1][0] + 1]


def toy(n, links, **kw):
    t = np.full((n, n), inf)
    for a, b, there, back in links:
        t[a, b], t[b, a] = there, back
    od = np.outer(np.arange(1, n + 1), np.arange(n, 0, -1)).astype(float)
    np.fill_diagonal(od, 0)
    return Problem(time=t, od=kw.pop("od", od), xy=np.zeros((n, 2)), **kw)


RING = [(0, 1, 3, 3), (1, 2, 3, 4), (2, 3, 3, 3), (3, 4, 5, 3), (4, 0, 3, 3), (2, 5, 3, 3)]  # a ring of five and a dead end


def ga_maps():
    at = lambda n, *on: np.isin(np.arange(n), on)
    yield "ring", toy(6, RING, max_len=4), [[0, 1]]
    yield "rules", toy(6, RING, max_len=4, max_route_min=9, min_route_min=5, rest_end=at(6, 0, 2, 3, 5), towns=((0,), (5,)),
                       uturn={(1, 2, 3): 10.0, (3, 2, 1): 6.0}), [[0, 1, 2]]
    yield "crossing", toy(5, [(0, 1, 3, 3), (1, 2, 3, 3), (1, 3, 3, 3), (3, 4, 3, 3), (2, 3, 4, 4)], max_len=4, max_route_min=8,
                          rest_end=at(5, 0, 2, 4), towns=((0,), (4,))), [[2, 3]]
    yield "split", toy(6, [(0, 1, 3, 3), (1, 2, 3, 3), (3, 4, 3, 3), (4, 5, 3, 3), (3, 5, 3, 3)], max_len=3,
                       rest_end=at(6, 0, 3)), [[0, 1]]  # no road joins its two rest places


def all_routes(p):
    """Every route of the map that keeps the length limits, one of its two directions."""
    n = len(p.od)
    return [list(r) for k in range(p.min_len, p.max_len + 1) for r in permutations(range(n), k)
            if r[0] < r[-1] and all(np.isfinite(p.time[a, b]) for a, b in zip(r, r[1:]))]


same = lambda r: min(tuple(r), tuple(r[::-1]))


def sound(p, rs):
    """Rule 5 for a whole plan."""
    return all(p.min_len <= len(r) <= p.max_len and len(set(r)) == len(r)
               and all(np.isfinite(p.time[a, b]) and np.isfinite(p.time[b, a]) for a, b in zip(r, r[1:])) for r in rs)


def worth(p, rs):
    """How good a whole plan is, smaller is better: (routes held twice, road rules broken, score), what the owner approved. Kept
    apart from routes.rank, which it judges."""
    m = sim.evaluate(p, rs)
    return len(rs) - len({same(r) for r in rs}), round(m["violation"], 6), m["score"]


def insides(p, k, locked, seeds=(), pop=3):
    """The real evolve after its first population, its random numbers loaded -> (generator, its own functions, dice)."""
    gen = routes.evolve(p, k, locked, pop=pop, seeds=seeds)
    scored = next(gen)
    return gen, gen.gi_frame.f_locals, scored


@contextmanager
def fast():
    """Loaded dice, and each plan scored once."""
    real, memo = sim.evaluate, {}

    def evaluate(p, rs, *a, **kw):
        if a or kw:
            return real(p, rs, *a, **kw)
        k = id(p), tuple(map(tuple, rs))
        if k not in memo:
            memo[k] = p, real(p, rs)  # p is kept: its id stays its own
        return memo[k][1]

    with patch.object(routes.random, "Random", Dice), patch.object(routes, "evaluate", evaluate), \
            patch.object(sim, "evaluate", evaluate), patch.object(kelantan, "evaluate", evaluate):
        yield


def check_ga(rep, only):
    """Every plan of two routes and every dice roll for one child; whole generations from a spread of plans. A route is taken in
    one direction: mutate turns it round, or cuts either end, on a roll of its own."""
    for name, p, locked in ga_maps():
        if name != only:
            continue
        pool = [r for r in all_routes(p) if same(r) not in {same(x) for x in locked}]
        plans = [[list(a), list(b)] for a, b in permutations(pool, 2)]
        k = len(locked) + 2
        gen, own, scored = insides(p, k, locked, seeds=plans[:2])
        dice, before = own["rng"], [list(r) for r in locked]

        def child(what, rs, frm):
            rep.check(what, 9, rs is not Stuck, lambda: f"{name}: {what} of {frm} never ends")
            if rs is Stuck:
                return
            rep.check(what, 5, sound(p, rs), lambda: f"{name}: {what} of {frm} gives {rs}")
            rep.check(what, 4, len(rs) == 2, lambda: f"{name}: {what} of {frm} gives {len(rs)} routes")

        for r in dice.every(own["new_route"]):
            child("new route", r if r is Stuck else [r, [0, 1]], "nothing")
        for rs in plans:  # every plan, every roll
            for kid in dice.every(lambda: own["mutate"](rs)):
                child("mutate", kid, rs)
        for a, b in product(plans, repeat=2):
            child("cross", own["cross"](a, b), (a, b))
        rep.check("locked", 3, own["locked"] == before == [list(r) for r in locked], f"{name}: {own['locked']}")

        # One whole generation of one child, every roll, from pairs of plans spread over the map: the order of the population,
        # and what the next one keeps.
        for i in range(0, len(plans) - 1, max(1, len(plans) // 4)):
            seeds = [plans[i], plans[-1 - i]]
            first = insides(p, k, locked, seeds=seeds)[2]

            def generation():
                g, own, old = insides(p, k, locked, seeds=seeds)
                best = [list(r) for r in old[0][1]]  # a copy: a child must not change its parents
                return best, next(g)[0][1]

            for x, y in combinations([rs for _, rs in first], 2):
                rep.check("order", 1, worth(p, locked + x)[:2] <= worth(p, locked + y)[:2], lambda: f"{name}: {x} is put before {y}")
            for out in Dice_runs(generation):
                if out is Stuck:
                    continue
                old, new = out
                was, now = worth(p, locked + old), worth(p, locked + new)
                rep.check("generation", 4, now[0] <= was[0], lambda: f"{name}: best plan {new} repeats a route")
                rep.check("generation", 2, now <= was, lambda: f"{name}: best {old} becomes {new}")
                rep.check("generation", 5, sound(p, new), lambda: f"{name}: best plan {new}")


def Dice_runs(f):
    """every() for a function that makes its own evolve, and so its own dice: all of them share one run of rolls."""
    one = Dice()
    with patch.object(routes.random, "Random", lambda seed=None: one):
        yield from one.every(f)


# --- Part B: the map, every choice of stops ----------------------------------------------------------------------------------

def roads(P, ways, no_stop=()):
    """kelantan.roads() for a made-up network. P: metres of each road node; ways: (name, class, minutes a link, one way?, its nodes)."""
    P, e = np.asarray(P, float), {}
    for name, cls, mins, one, on in ways:
        for a, b in zip(on, on[1:]):
            for u, v in ((a, b),) if one else ((a, b), (b, a)):
                e[u, v] = name, cls, mins
    u, v = np.array(sorted(e)).T
    n, mins = len(P), np.array([e[x][2] for x in sorted(e)], float)
    km = np.hypot(*(P[v] - P[u]).T) / 1000
    R = {"P": P, "lat": P[:, 1] / 110_570, "lng": P[:, 0] / 110_800, "u": u, "v": v, "km": km, "minutes": mins,
         "stop_ok": ~np.isin(np.arange(n), no_stop), "node_cls": np.empty(n, object), "node_name": np.empty(n, object)}
    for x in sorted(e):
        R["node_name"][x[0]], R["node_cls"][x[0]] = e[x][:2]
    R["G"], R["K"] = (kelantan.csr_matrix((w, (u, v)), shape=(n, n)) for w in (mins, km))
    R["E"], R["link"] = kelantan.turn_graph(u, v, mins)
    part = kelantan.connected_components(R["G"], connection="strong")[0]
    assert part == 1, "kelantan.roads() keeps one part in which every bus can get back"
    return R


# A main road of nine nodes, a side road beside its middle, a dead end south; a town at each end.
TOWN = roads([(500 * i, 0) for i in range(9)] + [(1000 + 500 * i, 400) for i in range(5)] + [(2000, -500), (2000, -1000)],
             [("Main", "primary", 4, False, range(9)), ("Side", "tertiary", 5, False, (2, 9, 10, 11, 12, 13, 6)),
              ("Spur", "tertiary", 4, False, (4, 14, 15))], no_stop=(2, 4, 6))
# Three towns far apart. kelantan.build looks two hours ahead: 118 minutes from node 1 to B is in sight, 122 from node 0 is not;
# to C it is 100 minutes there and 140 back. A stop at node 1 can move to node 0, on another road; then no link reaches B.
FAR = roads([(0, 0), (500, 0), (40_000, 0), (40_500, 0), (0, 30_000), (500, 30_000), (20_000, 20_000), (0, 600)],
            [("A", "tertiary", 4, False, (7, 0, 1)), ("B", "tertiary", 4, False, (3, 2)), ("C", "tertiary", 4, False, (4, 5)),
             ("AB", "primary", 118, False, (1, 2)), ("AC", "primary", 50, True, (1, 6, 4)), ("CA", "primary", 140, True, (4, 1))],
            no_stop=(6,))
# A far place B, 118 minutes from node 1 and 122 from node 0, and a town D 40 minutes away. A stop that moves from node 1 to 0 cuts
# off the route to B, which broke the time limit: the plan breaks fewer rules without it, but a route is lost.
CUT = roads([(0, 0), (500, 0), (40_000, 0), (0, 30_000), (0, 600), (500, 30_000)],
            [("A", "tertiary", 4, False, (4, 0, 1)), ("AB", "primary", 118, False, (1, 2)), ("AD", "secondary", 40, False, (0, 3)),
             ("D", "tertiary", 4, False, (3, 5))])
BOX = (-0.5, -0.5, 0.5, 0.5)


@contextmanager
def world(R, towns=(0, 8), rest=(0, 8, 15), people=200):
    """kelantan's data replaced by the made-up network R: homes at every node, a bus station at node 0."""
    P, n = R["P"], len(R["P"])
    ppl = np.full(n, float(people))
    place = [{"lat": R["lat"][x], "lng": R["lng"][x], "name": f"Place {x}", "kind": k, "trips": 100.0} for x, k in ((0, "bus_station"), (n - 1, "rail"))]
    dod = np.stack([np.outer(np.arange(1, n + 1), np.arange(n, 0, -1)).astype(float)] * len(kelantan.PERIODS))
    rest_min = np.where(np.isin(np.arange(n), rest), 0.0, 99.0)
    fake = {"roads": lambda: R, "population": lambda: (R["lat"], R["lng"], ppl, 2026), "people": lambda: (R["lat"], R["lng"], ppl),
            "places": lambda: place, "zones": lambda: (P, ppl, None), "jobs": lambda: (P[:1], np.ones(1)), "_asc": lambda: 0.0,
            "demand": lambda: (dod, dod * 0.2, {"other": 0.05}, dod.sum((0, 1)), np.ones(2), np.ones(1)),
            "main_towns": lambda: [[f"Town {x}", R["lat"][x], R["lng"][x]] for x in towns],
            "bases": lambda: (rest_min, np.ones(n)), "_people_tree": lambda: (kelantan.cKDTree(P), ppl)}
    with patch.multiple(kelantan, **fake):
        yield


def at(R, *nodes):
    return [{"lat": R["lat"][v], "lng": R["lng"][v], "name": f"Stop {v}", "demand": 0} for v in nodes]


def whole(net, p, nodes):
    """Rule 3 for one locked route: at least two stops, on real links, past the planner's stops in their order."""
    def ok(r):
        rest = iter(net["nodes"][r].tolist())
        return len(r) >= 2 and all(np.isfinite(p.time[a, b]) for a, b in zip(r, r[1:])) and all(v in rest for v in nodes)
    return ok


WORLDS = {"town": (TOWN, (0, 8), (0, 8, 15), 3, 5), "far": (FAR, (0, 3, 5), (0, 3, 5), 4, 99),
          "cut": (CUT, (0, 3), (0, 3), 3, 99)}  # roads, main towns, planner's stops, AI stops, plans a map


def maker(R, lock):
    """make(spots) as server.py gives it to improve_stops; each map is built once."""
    return cache(lambda *s: kelantan.build(BOX, locked=[at(R, *lock)] if lock else [], spots=s, max_route_min=90.0))


def check_map(rep, name):
    """Every choice of AI stops, every order of two or three planner's stops as a locked route."""
    R, towns, planner, k, _ = WORLDS[name]
    with world(R, towns, rest=range(len(R["P"]))):
        free = np.flatnonzero(R["stop_ok"]).tolist()
        for lock in [()] + [x for m in (2, 3) for x in permutations(planner, m)]:
            make = maker(R, lock)
            for spots in combinations(free, k) if lock else permutations(free, k) if k < 3 else [
                    y for x in combinations(free, k) for y in (x, x[::-1])]:
                where = f"{name}: stops {list(spots)}, locked {list(lock)}"
                try:
                    p, net = make(*spots)
                except ValueError as err:  # refused in words the planner sees
                    rep.check("build", 9, str(err).startswith("locked route"), f"{where}: {err}")
                    continue
                except Exception as err:
                    rep.check("build", 9, False, f"{where}: {type(err).__name__} {err}")
                    continue
                if not lock or spots[0] == free[0]:
                    p2, net2 = kelantan.build(BOX, locked=[at(R, *lock)] if lock else [], spots=net["spots"], max_route_min=90.0)
                    rep.check("build", 7, np.array_equal(net["nodes"], net2["nodes"]) and net["locked"] == net2["locked"] and all(
                        np.array_equal(getattr(p, x), getattr(p2, x)) for x in ("time", "od", "km", "rest_end", "cover_pop"))
                              and (p.towns, p.uturn, p.dead) == (p2.towns, p2.uturn, p2.dead), where)
                both = np.isfinite(p.time)
                rep.check("build", 5, (both == both.T).all(), lambda: f"{where}: one way only {np.argwhere(both & ~both.T).tolist()}")
                if lock:
                    rep.check("build", 3, whole(net, p, lock)(net["locked"][0]), lambda: f"{where}: becomes {net['nodes'][net['locked'][0]]}")


def check_repair(rep):
    """_repair: every two-way map of four stops, every route the old map can have had."""
    pairs = list(combinations(range(4), 2))
    for on in product((0, 1), repeat=len(pairs)):
        p = toy(4, [(a, b, 3, 3) for (a, b), x in zip(pairs, on) if x])
        for r in (list(x) for k in (2, 3, 4) for x in permutations(range(4), k)):
            out = kelantan._repair(p, [r])
            rep.check("repair", 5, sound(p, out), lambda: f"links {[x for x, y in zip(pairs, on) if y]}: {r} becomes {out}")


def check_moves(rep, name):
    """improve_stops from every choice of AI stops, with plans of two routes spread over all there are; every kept move is
    checked. The short GA inside it is the real evolve for three generations."""
    import rl

    def ga(p, k, locked, seconds, seeds=()):
        gen = routes.evolve(p, k, locked, pop=6, seeds=seeds)
        for _ in range(3):
            out = next(gen)
        return locked + out[0][1]

    R, towns, planner, k, spread = WORLDS[name]
    with world(R, towns, rest=range(len(R["P"]))), patch.object(routes, "ga", ga), patch.object(rl, "samples", lambda *a: []):
        free = np.flatnonzero(R["stop_ok"]).tolist()
        for lock in ((), planner[:2]):
            make = maker(R, lock)
            for spots in combinations(free, k):
                try:
                    p, net = make(*spots)
                except ValueError:  # no design to improve
                    continue
                pool = [r for r in all_routes(p) if same(r) not in {same(x) for x in net["locked"]}]
                plans = [[list(a), list(b)] for a, b in combinations(pool, 2)]
                for rs in plans[::max(1, len(plans) // spread)]:
                    where, old = f"{name}: stops {list(spots)}, locked {list(lock)}, routes {rs}", (p, net, rs)
                    try:
                        for n, (_, s, new, p2, net2, kept) in enumerate(kelantan.improve_stops(lambda s: make(*s), spots, rs, len(lock[:1]) + 2)):
                            rep.check("move tried", 9, n < 200, f"{where}: never ends")
                            if n >= 200:
                                break
                            if not kept:
                                continue
                            q, qnet, was = old
                            full, before = net2["locked"] + new, qnet["locked"] + was
                            now = f"{where}: stops {[int(x) for x in s]} routes {new}"
                            x, y = worth(q, before), worth(p2, full)
                            rep.check("move", 1, y[:2] <= x[:2], f"{now}: from {x} to {y}")
                            rep.check("move", 2, y < x, f"{now}: from {x} to {y}")
                            rep.check("move", 4, len(new) == len(was) and y[0] <= x[0], f"{now}: {len(was)} routes before")
                            rep.check("move", 5, sound(p2, new), now)
                            rep.check("move", 8, len(p2.towns) >= len(q.towns), f"{now}: {len(q.towns)} main towns to join become {len(p2.towns)}")
                            if lock:
                                rep.check("move", 3, whole(net2, p2, lock)(net2["locked"][0]), f"{now}: locked route {net2['nodes'][net2['locked'][0]]}")
                            old = p2, net2, new
                    except Exception as err:
                        rep.check("move", 9, False, f"{where}: {type(err).__name__} {err}")


# --- Part C: the buttons, every order ----------------------------------------------------------------------------------------

# The run's file, or a thread's copy of it: how many times its routes and its map changed, for which routes the traffic and the
# range result are, and on which map the saved population was numbered.
Run = namedtuple("Run", "routes map sumo range pop", defaults=(0, 0, None, None, None))
# One button's thread, or a training: what it does, its next step, its copy of the run.
Work = namedtuple("Work", "what step run", defaults=(0, None))
# lock: who holds start_lock; moved: the range check has changed sim's demand constants; check: _robust_lock; tmp: run.tmp.
State = namedtuple("State", "file tmp works lock stop moved check pressed", defaults=(Run(), None, (), False, False, False, False, 0))
BUTTONS = "design", "train", "move", "pause", "simulate", "range"
OLD = {"copy": "a result is saved with the copy of the run its button read at the start",
       "check": "a button looks at what is running and starts later, in two steps; designs and simulations are not looked at",
       "drop": "pausing writes the design anew without its traffic and range results",
       "population": "the saved population does not say which map its stop numbers are from"}


def steps(s, old, say):
    """Every state one step after s: (what happened, state). old: the parts of server.py (OLD) that work as before the fixes;
    say(rule, text) reports a broken rule."""
    trainings = [w for w in s.works if w.what in ("training", "moving")]

    def on(w, step=None, run=None, **kw):
        """w goes on with `step` (None: it is done), the state changes by kw."""
        rest = list(s.works)
        rest.remove(w)
        rest += ([w._replace(step=step, run=run or w.run)] if step is not None else []) + list(kw.pop("start", ()))
        return f"{w.what} {w.step}", s._replace(works=tuple(sorted(rest, key=repr)), **kw)

    def write(w, new, step):
        """_save, first half: the .tmp file."""
        return on(w, step, new, tmp=new)

    def rename(w, step=None, **kw):
        """_save, second half: the .tmp file becomes the run."""
        new, was = s.tmp, s.file
        if new is None:
            say(9, f"{w.what}: its .tmp file is gone")
            return on(w, step, **kw)
        if new.routes < was.routes or new.map < was.map:
            say(10, f"{w.what} saves older routes over newer ones")
        for x in ("sumo", "range"):
            if getattr(new, x) not in (None, new.routes):
                say(10, f"{w.what} saves a {x} result with routes it was not measured on")
            if new.routes == was.routes == getattr(was, x) and getattr(new, x) is None:
                say(10, f"{w.what} loses the saved {x} result")
        return on(w, step, file=new, tmp=None, **kw)

    def scored(w):
        if s.moved:
            say(10, f"{w.what} scores with the range check's demand")

    for w in set(s.works):
        d, busy = w.run, {x.what for x in s.works if x.step}
        if w.what == "design":
            if w.step == 0:
                if "check" in old or not s.lock:
                    yield on(w, None if s.check else 1)
            else:
                scored(w)
                yield on(w, w.step + 1 if w.step < 2 else None)
        elif w.what == "simulate":
            if w.step == 0:
                if "check" in old or not s.lock:
                    yield on(w, None if trainings else 1, s.file)
            elif w.step == 1:
                if "copy" in old:
                    yield write(w, d._replace(sumo=d.routes), 2)
                elif not s.lock:
                    yield on(w, 2, tmp=s.file._replace(sumo=d.routes), lock=True)
            else:
                yield rename(w, **({} if "copy" in old else {"lock": False}))
        elif w.what == "range":
            if w.step == 0:
                if "check" in old:
                    yield on(w, None if trainings else 1)
                elif not s.lock:
                    yield on(w) if trainings or s.check or "design" in busy else on(w, 2, s.file, check=True)
            elif w.step == 1:
                yield on(w) if s.check else on(w, 2, s.file, check=True)
            elif w.step == 2:
                yield on(w, 3, moved=True)
            elif w.step == 3:
                yield on(w, 4, moved=False)
            elif w.step == 4:
                if "copy" in old:
                    yield write(w, d._replace(range=d.routes), 5)
                elif not s.lock:
                    yield on(w, 5, s.file._replace(range=d.routes), tmp=s.file._replace(range=d.routes), lock=True)
            else:
                yield rename(w, check=False, **({} if "copy" in old else {"lock": False}))
        elif w.what in ("train", "move"):
            if w.step == 0:
                if not s.lock:
                    no = s.check or trainings or ("check" not in old and "simulate" in busy)
                    yield on(w) if no else on(w, 1, s.file, lock=True)
            else:
                yield on(w, lock=False, stop=False, start=[Work({"train": "training", "move": "moving"}[w.what], 0, d)])
        elif w.what == "pause":
            if w.step == 0:
                yield on(w, 1, stop=True) if trainings else on(w)
            elif not trainings:
                yield on(w)
        elif w.what == "training":
            if w.step == 0:
                if d.pop not in (None, d.map) and "population" in old:
                    say(6, "training reads the saved population of another map")
                yield on(w, 1)
            elif w.step == 1:
                if s.stop:
                    yield write(w, d._replace(sumo=None, range=None) if "drop" in old else d, 3)
                else:
                    scored(w)
                    yield write(w, d._replace(pop=d.map), 2)  # a generation without a better plan
                    if d.routes < 2:
                        yield write(w, d._replace(routes=d.routes + 1, sumo=None, range=None, pop=d.map), 2)
            else:
                yield rename(w, 1 if w.step == 2 else None)
        else:  # moving
            if w.step < 2:
                scored(w)
                yield write(w, d, 3)  # paused, or nothing left to move
                if not s.stop and d.map < 2:
                    yield write(w, d._replace(routes=d.routes + 1, map=d.map + 1, sumo=None, range=None), 2)
            else:
                yield rename(w, 1 if w.step == 2 else None)


def check_buttons(rep, old=(), presses=6, at_once=3):
    """Every order of up to `presses` button presses, each pressed at any moment, up to `at_once` still working; the engine may be
    closed and started again at any moment. Breadth first, so the first example of a broken rule is a shortest one."""
    seen, todo = {State(): None}, deque([State()])

    def story(s):
        out = []
        while seen[s]:
            s, what = seen[s]
            out.append(what)
        return ", ".join(out[::-1])

    while todo:
        s = todo.popleft()
        said = []
        after = list(steps(s, old, lambda *x: said.append(x)))
        rep.check("buttons", 9, bool(after) or not s.works, lambda: f"nothing can go on: {story(s)}")
        for rule, text in said:
            rep.check("buttons " + text, rule, False, lambda: story(s))
        if s.pressed < presses:
            if sum(w.what not in ("training", "moving") for w in s.works) < at_once:
                after += [(f"press {b}", s._replace(works=tuple(sorted(s.works + (Work(b),), key=repr)), pressed=s.pressed + 1)) for b in BUTTONS]
            if s.works:
                after.append(("engine restarts", State(file=s.file, pressed=s.pressed + 1)))
        for what, x in after:
            if x not in seen:
                seen[x] = s, what
                todo.append(x)


# --- The run: the real code, then the planted bugs --------------------------------------------------------------------------

PARTS = [(check_ga, "ring"), (check_ga, "rules"), (check_ga, "crossing"), (check_ga, "split"), (check_map, "town"), (check_map, "far"),
         (check_repair,), (check_moves, "town"), (check_moves, "far"), (check_moves, "cut"), (check_buttons,)]

# A bug put into the real code (module, function, the text there, the text instead) -> the rule that must break, and where.
PLANTED = [
    (1, (routes, "rank", 'round(m["violation"], 6), m', '0, m'), (check_ga, "rules")),
    (2, (routes, "evolve", "scored[:2] + fit(kids)", "fit(kids)"), (check_ga, "ring")),
    (2, (routes, "evolve", "rs = [list(r) for r in rs]\n        k =", "k ="), (check_ga, "ring")),
    (4, (routes, "rank", "twice(rs)", "0"), (check_ga, "rules")),
    (5, (routes, "evolve", "if s not in r and (len(r) < 2", "if (len(r) < 2"), (check_ga, "ring")),
    (9, (routes, "evolve", "joined(rest) or joined(range(n))", "joined(rest)"), (check_ga, "split")),
    (3, (kelantan, "build", 'raise ValueError(f"locked route {no}: no road in view joins two of its stops")', "continue"), (check_map, "far")),
    (5, (kelantan, "build", "if a < b and (b, a) in way:", "if a < b:"), (check_map, "far")),
    (7, (kelantan, "build", '"spots": [int(v) for v in pick[len(planner):]]', '"spots": sorted(int(v) for v in pick[len(planner):])'), (check_map, "far")),
    (5, (kelantan, "_repair", "if x in keep:", "if False:"), (check_repair,)),
    (1, (kelantan, "improve_stops", "kept = s2 < best", "kept = s2[-1] < best[-1]"), (check_moves, "town")),
    (4, (kelantan, "improve_stops", " and len(rs2) >= len(rs)", ""), (check_moves, "cut")),
    (8, (kelantan, "improve_stops", "len(p2.towns) < len(p.towns)", "False"), (check_moves, "far")),
    *((6 if x == "population" else 10, x, (check_buttons, (x,), 4)) for x in OLD),
]


@contextmanager
def plant(module, name, old, new):
    """The function with one piece of its text replaced, for as long as the with block runs."""
    real = getattr(module, name)
    text = textwrap.dedent(inspect.getsource(real))
    assert text.count(old) == 1, f"{name} has changed: plant this bug anew: {old}"
    exec(text.replace(old, new), vars(module))
    try:
        yield
    finally:
        setattr(module, name, real)


def work(job, names=OLD):
    """One job of PARTS + PLANTED -> (rule, name, what it found, seconds). names: what each planted bug of a model means."""
    rule, bug, part = job if len(job) == 3 and isinstance(job[0], int) else (None, None, job)
    t, rep = time.time(), Report(until=rule)
    with plant(*bug) if isinstance(bug, tuple) else nullcontext(), fast() if part[0] is check_ga else nullcontext():
        try:
            part[0](rep, *part[1:])
        except Caught:
            pass
        except Exception as err:
            try:
                rep.check("crash", 9, False, f"{type(err).__name__}: {err}")
            except Caught:
                pass
    name = " ".join(str(getattr(x, "__name__", x)) for x in part)
    return rule, f"{name}, planted: {names[bug] if bug in names else f'{bug[1]}: {bug[2]!r} is now {bug[3]!r}'}" if rule else name, rep, time.time() - t


def run(number):
    """Job `number` (a job holds modules, which cannot go to another process)."""
    return work((PARTS + PLANTED)[number])


def main(jobs, run, processes=2):
    """Runs the jobs whose text holds a word of the command line (all without one); exit code 1 when a rule broke or a planted bug was missed."""
    want = sys.argv[1:]
    todo = [i for i, j in enumerate(jobs) if not want or any(w in str(j) for w in want)]
    bad = 0
    with Pool(processes) as pool:
        for rule, name, rep, s in pool.imap_unordered(run, todo):
            if rule:
                ok = any(r == rule for r, _ in rep.n)
                print(f"{'caught' if ok else 'MISSED'}  rule {rule}, {s:.0f} s, {name}", flush=True)
            else:
                ok = not rep.n and rep.tried and (name.split()[0] != "check_moves" or rep.tried["move"])  # a part that tried nothing proves nothing
                print(f"{'ok    ' if ok else 'BROKEN'}  {name}: {dict(rep.tried)}, {s:.0f} s", flush=True)
                for (r, _), n in sorted(rep.n.items()):
                    print(f"        rule {r} broken {n} times: {rep.first[r, _]}", flush=True)
            bad += not ok
    sys.exit(bad > 0)


if __name__ == "__main__":
    main(PARTS + PLANTED, run)
