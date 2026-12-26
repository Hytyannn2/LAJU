"""Tries every choice the AI brain can make (rl.py) and every order of a training night, on made-up maps of 4-6 stops, and reports
each rule that breaks. No real data; the saved brain is never loaded or touched. The other half of the system: check_orders.py.

    python check_ai.py          the real code must break no rule, and every planted bug must be caught (exit code 1 if not)
    python check_ai.py draw     only the parts with "draw" in their name

Part A: the real drawing (rl.Rollouts, rl.rollout) with Hand in place of the network: it makes every choice the rules leave open.
Part B: the real search on top (search.sample, lns, design, rl.design, polish) and one visit of a training worker (rl._worker),
        with every dice roll.
Part C: a small model of a training night (rl.train, its workers, the files), searched in every order (test_ai.py replays the
        orders on the real code).

The rules, "must never happen" (approved by the owner 2026-12-24):
 1 a plan or brain that breaks more road rules beats one that       6 what the AI believes about its plan so far is not the plan
   breaks fewer                                                      7 the AI learns from another design than the one scored, or
 2 a better plan, brain or best-so-far is replaced by a worse one      reads a saved design on another map
 3 a locked route is changed, dropped or copied                      8 the search throws away a try unseen that would have won
 4 a plan has too few routes, a route of one stop, or the same       9 a legal request or training crashes, never ends, or fills
   route twice                                                         the brain with broken numbers
 5 a route on a missing road, twice past a stop, or breaking a      10 an order of events in a night loses the best brain or
   hard rule (short, cap, ends) while a legal choice was open          designs, says "saved" when not, or leaves workers running
"""
import pickle
import random
import sys
import tempfile
import types
from collections import deque, namedtuple
from contextlib import contextmanager
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import check_orders as c
import rl
import routes
import search
import sim

at = lambda n, *on: np.isin(np.arange(n), on)


def maps():
    """name -> (map, locked routes): each with rules of its own; bus minutes differ by direction, as on real roads."""
    ring = [(0, 1, 3, 3), (1, 2, 3, 5), (2, 3, 3, 3), (3, 4, 5, 3), (4, 0, 3, 3), (2, 5, 3, 3)]
    rules = c.toy(6, ring, max_len=4, max_route_min=11, min_route_min=5, rest_end=at(6, 0, 2, 3, 5),
                  uturn={(1, 2, 3): 10.0, (3, 2, 1): 6.0})
    far = routes.quickest(rules)[0]
    return {
        "free": (c.toy(6, ring, max_len=3), [[0, 1]]),
        "rules": (rules, [[0, 1, 2]]),
        "spur": (replace(rules, rest_end=at(6, 0, 2, 3), min_route_min=0.0), [[0, 1, 2]]),  # no route may end at the dead end
        "back": (replace(rules, min_route_min=0.0, max_route_min=9), []),  # the cap holds one way and not the other
        "towns": (replace(rules, towns=((0,), (5,)), max_transfers=1), []),
        "cross": (c.toy(5, [(0, 1, 3, 3), (1, 2, 3, 3), (1, 3, 3, 3), (3, 4, 3, 3), (2, 3, 4, 4)], max_len=4, max_route_min=8,
                        rest_end=at(5, 0, 2, 4)), [[2, 3]]),
        "buses": (replace(rules, headways=(30, 30, 60), drive=far, budget=8.0, budget_km=900.0, period_h=(6.0, 10.0),
                          od_k=np.stack([rules.od * 0.4, rules.od * 0.6]), must_run=(True, False),
                          dead=frozenset({(1, 2, 3), (3, 2, 1)}), km=np.where(np.isfinite(rules.time), rules.time / 5, np.inf)), []),
    }


ODD = {  # legal requests at the edge: (map, routes)
    "no two ends joined": (c.toy(5, [(0, 1, 3, 3), (2, 3, 3, 3), (3, 4, 3, 3)], rest_end=at(5, 0, 2)), 2),
    "every road over the time cap": (c.toy(4, [(0, 1, 9, 9), (1, 2, 9, 9), (2, 3, 9, 9)], max_route_min=5), 2),
    "a stop without a road": (c.toy(4, [(0, 1, 3, 3), (1, 2, 3, 3)]), 2),
    "no road at all": (c.toy(3, []), 1),
    "nobody travels": (c.toy(4, [(0, 1, 3, 3), (1, 2, 3, 3), (2, 3, 3, 3)], od=np.zeros((4, 4))), 2),
    "one route possible": (c.toy(2, [(0, 1, 3, 3)]), 1),
}


def worth(p, rs):
    """How good a whole plan is, smaller is better: (routes held twice, road rules broken, then sim.key's riders, net value or
    score). Kept apart from the code it judges."""
    m = sim.evaluate(p, rs)
    return len(rs) - len({c.same(r) for r in rs}), *sim.key(m)


def legal(p, r):
    """Hard rules of one route: short, cap, ends."""
    turn = sim._turns(p, r)
    go, back = (sum(p.time[a, b] for a, b in zip(q, q[1:])) + sim._turns(p, q) for q in (r, r[::-1]))
    return len(r) >= p.min_len and go - turn >= p.min_route_min and (p.rest_end is None or bool(p.rest_end[r[0]] and p.rest_end[r[-1]])) \
        and not (p.max_route_min and sim._late(p, [r], {"route_min": [go], "route_min_back": [back]}))


@contextmanager
def fast():
    """Each plan scored once."""
    real, memo = sim.evaluate, {}

    def evaluate(p, rs, *a, **kw):
        k = id(p), tuple(map(tuple, rs))
        if k not in memo:
            memo[k] = p, real(p, rs)  # p is kept: its id stays its own
        return memo[k][1]

    with patch.object(sim, "evaluate", evaluate), patch.object(rl, "evaluate", evaluate), patch.object(routes, "evaluate", evaluate):
        yield


# --- Part A: drawing, every choice -------------------------------------------------------------------------------------------

class Hand:
    """Stands in for the network: pick(row, allowed choices) decides. seen(rollouts) is called before every decision."""

    def __init__(self, pick, seen=lambda s: None):
        self.pick, self.seen, self.now = pick, seen, None

    def encode(self, G):
        return torch.zeros(1)

    def parameters(self):
        return [torch.nn.Parameter(torch.zeros(1))]

    def __call__(self, H, G, x, end):
        s, out = self.now, torch.zeros(len(end), G.n + 1)
        assert torch.isfinite(x).all(), "broken numbers in what the network reads"
        self.seen(s)
        for i in np.flatnonzero(s.alive.numpy()):
            can = np.flatnonzero(s.m[i].numpy()).tolist()
            assert can, "no choice is left open"
            a = self.pick(i, can)
            s.acts[i].append(a)
            out[i, a] = 1e6  # certain, for argmax and for the dice alike
        return out


@contextmanager
def watched(hand):
    """rl.Rollouts tells the Hand its mask, and keeps each row's decisions (acts)."""
    class Watch(rl.Rollouts):
        def __init__(self, G, k):
            super().__init__(G, k)
            self.acts, hand.now = [[] for _ in range(k)], self

        def mask(self):
            self.m = super().mask()
            return self.m

    with patch.object(rl, "Rollouts", Watch):
        yield


def every_draw(G, seen=lambda s: None, width=256, after=((),)):
    """(plan, decisions) for every run of choices the real drawing leaves open after the choices `after`, `width` at once."""
    todo = [list(a) for a in after]
    while todo:
        now, todo = todo[-width:], todo[:-width]

        def pick(i, can):
            done = len(hand.now.acts[i])
            if done < len(now[i]):
                return now[i][done]
            todo.extend(hand.now.acts[i] + [a] for a in can[1:])
            return can[0]

        hand = Hand(pick, seen)
        with watched(hand):
            sets, _ = rl.rollout(hand, G, len(now))
        yield from zip(sets, hand.now.acts)


def belief(rep, name):
    """Rule 6: what every row of a Rollouts knows, against its finished routes and the one it is drawing."""
    def seen(s):
        p, n = s.G.p, s.G.n
        for i in np.flatnonzero(s.alive.numpy()).tolist():
            done, cur = s.sets[i], s.cur[i]
            cover, meet, direct = np.zeros(n, bool), np.zeros(n), np.zeros((n, n), bool)
            for r in done:
                cover[r] = True
                meet[r] += 1
            for r in done + [cur]:
                direct[np.ix_(r, r)] = True
            np.fill_diagonal(direct, False)  # nobody travels from a stop to itself
            mins = lambda r: sum(p.time[a, b] for a, b in zip(r, r[1:])) + sim._turns(p, r)
            spent = sum(mins(r) + mins(r[::-1]) + sim.LAYOVER_MIN for r in done)
            for what, ok in (("stops served", (s.covered[i].numpy() == cover).all()), ("routes at a stop", (s.meet[i].numpy() == meet).all()),
                             ("trips made direct", ((s.direct[i].numpy() & ~np.eye(n, dtype=bool)) == direct).all()),
                             ("buses used", abs(float(s.spent[i]) - spent) < 1e-3),
                             ("stops so far", int(s.stops[i]) == len(cur)), ("minutes so far", abs(float(s.mins[i]) - mins(cur)) < 1e-3),
                             ("routes finished", int(s.done[i]) == len(done))):
                rep.check("belief: " + what, 6, ok, lambda: f"{name}: finished {done}, drawing {cur}")
    return seen


def check_draw(rep, name):
    """Every route the AI can draw next on the map, then every second one after 12 of them."""
    p, locked = maps()[name]
    given = rl.Graph(p, 99, locked).locked  # with the routes that join the towns
    tree, first = {}, []
    for free in (1, 2):
        G = rl.Graph(p, len(given) + free, locked)
        for n, (rs, acts) in enumerate(every_draw(G, belief(rep, name), after=few(first, 12) if first else ((),))):
            rep.check("draw", 3, rs[:len(given)] == given == G.locked, lambda: f"{name}: {rs}")
            rep.check("draw", 4, len(rs) == G.R and all(len(r) >= p.min_len for r in rs), lambda: f"{name}: choices {acts} give {rs}")
            rep.check("draw", 5, c.sound(p, [r for r in rs if len(r) > 1]), lambda: f"{name}: choices {acts} give {rs}")
            if free == 1:
                tree[tuple(acts)] = legal(p, rs[-1])  # a route's choices do not depend on the plan around it
            if n % 40 == 0:
                again = rl.replay(G, acts)
                rep.check("replay", 7, again is not None and again[1] == rs[len(given):], lambda: f"{name}: {acts} gives {rs}, replayed {again and again[1]}")
        first = first or list(tree)
    can = {}
    for one, ok in tree.items():  # can a legal route still come of these choices?
        for k in range(len(one) + 1):
            can[one[:k]] = can.get(one[:k], False) or ok
    rep.check("choice", 5, can[()], f"{name}: no legal route at all: this map proves nothing")
    for x, ok in can.items():
        if x:
            rep.check("choice", 5, ok or not can[x[:-1]], lambda: f"{name}: after {x[:-1]}, choice {x[-1]} leads to no legal route, another one does")


def check_odd(rep, what):
    """Rule 9: a legal request is designed, or refused in words (ValueError, which the website shows)."""
    p, k = ODD[what]
    dice = random.Random(0)
    hand = Hand(lambda i, can: dice.choice(can))
    for how, f in (("rl", lambda: rl.design(p, k, k=4)), ("rl+ga", lambda: search.design(p, k, seconds=0.5)),
                   ("samples", lambda: search.sample(p, k, n=64))):
        turns = [0]

        def limit(s):
            turns[0] += 1
            if turns[0] > 3000:
                raise RuntimeError("never ends")

        hand.seen = limit
        try:
            with watched(hand), patch.object(rl, "_load", lambda: hand):
                rs = f()
        except ValueError as err:
            rep.check("odd", 9, "road" in str(err) or "route" in str(err), f"{what}, {how}: refused with: {err}")
            continue
        except Exception as err:
            rep.check("odd", 9, False, f"{what}, {how}: {type(err).__name__} {err}")
            continue
        rs = rs[0][1] if how == "samples" else rs
        rep.check("odd", 9, True)
        rep.check("odd", 4, len(rs) == k and all(len(r) > 1 for r in rs), f"{what}, {how}: {rs}")


# --- Part B: the search and the training, every dice roll and try ----------------------------------------------------------------

class Dice(c.Dice):
    """One run of rolls shared by random.Random, numpy's generator and the Hand."""
    COINS = (0.1, 0.8)  # lns asks only: under a half?
    seeds = 1  # how many seeds of the joining routes' own dice to try

    def randint(self, a, b):
        return a + self.roll(b - a + 1)

    def randrange(self, n):
        return self.roll(min(n, self.seeds))

    def integers(self, a, b=None):
        a, b = (0, a) if b is None else (a, b)
        return a + self.roll(b - a)

    def choice(self, xs, size=None, replace=False):
        return super().choice(xs) if size is None else np.array(self.sample(range(xs) if isinstance(xs, int) else xs, size))


class Clock:
    """time for a loop with a deadline: each look at the clock is one second later."""

    def __init__(self):
        self.t = 0

    def time(self):
        self.t += 1
        return self.t


def tries(dice, pool, log):
    """rl.rollout, its answer any plan at all: the locked routes, then any route of the pool, legal or not, for each one missing."""
    def rollout(net, G, k, greedy=False, gen=None, H=None):
        sets = [[list(r) for r in G.locked] + [list(dice.choice(pool)) for _ in range(G.R - len(G.locked))] for _ in range(k)]
        log.extend(sets)
        return sets, []
    return rollout


def judged(rep, what, p, got, log, locked, k, where):
    """The plan `got` is the best of all that were tried (rules 1, 2, 8), whole (4), and holds the locked routes (3)."""
    best = min(log, key=lambda rs: worth(p, rs))
    a, b = worth(p, got), worth(p, best)
    rep.check(what, 1, a[1] <= b[1] or a[0] < b[0], lambda: f"{where}: takes {got} {a} over {best} {b}")
    rep.check(what, 2, a <= b, lambda: f"{where}: takes {got} {a} over {best} {b}")
    rep.check(what, 4, a[0] <= b[0] and (k is None or len(got) == k), lambda: f"{where}: takes {got}, though {best} was tried")
    for rs in [got, *log]:  # the tries too: a plan scored without the locked routes is not the plan that comes out
        rep.check(what, 3, [list(r) for r in rs[:len(locked)]] == [list(r) for r in locked], lambda: f"{where}: locked {locked}, plan {rs}")


def few(xs, n):
    return xs[::max(1, len(xs) // n)][:n + 1]


def check_search(rep, name):
    """One move of search.lns from plans spread over the map, every choice of routes to drop, with 9 routes
    of the map to put in their place; search.sample and rl.design with every pair of tries from a few routes."""
    p, locked = maps()[name]
    pool = c.all_routes(p)
    dice, net = Dice(), Hand(None)
    dice.seeds = 2 if p.towns else 1
    with patch.object(random, "Random", lambda seed=None: dice), patch.object(rl, "_load", lambda: net):
        for start in few([[a, b] for a, b in combinations(pool, 2)] + [[a, a] for a in pool[:2]], 4):
            for k, routes_in, counts in ((1, few(pool, 8), None), (2, few(pool, 2), None), (1, few(pool, 2), (len(locked) + 1, len(locked) + 3))):
                log = []

                def move():
                    log[:] = [locked + start]
                    with patch.object(rl, "rollout", tries(dice, routes_in, log)), patch.object(search, "time", Clock()):
                        return search.lns(p, len(locked) + 2, start, 1.5, locked, k=k, net=net, counts=counts)

                for out in dice.every(move):
                    where = f"{name}: lns from {start}"
                    rep.check("lns", 8, worth(p, locked + out) <= min(worth(p, rs) for rs in log), lambda: f"{where}: best of {log} not taken: {out}")
                    judged(rep, "lns", p, locked + out, log, locked, None if counts else len(locked) + 2, where)
                    if counts:
                        rep.check("lns", 4, counts[0] <= len(locked + out) <= counts[1], lambda: f"{where}: {len(out)} routes, asked {counts}")
        for how in ("rl.design", "sample"):
            log = []

            def best():
                nonlocal log
                log = []
                with patch.object(rl, "rollout", tries(dice, few(pool, 5), log)), patch.object(search, "time", Clock()):
                    return rl.design(p, len(locked) + 2, locked, k=2) if how == "rl.design" else \
                        locked + search.sample(p, len(locked) + 2, n=1, locked=locked, k=2, net=net)[0][1]

            for out in dice.every(best):
                if how == "sample":  # the same routes in another order are one plan to it, though sim shares the buses out in their order
                    log = list({tuple(sorted(map(tuple, rs))): rs for rs in log[::-1]}.values())
                judged(rep, how, p, out, log, locked, len(locked) + 2, f"{name}: {how}")


def check_least(rep, name):
    """Rule 8: search.least never claims more broken rules than the score finds: every plan of one or two routes, legal or not."""
    p, locked = maps()[name]
    pool = c.all_routes(p)
    for x in (p, replace(p, budget_km=60.0) if p.headways else p):
        for rs in [[r] for r in pool] + [list(q) for q in product(pool, repeat=2)]:
            got, real = search.least(x, locked + rs), sim.evaluate(x, locked + rs)["violation"]
            rep.check("least", 8, got <= real + 1e-6, lambda: f"{name}: {locked + rs} breaks {real}, least says {got}")


SMALL = c.toy(4, [(0, 1, 3, 3), (1, 2, 3, 4), (2, 3, 3, 3), (3, 0, 5, 5)], max_len=3, rest_end=at(4, 0, 1, 2), max_route_min=9)


def draws_of(G):
    return {tuple(a): rs for rs, a in every_draw(G)}


def check_polish(rep, moves, part):
    """rl.polish: one move from every plan, every choice of routes to drop and every way to redraw them; two moves
    from one plan, with two choices at each step (minutes for each more plan). part: every third starting plan from this one on."""
    p, G = SMALL, rl.Graph(SMALL, 2)
    plans, dice = draws_of(G), Dice()
    hand = Hand(lambda i, can: can[dice.roll(len(can))])
    fork = Hand(lambda i, can: [can[0], can[-1]][dice.roll(min(len(can), 2))])  # two moves: the first or the last choice only
    plans = list(plans.items())
    for starts in (few(plans, 5)[part::3] if moves == 1 else [plans[len(plans) // 2]],):
        for acts, rs in starts:
            key = worth(p, rs)
            old = rl._rank(p, rs) if hasattr(rl, "_rank") else sim.key(sim.evaluate(p, rs))
            net = hand if moves == 1 else fork
            with watched(net):
                for new in dice.every(lambda: rl.polish(net, G, old, rs, list(acts), moves, None, dice, k=1)):
                    rep.check("polish", 3, G.locked == [], "the map stays locked after a move")
                    if new is None:
                        continue
                    again = rl.replay(G, new[1])
                    rep.check("polish", 7, again is not None, lambda: f"{rs}: {new[1]} does not replay")
                    if again:
                        now = worth(p, again[1])
                        rep.check("polish", 7, tuple(new[0])[-2:] == now[-2:], lambda: f"{rs}: says {new[0]}, replays to {again[1]} {now}")
                        rep.check("polish", 1, now[:2] <= key[:2], lambda: f"{rs} {key} becomes {again[1]} {now}")
                        rep.check("polish", 2, now < key, lambda: f"{rs} {key} becomes {again[1]} {now}")
                        rep.check("polish", 4, len(again[1]) == 2, lambda: f"{rs} becomes {again[1]}")


def visit(maps_file, hand, archive, dice, k=1, moves=0, visits=1):
    """The real rl._worker for `visits` visits of map 0. -> the decisions it learned from, per visit"""
    learned, left = [], [visits]
    lock = types.SimpleNamespace(value=0, get_lock=lambda: patch.dict({}))  # any with block does
    stop = types.SimpleNamespace(is_set=lambda: left.__setitem__(0, left[0] - 1) or left[0] < 0)
    real = np.random.default_rng
    with watched(hand), patch.object(rl, "SYNTHETIC", 0.0), patch.object(rl, "imitate", lambda net, opt, G, tr: learned.append((G, tr))), \
            patch.object(np.random, "default_rng", lambda seed=None: dice if seed == 0 else real(seed)), \
            patch.object(torch, "set_num_threads", lambda n: None):
        rl._worker(0, hand, stop, 1e-4, k, 0, 1, lock, lock, maps_file, archive, types.SimpleNamespace(value=0.0), moves)
    return learned


def check_worker(rep, part):
    """One visit of a training worker to a map: every design it can draw against every kind of saved best (none, any design of this
    map, one saved for another map under the same name). part: every third of the saved ones from this one on."""
    p, G = SMALL, rl.Graph(SMALL, 2)
    other = replace(SMALL, od=SMALL.od[::-1, ::-1] * 3)  # the same roads, other trips: a saved design still replays, its key is another's
    plans, dice = draws_of(G), Dice()
    stored = lambda q, rs: tuple(rl._rank(q, rs)) if hasattr(rl, "_rank") else sim.key(sim.evaluate(q, rs))
    olds = [None] + [(stored(q, rs), list(a), rs) for q in (p, other) for a, rs in few(list(plans.items()), 3)]
    hand = Hand(lambda i, can: can[dice.roll(len(can))])
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "maps.pkl"
        f.write_bytes(pickle.dumps([(p, 2)]))
        real = pickle.loads(f.read_bytes())
        with patch.object(rl, "pickle", types.SimpleNamespace(loads=lambda b: real)):
            for old in olds[part::3]:
                archive = {}

                def once():
                    archive.clear()
                    if old:
                        archive[0] = old[:2]
                    return visit(f, hand, archive, dice)

                for learned in dice.every(once):
                    key, acts = archive[0]
                    again, now = rl.replay(G, acts), None
                    rep.check("worker", 7, again is not None, lambda: f"saved best {acts} does not replay")
                    if again:
                        now = worth(p, again[1])
                        rep.check("worker", 7, tuple(key)[-2:] == now[-2:], lambda: f"saved with {key}, on this map it is {now}: {again[1]}")
                        if old:
                            was = worth(p, old[2])
                            rep.check("worker", 2, now <= was, lambda: f"best {old[2]} {was} replaced by {again[1]} {now}")
                            rep.check("worker", 1, now[:2] <= was[:2], lambda: f"best {old[2]} {was} replaced by {again[1]} {now}")
                        drew = plans[tuple(hand.now.acts[0])] if tuple(hand.now.acts[0]) in plans else None
                        if drew:
                            rep.check("worker", 2, now <= worth(p, drew), lambda: f"drew {drew} {worth(p, drew)}, kept {again[1]} {now}")
                    got = [int(t[3]) for t in learned[0][1]]
                    rep.check("worker", 7, got == list(acts), lambda: f"learned {got}, saved best {acts}")


# --- Part C: a training night, every order ----------------------------------------------------------------------------------------

# Brains and designs are numbers, smaller is better. disk: the brain file; best: what the parent believes is saved there; part: a
# better brain still waiting beside it; mem, arch: one map's best design in memory and in archive.json; busy: the engine or OneDrive
# holds the files; parent: its next step; work: per worker its next step and the best design it read; told: "not saved" was printed.
Night = namedtuple("Night", "disk best part mem arch busy parent work stop told events", defaults=(
    3, 3, None, 3, 3, False, "loop", (("read", None), ("read", None)), False, False, 0))
OLD_NIGHT = {"swap": "a brain that could not be written is counted as saved and forgotten",
             "race": "a worker writes its design over one another worker saved meanwhile",
             "last": "the list of best designs is dropped when its file is busy at the end",
             "error": "an error in the parent does not tell the workers to stop, and the parent waits for them",
             "orphan": "workers do not notice that the parent is gone"}


def night(s, old, say):
    """Every state one step after s: (what happened, state)."""
    go = lambda what, **kw: (what, s._replace(**kw))
    for i in {x: i for i, x in enumerate(s.work)}.values():  # workers alike are the same
        step, read = s.work[i]
        put = lambda x: tuple(sorted(s.work[:i] + (x,) + s.work[i + 1:], key=repr))
        if step == "read":
            ends = s.stop or (s.parent == "gone" and "orphan" not in old)
            yield go("worker ends", work=put(("over", None))) if ends else go("worker reads the best", work=put(("write", s.mem)))
        elif step == "write":
            for new in (1, 2):
                if new < read:
                    keep = "race" not in old and s.mem <= new
                    if not keep and new > s.mem:
                        say(2, "a worker replaces the best design of a map by a worse one")
                    yield go(f"worker writes {new}", mem=s.mem if keep else new, work=put(("read", None)))
            yield go("worker draws nothing better", work=put(("read", None)))
    over = all(x[0] == "over" for x in s.work)
    if s.parent == "loop":
        if s.part is not None and not s.busy:  # a brain still waiting is written first
            yield go("the waiting brain is saved", disk=s.part, part=None)
        for v in (1, 2):
            if v < s.best:
                if not s.busy:
                    yield go(f"brain {v} saved", disk=v, best=v, part=None)
                else:
                    yield go(f"brain {v} cannot be written", best=v, part=None if "swap" in old else v)
        if not s.busy:
            yield go("designs saved", arch=s.mem)
        yield go("time is up", stop=True)
        if over:
            yield go("the loop ends", parent="last")
    elif s.parent == "error":  # an error in the loop
        yield go("stops the workers", parent="last", stop="error" not in old or s.stop)
    elif s.parent == "last" and over or s.parent == "last" and "error" in old:
        told = s.told or s.busy and ("last" not in old and s.mem != s.arch or s.part is not None)
        yield go("the last save", parent="waits", arch=s.arch if s.busy else s.mem, disk=s.disk if s.busy or s.part is None else s.part,
                 part=s.part if s.busy else None, told=bool(told))
    elif s.parent == "waits" and over:
        if not s.told and s.disk != s.best:
            say(10, "the night ends, its best brain is not in the file, and nothing says so")
        if not s.told and s.arch != s.mem:
            say(10, "the night ends, its best designs are not in the file, and nothing says so")
        yield go("the parent ends", parent="gone")


def check_night(rep, old=(), events=3):
    """Every order of the parent, two workers and up to `events` events: a file gets busy or free, a worker crashes, an error stops the
    parent, the parent is killed alone, the window is closed."""
    first = Night()
    seen, todo, back, quiet = {first: None}, deque([first]), {}, set()

    def story(s):
        out = []
        while seen[s]:
            s, what = seen[s]
            out.append(what)
        return ", ".join(out[::-1])

    over = lambda s: s.parent == "gone" and all(x[0] == "over" for x in s.work)
    while todo:
        s, said = todo.popleft(), []
        after = list(night(s, old, lambda *x: said.append(x)))
        rep.check("night", 10, True)
        for rule, text in said:
            rep.check("night: " + text, rule, False, lambda: story(s))
        for _, x in after:
            back.setdefault(x, []).append(s)
        if over(s):
            quiet.add(s)
            rep.check("night: the brain file is never worse than before", 2, s.disk <= 3, lambda: story(s))
        elif s.events < events:
            e = {"events": s.events + 1}
            after.append(("the files get " + ("free" if s.busy else "busy"), s._replace(busy=not s.busy, **e)))
            for i, x in enumerate(s.work):
                if x[0] != "over":
                    after.append(("a worker crashes", s._replace(work=tuple(sorted(s.work[:i] + (("over", None),) + s.work[i + 1:], key=repr)), **e)))
            if s.parent == "loop":
                after.append(("an error in the parent", s._replace(parent="error", **e)))
            if s.parent != "gone":
                after.append(("the parent is killed", s._replace(parent="gone", **e)))
                after.append(("the window is closed", s._replace(parent="gone", work=(("over", None),) * 2, **e)))
        for what, x in after:
            if x not in seen:
                seen[x] = s, what
                todo.append(x)
    todo = deque(quiet)  # from every state the night can come to an end by itself
    while todo:
        for s in back.get(todo.popleft(), ()):
            if s not in quiet:
                quiet.add(s)
                todo.append(s)
    for s in seen:
        rep.check("night: it can always end", 10, s in quiet, lambda: "never ends: " + story(s))


# --- The run: the real code, then the planted bugs --------------------------------------------------------------------------------

PARTS = [(check_polish, 2, 0), *((check_draw, x) for x in maps()), *((check_odd, x) for x in ODD), *((check_search, x) for x in maps()),
         *((check_least, x) for x in maps()), *((check_polish, 1, x) for x in range(3)),
         *((check_worker, x) for x in range(3)), (check_night,)]
DRAW, SEARCH, WORKER = "Rollouts", (check_search, "cross"), (check_worker, 1)
# A bug put into the real code (module, function or class, the text there, the text instead) -> the rule that must break, and where.
PLANTED = [
    (1, (rl, "_rank", "*sim.key(m or evaluate(p, rs))", "0, sim.key(m or evaluate(p, rs))[1]"), (check_search, "rules")),
    (2, (search, "lns", "if cand and cand[0] < best:", "if cand:"), SEARCH),
    (2, (rl, "_worker", "won.append(again is not None and key < was)", "won.append(True)"), WORKER),
    (3, (search, "lns", "G.lock(locked + kept,", "G.lock(kept,"), SEARCH),
    (4, (rl, "_rank", "routes.twice(rs)", "0"), SEARCH),
    (5, (rl, DRAW, " & ~(G.on[e] & self.inroute[r][:, None, :]).any(-1)", ""), (check_draw, "free")),
    (5, (rl, DRAW, "if G.tail is not None:", "if False:"), (check_draw, "spur")),
    (6, (rl, DRAW, "self.stops[i] = self.mins[i] = self.back[i] = self.turned[i] = 0", "pass"), (check_draw, "free")),
    (6, (rl, "_bus_min", "p.time[a, b] + p.time[b, a]", "2 * p.time[a, b]"), (check_draw, "back")),
    (7, (rl, "_worker", "was = _rank(G.p, G.locked + again[1])", "was = tuple(old[0])"), WORKER),
    (8, (search, "lns", "<= best[:2]", "< best[:2]"), SEARCH),
    (8, (search, "least", "/ (2 * n)", "/ n"), (check_least, "rules")),
    (9, (search, "sample", "stale < 20", "True"), (check_odd, "one route possible")),
    (9, (rl, "Graph", "if len(self.locked) < n_routes:", "if False:"), (check_odd, "every road over the time cap")),
    *((2 if x == "race" else 10, x, (check_night, (x,))) for x in OLD_NIGHT)]


def run(number):
    """Job `number` of PARTS + PLANTED, in a process of its own."""
    torch.set_num_threads(1)
    with fast():
        return c.work((PARTS + PLANTED)[number], OLD_NIGHT)


if __name__ == "__main__":
    c.main(PARTS + PLANTED, run, processes=6)
