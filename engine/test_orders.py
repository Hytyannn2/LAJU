"""One test for each bug check_orders.py found: the shortest order or map that broke a rule, replayed on the real code. Made-up
maps, files in a temp folder, no real data. Every test failed on the code of 2026-12-23 (33a381f).

    python test_orders.py [name ...]
"""
import json
import random
import sys
import tempfile
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

import check_orders as c
import exam
import experiments
import kelantan
import rl
import routes
import server
import sim
import traffic

RULES = next(m for m in c.ga_maps() if m[0] == "rules")[1:]  # map, locked routes
BAD = (99, 99.0, 99.0)  # routes.rank of a very bad plan
broken = lambda p, rs: (len(rs) - len({c.same(r) for r in rs}), round(sim.evaluate(p, rs)["violation"], 6))  # routes held twice, road rules


# --- The GA ------------------------------------------------------------------------------------------------------------------

def test_plan_with_fewer_broken_rules_comes_first():  # rule 1
    p, locked = RULES
    first = next(routes.evolve(p, 3, locked, pop=3, seeds=[[[2, 5], [1, 0, 4, 3]], [[0, 1, 2, 5], [0, 4]]]))
    order = [broken(p, locked + rs) for _, rs in first]
    assert order == sorted(order), order


def test_training_never_breaks_more_rules():  # rule 2
    p, locked = RULES
    for seed in range(20):
        gen = routes.evolve(p, 3, locked, pop=6, seed=seed, seeds=[[[4, 3, 2, 5], [2, 1, 0, 4]]])
        best = [broken(p, locked + next(gen)[0][1]) for _ in range(15)]
        assert best == sorted(best, reverse=True), (seed, best)


def test_best_plan_does_not_repeat_a_locked_route():  # rule 4
    p, locked = RULES
    first = next(routes.evolve(p, 3, locked, pop=2, seeds=[[[0, 1, 2], [4, 3, 2, 5]]]))  # against the baseline
    assert [0, 1, 2] not in first[0][1] and [2, 1, 0] not in first[0][1], first


def test_new_route_ends_when_no_two_ends_are_joined():  # rule 9: rolled for ever
    class Tired(random.Random):
        rolls = 0

        def choices(self, *a, **kw):
            self.rolls += 1
            assert self.rolls < 10_000, "new_route never ends"
            return super().choices(*a, **kw)

    on = np.array([True, False, True, False])
    with patch.object(routes.random, "Random", Tired):
        gen = routes.evolve(c.toy(4, [(0, 1, 3, 3), (2, 3, 3, 3)], rest_end=on), 2, pop=4)
        assert all(routes.valid(c.toy(4, [(0, 1, 3, 3), (2, 3, 3, 3)]), rs) for _ in range(5) for _, rs in next(gen))
        try:
            next(routes.evolve(c.toy(3, []), 1, pop=4))
        except ValueError:
            return
    raise AssertionError("a map without a single link must be refused")


# --- The map and moving stops ---------------------------------------------------------------------------------------------------

def test_locked_route_is_kept_or_refused():  # rule 3: [0, 3] became [0]
    with c.world(c.FAR, (0, 3, 5), rest=range(8)):
        try:
            p, net = c.maker(c.FAR, (0, 3))(0, 1)
        except ValueError as err:
            assert str(err).startswith("locked route"), err
        else:
            assert c.whole(net, p, (0, 3))(net["locked"][0]), net["locked"]


def test_every_link_has_a_way_back():  # rule 5; rule 9: moving the stops of a route over such a link crashed (OverflowError)
    with c.world(c.FAR, (0, 3, 5), rest=range(8)):
        p, _ = c.maker(c.FAR, ())(0, 1)
        on = np.isfinite(p.time)
        assert (on == on.T).all(), np.argwhere(on & ~on.T).tolist()


def moves(stops, rs, R=c.TOWN, towns=(0, 8)):
    """The moves the real improve_stops keeps, its GA cut to three generations: (map, all its routes) before the first and after each."""
    def ga(p, k, locked, seconds, seeds=()):
        gen = routes.evolve(p, k, locked, pop=6, seeds=seeds)
        return locked + [next(gen) for _ in range(3)][-1][0][1]

    with c.world(R, towns, rest=range(len(R["P"]))), patch.object(routes, "ga", ga), patch.object(rl, "samples", lambda *a: []):
        make = c.maker(R, ())
        out = [(make(*stops)[0], rs)]
        for _, _, new, p, _, kept in kelantan.improve_stops(lambda s: make(*s), stops, rs, len(rs)):
            if kept:
                out.append((p, new))
        return out


def test_moved_stop_never_breaks_more_rules():  # rules 1 and 2
    seen = [broken(p, rs) for p, rs in moves([0, 1, 3], [[0, 1], [1, 2]])]
    assert seen == sorted(seen, reverse=True), seen


def test_moved_stop_never_repeats_a_route():  # rule 4
    for p, rs in moves([0, 1, 9], [[1, 3], [1, 2, 3]]):
        assert len({c.same(r) for r in rs}) == 2, rs


def test_moved_stop_never_loses_a_route():  # rule 4: the move cut off the far place, and its route was dropped without a word
    for p, rs in moves([1, 2, 4], [[0, 1], [2, 3]], c.CUT, (0, 3)):
        assert len(rs) == 2, rs


def test_moved_stop_keeps_every_main_town():  # rule 8: from node 0 no link reaches the other town, so nothing had to join it
    with c.world(c.FAR, (0, 3, 5), rest=range(8)), patch.object(rl, "samples", lambda *a: []), \
            patch.object(routes, "ga", lambda p, k, locked, *a, seeds, **kw: locked + seeds[0]):
        make = c.maker(c.FAR, ())
        for _, _, _, p, _, _ in kelantan.improve_stops(lambda s: make(*s), (0, 1, 2, 3), [[0, 1], [2, 3]], 2):
            assert len(p.towns) == 2, p.towns


# --- The buttons ----------------------------------------------------------------------------------------------------------------

@contextmanager
def engine():
    """The real server.py on the made-up town with one saved design -> its run id. Trainings still going are paused at the end."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, c.world(c.TOWN, (0, 8), rest=range(16)), \
            patch.multiple(server, RESULTS=Path(tmp), RL_LIVE=Path(tmp) / "none", KELANTAN=c.BOX, jobs={}, CHECKPOINT_S=0, _ai=lambda *a: []), \
            patch.object(experiments, "record", lambda *a, **kw: Path(tmp) / "exp"):
        try:
            yield server.design(ask())["id"]
            for rid in server.jobs:
                assert not server.pause(rid)["error"], server.jobs[rid]["error"]
        finally:
            for j in server.jobs.values():
                j["stop"].set()
                j["thread"].join(30)


def ask(**kw):
    return server.DesignRequest(**{"bbox": c.BOX, "n_routes": 2, "optimizer": "baseline", "spots": [1, 3, 5, 7]} | kw)


def saved(rid):
    return json.loads((server.RESULTS / f"{rid}.json").read_text())


def edit(rid, change):
    d = saved(rid)
    change(d)
    server._save(server.RESULTS / f"{rid}.json", d)


class Press(threading.Thread):
    """A button pressed while others work; .out: its answer, or the error."""

    def __init__(self, f, *a, **kw):
        super().__init__(daemon=True)
        self.job, self.out = (f, a, kw), None
        self.start()

    def run(self):
        f, a, kw = self.job
        try:
            self.out = f(*a, **kw)
        except Exception as err:
            self.out = err

    def answer(self):
        self.join(30)
        assert not self.is_alive(), "never ends"
        if isinstance(self.out, Exception) and getattr(self.out, "status_code", 0) != 409:  # 409: refused in plain words
            raise self.out
        return self.out


class Gate:
    """Stops whoever comes first until open(), at most `most` seconds: a fixed engine may make the other button wait for this one."""

    def __init__(self, most=20.0):
        self.here, self.go, self.most = threading.Event(), threading.Event(), most

    def wait(self):
        if not self.here.is_set():
            self.here.set()
            self.go.wait(self.most)

    def then(self, f):
        """f, with the gate in front."""
        def g(*a, **kw):
            self.wait()
            return f(*a, **kw)
        return g

    def reached(self):
        assert self.here.wait(20), "the button never got here"


@contextmanager
def scenarios(gate):
    """The range check with other demand constants while the gate is shut, as experiments.scenarios has."""
    def run(base, cands, **kw):
        with experiments._demand(0.03, 2.5):
            gate.wait()
        n = len(experiments.SCENARIOS)
        return {"riders": [[1.0] * n], "base_riders": [1.0] * n, "violation": [[0.0] * n], "scenarios": []}

    with patch.object(experiments, "scenarios", run), patch.object(exam, "load", lambda name: (None,) * 7):
        yield


def test_design_is_not_scored_with_the_range_checks_demand():  # rule 10: press design, design 0, press range, range 0, 1, 2
    with engine() as rid:
        right = saved(rid)["output"]["metrics"]["score"]
        built, ranged = Gate(), Gate()
        with scenarios(ranged), patch.object(server, "_problem", built.then(server._problem)):
            a = Press(server.design, ask())
            built.reached()
            b = Press(server.robust_range, rid)
            ranged.here.wait(3)  # a fixed engine refuses it
            built.go.set()
            out = a.answer()
            ranged.go.set()
            b.answer()
        assert abs(out["metrics"]["score"] - right) < 1e-9, (out["metrics"]["score"], right)


def test_training_does_not_start_inside_a_range_check():  # rule 10: the range check looks at the trainings, one starts, it goes on
    with engine() as rid:
        looked, ranged, seen = Gate(2), Gate(3), []

        class Jobs(dict):
            def items(self):  # what the range check looks at
                out = list(super().items())
                looked.wait()
                return out

        real = routes.evolve
        with scenarios(ranged), patch.object(server, "jobs", Jobs()), patch.object(
                routes, "evolve", lambda *a, **kw: (seen.append(sim.THETA) or x for x in real(*a, **kw))):
            theta = sim.THETA
            b = Press(server.robust_range, rid)
            looked.reached()
            a = Press(server.train, rid)
            time.sleep(1)
            looked.go.set()
            a.answer(), b.answer()
            server.pause(rid)
        assert set(seen) <= {theta}, "generations scored with a scenario's demand"


def test_simulation_does_not_bring_back_older_routes():  # rule 10: press simulate, train, training saves, simulate saves
    with engine() as rid:
        drives = Gate()
        with patch.object(traffic, "simulate", drives.then(lambda out, scale: {"trips": 1})):
            a = Press(server.simulate, rid)
            drives.reached()
            Press(server.train, rid).answer()
            time.sleep(1)
            server.pause(rid)
            trained = saved(rid).get("train")
            drives.go.set()
            a.answer()
        assert saved(rid).get("train") == trained, "the simulation saved the run it read before the training"


def test_two_results_are_both_kept():  # rule 10: press simulate, press range, both save their own copy
    with engine() as rid:
        drives, ranged = Gate(), Gate()
        with scenarios(ranged), patch.object(traffic, "simulate", drives.then(lambda out, scale: {"trips": 1})):
            a = Press(server.simulate, rid)
            drives.reached()
            b = Press(server.robust_range, rid)
            ranged.reached()
            drives.go.set()
            a.answer()
            ranged.go.set()
            b.answer()
        assert {"sumo", "robust"} <= set(saved(rid)["output"]), "one result is lost"


def test_two_saves_at_once():  # rule 9: the second one's .tmp file was gone (FileNotFoundError)
    with engine() as rid:
        moved, real = Gate(2), Path.replace
        with patch.object(traffic, "simulate", lambda out, scale: {"trips": 1}), patch.object(Path, "replace", moved.then(real)):
            a = Press(server.simulate, rid)
            moved.reached()
            b = Press(server.simulate, rid)
            time.sleep(1)
            moved.go.set()
            a.answer(), b.answer()


def test_pause_keeps_the_results_of_an_unchanged_design():  # rule 10: press simulate, train, pause before a better plan
    with engine() as rid:
        edit(rid, lambda d: d["output"].update(sumo={"trips": 1}, robust={"low": 1}))
        now = saved(rid)
        with patch.object(routes, "evolve", lambda *a, seeds, **kw: ([(BAD, seeds[-1])] for _ in iter(int, 1))):
            edit(rid, lambda d: d.update(train={"generation": 1, "seconds": 1.0, "history": [[0, d["output"]["metrics"]["score"]]]}))
            server.train(rid)
            time.sleep(0.5)
            server.pause(rid)
        out = saved(rid)["output"]
        assert [r["stops"] for r in out["routes"]] == [r["stops"] for r in now["output"]["routes"]]
        assert {"sumo", "robust"} <= set(out), "the results of the same routes are gone"


def test_population_of_another_map_is_not_read():  # rule 6: press train, pause, move, train
    with engine() as rid:
        server.train(rid)
        time.sleep(1)
        server.pause(rid)
        old = saved(rid)["train"]["population"]
        assert old

        def move(make, spots, rs, k, stop):
            p, net = make([1, 9, 5, 7])
            yield 1.0, [1, 9, 5, 7], rs, p, net, True

        with patch.object(kelantan, "improve_stops", move):
            server.train(rid, stops=True)
            server.jobs[rid]["thread"].join(30)
        assert saved(rid)["input"]["spots"] == [1, 9, 5, 7]
        seeds, real = [], routes.evolve
        with patch.object(routes, "evolve", lambda *a, **kw: seeds.append(kw["seeds"]) or real(*a, **kw)):
            server.train(rid)
            time.sleep(0.5)
            server.pause(rid)
        assert len(seeds[0]) <= 1, f"{len(seeds[0])} starting plans, all but one numbered on the map before the move"


def test_first_training_keeps_a_better_saved_plan():  # rule 2: a run never trained took the GA's first plan, whatever it was
    with engine() as rid:
        now = saved(rid)["output"]
        worse = [[[0, 1], [0, 1]]]
        with patch.object(routes, "evolve", lambda *a, **kw: ([(BAD, rs) for rs in worse] for _ in iter(int, 1))):
            server.train(rid)
            time.sleep(0.5)
            server.pause(rid)
        assert [r["stops"] for r in saved(rid)["output"]["routes"]] == [r["stops"] for r in now["routes"]], "replaced by a worse plan"


if __name__ == "__main__":
    bad = 0
    for name, f in [x for x in globals().items() if x[0].startswith("test_") and (len(sys.argv) < 2 or x[0] in sys.argv[1:])]:
        t = time.time()
        try:
            f()
            print(f"ok    {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception as err:
            bad += 1
            print(f"FAIL  {name} ({time.time() - t:.1f} s): {type(err).__name__} {str(err)[:200]}", flush=True)
            if not isinstance(err, (AssertionError, HTTPException)):
                traceback.print_exc()
    sys.exit(bool(bad))
