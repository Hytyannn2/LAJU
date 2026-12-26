"""One test for each bug check_ai.py found: the shortest case that broke a rule, on the real rl.py and search.py. Made-up maps,
files in a temp folder, no real data, the saved brain is not touched. Every test failed on the code of 2026-12-24 (05cee3f).

    python test_ai.py [name ...]
"""
import contextlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import traceback
import types
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import check_ai as a
import check_orders as c
import experiments
import rl
import routes
import search
import server
import sim

MAPS = a.maps()
SMALL = a.SMALL
twice = lambda rs: len(rs) - len({c.same(r) for r in rs})


def prefers():
    """(map, clean plan, plan with a better score that breaks a rule): stop 1 is a dead end 500 m from stop 0, so 0-1-2 is a T on the
    map (sim._forks), which the score does not see."""
    p = replace(SMALL, dead=frozenset({(0, 1, 2), (2, 1, 0)}), km=np.where(np.isfinite(SMALL.time), 0.5, np.inf))
    clean, broken = [[0, 1]], [[0, 1, 2]]
    x, y = sim.evaluate(p, clean), sim.evaluate(p, broken)
    assert x["violation"] < y["violation"] and x["score"] > y["score"], (x, y)
    return p, clean, broken


def drawn(G, plans):
    """rl.rollout's answer when the AI draws exactly `plans` (each a run of decisions)."""
    hand = a.Hand(lambda i, can: plans[i][len(hand.now.acts[i])])
    with a.watched(hand):
        return rl.rollout(hand, G, len(plans))


def decisions(G, rs):
    return next(acts for got, acts in a.every_draw(G) if got == rs)


# --- Drawing -----------------------------------------------------------------------------------------------------------------

def beliefs(name, what):
    rep, (p, locked) = c.Report(), MAPS[name]
    G = rl.Graph(p, len(rl.Graph(p, 99, locked).locked) + 2, locked)
    seen = a.belief(rep, name)
    for n, _ in enumerate(a.every_draw(G, seen, after=((),), width=64)):
        if n > 600:
            break
    assert rep.tried["belief: " + what] > 100
    bad = {k: v for k, v in rep.first.items() if k[1] == "belief: " + what}
    assert not bad, bad


def test_new_route_starts_from_zero():  # rule 6: a new route began with the stops and minutes of the last one
    beliefs("free", "stops so far")
    beliefs("free", "minutes so far")


def test_buses_used_counts_the_way_back():  # rule 6: twice the way there, and no U-turns on locked routes
    beliefs("back", "buses used")
    beliefs("spur", "buses used")


def test_cut_stops_are_not_served():  # rule 6: a stuck route is cut back, the stops cut off still counted as served
    p, locked = MAPS["spur"]
    s = rl.Rollouts(rl.Graph(p, 3, locked), 1)
    for x in (0, 3, 2, 5, 6):  # to the dead end, where no route may end, then "end": cut back to stop 2
        s.act(torch.tensor([x]))
    assert s.sets[0][-1][-1] == 2, s.sets
    assert not s.covered[0, 5] and not s.meet[0, 5] and not s.direct[0, 2, 5], "stop 5 counts as served"


def choices(name):
    rep = c.Report()
    a.check_draw(rep, name)
    assert rep.tried["choice"] > 10
    assert not [x for x in rep.first if x[1] == "choice"], rep.first


def test_ai_never_walks_into_a_dead_end():  # rule 5: ends and short
    choices("spur")
    choices("rules")


def test_time_cap_holds_both_ways():  # rule 5: cap was checked on the way there only
    choices("back")


# --- Requests ------------------------------------------------------------------------------------------------------------------

def test_map_without_a_legal_route_is_refused_in_words():  # rules 4 and 9: a plan of routes with one stop
    net = rl.Net()
    with patch.object(rl, "_load", lambda: net):
        for name in ("every road over the time cap", "no road at all"):
            p, k = a.ODD[name]
            for f in (lambda: rl.design(p, k, k=4), lambda: search.design(p, k, seconds=0.5)):
                try:
                    rs = f()
                except ValueError as err:
                    assert "route" in str(err), err
                else:
                    raise AssertionError(f"{name}: designed {rs}")


def test_training_goes_on_when_the_ai_has_no_design():  # rule 9: the refusal would stop the Train button's own search
    def refuse(*a, **kw):
        raise ValueError("no route")

    with patch.object(rl, "samples", refuse), patch.object(server, "RL_LIVE", Path("none")):
        assert server._ai(SMALL, {"nodes": []}, 2, [], 0) == []


def test_sampling_ends_on_a_map_with_few_plans():  # rule 9: asked for 64 different plans of a map that has one, it went on for ever
    p, k = a.ODD["one route possible"]
    n, real = [0], rl.rollout

    def count(*x, **kw):
        n[0] += 1
        assert n[0] < 500, "sample never ends"
        return real(*x, **kw)

    with patch.object(rl, "rollout", count):
        assert search.sample(p, k, n=64, net=rl.Net())[0][1] in ([[0, 1]], [[1, 0]])


def test_learning_without_riders_keeps_the_brain_whole():  # rule 9: the logarithm of a score of 0 filled the brain with NaN
    p, k = a.ODD["nobody travels"]
    net = rl.Net()
    rl.learn(net, torch.optim.Adam(net.parameters()), rl.Graph(p, k), 4)
    assert all(torch.isfinite(w).all() for w in net.parameters()), "the brain is full of NaN"


# --- Which plan is better --------------------------------------------------------------------------------------------------------

def test_rl_design_puts_rules_first():  # rule 1
    p, clean, broken = prefers()
    with patch.object(rl, "samples", lambda *x: [broken, clean]):
        assert rl.design(p, 1) == clean


def test_active_search_puts_rules_first():  # rule 1: the search after the first samples
    p, clean, broken = prefers()
    G = rl.Graph(p, 1)
    both, learn = drawn(G, [decisions(G, clean), decisions(G, broken)]), rl.learn
    with patch.object(rl, "samples", lambda *x: [clean]), patch.object(rl, "_load", rl.Net), patch.object(rl, "rollout", lambda *x, **kw: both), \
            patch.object(rl, "learn", lambda net, opt, G, k, gen: learn(net, opt, G, 2, gen)), \
            patch.object(rl.time, "time", a.Clock().time):
        assert rl.design(p, 1, seconds=1.5) == clean


def test_learning_never_prefers_a_plan_that_breaks_more():  # rule 1
    p, clean, broken = prefers()
    G, torch_seed = rl.Graph(p, 1), torch.manual_seed(0)
    both = drawn(G, [decisions(G, clean), decisions(G, broken)])
    net = rl.Net()

    def lead():
        """How much likelier the clean plan is than the other one."""
        with torch.no_grad():
            H = net.encode(G)
            logp = [sum(float(torch.log_softmax(net(H, G, x, e).masked_fill(~m, -1e9), -1)[0, int(d)]) for x, e, m, d, _ in rl.single(both[1], i))
                    for i in (0, 1)]
        return logp[0] - logp[1]

    before = lead()
    with patch.object(rl, "rollout", lambda *x, **kw: both), patch.object(rl, "ENTROPY", 0.0):
        rl.learn(net, torch.optim.SGD(net.parameters(), 0.01), G, 2)
    assert lead() >= before - 1e-4, (before, lead())


def test_search_never_takes_a_repeated_route():  # rules 2 and 4: lns, sample and polish did not see that a route was held twice
    p, G = SMALL, rl.Graph(SMALL, 2)
    good, bad = [[0, 1, 2], [1, 0]], [[0, 3, 2], [0, 3, 2]]
    assert sim.key(sim.evaluate(p, bad)) < sim.key(sim.evaluate(p, good))
    tries = lambda *x, **kw: ([[list(r) for r in bad]], [])
    with patch.object(rl, "rollout", tries), patch.object(search, "time", a.Clock()):
        out = search.lns(p, 2, good, 3.5, net=a.Hand(None), k=1)
    assert not twice(out), out
    with patch.object(rl, "rollout", lambda net, G, k, **kw: ([bad, good][:k] if k > 1 else [bad], [])):
        out = search.sample(p, 2, n=2, k=3, net=a.Hand(None))[0][1]
    assert not twice(out), out
    key, acts = rl._rank(p, good) if hasattr(rl, "_rank") else sim.key(sim.evaluate(p, good)), decisions(G, good)
    dice, redraw = a.Dice(), decisions(G, bad)
    hand = a.Hand(lambda i, can: redraw[len(hand.now.acts[i])])
    drop = types.SimpleNamespace(integers=lambda *x: 2, choice=lambda n, k, replace: np.arange(k))
    with a.watched(hand):
        assert rl.polish(hand, G, key, good, acts, 1, None, drop, k=1) is None, "polish keeps a plan that holds a route twice"


def test_live_design_puts_rules_first():  # rule 1: the design the website shows while the AI trains
    p, clean, broken = prefers()
    drawing = lambda p, net, rs, req, why: {"model": 0, "rs": rs, "metrics": sim.evaluate(p, rs)}
    with patch.object(rl, "_samples", lambda *x: [broken, clean]), patch.object(server, "_output", drawing):
        assert rl.frame(None, (rl.Graph(p, 1), {}, None))["rs"] == clean


# --- The best design of each training map -------------------------------------------------------------------------------------------

@contextmanager
def training_map(p, k):
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "maps.pkl"
        f.write_bytes(pickle.dumps([(p, k)]))
        yield f


def ranked():
    """Every plan of the small map, best first: [(key as the archive holds it, decisions, routes)]"""
    key = lambda rs: rl._rank(SMALL, rs) if hasattr(rl, "_rank") else sim.key(sim.evaluate(SMALL, rs))
    return sorted(((key(rs), list(acts), rs) for acts, rs in a.draws_of(rl.Graph(SMALL, 2)).items()), key=lambda x: x[0])


def test_two_workers_keep_the_better_design():  # rule 2: both visit one map; the one that ends last wrote its worse design over the better one
    all_ = ranked()
    good, bad = all_[0], all_[len(all_) // 2]

    class Shared(dict):
        def get(self, i):
            seen = dict.get(self, i)
            self.setdefault(i, good[:2])  # the other worker finishes right after this one has looked
            return seen

    hand, saved = a.Hand(lambda i, can: bad[1][len(hand.now.acts[i])]), Shared()
    with training_map(SMALL, 2) as f:
        a.visit(f, hand, saved, a.Dice())
    assert tuple(saved[0][0]) == tuple(good[0]), f"{good[2]} was replaced by {bad[2]}"


def test_saved_design_of_another_map_is_scored_anew():  # rule 7: the key of another map stayed, and no design of this map could beat it
    all_ = ranked()
    good, bad = all_[0], all_[-1]
    other = (tuple(good[0][:-1]) + (good[0][-1] - 1000,), bad[1])  # a bad design here that was very good there
    hand, saved = a.Hand(lambda i, can: good[1][len(hand.now.acts[i])]), {0: other}
    with training_map(SMALL, 2) as f:
        a.visit(f, hand, saved, a.Dice())
    assert saved[0][1] == good[1], "the design saved for another map stayed"


# --- A training night, the real rl.train ----------------------------------------------------------------------------------------------

@contextmanager
def night():
    """rl.train on the small map in a temp folder -> (folder, train)"""
    drawing = lambda p, net, rs, req, why: {"model": 0, "metrics": {"score": sim.evaluate(p, rs)["score"]}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        maps = tmp / "maps.pkl"
        maps.write_bytes(pickle.dumps([(SMALL, 2)] * 3))
        with patch.multiple(rl, CHECKPOINTS=tmp / "checkpoints", LIVE_S=0.2, kelantan_cities=lambda n, seed: [(SMALL, 2)], synthetic=lambda rng: SMALL,
                            showcase=lambda: (rl.Graph(SMALL, 2), {}, None)), \
                patch.multiple(server, RL_LIVE=tmp / "live.json", _output=drawing), patch.object(experiments, "record", lambda *x, **kw: None):
            yield tmp, lambda workers=0, minutes=0.001: rl.train(minutes, workers, out=tmp / "route_gnn.pt", awake=False, maps=maps, moves=0)


def busy(name, times):
    """Files called `name` cannot be replaced the first `times` times: the engine or OneDrive holds them."""
    real, left = Path.replace, [times]

    def replace(self, to):
        if Path(to).name == name and left[0] > 0:
            left[0] -= 1
            raise PermissionError(name)
        return real(self, to)

    return patch.object(Path, "replace", replace)


def test_better_brain_is_saved_when_the_file_was_busy():  # rule 10: after 10 tries it was dropped, and counted as saved
    with night() as (tmp, train), busy("route_gnn.pt", 12), patch.object(rl.time, "sleep", lambda s: None):
        train()
        assert (tmp / "route_gnn.pt").exists(), "the brain is gone"


def test_best_designs_are_saved_when_the_file_was_busy():  # rule 10: one try at the end of the night
    with night() as (tmp, train), busy("archive.json", 3), patch.object(rl.time, "sleep", lambda s: None):
        train()
        assert (tmp / "archive.json").exists(), "the best designs of the night are gone"


def test_a_brain_that_cannot_be_saved_is_told():  # rule 10
    said = io.StringIO()
    with night() as (tmp, train), busy("route_gnn.pt", 10**6), patch.object(rl.time, "sleep", lambda s: None), contextlib.redirect_stdout(said):
        train()
    assert "NOT saved" in said.getvalue(), "nothing says that the brain was not saved"


def test_a_checkpoint_that_cannot_be_saved_is_told():  # rule 10: "checkpoint ..." was printed all the same
    said = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, patch.object(rl, "CHECKPOINTS", Path(tmp)), patch.object(rl, "_swap", lambda *x: False), \
            contextlib.redirect_stdout(said):
        rl._checkpoint(rl.Net(), 60)
    assert "NOT saved" in said.getvalue(), said.getvalue()


def test_live_best_never_breaks_more_rules():  # rule 1: a cheaper design with a broken rule became "the best so far" on the website
    frames = [{"name": "clean", "rank": [0, 0.0, -5.0], "metrics": {"score": 2.0, "violation": 0.0}},
              {"name": "broken", "rank": [0, 0.5, -9.0], "metrics": {"score": 1.0, "violation": 0.5}}]
    n = [0]

    def frame(net, show):
        n[0] += 1
        return frames[min(n[0], 2) - 1]

    with night() as (tmp, train), patch.object(rl, "frame", frame):
        train(workers=1, minutes=0.02)
        assert n[0] > 1, "one frame only: this test proves nothing"
        assert json.loads((tmp / "live.json").read_text())["best"]["name"] == "clean", "the broken one is the best"


def test_error_in_the_parent_stops_the_workers():  # rule 10: they went on, and the window never closed
    from multiprocessing import active_children

    def broken(net, show):
        raise RuntimeError("the drawing failed")

    try:
        with night() as (tmp, train), patch.object(rl, "frame", broken):
            try:
                train(workers=1, minutes=60)
            except RuntimeError as err:
                assert "drawing failed" in str(err), err
            left = [x for x in active_children() if "Manager" not in x.name]
            assert not left, f"{left} still train"
    finally:
        for x in active_children():
            x.terminate()


def long_night():
    """For the next test, in a process of its own: prints its number and those of the processes it started, and trains for an hour."""
    from multiprocessing import active_children

    def frame(net, show):
        print("PIDS", os.getpid(), *[x.pid for x in active_children()], flush=True)
        time.sleep(1)
        return {"metrics": {"score": 1.0}, "rank": [0, 0.0, 0.0]}

    with night() as (_, train), patch.object(rl, "frame", frame):
        train(workers=1, minutes=60)


def alive(pid):
    if sys.platform == "win32":
        return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return Path(f"/proc/{pid}").exists()


def test_workers_end_when_the_parent_is_killed():  # rule 10: they trained on by themselves and kept the memory (seen on real nights)
    run = subprocess.Popen([sys.executable, "-c", "import test_ai; test_ai.long_night()"], stdout=subprocess.PIPE, text=True, cwd=Path(__file__).parent)
    parent, *started = next([int(x) for x in line.split()[1:]] for line in run.stdout if line.startswith("PIDS"))
    try:
        time.sleep(12)  # the worker has started to train
        assert len(started) == 2 and all(map(alive, started)), "a worker or the archive's process ended by itself: this test proves nothing"
        os.kill(parent, 9)
        end = time.time() + 15
        while any(map(alive, started)) and time.time() < end:
            time.sleep(0.5)
        assert not any(map(alive, started)), f"{sum(map(alive, started))} of 2 processes still run"
    finally:
        for pid in (parent, *started):
            with contextlib.suppress(OSError):
                os.kill(pid, 9)


if __name__ == "__main__":
    bad = 0
    torch.set_num_threads(2)
    for name, f in [x for x in globals().items() if x[0].startswith("test_") and (len(sys.argv) < 2 or x[0] in sys.argv[1:])]:
        t = time.time()
        try:
            f()
            print(f"ok    {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception as err:
            bad += 1
            print(f"FAIL  {name} ({time.time() - t:.1f} s): {type(err).__name__} {str(err)[:200]}", flush=True)
            if not isinstance(err, AssertionError):
                traceback.print_exc()
    sys.exit(bool(bad))
