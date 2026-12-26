"""One test for each bug check_score.py found in the score: the shortest case that broke a rule, on the real sim.py (and exam.py, which
had one of them too). Made-up maps, no real data. Every test failed on the code of score v4.5 (05cee3f).

    python test_score.py [name ...]
"""
import sys
import time
import traceback
from dataclasses import replace

import numpy as np

import check_score as k
import exam
import sim

M = k.maps()
WORSE = lambda a, b: sim.key(a) > sim.key(b)


def by_hand(name, rs):
    """The riders of the score and of the plain scorer, which must agree."""
    m = sim.evaluate(M[name], rs, detail=True)
    s = k.slow(M[name], rs, m)
    assert k.near(m["riders"], s["riders"]), f"{m['riders']:.2f} riders, {s['riders']:.2f} by hand"
    return m


def test_order():
    """Two buses as quick for 1-2: whichever route stood first got the riders, so the order moved the buses and the score."""
    a, b = (sim.evaluate(M["ring"], rs) for rs in ([[1, 2], [1, 2, 3]], [[1, 2, 3], [1, 2]]))
    assert k.near(a["score"], b["score"]) and a["periods"] == b["periods"][::-1], (a["periods"], b["periods"])


def test_other_end():
    """A route written from its other end is the same route (one plan scored 5.1 and 10.3); its own minutes come back the way it was written."""
    a, b = (sim.evaluate(M["turn"], rs) for rs in ([[1, 2, 3], [0, 1, 2, 5]], [[1, 2, 3], [5, 2, 1, 0]]))
    assert k.near(a["score"], b["score"]) and a["periods"] == b["periods"], (a["score"], b["score"])
    assert (a["route_min"][1], a["route_min_back"][1]) == (b["route_min_back"][1], b["route_min"][1]) and a["loads"][1] == b["loads"][1][::-1]


def test_express_time():
    """An express bus skips stops: people walked further to it, the bus was quicker, and its riders were not."""
    m = by_hand("express", [[0, 1], [0, 1, 2, 3]])
    assert any(map(any, m["express"]))


def test_uturn_back():
    """Coming back, the U-turn's 10 minutes were on the link before the turn: riders who got off there paid, those who went on did not."""
    by_hand("turn", [[0, 1, 2]])


def test_hub_step_on_and_off():
    """Riders starting at a hub took a frequent bus, got off before it moved (or a stop later, and came back), and had a timed change to
    the rare one: 1,725 riders for 1,723."""
    m = by_hand("express", [[1, 2], [0, 1, 2], [1, 4, 3, 2]])
    assert m["hubs"] == [1, 2]


def test_exam_hub():
    """The same trick in the exam: from hub 0 to 2, where a bus comes every 60 minutes; the other route comes every 10."""
    seqs, one = [np.array([0, 1]), np.array([0, 2])], [np.array([5.0])] * 2
    T, C = exam.transit(seqs, one, one, [10, 60], 3, hubs=[0])
    assert abs(T[0, 2] - 35) < 1e-6 and C[0, 2] == 0, (T[0, 2], C[0, 2])  # half of 60, and the ride
    assert abs(T[1, 2] - (5 + 5 + sim.TIMED_MIN + 5)) < 1e-6 and C[1, 2] == 1, T[1, 2]  # who comes by bus has the timed change


def test_twice_no_hub():
    """A route listed twice, or one that passes a stop twice, counted as two routes: a "hub" with 5-minute changes."""
    assert sim.evaluate(M["stations"], [[0, 1], [1, 0]])["hubs"] == [] == sim.evaluate(M["stations"], [[1, 2, 1]])["hubs"]
    assert sim.evaluate(M["stations"], [[0, 1], [1, 2]])["hubs"] == [1]


def test_one_more_bus():
    """With a 5th bus the peak ran better and the price of a bus jumped from 0: the quiet hours went from 15 to 30 minutes."""
    a, b = (sim.evaluate(replace(M["ring"], budget=x), [[0, 1, 2]]) for x in (4.0, 5.0))
    assert not WORSE(b, a), (a["riders"], b["riders"])


def test_free_step():
    """20 to 15 minutes needed no more buses, but 30 to 20 was judged without it, and lost its bus to a step that saves less."""
    a, b = (sim.evaluate(replace(M["limits"], budget=x), [[2, 3], [2, 5]]) for x in (7.0, 8.0))
    assert not WORSE(b, a), (a["riders"], b["riders"], a["periods"], b["periods"])


def test_full_bus():
    """512 people an hour in buses for 360, and the plan broke no rule."""
    m = sim.evaluate(replace(M["crowd"], budget=12.0), [[0, 4, 3]])
    assert m["headway"] == [5] and m["violations"]["full"] > 0 and m["penalties"]["full"] > 1, m["violations"]


def test_full_bus_runs_more():
    """The buses were sized on the first sharing-out of the riders and never again: 31% over-full, with buses and kilometres to spare."""
    m = sim.evaluate(replace(M["limits"], budget=200.0), [[1, 0, 4], [1, 2, 5]])
    room = [{x[0]: x[2] for x in sim.CATEGORIES}[cat] * 60 / h for cat, h in zip(m["category"], m["headway"])]
    assert all(load <= r + 1 for load, r in zip(m["peak_hour_load"], room)), (m["peak_hour_load"], room, m["headway"])
    assert m["violation"] == 0, m["violations"]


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
            if not isinstance(err, AssertionError):
                traceback.print_exc()
    sys.exit(bool(bad))
