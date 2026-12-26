"""One test for each way a route turned round where a bus cannot (the owner's route 8 at Wisma Air, 2026-12-26), on the real map
building. A made-up dual road, no real data. Every test but the last failed on the code of score v4.6 (05cee3f);
the last one on a slip made while fixing the others.

    python test_turns.py [name ...]
"""
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
from shapely import LineString

import check_orders as c
import kelantan
import sim

# A dual road from west to east, its two sides 15 m apart: nodes 0-8 go east, 9-17 west. A gap in the middle strip at 5-14, a way
# round past each end (18, 19: 20 minutes at the east one), a side road south at 2. Every other link takes a minute.
P = [(500 * i, 0) for i in range(9)] + [(500 * i, 15) for i in range(9)] + [(-300, 7), (4300, 7), (1000, -400), (1000, -800)]
WAYS = [("East", 1, True, range(6)), ("East", 1, True, range(5, 9)), ("West", 1, True, range(17, 13, -1)), ("West", 1, True, range(14, 8, -1)),
        ("Gap", 1, False, (5, 14)), ("West end", 1, True, (9, 18, 0)), ("East end", 20, True, (8, 19, 17)), ("Side", 1, False, (11, 2, 20, 21))]
FROM, ON, BACK, GAP = 0, 1, 3, 4  # places in WAYS
STOPS = 0, 4, 21  # west on the dual road, its middle, down the side road


def city(tags=None, members=(), ring=(), P=P, WAYS=WAYS, STOPS=STOPS, no_stop=(2, 5, 11, 14)):
    """(problem, the route west > middle > side road): after the middle stop the bus is on the side going east, and the side road
    lies west. tags, members: one OpenStreetMap turn restriction; ring: ways of a roundabout."""
    R = c.roads(P, [(name, "primary", mins, one, on) for name, mins, one, on in WAYS], no_stop=no_stop)
    R["lat"], R["lng"] = R["lat"].round(7), R["lng"].round(7)
    lines = gpd.GeoDataFrame({"osm_id": [str(i) for i in range(len(WAYS))], "other_tags": ['"junction"=>"roundabout"' if i in ring else None for i in range(len(WAYS))]},
                             geometry=[LineString([(R["lng"][x], R["lat"][x]) for x in w[3]]) for w in WAYS])
    with tempfile.TemporaryDirectory() as tmp, c.world(R, towns=(STOPS[0], STOPS[-1]), rest=range(len(P))), \
            patch.multiple(kelantan, _osm=lambda *a: lines, _signs=lambda: [(tags, members)] if tags else [], CACHE=Path(tmp), create=True):
        if hasattr(kelantan, "_turn_rules"):
            R["E"], R["link"] = kelantan.turn_graph(R["u"], R["v"], R["minutes"], *kelantan._turn_rules(R))
        p, net = kelantan.build(c.BOX, spots=STOPS, max_route_min=300.0)
    return p, [net["nodes"].tolist().index(v) for v in STOPS]


def turn_min(*a, **k):
    """Minutes the route takes beyond its two links, there and back."""
    p, r = city(*a, **k)
    m = sim.evaluate(p, [r])
    links = sum(p.time[a, b] for a, b in zip(r, r[1:])), sum(p.time[b, a] for a, b in zip(r, r[1:]))
    return round(m["route_min"][0] - links[0], 6), round(m["route_min_back"][0] - links[1], 6)


def test_drive_to_the_turn():
    """The way on to the gap and back to the stop, 3 minutes with room to turn there, was free: under 10 there and back."""
    assert turn_min(ring=(GAP,)) == (3, 3), turn_min(ring=(GAP,))


def test_no_room():
    """15 m between the two sides: a 12 m bus cannot turn round in the gap in one go."""
    assert turn_min() == (3 + sim.UTURN_MIN,) * 2, turn_min()


def test_no_u_turn_sign():
    """The sign sends the bus round the far end: 8 links of a minute and 2 of 20."""
    got = turn_min({"type": "restriction", "restriction": "no_u_turn"}, [("from", 1, FROM), ("via", 1, GAP), ("to", 1, BACK)])
    assert got == (48, 48), got


def test_only_straight_on_sign():
    """The same said the other way round, and at a node; a sign that does not count for buses changes nothing."""
    tags, members = {"type": "restriction", "restriction": "only_straight_on"}, [("from", 1, FROM), ("via", 0, 0), ("to", 1, ON)]
    assert turn_min(tags, members) == (48, 48), turn_min(tags, members)
    assert turn_min({**tags, "except": "bus"}, members) == (3 + sim.UTURN_MIN,) * 2


def test_turn_on_the_line_drawn():
    """A stop down a side road, and a way round that reaches it from the other end just as fast: the map draws the road in and
    out again, so that is what the route pays for (2.1 minutes round the block), not the way round nobody sees."""
    at = [(-1000, 0), (0, 0), (1000, 0), (0, -500), (0, -1000), (-1000, -1000)]
    ways = [("Main", 1, False, (0, 1, 2)), ("Side", 1, False, (1, 3)), ("Round", 0.7, False, (3, 4, 5, 0))]
    got = turn_min(P=at, WAYS=ways, STOPS=(0, 3, 2), no_stop=(1,))
    assert got == (2.1, 0.1), got


def test_turn_drawn_but_not_driven():
    """The road into the side stop is slower than the way round, the road out of it is not: a bus really drives through, for next
    to nothing. The map draws one road a link, in and out by the side road, so the AI must still know it as a turn back."""
    at = [(-1000, 0), (0, 0), (1000, 0), (0, -500), (0, -1000), (-1000, -1000), (30, -250)]
    ways = [("Main", 1, False, (0, 1, 2)), ("Side out", 1, True, (3, 1)), ("Side in", 0.75, True, (1, 6, 3)), ("Round", 2.2 / 3, False, (3, 4, 5, 0))]
    p, r = city(P=at, WAYS=ways, STOPS=(0, 3, 2), no_stop=(1, 6))
    assert tuple(r) in p.uturn and tuple(r[::-1]) in p.uturn, p.uturn
    assert p.uturn[tuple(r)] + p.uturn[tuple(r[::-1])] < kelantan.UTURN_FROM, p.uturn  # the minutes stay the real ones


def test_length_of_a_road_drawn_from_its_way_back():
    """The way there is a slow one-way road, so the map draws the quicker way back, 2 km. Read forwards, a one-way road the
    other way has no length: 92 of 309 links of the Kota Bharu map were too short (2026-12-26, before v4.7 was used)."""
    at = [(0, 0), (1000, 0), (2000, 0), (1000, 300)]
    p, r = city(P=at, WAYS=[("There", 4, True, (0, 3, 2)), ("Back", 1, True, (2, 1, 0))], STOPS=(0, 2, 2), no_stop=(1, 3))
    assert p.time[r[0], r[1]] > p.time[r[1], r[0]] and abs(p.km[r[0], r[1]] - 2) < 0.01, (p.time[r[0], r[1]], p.km[r[0], r[1]])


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
