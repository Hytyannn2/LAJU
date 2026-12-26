"""Phase 3 transit simulation (macroscopic): put every origin-destination trip on its quickest path over a route set.

Passenger time = wait (half the headway) + in-vehicle minutes + a fixed penalty per transfer. With no waiting and a
5-minute penalty this is the standard UTRP evaluation (Mandl 1979, Mumford 2013), so Mandl numbers compare with papers.
`score` folds passenger time, operator cost and unserved demand into one cost per trip: the GA fitness and RL reward.

Bus categories (Kelantan, Problem.headways): a route's length and stops make it a shuttle, a local or an inter-town
route, which sets its bus and how often it comes at least (the planner's minimum service). Busy routes run more often:
as their busiest hour needs (peak load / bus capacity, Baaj & Mahmassani 1991) or as their riders' waiting is worth
(square-root rule, Mohring 1972: the frequency where an extra bus costs what its riders' waiting saves). Riders wait half
the headway the route really runs. So quiet routes keep the minimum service with few buses, and the optimisers learn
which categories to deploy where from the score alone.

A trip needing more than Problem.max_transfers transfers counts as unserved (riders would not make it; Kelantan: 2,
as in the UTRP literature's d_un).

Walking (Kelantan, Problem.walk): every trip end adds the walk from home to the nearest stop a bus serves. Inter-town
buses run express (key stops only) on a link where another bus still stops, or where their riders save more minutes
than the people near the skipped stops then walk.

Score v3 by period of the day (brain v2 Phase 3, Problem.period_h): each route's buses per period follow its riders then,
at clock-face headways (CLOCK) so buses meet; a change at a hub waits TIMED_MIN; a route that does not end where a bus
can wait drives empty to the nearest such place and back (Problem.rest_min).
"""
import bisect
import heapq
import math
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

SCORE_VERSION = "v4.7"  # how evaluate() scores (plan.md T-A6). Any change to the score bumps it and stores the new GOLDEN
# (the self-check fails until then): results, records and training maps of different versions are never mixed.
# v4.0 2026-11-08: riders only, coverage a floor (COVER_SHORT). v4.1 2026-11-14 (plan.md stage 1): BUS_ASC refitted to
# today's graph (calib.py), express links stop again to meet the coverage floor (_floor), vehicle-hour and bus-km budgets
# and a night a route may skip (Problem.budget_vh, budget_km, must_run; kelantan.MUST_RUN), m["violation"] and key()
# v4.2 2026-12-12 (T-D1): road speeds are BAS.MY's observed medians (kelantan.ROADS) and a stop costs 24 s (DWELL_MIN), from
# 36 days of GPS; roads.npz, zones.npz and calibration.json rebuilt. The toy keeps v4.1's value: its links hold 10 min of dwell at any DWELL_MIN
# v4.3 2026-12-19: a key stop on a dual road is a pair, one stop each side (kelantan.sides): buses no longer loop round to
# reach the far side nor pay a U-turn for it; the airport is its terminal. New stop graph, calibration.json refitted; the toy keeps its value
# v4.4 2026-12-19 (owner): every jajahan town joined to every other within max_transfers changes (Problem.towns, apart), with the cap
# widened where no bus could keep it (_remote, town_min) and a bus every two hours there (FAR_HEADWAY); a U-turn's minutes no longer lift
# a route over min_route_min (_stubs); no route serves both arms of one junction (_forks). The toy has two towns now
# v4.5 2026-12-20: trips start and end at the key stop nearest their door, no longer all at the one nearest their demand zone's
# centre (kelantan.build step 4); calibration.json refitted; the toy keeps v4.4's value
# v4.6 2026-12-26 (check_score.py): a plan scores the same in any order and from either end; riders get the minutes an express bus
# saves; a U-turn's minutes on the way back fall after the turn; a route listed twice makes no hub; one more bus in the budget
# no longer empties the quiet hours; a bus over-full in the busiest hour runs more often or breaks a rule (m["full"])
# v4.7 2026-12-26 (test_turns.py): a bus turns round only where it can (kelantan.turn_graph): turn signs hold, a U-turn with no room
# for a bus costs UTURN_MIN, and a turn back at a key stop costs the minutes it really takes (Problem.uturn), each way its own. New
# stop graph, calibration.json refitted; the toy keeps v4.6's value
GOLDEN = 235.8958828371108  # the golden toy's scores (self-check) under SCORE_VERSION; v4.4-v4.5: 238.11121179131976; v4.1-v4.3's toy: 182.9223213967183 (no towns)
EVALS = 0  # evaluate() calls in this process: experiment records count the search effort (plan.md T-A1)
PEAK_SHARE = 0.1  # share of daily trips in the busiest hour
LAYOVER_MIN = 10  # turnaround time per round trip
UTURN_MIN = 10    # minutes a turn a bus cannot make costs: on the spot, or tighter than its turning circle (kelantan.turn_graph; calibration knob)
FORK_KM = 1.0     # two dead ends nearer than this by road are two arms of one junction: a route serves one (_forks; calibration knob)
DWELL_MIN = 0.4   # time lost per intermediate stop (Problem.time includes it; express links skip it). 24 s: the median over
# BAS.MY's 32 route-directions of (GPS trip minutes - minutes at kelantan.ROADS speeds) / stops between (results/dwell.py
# method, 2026-12-12). It holds the slowing at stops and the jams the median speed leaves out. Was a 30 s guess until v4.2
CROOKED_MIN = 600  # each minute a route runs beyond Problem.max_detour x its quickest drive adds 1/600 to the score:
                  # as strong as the averaged rule was on 8-route designs (1/480), now for any number of routes
# Score v3 (brain v2 Phase 2, 2026-10-29), when a Problem has `drive`: riders choose, and the score counts them.
WAIT_WEIGHT = 2.0   # a waiting minute feels like 2 riding minutes (heat, not knowing when the bus comes; studies 1.5-2.5)
THETA = 0.015       # logit: each felt minute the bus loses to the motorbike divides its odds by e^0.015. Halving the headway
                    # of an hourly bus then brings ~55% more riders, of a half-hourly one ~25%: the 0.4 (short run) to 0.7
                    # (long run) frequency elasticity transport studies report
LIFT_MIN = 120      # people without a vehicle: a lift, the walk or not going feels this much worse than driving would, so
                    # they take the same bus ~6x as often as people with one (e^(0.015 x 120); at 30 it was 1.6x)
SCORE_SCALE = 1000  # score = SCORE_SCALE / (riders + cover_weight x people near a served stop): lower is better
# Brain v2 Phase 3 (2026-10-29): buses by period of the day, clock-face headways, timed transfers, route ends.
CLOCK = (5, 10, 15, 20, 30, 60, 120)  # the headways a route runs (min): each divides an hour or two, so buses can meet
TIMED_MIN = 5.0   # a change at a hub waits this long, not half the headway: its buses arrive and leave together
HUB_ROUTES = 3    # a stop where this many routes meet is a hub; at a bus or rail station (Problem.hubs) two are enough
FULL_TRIES = 2    # times the buses are shared again when the riders they win no longer fit in them; what is left is a rule broken
PEAK_HOUR = 1.3   # a period's busiest hour carries 1.3x its average hour: no bus may be over-full in it
REST_END = 0.1   # each route end too far from a rest place (Problem.rest_end) multiplies the score by 1.1: routes end only
                 # where a bus can wait (planner, 2026-10-28). The empty run there alone (rest_min) left 4 of 16 GA routes
                 # 15-26 min there and back from one (2026-10-29)
# Brain v2 Phase 4 (2026-11-01): each route explains itself (explain), and a master network changes a little at a time.
TRUNK_MIN = 15      # a route with a bus every 15 min or better at its busiest is a trunk: a main corridor (planner, 2026-10-28)
FEEDER_SHARE = 0.3  # a route on which this share of the boardings are riders changing to or from another bus is a feeder
SHORT = 0.1         # each route shorter one way than Problem.min_route_min multiplies the score by 1.1: no stub that
                    # carries a handful of riders but counts thousands of people near its stops (planner, 2026-11-07)
OVER_BUDGET = 10.0  # each bus the minimum services need beyond Problem.budget multiplies the score by 1 + 10 / budget:
                    # buses are not free ("they cant just infinitely add bus", planner, 2026-11-07). At 1 / budget the
                    # coverage floor bought them: a GA design ran 74 of 64 buses (2026-11-08)
COVER_SHORT = 2.0   # score v4 (planner, 2026-11-08: the goal is people choosing the bus over their motorbike or car;
                    # coverage is a fairness rule, not the goal): each 1% of Problem.min_cover missing multiplies the score
                    # by 1.02; people near a stop beyond it earn nothing, only the riders they bring
KEEP = 0.01         # each route changed from the network training started with (Problem.keep) multiplies the score by 1.01:
                    # a change must win 1% more riders (or people near a stop) per route it changes, a small tweak less
E_RANGE_KM = 250  # an electric bus on one charge (12 m e-buses: 200-300 km)
E_CHARGE_KM_MIN = 2.0  # range a minute of charging at a layover adds (~120 kW at 1 kWh/km)
CATEGORIES = (  # name, minimum service (a bus at least every ... min), passengers per bus, RM per bus-km: knobs, not data
    ("shuttle", 30, 30, 2.5),    # minibus: first/last mile between homes, offices and stations
    ("local", 30, 60, 4.0),      # 12 m city bus: town centre and its suburbs
    ("intertown", 60, 45, 3.5),  # coach, seated: town to town along a corridor
)  # minimum service 10 / 15 / 30 min until 2026-10-18: quiet routes then needed as many buses as busy ones
HEADWAYS = tuple(c[1] for c in CATEGORIES)
FAR_HEADWAY = 120  # minimum service of a route longer than max_route_min, which only a far town allows (_remote, town_min)
C_KM = 3.4  # RM per bus-km (with empty runs from depots): the contract rate implied for BAS.MY (plan.md §16.4); F-a, T-F1
C_BUS = 0.0  # RM per bus owned, a day (depreciation, driver): 0 until an operator's figure is known (plan.md §16.4)
RIDER_VALUE = 25.0  # RM a day one rider is worth (F-b, owner default 2026-11-23): what BAS.MY pays per rider in the model,
                    # about RM 57,000 a day / 2,318 riders. The exam's net value; price mode uses Problem.rider_value (T-F1 step 3)


def category(km, stops):
    """0 shuttle (under 20 km and under 25 stops), 1 local (up to 40 km and 65 stops), 2 inter-town (longer)."""
    return 0 if km < 20 and stops < 25 else 1 if km <= 40 and stops <= 65 else 2


@dataclass
class Problem:
    """A stop graph. Buses may only run between stops whose `time` is finite."""
    time: np.ndarray              # (n, n) bus minutes between adjacent stops, inf = no direct road link
    od: np.ndarray                # (n, n) trips (per day for Kelantan)
    xy: np.ndarray                # (n, 2) coordinates (RL features)
    km: np.ndarray | None = None  # (n, n) road km between adjacent stops; None = operator cost counted in minutes
    min_len: int = 2              # stops per route
    max_len: int = 8
    transfer_min: float = 5.0     # penalty per transfer
    service_hours: float = 16.0
    vot: float = 1.0              # cost per passenger-minute
    unserved_cost: float = 60.0   # cost per trip the network cannot carry
    max_buses: int = 0            # budgets, 0 = none
    max_km: float = 0.0
    max_route_min: float = 0.0    # longest one-way trip a route may take (driver shift, reliability), 0 = none
    min_route_min: float = 0.0    # shortest one-way trip a route should take (SHORT), 0 = none
    max_detour: float = 0.0       # a route may take this x the quickest drive between its two ends (no hooks), 0 = none
    uturn: dict = field(default_factory=dict)  # (a, b, c) -> minutes: going a -> b -> c means turning back at b, which adds these
    dead: frozenset = frozenset()   # (a, b, c): the way on from b runs back over the way in, one of the two links under FORK_KM
    headways: tuple = ()          # per bus category: a bus at least this often; () = no waiting, no fleet (Mandl convention)
    mids: np.ndarray | None = None  # (n, n) stops along each link, between its two key stops (counted for categories)
    walk: np.ndarray | None = None  # (n,) minutes the residents around each key stop walk to it, per trip end
    walk_save: np.ndarray | None = None  # (n, n) minutes less for a's residents while a bus stops along link (a, b)
    walk_weight: float = 1.0      # a walking minute costs this many riding minutes (heat, effort); reported minutes stay real
    max_transfers: int | None = None  # a trip needing more transfers counts as unserved; None = any (Mandl convention)
    drive: np.ndarray | None = None       # (n, n) felt minutes by motorbike or car, door to door: set = score v3, od = all trips
    od_captive: np.ndarray | None = None  # (n, n) the part of od made by people without a vehicle
    asc: float = 0.0                      # felt minutes the bus loses to a motorbike before any minute counts (calibrated)
    budget: float = 0.0                   # buses the routes share (score v3)
    budget_vh: float = 0.0                # vehicle-hours a day they may run, 0 = none (plan.md T-A3: equal resources)
    budget_km: float = 0.0                # bus-km a day they may run, 0 = none
    rider_value: float = 0.0              # RM a day one rider is worth: set = price mode (T-F1): no fleet cap, key ranks net value; 0 = fleet mode
    must_run: tuple = ()                  # per period: False = a route may not run then (no minimum service); () = all run
    cover_cells: object = None            # sparse (cells, n + links): the key stops and links (cover_links) that cover each
    cover_pop: np.ndarray | None = None   # group of homes (a cell: homes with the same stops near), and its people
    cover_links: np.ndarray | None = None  # (links, 2) key-stop pairs; a link covers while a bus stops on it
    cover_weight: float = 0.0             # a person near a served stop counts as this many daily riders
    min_cover: float = 0.0                # people who should live near a served stop; fewer cost (COVER_SHORT), 0 = none
    period_h: tuple = ()                  # hours of each period of the day (score v3); () = one period, service_hours long
    od_k: np.ndarray | None = None        # (periods, n, n) od by period (od is their sum)
    captive_k: np.ndarray | None = None   # (periods, n, n) od_captive by period
    hubs: np.ndarray | None = None        # (n,) bool: at a bus or rail station, where two routes meeting time their changes
    rail: np.ndarray | None = None        # (n,) bool: at a rail station (the AI sees it; buses feed the trains)
    rest_min: np.ndarray | None = None    # (n,) minutes from each stop to the nearest place a route may end, and back
    rest_end: np.ndarray | None = None    # (n,) bool: near enough such a place for a route to end here
    depot_km: np.ndarray | None = None    # (n,) km from the nearest depot to each stop, and back
    keep: tuple = ()                      # routes of the master network being improved: changing one costs (KEEP)
    towns: tuple = ()                     # the key stops of each main town (kelantan: one a district): every pair joined (apart)
    town_min: tuple = ()                  # per main town: minutes of its quickest legal route to another one if over max_route_min, else 0


def quickest(p):
    """All-pairs quickest paths on the stop graph: (minutes, predecessors)."""
    return dijkstra(csr_matrix(np.where(np.isfinite(p.time), p.time, 0)), return_predecessors=True)


def _clock(h):
    """The longest clock-face headway (CLOCK) not over h minutes (the shortest one if h is shorter still)."""
    return CLOCK[max(0, bisect.bisect_right(CLOCK, h + 1e-9) - 1)]


def electric(km, cycle, hours):
    """Can an electric bus run a route of `km` one way all day (`hours` of round trips of `cycle` minutes, back to back)
    on its range (E_RANGE_KM) plus what it charges in each layover (LAYOVER_MIN)?"""
    return hours * 60 / cycle * (2 * km - E_CHARGE_KM_MIN * LAYOVER_MIN) <= E_RANGE_KM


def _assign(p, routes, heads, wait=1.0, hubs=(), express=None):
    """Quickest paths over the routes: every boarding waits `wait` x half its route's headway and pays the transfer
    penalty, taken off again for the first boarding; a change at one of the `hubs` waits at most TIMED_MIN (timed
    transfers). A route whose headway is infinite does not run. express (per route, per link): the link's stops between are
    skipped, and their dwell with them. A U-turn's minutes fall on the link after the turn, each way. -> (minutes between
    stops (n, n), predecessors over the nodes: stops 0..n-1, one per (route, stop) from n, then each hub's change node, where
    its buses let riders off). A trip that starts at a hub has no change there: riders stepped on and off the first bus, or rode
    a stop and back, for a timed change to a rarer one."""
    n = len(p.od)
    hub = {s: n + sum(len(r) for r in routes) + i for i, s in enumerate(hubs)}
    rows, cols, w, base = [], [], [], n
    for i, (r, h) in enumerate(zip(routes, heads)):
        board = p.transfer_min + wait * h / 2  # every boarding pays this; the first boarding's penalty is removed below
        for k, s in enumerate(r if np.isfinite(h) else ()):
            rows += [s, base + k]
            cols += [base + k, hub.get(s, s)]
            w += [board, 1e-9]  # board, alight (csgraph drops exact zeros)
            if s in hub:  # board after a change here
                rows.append(hub[s])
                cols.append(base + k)
                w.append(p.transfer_min + wait * min(TIMED_MIN, h / 2))
            if k:
                a = r[k - 1]
                skip = DWELL_MIN * p.mids[a, s] if express and express[i][k - 1] else 0.0
                turn = p.uturn.get((r[k - 2], a, s), 0) if k >= 2 else 0
                back = p.uturn.get((r[k + 1], s, a), 0) if k + 1 < len(r) else 0
                rows += [base + k - 1, base + k]
                cols += [base + k, base + k - 1]
                w += [p.time[a, s] + turn - skip, p.time[s, a] + back - skip]
        base += len(r)
    rows += list(hub.values())  # off the bus at a hub: arrived there
    cols += list(hub)
    w += [1e-9] * len(hub)
    G = csr_matrix((w, (rows, cols)), shape=(base + len(hub),) * 2)
    D, P = np.empty((n, base + len(hub))), np.empty((n, base + len(hub)), np.int32)
    rest = [s for s in range(n) if s not in hub]
    D[rest], P[rest] = dijkstra(G, indices=rest, return_predecessors=True)
    for s, x in hub.items():
        row = slice(G.indptr[x], G.indptr[x + 1])
        was, G.data[row] = G.data[row].copy(), np.inf
        D[s], P[s] = dijkstra(G, indices=s, return_predecessors=True)
        G.data[row] = was
    return D[:, :n] - p.transfer_min, P


PER_ROUTE = ("route_min", "route_min_back", "route_km", "loads", "peak_hour_load", "category", "express", "periods", "headway",
             "buses", "electric", "route_boardings", "route_direct", "route_change", "pairs")  # the metrics with one entry a route


def evaluate(p, routes, detail=False, fixed=None):
    """Metrics for a route set (lists of stop indices). detail=True adds transfers and per-segment bus loads.
    fixed: each route's own headway (a real timetable) instead of the frequencies score v3 sets: one for the whole day
    or one per period (Problem.period_h; inf = no bus then).

    A plan is a set of routes: it is scored in one fixed order, each route from its lower end, and the metrics are handed
    back in the caller's. Riders with two equally quick buses all take one, and express links and buses go to routes in turn,
    so the order and the first end moved the score (check_score.py, 2026-12-26)."""
    global EVALS
    EVALS += 1
    routes = [list(r) for r in routes if len(r) >= 2]
    flip = [r[::-1] < r for r in routes]
    one = [r[::-1] if f else r for r, f in zip(routes, flip)]
    order = sorted(range(len(one)), key=one.__getitem__)
    m = _evaluate(p, [one[i] for i in order], detail, None if fixed is None else [fixed[i] for i in order])
    for x in PER_ROUTE:
        if x in m:
            was, m[x] = m[x], [None] * len(one)
            for i, v in zip(order, was):
                m[x][i] = v[::-1] if flip[i] and x in ("loads", "express") else v
    there, back = m["route_min"], m["route_min_back"]
    m["route_min"], m["route_min_back"] = ([b if f != way else a for a, b, f in zip(there, back, flip)] for way in (False, True))
    return m


def _evaluate(p, routes, detail, fixed):
    """evaluate() of routes in its fixed order."""
    n = len(p.od)
    km = p.time if p.km is None else p.km
    route_km = [float(sum(km[a, b] for a, b in zip(r, r[1:]))) for r in routes]
    if p.headways:
        stops = [len(r) + (0 if p.mids is None else int(sum(p.mids[a, b] for a, b in zip(r, r[1:])))) for r in routes]
        cats = [category(k, s) for k, s in zip(route_km, stops)]
        heads = [p.headways[c] for c in cats]
        if len(p.towns) > 1 and p.max_route_min:  # over the cap: only the road to a far town may take a route there (_late)
            heads = [max(h, FAR_HEADWAY) if sum(p.time[a, b] for a, b in zip(r, r[1:])) > p.max_route_min else h
                     for h, r in zip(heads, routes)]
    else:
        cats, heads = [], [0.0] * len(routes)
    if p.drive is not None:
        return _v3(p, routes, cats, heads, route_km, fixed, detail)
    T, P = _assign(p, routes, heads)
    reach = np.isfinite(T)
    total = float(p.od.sum())
    paths = _transfers_and_loads(p, routes, P, reach, total) if detail or p.headways or p.max_transfers is not None else None
    served = float(p.od[reach].sum())
    pax_min = float((p.od[reach] * T[reach]).sum())
    trips = np.where(reach, p.od, 0)
    ends = trips.sum(1) + trips.sum(0)  # served trips starting or ending at each key stop

    m = {
        "unserved": float(1 - served / total) if total else 0.0,
        "route_min": [float(sum(p.time[a, b] for a, b in zip(r, r[1:])) + _turns(p, r)) for r in routes],
        "route_min_back": [float(sum(p.time[b, a] for a, b in zip(r, r[1:])) + _turns(p, r[::-1])) for r in routes],
        "route_km": route_km,
        "total_km": sum(route_km),
    }
    if paths:
        m.update(paths)
        peak = [max(x) * PEAK_SHARE for x in m["loads"]]  # busiest segment, busiest hour
        m["peak_hour_load"] = [round(q) for q in peak]
        riders, boards = m.pop("riders"), m.pop("boardings")
        for k in ("direct", "change", "direct_od"):  # score v3's per-route explanations
            m.pop(k)
    express = [[False] * (len(r) - 1) for r in routes]
    if p.headways and p.mids is not None:
        express = _express(p, routes, cats, riders, ends)
        for i, (r, e, q) in enumerate(zip(routes, express, riders)):
            skip = [DWELL_MIN * p.mids[a, b] if x else 0.0 for (a, b), x in zip(zip(r, r[1:]), e)]
            m["route_min"][i] -= sum(skip)
            m["route_min_back"][i] -= sum(skip)
            pax_min -= float(np.dot(q, skip))  # its riders no longer stop at the skipped stops
    walk = 0.0
    if p.walk is not None:
        walk = float(ends @ (p.walk - (p.walk_save * _stopping(n, routes, express)).sum(1)))
        pax_min += walk
        m["walk"] = walk / served if served else 0.0
    if p.headways:  # buses per hour: the planner's minimum, what the busiest hour needs, or what waiting riders are worth
        per_h = [max(60 / h, q / CATEGORIES[c][2], math.sqrt(30 * b * p.vot / (2 * max(k, 1e-9) * p.service_hours * CATEGORIES[c][3])))
                 for h, q, c, b, k in zip(heads, peak, cats, boards, route_km)]
        pax_min += sum(b * (60 / f - h) / 2 for b, f, h in zip(boards, per_h, heads))  # the routing assumed the minimum service
    m["att"] = pax_min / served if served else 0.0
    cost = p.vot * (pax_min + (p.walk_weight - 1) * walk) + float((p.unserved_cost * p.od)[~reach].sum())
    if p.headways:
        m["category"] = [CATEGORIES[c][0] for c in cats]
        m["express"] = express  # per route, per link
        m["headway"] = [round(60 / f, 1) for f in per_h]
        m["buses"] = [math.ceil((t + b + LAYOVER_MIN) * f / 60) for t, b, f in zip(m["route_min"], m["route_min_back"], per_h)]
        m["fleet"] = sum(m["buses"])
        # ponytail: all day at the frequency of the busiest hour; a peak/off-peak timetable would cut off-peak bus-km
        day = [2 * k * p.service_hours * f for k, f in zip(route_km, per_h)]
        m["bus_km_day"] = sum(day)
        cost += sum(CATEGORIES[c][3] * x for c, x in zip(cats, day))
    s = cost / total if total else 0.0
    if p.max_buses and m.get("fleet", 0) > p.max_buses:
        s *= 1 + (m["fleet"] - p.max_buses) / p.max_buses
    m["score"] = s * _shape(p, routes, m)
    _violations(p, routes, m)
    return m


def match(old, new):
    """Each of the routes `old` paired with one of `new` (the pairing that keeps most stops in common:
    linear_sum_assignment on the share of their stops in common, Jaccard). -> (the new routes in the order of the old
    routes they pair with, unpaired ones last, so a route keeps its number; how many old routes changed: 1 - that share
    each, an old route with no new one 1). A route that grows by one stop of 10 changed 0.09, one moved elsewhere 1."""
    if not old or not new:
        return list(new), float(len(old))
    size = 1 + max(s for r in [*old, *new] for s in r)
    A, B = np.zeros((len(old), size)), np.zeros((len(new), size))
    for M, rs in ((A, old), (B, new)):
        for i, r in enumerate(rs):
            M[i, list(r)] = 1
    both = A @ B.T
    J = both / (A.sum(1)[:, None] + B.sum(1)[None] - both)
    i, j = linear_sum_assignment(-J)  # i ascending: j in the old routes' order
    return [new[k] for k in j] + [r for k, r in enumerate(new) if k not in set(j)], float(len(old) - J[i, j].sum())


def explain(p, routes, m):
    """Why each route exists (brain v2 Phase 4), from the design's metrics m (evaluate(p, routes, detail=True), score v3):
    the riders boarding it, those it carries the whole way and their busiest key-stop pairs (m["pairs"]); who loses what
    without it: riders (the same design run without it, its buses shared out among the other routes: below 0 when they
    would carry more elsewhere), the people whose only served stop near home it has (the other routes stopping as they
    do), the key stops no other route serves, busiest first; and its role: trunk (a bus every TRUNK_MIN min or better),
    feeder (FEEDER_SHARE of its riders change to or from another bus) or coverage (the rest: it runs so that the people
    along it have a bus). One evaluation per route."""
    ends = p.od.sum(0) + p.od.sum(1)
    out = []
    for i, r in enumerate(routes):
        rest, ex = routes[:i] + routes[i + 1:], m["express"][:i] + m["express"][i + 1:]
        others, board = {s for x in rest for s in x}, m["route_boardings"][i]
        out.append({"role": "trunk" if m["headway"][i] <= TRUNK_MIN else
                    "feeder" if board and m["route_change"][i] >= FEEDER_SHARE * board else "coverage",
                    "boardings": round(board), "direct": round(m["route_direct"][i]), "pairs": m["pairs"][i],
                    "lost_riders": round(m["riders"] - evaluate(p, rest)["riders"]),
                    "lost_covered": round(m["covered"] - _near(p, rest, ex)),
                    "only": sorted((int(s) for s in r if s not in others), key=lambda s: -ends[s])[:3]})
    return out


def _stubs(p, routes, m):
    """Routes shorter one way than min_route_min, a U-turn's minutes left out: two of them made a 10-minute shuttle round
    AEON Mall and Terminal Bas a "20-minute" route in three designs (2026-12-19)."""
    return sum(t - _turns(p, r) < p.min_route_min for r, t in zip(routes, m["route_min"]))


def _forks(p, r):
    """Links of route r under FORK_KM that lead from one dead end straight into another (its own two ends are dead ends): the
    bus goes into one arm of a junction, back out and into the other, a T on the map. Found by the owner (2026-12-19) at AEON
    Mall and Kolej Poly-Tech MARA, 575 m apart by road: in 4 of 11 test designs, worth 1.5% of the riders in the one measured.
    A single side trip (a bus into a mall and out again) is none. ponytail: a through route with two short dips this near
    each other counts too (Padang Merdeka, then Wan City World); compare the metres driven twice if that ever costs riders."""
    if not p.dead or len(r) < 3:
        return 0
    dead = [True, *(t in p.dead for t in zip(r, r[1:], r[2:])), True]
    return sum(bool(x and y and p.km[a, b] < FORK_KM) for x, y, a, b in zip(dead, dead[1:], r, r[1:]))


def _remote(p):
    """Links no route could run within max_route_min: from the last place a route may end before the link to the first one
    after it is already longer (the road to Gua Musang: 120 min without a rest place). Once per problem."""
    if "_far" not in p.__dict__:
        D, E, far = quickest(p)[0], np.flatnonzero(p.rest_end), np.zeros(p.time.shape, bool)
        for a, b in zip(*np.nonzero(np.isfinite(p.time) & (p.time > 0))):
            to, on = D[E, a], D[b, E]  # only ends whose quickest way does not cross the link backwards
            to, on = to[to < D[E, b] + D[b, a] - 1e-6], on[on < D[b, a] + D[a, E] - 1e-6]
            far[a, b] = to.min(initial=np.inf) + p.time[a, b] + on.min(initial=np.inf) > p.max_route_min
        p._far = far
    return p._far


def _late(p, routes, m):
    """Minutes over max_route_min, both ways, all routes. Where towns must be joined, the minutes on links no route could
    run within the cap do not count (_remote), and a route that joins a town whose quickest legal route to another one is
    over the cap may take as long as that one (town_min): these towns would get no bus, or only one the wrong way."""
    cap = [p.max_route_min] * len(routes)
    if len(p.towns) > 1 and p.rest_end is not None:
        far = _remote(p)
        cap = [p.max_route_min + max(sum(p.time[a, b] for a, b in zip(x, x[1:]) if far[a, b]) for x in (r, r[::-1])) for r in routes]
        for i, r in enumerate(routes):
            own = max((t for g, t in zip(p.towns, p.town_min) if t and not set(g).isdisjoint(r)), default=0.0)
            if own > cap[i] and sum(not set(g).isdisjoint(r) for g in p.towns) > 1:
                cap[i] = own
    return sum(max(0.0, t - c) + max(0.0, b - c) for t, b, c in zip(m["route_min"], m["route_min_back"], cap))


def apart(p, routes):
    """Share of the pairs of main towns (p.towns: the key stops of each) that no trip with at most max_transfers changes
    joins. Owner, 2026-12-19: the network connects every jajahan, for the people and not for the riders it wins."""
    on = np.zeros((len(p.od), len(routes)), int)
    for i, r in enumerate(routes):
        on[r, i] = 1
    at = np.array([on[list(t)].any(0) for t in p.towns], int)  # town x route
    go, meet = at, on.T @ on
    for _ in range(len(routes) if p.max_transfers is None else p.max_transfers):
        go = (go @ meet > 0).astype(int)
    n = len(p.towns)
    return 1 - float(np.triu(go @ at.T > 0, 1).sum()) / (n * (n - 1) / 2)


def _shape(p, routes, m):
    """The score's multiplier for route km over budget, routes over the time cap, crooked minutes, route ends away from a
    rest place, routes shorter than min_route_min, people near a stop short of min_cover, towns left apart (m["apart"]: the
    share of pairs) and routes changed from the master network (p.keep: m["changed"] says how many). Each factor is kept in
    m["penalties"] (plan.md T-A4: which rule the score's spread comes from), multiplied in the order they appear."""
    x = {}
    if p.keep:
        m["changed"] = match(p.keep, routes)[1]
        x["keep"] = 1 + KEEP * m["changed"]
    if p.min_cover and "covered" in m:
        x["cover"] = 1 + COVER_SHORT * max(0.0, p.min_cover - m["covered"]) / p.min_cover
    if len(p.towns) > 1:
        m["apart"] = apart(p, routes)
        x["towns"] = 1 + COVER_SHORT * m["apart"]
    if p.min_route_min:
        x["short"] = 1 + SHORT * _stubs(p, routes, m)
    if p.rest_end is not None:
        x["ends"] = 1 + REST_END * sum((not p.rest_end[r[0]]) + (not p.rest_end[r[-1]]) for r in routes)
    if p.max_km and m["total_km"] > p.max_km:
        x["km"] = 1 + (m["total_km"] - p.max_km) / p.max_km
    if p.max_route_min:
        x["cap"] = 1 + _late(p, routes, m) / p.max_route_min
    if p.max_detour:  # crooked routes: every minute beyond max_detour x the quickest drive between the route's two ends
        if "_quick" not in p.__dict__:  # once per problem: its stop graph never changes
            p._quick = quickest(p)[0]
        over = sum(max(0.0, t - p.max_detour * p._quick[r[0], r[-1]]) + max(0.0, b - p.max_detour * p._quick[r[-1], r[0]])
                   for r, t, b in zip(routes, m["route_min"], m["route_min_back"]))
        x["detour"] = 1 + over / CROOKED_MIN  # per crooked minute, however many routes (2026-10-18; averaged over the routes before,
        # which made a crooked route nearly free in a 60-route network). The first rule (1/60 per minute, summed) outweighed
        # RM 50 per unserved trip, and the GA and RL dropped riders to avoid it (2026-10-10)
    m.setdefault("penalties", {}).update(x)  # after _v3's own: buses, vehicle-hours and bus-km over budget
    return math.prod(x.values())


def _violations(p, routes, m):
    """How far a design is from feasible (plan.md T-O1, section 16.2), each rule as a share of its own limit:
    m["violations"] and their sum m["violation"], 0 = feasible. Detours are a preference the exam reports, not a rule."""
    nr = max(len(routes), 1)
    v = {"fleet": m.get("over", 0) / p.budget if p.budget else 0.0,
         "cover": max(0.0, p.min_cover - m.get("covered", 0.0)) / p.min_cover if p.min_cover else 0.0,
         "vh": m.get("over_vh", 0.0) / p.budget_vh if p.budget_vh else 0.0,
         "km": m.get("over_km", 0.0) / p.budget_km if p.budget_km else 0.0,
         "towns": m.get("apart", 0.0),
         "short": _stubs(p, routes, m) / nr if p.min_route_min else 0.0,
         "forks": sum(_forks(p, r) for r in routes) / nr,
         "cap": _late(p, routes, m) / (p.max_route_min * nr) if p.max_route_min else 0.0,
         "ends": sum((not p.rest_end[r[0]]) + (not p.rest_end[r[-1]]) for r in routes) / (2 * nr)
         if p.rest_end is not None else 0.0,
         "full": m.get("full", 0.0) / nr}
    m["violations"], m["violation"] = v, float(sum(v.values()))


def key(m):
    """Which of two designs is better, from their metrics (plan.md T-O1): feasible beats infeasible, less violation beats
    more, then more riders (a minutes-score problem, Mandl: lower score). Search and imitation only ever ask which design
    is best, so the penalties' fixed exchange rates (section 6.2) leave them; `score` stays for the website and older
    runs. Smaller is better. In price mode (Problem.rider_value) net value a day ranks instead of riders."""
    return round(m["violation"], 6), -m["net_day"] if "net_day" in m else -m["riders"] if "riders" in m else m["score"]


def _choose(p, T, reach, wz):
    """The chance that a trip between key stops takes the bus, for people with a motorbike or car and for people without
    one: the logit (THETA) of its felt minutes (T, plus both walks x walk_weight, plus asc) against driving (p.drive),
    or against a lift (LIFT_MIN). -> (own, lift), each (n, n)"""
    gap = np.where(reach, T + p.walk_weight * (wz[:, None] + wz[None]) + p.asc - p.drive, np.inf)
    return tuple(1 / (1 + np.exp(np.minimum(THETA * g, 700))) for g in (gap, gap - LIFT_MIN))


def _share(budget, cycle, rate, floor, hours, km, vh_max=0.0, km_max=0.0, must_run=(), value=0.0):
    """Clock-face headways (CLOCK) per route and period of the day for a budget of buses. Each route starts at the
    longest one within its floor (floor (routes, periods): the longest headway allowed, the minimum service or less so
    that no bus is over-full); then the step to the next shorter headway that saves most waiting per extra bus goes first
    (rate (routes, periods): boardings an hour, x the minutes of half-headway saved: the square-root rule, Newell 1971,
    in whole buses and clock-face steps), while the period's buses fit the budget. One price of a bus all day: a period
    that never runs short of buses buys only the steps worth as much as the best one the budget refused in a period that
    did (until v4.6 the last one it allowed: with one more bus that price could rise, and the quiet hours lost more riders
    than the peak won), so quiet hours run fewer buses ("jimat", the planner, 2026-10-28). cycle (routes,): minutes a round trip takes.
    -> (headways (routes, periods), buses (routes, periods), buses the floors need beyond the budget). ponytail: with buses
    to spare all day every step that saves any waiting runs; a cost per bus-hour would keep the night lean then.

    Equal resources (plan.md T-A3): vh_max and km_max cap the day's vehicle-hours and bus-km (0 = none; hours (periods,)
    and km (routes,) one way price them), and must_run[k] False lets a route not run in period k (the night: planner,
    2026-11-14). When the floors alone break a budget, optional (route, period) cells stop, the fewest boardings per bus
    first, while that relieves a broken budget (a route keeps at least one period). With vh_max or km_max every step
    comes from one queue over all routes and periods, and a step runs only while its period's buses, the day's
    vehicle-hours and its bus-km all fit. -> also the vehicle-hours and the bus-km the floors need beyond vh_max, km_max.
    value (RM a day a rider is worth; 0 = fleet mode) is price mode (T-F1): the budget is then inf, and a step runs only
    while the riders its shorter wait wins are worth its bus-km."""
    nr, nk = rate.shape
    start = np.maximum(np.searchsorted(CLOCK, floor + 1e-9, side="right") - 1, 0)
    buses = [[max(1, math.ceil(c / h - 1e-9)) for h in CLOCK] for c in cycle]
    need = lambda r, i: buses[r][i]

    def worth(r, k, i):
        """What the step from CLOCK[i] to the next shorter headway saves, with the steps after it that need no more buses:
        counted alone it lost its bus to a step that saves less (one more bus then won fewer riders)."""
        j = i - 1
        while j and buses[r][j - 1] == buses[r][i - 1]:
            j -= 1
        return rate[r, k] * (CLOCK[i] - CLOCK[j]) / 2

    hours, km = np.asarray(hours, float), np.asarray(km, float)
    day_km = lambda r, k, i: 2 * km[r] * hours[k] * 60 / CLOCK[i]  # route r's bus-km in period k at headway CLOCK[i]
    on = np.ones((nr, nk), bool)
    nb = np.array([[need(r, start[r, k]) for k in range(nk)] for r in range(nr)], int).reshape(nr, nk)  # at the floors

    def floors():  # what the running cells need at their floors: (buses per period, vh beyond vh_max, km beyond km_max)
        return ((nb * on).sum(0), (nb * on * hours).sum() - vh_max if vh_max else 0.0,
                sum(day_km(r, k, start[r, k]) for r, k in zip(*np.nonzero(on))) - km_max if km_max else 0.0)

    optional = [k for k in range(nk) if k < len(must_run) and not must_run[k]]
    for _, r, k in sorted((rate[r, k] / nb[r, k], r, k) for r in range(nr) for k in optional):
        fleet, vh, kd = floors()
        if (fleet <= budget).all() and vh <= 0 and kd <= 0:
            break
        if (fleet[k] > budget or vh > 0 or kd > 0) and on[r].sum() > 1:
            on[r, k] = False  # the route does not run then

    def run(k, price):
        i, heap = start[:, k].copy(), []
        b = [need(r, i[r]) if on[r, k] else 0 for r in range(nr)]
        used, short = sum(b), 0.0

        def push(r):
            if i[r] > 0 and on[r, k]:
                db = need(r, i[r] - 1) - b[r]
                heapq.heappush(heap, (-worth(r, k, i[r]) / max(db, 1e-9), r, db))

        for r in range(nr):
            push(r)
        while heap:
            v, r, db = heapq.heappop(heap)
            if -v <= 0 or -v < price:
                break
            if used + db > budget:
                short = max(short, -v)  # this step does not fit: the route keeps its headway
                continue
            i[r], b[r], used = i[r] - 1, b[r] + db, used + db
            push(r)
        return i, b, used, short

    if vh_max or km_max or value:  # one queue: the day's vehicle-hours and bus-km are shared by every period
        i, b = start.copy(), np.where(on, nb, 0)
        fleet, vh = b.sum(0), float((b * hours).sum())
        kd, heap = sum(day_km(r, k, i[r, k]) for r, k in zip(*np.nonzero(on))), []

        def step(r, k):
            if i[r, k] > 0 and on[r, k]:
                db = need(r, i[r, k] - 1) - b[r, k]
                heapq.heappush(heap, (-worth(r, k, i[r, k]) / max(db, 1e-9), r, k, db))

        for r in range(nr):
            for k in range(nk):
                step(r, k)
        while heap:
            v, r, k, db = heapq.heappop(heap)
            if -v <= 0:
                break
            dk = day_km(r, k, i[r, k] - 1) - day_km(r, k, i[r, k])
            # ponytail: price mode's riders = boardings x THETA x felt minutes saved, the linear logit slope (ignores 1 - bus
            # share); boardings, not riders; C_BUS charged per period-step though the fleet is the busiest period's; depot empty km not priced
            if value and (value * rate[r, k] * hours[k] * THETA * WAIT_WEIGHT * (CLOCK[i[r, k]] - CLOCK[i[r, k] - 1]) / 2
                          < C_KM * dk + C_BUS * db):
                continue  # price mode: the riders the shorter wait wins are worth less than the step's bus-km
            if fleet[k] + db > budget or vh_max and vh + db * hours[k] > vh_max or km_max and kd + dk > km_max:
                continue  # does not fit, and never will: what is spent is never given back
            i[r, k], b[r, k], fleet[k], vh, kd = i[r, k] - 1, b[r, k] + db, fleet[k] + db, vh + db * hours[k], kd + dk
            step(r, k)
        heads = np.where(on, np.array(CLOCK, float)[i], np.inf)
    else:
        out = [run(k, 0.0) for k in range(nk)]
        price = max((x[3] for x in out), default=0.0)
        out = [x if x[3] == price else run(k, price) for k, x in enumerate(out)]
        heads = np.where(on, np.array([[CLOCK[j] for j in x[0]] for x in out], float).reshape(nk, nr).T, np.inf)
        b = np.array([x[1] for x in out], int).reshape(nk, nr).T
    fleet, vh, kd = floors()
    return (heads, b, max(0, int(fleet.max(initial=0)) - int(budget)) if math.isfinite(budget) else 0,
            max(0.0, float(vh)), max(0.0, float(kd)))


def _v3(p, routes, cats, floor_h, route_km, fixed=None, detail=False):
    """Score v3 (brain v2 Phase 2, 2026-10-29; by period of the day since Phase 3): riders choose, and the routes share a
    budget of buses. Every trip compares the bus (waits x WAIT_WEIGHT, walks x walk_weight, transfer_min per change, asc)
    with the motorbike or car, or a lift for people without one (_choose); a trip needing more than max_transfers changes
    takes no bus. Two rounds: every period's trips on the paths at the minimum service, which set the express links and
    each route's riders and loads per period; then each period at the clock-face headways the budget buys (_share), or at
    the fixed timetable. If the riders that wins do not fit in the busiest hour, the buses are shared again, up to
    FULL_TRIES times, and the day that breaks the rules least counts; what stays over-full breaks one (m["full"]). A change at a hub waits at most TIMED_MIN (a fixed timetable does not time them); a route end
    away from a rest place costs the empty run there and back (p.rest_min) every round trip. Score = SCORE_SCALE / (riders
    + cover_weight x people near a served stop), times the shape penalties (_shape) and the buses the floors need beyond
    the budget. ponytail: riders the second round's frequencies win change the shares only where a bus is over-full; the express pattern
    is decided in the first round; a hub times every change there, where a real timetable can time a route at about two."""
    n, nr = len(p.od), len(routes)
    hours = np.array(p.period_h or (p.service_hours,), float)
    od_k = p.od[None] if p.od_k is None else p.od_k
    cap_k = p.captive_k if p.captive_k is not None else None if p.od_captive is None else p.od_captive[None]
    route_min = np.array([sum(p.time[a, b] for a, b in zip(r, r[1:])) + _turns(p, r) for r in routes], float)
    route_back = np.array([sum(p.time[b, a] for a, b in zip(r, r[1:])) + _turns(p, r[::-1]) for r in routes], float)
    dead = np.array([0.0 if p.rest_min is None else p.rest_min[r[0]] + p.rest_min[r[-1]] for r in routes])
    meet = Counter(s for r in {min(tuple(r), tuple(r[::-1])) for r in routes} for s in set(r))  # different routes that stop there
    hubs = [] if fixed is not None else sorted(int(s) for s, c in meet.items()
                                               if c >= HUB_ROUTES or c >= 2 and p.hubs is not None and p.hubs[s])
    express = [[False] * (len(r) - 1) for r in routes]

    paths_at = {}  # headways -> quickest paths: round 2 often runs the minimum service of round 1

    def ride(heads, ks):
        """Periods ks at the same headways: (T, reach, walk per trip end, bus trips (len(ks), n, n), paths, trips that
        chose the bus before the limit on changes)."""
        if tuple(heads) not in paths_at:
            paths_at[tuple(heads)] = _assign(p, routes, heads, WAIT_WEIGHT, hubs, express)
        T, P = paths_at[tuple(heads)]
        wz = np.zeros(n) if p.walk is None else p.walk - (p.walk_save * _stopping(n, routes, express)).sum(1)  # minutes per trip end
        reach = np.isfinite(T)
        own, lift = _choose(p, T, reach, wz)
        cap = 0.0 if cap_k is None else cap_k[ks]
        R = (od_k[ks] - cap) * own + cap * lift
        chose = float(R.sum())
        paths = _transfers_and_loads(p, routes, P, reach, chose or 1.0, R)  # drops trips over max_transfers
        return T, reach, wz, np.where(reach, R, 0.0), paths, chose

    seats = np.array([CATEGORIES[c][2] for c in cats], float)[:, None] if cats else np.full((nr, 1), np.inf)
    if fixed is None:  # round 1: the minimum service
        _, _, _, R, paths, _ = ride([_clock(h) for h in floor_h], range(len(hours)))
        if p.mids is not None:
            express = _express(p, routes, cats, paths["riders"], R.sum((0, 1)) + R.sum((0, 2)))
            if p.min_cover and p.cover_pop is not None:
                express = _floor(p, routes, express, paths["riders"])
            skip = np.array([sum(DWELL_MIN * p.mids[a, b] for (a, b), x in zip(zip(r, r[1:]), e) if x)
                             for r, e in zip(routes, express)])
            route_min, route_back = route_min - skip, route_back - skip
            paths_at.clear()  # they stopped everywhere
    cycle = route_min + route_back + LAYOVER_MIN + dead  # minutes a round trip takes a bus
    if fixed is None:
        peak = np.array([x.max(0) for x in paths["loads"]]).reshape(nr, len(hours)) / hours * PEAK_HOUR  # busiest hour
        floor = np.minimum(np.array(floor_h, float)[:, None], 60 * seats / np.maximum(peak, 1e-9))
        rate = np.array(paths["boardings"]).reshape(nr, len(hours)) / hours
        share = lambda: _share(math.inf if p.rider_value else p.budget, cycle, rate, floor, hours, route_km, p.budget_vh, p.budget_km,
                               p.must_run, p.rider_value)
        plan = share()
    else:
        heads = np.broadcast_to(np.array(fixed, float).reshape(nr, -1), (nr, len(hours)))
        plan = (heads, np.where(np.isfinite(heads), np.maximum(1, np.ceil(cycle[:, None] / heads - 1e-9)), 0).astype(int),
                0, 0.0, 0.0)  # a real timetable: what it runs is what it costs (vh_day, bus_km_day)

    def day(heads):
        """Round 2: a day at these headways (routes, periods)."""
        groups = {}  # round 2: each period at its headways; periods with the same ones share their paths
        for k in range(len(hours)):
            groups.setdefault(tuple(heads[:, k]), []).append(k)
        board, loads = np.zeros((nr, len(hours))), [np.zeros((len(r) - 1, len(hours))) for r in routes]
        riders = chose = felt = walked = served = direct = change = 0.0
        by_changes = np.zeros(3)
        pairs = np.zeros((nr, n, n)) if detail else None  # trips each route carries direct, by key-stop pair
        for hk, ks in groups.items():
            T, reach, wz, R, paths, c = ride(list(hk), ks)
            riders, chose = riders + float(R.sum()), chose + c
            by_changes += c * np.array([paths["d0"], paths["d1"], paths["d2"]])
            direct, change = direct + paths["direct"], change + paths["change"]
            if detail:
                np.add.at(pairs, paths["direct_od"][:3], paths["direct_od"][3])
            board[:, ks] = np.array(paths["boardings"]).reshape(nr, len(ks))
            for x, y in zip(loads, paths["loads"]):
                x[:, ks] = y
            felt += float((R * np.where(reach, T + wz[:, None] + wz[None], 0.0)).sum())
            walked += float((R * (wz[:, None] + wz[None])).sum())
            served += float(sum(od_k[k][reach].sum() for k in ks))
        return riders, chose, felt, walked, served, direct, change, by_changes, pairs, board, loads

    tries = []  # the buses the budget bought won riders of their own: is there room for them in the busiest hour?
    while True:
        heads, _, over, over_vh, over_km = plan
        out = day(heads)
        peak = np.array([x.max(0) for x in out[-1]]).reshape(nr, len(hours)) / hours * PEAK_HOUR
        room = np.where(np.isfinite(heads), 60 * seats / heads, np.inf)
        full = float(np.maximum(peak / room - 1, 0).max(1, initial=0).sum())  # riders a bus has no room for, as a share of its seats
        broken = full / max(nr, 1) + sum(x / y for x, y in ((over, p.budget), (over_vh, p.budget_vh), (over_km, p.budget_km)) if y)
        tries.append((round(broken, 6), -out[0], len(tries), plan, out, full))
        more = (peak > room * (1 + 1e-9)) & (heads > CLOCK[0])
        if fixed is not None or len(tries) > FULL_TRIES or not more.any():
            break
        floor = np.where(more, np.minimum(floor, 60 * seats / np.maximum(peak, 1e-9)), floor)
        plan = share()
    *_, (heads, buses, over, over_vh, over_km), out, full = min(tries, key=lambda x: x[:3])
    riders, chose, felt, walked, served, direct, change, by_changes, pairs, board, loads = out
    covered = _near(p, routes, express)
    f = np.where(np.isfinite(heads), 60 / heads, 0.0)  # buses an hour each way
    most, fleet_k = buses.max(1, initial=0), buses.sum(0)
    m = {"riders": riders, "boardings": float(board.sum()), "covered": covered, "market": float(p.od.sum()),
         "unserved": float(1 - served / p.od.sum()) if p.od.sum() else 0.0,
         "route_min": route_min.tolist(), "route_min_back": route_back.tolist(), "route_km": route_km,
         "total_km": sum(route_km), "att": felt / riders if riders else 0.0, "walk": walked / riders if riders else 0.0,
         **{f"d{k}": float(by_changes[k] / chose) if chose else 0.0 for k in range(3)},
         "dun": float(1 - by_changes.sum() / chose) if chose else 0.0, "loads": [x.sum(1).round(1).tolist() for x in loads],
         "peak_hour_load": [round(float((x / hours).max() * PEAK_HOUR)) for x in loads],
         "category": [CATEGORIES[c][0] for c in cats], "express": express,
         "periods": [[round(float(h), 1) if np.isfinite(h) else None for h in row] for row in heads],  # per route, period
         "headway": [round(float(row[np.isfinite(row)].min()), 1) for row in heads],  # its busiest period's
         "buses": [int(x) for x in most], "fleet_k": [int(x) for x in fleet_k], "fleet": int(fleet_k.max(initial=0)),
         "budget": p.budget, "hubs": hubs, "bus_km_day": float((2 * np.array(route_km, float)[:, None] * hours * f).sum()),
         "vh_day": float((buses * hours).sum()),  # vehicle-hours a day: the buses on the road in each period x its hours
         "empty_km_day": 0.0 if p.depot_km is None else float(sum(b * min(p.depot_km[r[0]], p.depot_km[r[-1]])
                                                                  for r, b in zip(routes, most))),  # from depots and back
         "electric": [bool(electric(k, c, hours.sum())) for k, c in zip(route_km, cycle)],
         "route_boardings": board.sum(1).round(1).tolist(),  # per route, a day: riders boarding it,
         "route_direct": np.round(direct, 1).tolist() if nr else [],  # those riding it the whole way,
         "route_change": np.round(change, 1).tolist() if nr else []}  # those changing to or from another bus
    if detail:  # the 3 key-stop pairs each route carries most trips between direct, both ways together
        U = np.triu(pairs + pairs.transpose(0, 2, 1))
        m["pairs"] = [[[int(a), int(b), round(float(U[i, a, b]))] for a, b in zip(*np.unravel_index(
            np.argsort(U[i], None)[::-1][:3], (n, n))) if U[i, a, b] > 0] for i in range(nr)]
    m["cost_day"] = C_KM * (m["bus_km_day"] + m["empty_km_day"]) + C_BUS * m["fleet"]  # RM a day; not in the score; in key() in price mode
    if p.rider_value:
        m["net_day"] = riders * p.rider_value - m["cost_day"]  # RM a day (T-F1 price mode)
    m["full"] = full
    m["over"] = int(over)  # buses the minimum services need beyond the budget
    m["over_vh"], m["over_km"] = over_vh, over_km  # vehicle-hours and bus-km a day they need beyond budget_vh, budget_km
    pen = m["penalties"] = {"fleet": 1 + OVER_BUDGET * over / p.budget} if over else {}
    if over_vh:  # equal resources (plan.md T-A3): each share of the day's budget the minimum services overrun costs as much
        pen["vh"] = 1 + over_vh / p.budget_vh
    if m["full"] > 0:
        pen["full"] = 1 + m["full"] / nr
    if over_km:
        pen["bus_km"] = 1 + over_km / p.budget_km
    s = SCORE_SCALE / max(riders + p.cover_weight * covered, 1e-9)
    for x in pen.values():
        s *= x
    m["score"] = s * _shape(p, routes, m)
    _violations(p, routes, m)
    return m


def _stopping(n, routes, express):
    """(n, n) bool: links where a bus stops at the stops between the key stops (express: per route, per link, skips them)."""
    s = np.zeros((n, n), bool)
    for r, e in zip(routes, express):
        for (a, b), x in zip(zip(r, r[1:]), e):
            if not x:
                s[a, b] = s[b, a] = True
    return s


def _near(p, routes, express):
    """People with a stop a bus serves near home (p.cover_cells): a key stop of a route, or a stop along a link where a
    bus stops (express: per route, per link, skips them)."""
    if p.cover_pop is None:
        return 0.0
    n = len(p.od)
    on, stopping = np.zeros(n, bool), _stopping(n, routes, express)
    on[[s for r in routes for s in r]] = True
    return float(p.cover_pop @ (p.cover_cells @ np.r_[on, stopping[p.cover_links[:, 0], p.cover_links[:, 1]]] > 0))


def _express(p, routes, cats, riders, ends):
    """Per inter-town route and link: run express (key stops only) when another bus still stops at the stops between,
    or when the minutes its riders save there beat the extra minutes the people near those stops then walk. Greedy, in
    route order. ponytail: decided after the assignment, so riders who would switch to the faster bus are not counted."""
    stopping = Counter(frozenset(x) for r in routes for x in zip(r, r[1:]))
    out = []
    for r, c, q in zip(routes, cats, riders):
        row = []
        for (a, b), ride in zip(zip(r, r[1:]), q):
            dwell = DWELL_MIN * p.mids[a, b]
            lost = 0.0 if p.walk_save is None else (ends[a] * p.walk_save[a, b] + ends[b] * p.walk_save[b, a]) * p.walk_weight
            x = bool(c == 2 and dwell > 0 and (stopping[frozenset((a, b))] > 1 or ride * dwell > lost))
            stopping[frozenset((a, b))] -= x
            row.append(x)
        out.append(row)
    return out


def _floor(p, routes, express, riders):
    """Express links stop again until the people near a served stop reach p.min_cover (plan.md T-B5): the link that
    brings back the most people per minute its riders then lose (riders x the dwell it skipped) first, greedily, each
    time on what is still uncovered. The express rule knew nothing of the floor: it cost the Phase 5 design 3.3 points of
    coverage and BAS.MY's routes 8.1, and 99% of the policy's designs missed the floor (2026-11-10). If even every link
    stopping misses it, every link stops and the score pays the shortfall as before. -> express (per route, per link)"""
    n = len(p.od)
    if "_cover_col" not in p.__dict__:  # once per problem: coverage cells by stop or link (CSC), and each link's column
        p._cover_col = p.cover_cells.tocsc()
        p._link_ix = {(int(a), int(b)): n + i for i, (a, b) in enumerate(p.cover_links)}
    C, pop = p._cover_col, p.cover_pop
    x = np.zeros(C.shape[1])  # stops a bus serves and links where one stops
    x[[s for r in routes for s in r]] = 1
    todo = []
    for i, (r, e) in enumerate(zip(routes, express)):
        for k, ((a, b), fast) in enumerate(zip(zip(r, r[1:]), e)):
            col = p._link_ix.get((min(a, b), max(a, b)))
            if col is not None:
                x[col] = x[col] or not fast
                if fast:
                    todo.append((i, k, col, riders[i][k] * DWELL_MIN * p.mids[a, b]))
    hits = C @ x  # served stops near each cell
    covered = float(pop @ (hits > 0))
    express = [list(e) for e in express]
    while covered < p.min_cover and todo:
        gain = [0.0 if x[col] else float(pop[C.indices[C.indptr[col]:C.indptr[col + 1]]] @
                                         (hits[C.indices[C.indptr[col]:C.indptr[col + 1]]] == 0)) for _, _, col, _ in todo]
        j = max(range(len(todo)), key=lambda t: gain[t] / max(todo[t][3], 1e-9))
        if gain[j] <= 0:
            break  # nothing left to bring back
        i, k, col, _ = todo.pop(j)
        express[i][k], x[col] = False, 1
        rows = C.indices[C.indptr[col]:C.indptr[col + 1]]
        hits[rows] += C.data[C.indptr[col]:C.indptr[col + 1]]
        covered += gain[j]
    return express


def _turns(p, r):
    """Minutes route r loses turning back at its stops, driven this way round (the way back differs: r[::-1])."""
    return sum(p.uturn.get(t, 0) for t in zip(r, r[1:], r[2:]))


def _walk(P, o, d, n, m):
    """Walk the quickest paths o -> d back at once. -> (each path's boardings, and for the route edges v->v+1 (fwd) and
    v+1->v (bwd), stored at v, and the route nodes boarded at (on): (nodes, paths) of every use). Route nodes are
    n .. n + m - 1 (_assign): below them the stops, above them the hubs' change nodes."""
    cur, boards = d.copy(), np.zeros(len(d), int)
    ev = [([np.zeros(0, int)], [np.zeros(0, int)]) for _ in range(3)]  # (nodes, paths) of fwd, bwd, on
    live = cur != o
    while live.any():
        i = np.flatnonzero(live)
        prv, c = P[o[i], cur[i]], cur[i]
        rp, rc = (prv >= n) & (prv < n + m), (c >= n) & (c < n + m)
        up, down, b = rp & rc & (c == prv + 1), rp & rc & (c == prv - 1), rc & ~rp  # b: onto a bus from a stop / change node
        boards[i] += b
        for (at, of), x, v in zip(ev, (up, down, b), (prv, c, c)):
            at.append(v[x])
            of.append(i[x])
        cur[i] = prv
        live[i] = prv != o[i]
    return boards, *((np.concatenate(at), np.concatenate(of)) for at, of in ev)


def _put(use, flow, size):
    """The flow ((paths,) or (paths, periods)) of the paths onto the nodes they use (_walk): (size,) or (size, periods)."""
    at, of = use
    return (np.bincount(at, flow[of], minlength=size) if flow.ndim == 1 else
            np.stack([np.bincount(at, flow[of, k], minlength=size) for k in range(flow.shape[1])], 1))


def _transfers_and_loads(p, routes, P, reach, total, trips=None):
    """Walk every used shortest path back (vectorised over all OD pairs): count boardings, add up segment loads of
    `trips` (default p.od; (periods, n, n): loads and boardings per period, all on the same paths). Trips needing more
    than p.max_transfers transfers are taken off `reach` (in place): riders would not make them. Per route also the
    trips it carries direct and the boardings of riders changing to or from another bus (a day); "direct_od": (route,
    origin, destination, trips) of every direct path."""
    n, m, trips = len(p.od), sum(len(r) for r in routes), p.od if trips is None else trips
    o, d = np.nonzero((trips > 0).reshape(-1, n, n).any(0) & reach)
    flow = trips[..., o, d].T  # (pairs,) or (pairs, periods)
    boards, fwd, bwd, on = _walk(P, o, d, n, m)
    if p.max_transfers is not None and (far := boards > p.max_transfers + 1).any():
        reach[o[far], d[far]] = False
        flow = flow * ~far.reshape((-1,) + (1,) * (flow.ndim - 1))  # nobody rides them
    day = flow.sum(1) if flow.ndim == 2 else flow
    at, of = on
    route = np.searchsorted(n + np.cumsum([len(r) for r in routes]), at, side="right")  # the route of each boarding
    one = boards[of] == 1
    direct, change = (np.bincount(route[x], day[of[x]], minlength=len(routes)) for x in (one, ~one))
    direct_od = (route[one], o[of[one]], d[of[one]], day[of[one]])
    fwd, bwd, on = (_put(x, flow, P.shape[1]) for x in (fwd, bwd, on))
    shares = [float(flow[boards == k + 1].sum() / total) if total else 0.0 for k in range(3)]
    loads, riders, boarding, base = [], [], [], n
    for r in routes:
        seg = slice(base, base + len(r) - 1)
        ld = np.maximum(fwd[seg], bwd[seg])
        loads.append(ld.round(1).tolist() if ld.ndim == 1 else ld)
        riders.append((fwd[seg] + bwd[seg]).reshape(len(r) - 1, -1).sum(1))  # both directions, per day
        boarding.append(float(on[base: base + len(r)].sum()) if on.ndim == 1 else on[base: base + len(r)].sum(0))  # a day
        base += len(r)
    return {"d0": shares[0], "d1": shares[1], "d2": shares[2], "dun": 1 - sum(shares), "loads": loads, "riders": riders,
            "boardings": boarding, "direct": direct, "change": change, "direct_od": direct_od}


if __name__ == "__main__":
    inf = np.inf
    line = np.full((4, 4), inf)
    for a in range(3):
        line[a, a + 1] = line[a + 1, a] = 2.0
    od = np.ones((4, 4)) - np.eye(4)
    p = Problem(time=line, od=od, xy=np.zeros((4, 2)))

    m = evaluate(p, [[0, 1, 2, 3]], detail=True)
    assert abs(m["att"] - 2 * (3 * 1 + 2 * 2 + 1 * 3) * 2 / 12) < 1e-6, m["att"]  # mean |i-j| * 2 min
    assert m["d0"] == 1 and m["unserved"] == 0 and m["route_min"] == [6.0]
    assert m["loads"] == [[3.0, 4.0, 3.0]], m["loads"]  # middle segment carries 4 trips each way

    m = evaluate(p, [[0, 1], [1, 2, 3]], detail=True)
    assert abs(m["d1"] - 4 / 12) < 1e-9, m["d1"]  # 0<->2 and 0<->3 change at stop 1
    assert abs(m["att"] - (2 * (2 + 2 + 4 + 2) + 2 * (4 + 5) + 2 * (6 + 5)) / 12) < 1e-6, m["att"]

    m = evaluate(p, [[0, 1, 2]])
    assert abs(m["unserved"] - 6 / 12) < 1e-9 and m["score"] > evaluate(p, [[0, 1, 2, 3]])["score"]
    assert evaluate(p, [])["unserved"] == 1

    capped = Problem(time=line, od=od, xy=p.xy, max_route_min=4)
    assert evaluate(capped, [[0, 1, 2]])["score"] == evaluate(p, [[0, 1, 2]])["score"]  # 4 min: within the cap
    assert evaluate(capped, [[0, 1, 2, 3]])["score"] == 2 * evaluate(p, [[0, 1, 2, 3]])["score"]  # 2 min over, both ways

    ring = np.full((4, 4), inf)
    for a in range(4):
        ring[a, (a + 1) % 4] = ring[(a + 1) % 4, a] = 2.0
    plain, bent = Problem(time=ring, od=od, xy=p.xy), Problem(time=ring, od=od, xy=p.xy, max_detour=1.5)
    assert evaluate(bent, [[0, 1, 2]])["score"] == evaluate(plain, [[0, 1, 2]])["score"]  # 4 min: as quick as it gets
    assert abs(evaluate(bent, [[0, 1, 2, 3]])["score"] - 1.01 * evaluate(plain, [[0, 1, 2, 3]])["score"]) < 1e-9  # 6 min
    # the long way round where 0-3 is 2 min: 3 min over the 1.5x allowance, both ways; a straight route next to it changes
    # nothing (it did while the penalty was averaged over the routes)
    two = [[0, 1, 2, 3], [0, 1]]
    assert abs(evaluate(bent, two)["score"] - 1.01 * evaluate(plain, two)["score"]) < 1e-9

    hops = [[0, 1], [1, 2], [2, 3]]  # 0 <-> 3 needs two transfers
    assert evaluate(p, hops)["unserved"] == 0 and evaluate(Problem(time=line, od=od, xy=p.xy, max_transfers=2), hops)["unserved"] == 0
    m = evaluate(Problem(time=line, od=od, xy=p.xy, max_transfers=1), hops, detail=True)
    assert abs(m["unserved"] - 2 / 12) < 1e-9 and m["loads"][1] == [3.0], m  # 0 <-> 3 off the middle bus too

    turned = Problem(time=line, od=od, xy=p.xy, uturn={(0, 1, 2): UTURN_MIN})
    assert evaluate(turned, [[0, 1, 2, 3]])["route_min"] == [6.0 + UTURN_MIN]
    assert evaluate(turned, [[0, 1, 2, 3]])["att"] > evaluate(p, [[0, 1, 2, 3]])["att"]
    stub = [evaluate(replace(turned, min_route_min=t), [[0, 1, 2, 3]])["violations"]["short"] for t in (6.0, 7.0)]
    assert stub == [0, 1], stub  # 6 min of driving stays 6 min: the U-turn's 10 do not make it a 7-min route
    km = np.array([[0, .5, .9, 9], [.5, 0, 2, 9], [.9, 2, 0, .5], [9, 9, .5, 0]])
    tee = replace(p, km=km, dead=frozenset({(0, 1, 2), (2, 1, 0), (1, 2, 3), (3, 2, 1)}))
    # from the end at 0 into 1 and back out: a fork; in and out of 1 on a long way through, or an end next to a through stop: none
    assert [_forks(tee, r) for r in ([0, 1, 2], [2, 1, 0], [0, 1, 2, 3], [0, 1], [1, 2, 0], [0, 2, 1])] == [1, 1, 2, 0, 0, 0]
    assert evaluate(tee, [[0, 1, 2]])["violations"]["forks"] == 1 and evaluate(p, [[0, 1, 2]])["violations"]["forks"] == 0

    # every pair of towns joined with at most max_transfers changes: one route of three pairs, a change at 1, one change too many
    town = Problem(time=line, od=od, xy=p.xy, max_transfers=1, towns=((0,), (1,), (3,)))
    left = [round(evaluate(town, rs)["violations"]["towns"] * 3) for rs in ([[0, 1]], [[0, 1], [1, 2, 3]], hops)]
    assert left == [2, 0, 1] and evaluate(town, [])["violations"]["towns"] == 1, left
    far = np.full((5, 5), inf)  # ends at 0, 3 and 4; 90 min from 0 to 3 without one: no route within 50 min could run it
    for i, t in enumerate((30, 30, 30, 20)):
        far[i, i + 1] = far[i + 1, i] = t
    lone = Problem(time=far, od=np.ones((5, 5)) - np.eye(5), xy=np.zeros((5, 2)), max_route_min=50, towns=((0,), (4,)),
                   rest_end=np.isin(np.arange(5), [0, 3, 4]))
    assert _remote(lone).sum() == 6 and evaluate(lone, [[0, 1, 2, 3, 4]])["violation"] == 0  # 110 min, 20 of them counted
    assert evaluate(replace(lone, towns=()), [[0, 1, 2, 3, 4]])["violations"]["cap"] == 120 / 50  # nothing to join: the cap is the cap
    slow = replace(lone, rest_end=np.ones(5, bool), towns=((0,), (3,), (4,)), town_min=(90, 0, 0))  # no link is too long, the way
    # from town 0 to the next is: it may take its 90 min; a longer one, one that joins nothing and other towns' routes may not
    over = [evaluate(slow, [r])["violations"]["cap"] * 50 for r in ([0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2], [1, 2, 3, 4])]
    assert np.allclose(over, [0, 40, 20, 60]), over
    each = [evaluate(replace(x, headways=HEADWAYS), [[0, 1, 2, 3, 4], [3, 4]])["headway"] for x in (lone, replace(lone, towns=()))]
    assert each == [[FAR_HEADWAY, 30], [60, 30]], each  # the far town's bus may run every two hours, no other one

    km8 = np.where(np.isfinite(line), 8.0, inf)  # 8 km links
    cat = Problem(time=line, od=od, xy=p.xy, km=km8, headways=HEADWAYS)
    assert evaluate(cat, [[0, 1, 2]])["category"] == ["shuttle"]  # 16 km, 3 stops
    assert evaluate(cat, [[0, 1, 2, 3]])["category"] == ["local"]  # 24 km
    cat.mids = np.full((4, 4), 30)  # 30 stops between key stops
    assert evaluate(cat, [[0, 1, 2]])["category"] == ["local"]  # 16 km but 63 stops
    assert evaluate(cat, [[0, 1, 2, 3]])["category"] == ["intertown"]  # 94 stops
    busy = Problem(time=line, od=od * 3000, xy=p.xy, km=km8, headways=HEADWAYS, vot=0.01)
    m = evaluate(busy, [[0, 1, 2]])  # 6000 trips/day on each segment: 600 in the peak hour, 20 minibuses an hour
    assert m["headway"] == [3.0] and m["buses"] == [math.ceil((4 + 4 + LAYOVER_MIN) * 20 / 60)], m
    busy.vot = 1.0  # waiting 18,000 boardings a day worth RM 1 a minute: the square-root rule runs more buses still
    f = math.sqrt(30 * 18000 * 1.0 / (2 * 16 * 16 * 2.5))
    assert evaluate(busy, [[0, 1, 2]])["headway"] == [round(60 / f, 1)] and f > 20
    busy.vot = 0.01
    busy.max_buses = 3  # 6 buses needed: twice the budget doubles the score
    assert abs(evaluate(busy, [[0, 1, 2]])["score"] - 2 * m["score"]) < 1e-9

    dwelt = np.where(np.isfinite(line), 2 + DWELL_MIN * 30, inf)  # as in Kelantan: link time includes the 30 stops' dwell
    walk = np.where(np.isfinite(line), 50.0, 0)  # a resident walks 120 min to the key stop, 50 less per stopping link
    exp = Problem(time=dwelt, od=od, xy=p.xy, km=km8, headways=HEADWAYS, mids=np.full((4, 4), 30),
                  walk=np.full(4, 120.0), walk_save=walk)
    m = evaluate(exp, [[0, 1, 2, 3]])  # inter-town (94 stops): few riders, many walkers -> stops everywhere
    assert m["category"] == ["intertown"] and m["express"] == [[False, False, False]], m
    assert m["walk"] == 6 * (70 + 20 + 20 + 70) / 12  # trip ends per stop x minutes walked there, per trip
    exp.walk_weight = 2.0  # the same minutes reported, but each walking minute now costs two riding minutes
    m2 = evaluate(exp, [[0, 1, 2, 3]])
    assert m2["att"] == m["att"] and abs(m2["score"] - m["score"] - m["walk"]) < 1e-9, (m2["score"], m["score"])
    exp.walk_weight = 1.0
    exp.od = od.copy()
    exp.od[0, 3] = exp.od[3, 0] = 101
    assert evaluate(exp, [[0, 1, 2, 3]])["express"] == [[False, True, False]]  # 200 riders 0<->3 beat the walkers at 1, 2
    exp.od = od
    m = evaluate(exp, [[0, 1, 2, 3], [1, 2]])  # a local bus (32 stops) on the middle link still stops there
    assert m["category"] == ["intertown", "local"] and m["express"] == [[False, True, False], [False]], m
    assert m["route_min"][0] == 3 * (2 + DWELL_MIN * 30) - DWELL_MIN * 30  # skips the dwell on the middle link only
    # score v3: riders choose the bus over a 10-min drive; more buses, more riders; covered people count
    cells = csr_matrix(np.array([[1, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]))  # homes near stop 0 / 3 / link 1-2
    v3 = Problem(time=line, od=od * 100, xy=p.xy, km=km8, headways=HEADWAYS, drive=np.full((4, 4), 10.0), budget=4,
                 cover_cells=cells, cover_pop=np.array([100.0, 100, 50]), cover_links=np.array([[1, 2]]), cover_weight=0.1)
    a = evaluate(v3, [[0, 1, 2, 3]])
    v3.budget = 40
    b = evaluate(v3, [[0, 1, 2, 3]])
    assert b["riders"] > a["riders"] > 0 and b["score"] < a["score"] and b["headway"][0] < a["headway"][0], (a, b)
    assert a["covered"] == 250 and evaluate(v3, [[1, 2]])["covered"] == 50, a["covered"]
    assert abs(a["score"] - SCORE_SCALE / (a["riders"] + 0.1 * 250)) < 1e-9
    v3.min_cover = 500.0  # 250 people near its stops: half the floor missing
    assert abs(evaluate(v3, [[0, 1, 2, 3]])["score"] - (1 + COVER_SHORT / 2) * b["score"]) < 1e-9
    v3.min_cover = 250.0  # met: no cost
    assert evaluate(v3, [[0, 1, 2, 3]])["score"] == b["score"]
    v3.min_cover = 0.0
    v3.od_captive = v3.od / 2  # half the trips by people without a vehicle: the bus wins more of them
    assert evaluate(v3, [[0, 1, 2, 3]])["riders"] > b["riders"]
    assert evaluate(v3, [[0, 1, 2, 3]], fixed=[60])["headway"] == [60]  # a real timetable keeps its headway
    # Phase 3. Clock-face: a 22-min round trip runs every 10 min on 3 buses; a 4th bus would not shorten it, a 5th would
    assert (a["fleet"], a["headway"], b["headway"]) == (3, [10], [5]), (a["fleet"], a["headway"], b["headway"])
    T, _ = _assign(p, [[0, 1], [1, 2]], [60, 60])
    Th, _ = _assign(p, [[0, 1], [1, 2]], [60, 60], hubs=[1])  # a timed change at stop 1 waits TIMED_MIN, not 30 min
    assert abs(T[0, 2] - (30 + 2 + 5 + 30 + 2)) < 1e-6 and abs(Th[0, 2] - (30 + 2 + 5 + TIMED_MIN + 2)) < 1e-6, Th[0, 2]
    assert abs(Th[0, 1] - 32) < 1e-6 and abs(Th[1, 2] - 32) < 1e-6  # ending or starting at the hub: no change, no timing
    day = Problem(time=line, od=od * 100, xy=p.xy, km=km8, headways=HEADWAYS, drive=np.full((4, 4), 10.0), budget=4,
                  period_h=(3, 15), od_k=np.stack([od * 90, od * 10]))  # 90% of the trips in a 3-hour peak
    m = evaluate(day, [[0, 1, 2, 3]])  # the peak runs out of buses; the quiet hours buy none worth as much ("jimat")
    assert m["periods"] == [[10, 30]] and m["fleet_k"] == [3, 1] and m["fleet"] == 3, m["periods"]
    assert m["bus_km_day"] == 2 * 24 * (3 * 6 + 15 * 2) and m["electric"] == [False]  # 2,304 bus-km on 3 buses
    day.rest_min = np.array([0, 0, 0, 20.0])  # stop 3 is 10 min from a place to wait: 20 min more per round trip
    assert evaluate(day, [[0, 1, 2, 3]])["periods"] == [[15, 30]]
    day.rest_min, day.hubs = None, np.array([False, True, False, False])  # a bus station at stop 1
    two = evaluate(day, [[0, 1], [1, 2, 3]])
    same = [[h or np.inf for h in row] for row in two["periods"]]  # the same headways, changes not timed
    assert two["hubs"] == [1] and two["riders"] > evaluate(day, [[0, 1], [1, 2, 3]], fixed=same)["riders"]
    m = evaluate(day, [[0, 1, 2, 3]], fixed=[[60, np.inf]])  # a timetable with no bus after the peak
    assert m["periods"] == [[60, None]] and m["fleet_k"] == [1, 0] and m["hubs"] == []
    assert m["riders"] < evaluate(day, [[0, 1, 2, 3]], fixed=[[60, 60]])["riders"]
    assert electric(20, 100, 18) and not electric(60, 180, 18)
    one = evaluate(day, [[0, 1]])["score"]
    day.rest_end = np.array([True, False, True, True])  # no place to wait at stop 1: a route ending there costs 10%
    assert abs(evaluate(day, [[0, 1]])["score"] - (1 + REST_END) * one) < 1e-9
    # Phase 4: each route explains itself; a master network keeps its routes unless a change gains enough
    day.rest_end, day.hubs = None, None
    m = evaluate(day, [[0, 1, 2, 3]], detail=True)
    why = explain(day, [[0, 1, 2, 3]], m)[0]  # one route every 10 min at the peak, nobody changes: a trunk
    assert why["role"] == "trunk" and why["boardings"] == why["direct"] == round(m["riders"]) > 0, why
    assert why["lost_riders"] == round(m["riders"]) and why["only"] == [0, 1, 2], why  # equally busy stops: in route order
    assert why["pairs"][0][2] == max(x[2] for x in why["pairs"]) and len(why["pairs"]) == 3, why["pairs"]
    two = [[0, 1], [1, 2, 3]]
    m = evaluate(day, two, detail=True, fixed=[30, 30])  # 0 <-> 2, 0 <-> 3 change at stop 1: most of route 0's riders
    whys = explain(day, two, m)
    assert whys[0]["role"] == "feeder" and whys[0]["direct"] < whys[0]["boardings"] and whys[0]["only"] == [0], whys
    assert whys[1]["only"] == [2, 3] and whys[1]["pairs"][0][:2] in ([1, 2], [2, 3], [1, 3]), whys
    assert abs(sum(m["route_direct"]) + sum(m["route_change"]) - m["boardings"]) < 1, m
    assert match([[0, 1, 2]], [[2, 1, 0]])[1] == 0 and match([[0, 1, 2, 3]], [[0, 1, 2]])[1] == 0.25
    assert match([[0, 1], [2, 3]], [[2, 3]]) == ([[2, 3]], 1) and match([[0, 1], [2, 3]], [[2, 3], [0, 1]])[1] == 0
    assert match([[0, 1, 2], [2, 3]], [[3, 2], [0, 1, 2, 3], [1, 2]]) == ([[0, 1, 2, 3], [3, 2], [1, 2]], 0.25)
    base = evaluate(day, [[0, 1, 2]])["score"]
    day.keep = ([0, 1, 2, 3],)  # training the network [0, 1, 2, 3]: a route a quarter changed costs a quarter of KEEP
    kept = evaluate(day, [[0, 1, 2]])
    assert abs(kept["score"] - (1 + KEEP * 0.25) * base) < 1e-12 and kept["changed"] == 0.25, kept["score"]
    day.keep = ()
    # Golden test (plan.md T-A6): one toy every rule of the score touches: periods, riders with and without a vehicle,
    # express links and the walks they cost, the coverage floor, buses over budget, short routes, ends away from a rest
    # place, the time cap, a hub, towns to join. Any change to how evaluate() scores moves this number: bump SCORE_VERSION, set GOLDEN.
    t6, n6 = np.full((6, 6), inf), round(10 / DWELL_MIN)  # stops between key stops: 10 min of dwell whatever DWELL_MIN is
    for i6 in range(5):
        t6[i6, i6 + 1] = t6[i6 + 1, i6] = 8 + DWELL_MIN * n6  # 9 km links, n6 stops between the key stops (20 at 30 s)
    od6 = (np.ones((6, 6)) - np.eye(6)) * 40
    od6[0, 5] = od6[5, 0] = 600  # the line's two ends: an inter-town trip worth running express
    gold = Problem(time=t6, od=od6, xy=np.zeros((6, 2)), km=np.where(np.isfinite(t6), 9.0, inf), max_len=15,
                   headways=HEADWAYS, mids=np.where(np.isfinite(t6), n6, 0), walk=np.full(6, 10.0),
                   walk_save=np.where(np.isfinite(t6), 6.0, 0), walk_weight=2.0, transfer_min=10, max_transfers=2,
                   drive=0.8 * quickest(Problem(time=t6, od=od6, xy=np.zeros((6, 2))))[0] + 4, od_captive=od6 * 0.2,
                   asc=20.0, budget=3, period_h=(4, 14), od_k=np.stack([od6 * 0.6, od6 * 0.4]),
                   captive_k=np.stack([od6 * 0.12, od6 * 0.08]), cover_cells=csr_matrix(np.eye(11)),
                   cover_pop=np.r_[np.full(6, 100.0), np.full(5, 400.0)], cover_links=np.array([[i6, i6 + 1] for i6 in range(5)]),
                   min_cover=2200.0, hubs=np.isin(np.arange(6), [2]), rest_min=np.array([0, 10, 0, 0, 0, 0.0]),
                   rest_end=~np.isin(np.arange(6), [1]), max_route_min=50, min_route_min=20, max_detour=1.5,
                   towns=((0,), (3,), (5,)))
    long, few = [[0, 1, 2, 3, 4, 5], [1, 2]], [[0, 1, 2], [2, 3]]
    gm, gf = evaluate(gold, long), evaluate(gold, few)  # express down to the floor; far under it
    budgeted = replace(gold, must_run=(True, False), budget_vh=60.0, budget_km=2000.0)  # equal resources, night optional
    gb = evaluate(budgeted, long)
    assert any(gm["express"][0]) and gm["covered"] >= gold.min_cover > gf["covered"] and gf["penalties"]["cover"] > 1, gm
    assert gm["over"] and all(gm["penalties"][k] > 1 for k in ("fleet", "short", "ends", "cap")), gm["penalties"]
    assert gm["penalties"]["towns"] == 1 < gf["penalties"]["towns"], gf["penalties"]  # no route of `few` reaches stop 5
    assert None in sum(gb["periods"], []) and (gb["over_vh"] or gb["vh_day"] <= 60) and gb["violations"]["fleet"], gb
    golden = gm["score"] + gf["score"] + gb["score"]
    assert GOLDEN is not None and abs(golden / GOLDEN - 1) < 1e-9, \
        f"the score changed: bump SCORE_VERSION (now {SCORE_VERSION}) and set GOLDEN = {golden!r}"
    # Plan.md T-B5: express links stop again, the cheapest per person first, until the coverage floor is met
    assert gm["express"][0].count(True) == 2 and evaluate(replace(gold, min_cover=0.0), long)["express"][0].count(True) == 3
    # Plan.md T-A3: a vehicle-hour budget stops the quiet period where it may stop (18 vehicle-hours at the floors, 10
    # allowed): the peak then buys buses while they fit; a km budget stops a step; floors beyond it cost as a share of it
    mb = evaluate(replace(day, must_run=(True, False), budget_vh=10.0), [[0, 1, 2, 3]])
    assert mb["periods"] == [[10, None]] and mb["vh_day"] == 9 and mb["over_vh"] == 0 and mb["fleet_k"] == [3, 0], mb["periods"]
    free = evaluate(day, [[0, 1, 2, 3]])
    assert free["periods"] == [[10, 30]] and free["vh_day"] == 3 * 3 + 15 and free["bus_km_day"] == 2304
    mb = evaluate(replace(day, budget_km=1800.0), [[0, 1, 2, 3]])  # the floors run 1,728 km; any step would overrun
    assert mb["periods"] == [[30, 30]] and mb["bus_km_day"] == 1728 and mb["over_km"] == 0, mb["periods"]
    mb = evaluate(replace(day, budget_km=1000.0), [[0, 1, 2, 3]])
    base = evaluate(day, [[0, 1, 2, 3]], fixed=[[30, 30]])["score"]
    assert mb["over_km"] == 728 and abs(mb["score"] / base - 1.728) < 1e-9 and mb["violation"] == 0.728, mb["violations"]
    # Plan.md T-O1: feasible beats infeasible however many riders; between feasible ones more riders win
    assert key(free) < key(mb) and key(free) < key(evaluate(day, [[0, 1, 2]])) and key(free)[0] == 0
    assert key(evaluate(replace(day, budget=40), [[0, 1, 2, 3]])) < key(free)  # more buses, more riders
    # T-F1 step 3, price mode (Problem.rider_value): no fleet cap; each bus-km costs C_KM, each rider is worth rider_value a day,
    # and the step queue buys a shorter headway only while the riders it wins are worth its bus-km. The values show that on the
    # day toy: RM 1 buys no step (one bus, the minimum service), RM 25 the peak's first steps (two buses), RM 1,000 the peak
    # down to every 5 min (five buses). 0 is fleet mode, unchanged.
    pm = {v: evaluate(replace(day, rider_value=v), [[0, 1, 2, 3]]) for v in (1.0, 25.0, 1000.0)}
    assert evaluate(replace(day, rider_value=0.0), [[0, 1, 2, 3]]) == free
    assert 1 <= pm[1.0]["fleet"] <= pm[25.0]["fleet"] <= pm[1000.0]["fleet"] and pm[1000.0]["fleet"] > pm[1.0]["fleet"], \
        {v: x["fleet"] for v, x in pm.items()}
    assert all(x["net_day"] == x["riders"] * v - x["cost_day"] and x["over"] == 0 for v, x in pm.items())
    # 20-min buses in the peak and none after it carry fewer riders than the 30-min design but cost far less: net value ranks them first
    low = evaluate(replace(day, rider_value=1.0), [[0, 1, 2, 3]], fixed=[[20, inf]])
    assert low["riders"] < pm[1.0]["riders"] and key(low) < key(pm[1.0]), (low["riders"], pm[1.0]["riders"])
    assert key(pm[25.0])[1] == -pm[25.0]["net_day"] and key(free)[1] == -free["riders"]
    print("ok", {k: round(v, 3) for k, v in m.items() if isinstance(v, float)}, "v3 riders", round(a["riders"]), round(b["riders"]))
