"""Kelantan data and AI stop placement (Phase 2). Buses only: the network is the OSM roads a bus can use, never rail.

Downloaded once into engine/cache/ (delete a file there to refresh it):
  OpenStreetMap  Geofabrik Malaysia extract (ODbL), read with GDAL: Kelantan boundary and districts, roads from
                 expressway to tertiary with their road class, and hospitals, clinics, schools, universities, markets,
                 malls and bus stations
  population     Kontur 400 m H3 hexagons (CC BY 4.0) scaled to DOSM district estimates (OpenDOSM, CC BY 4.0)
  buildings      Microsoft Global ML Building Footprints (ODbL): each hexagon's people placed on the roofs seen from space
  district data  public hospital beds (MOH, data.gov.my) and government-school pupils (KPM, OpenDOSM), CC BY 4.0: how
                 big each hospital and school is, instead of one guess for all
build(): the AI picks key stops (weighted k-means over people and places, moved onto the road spot where a bus may stop
and the people around it walk least),
links neighbouring key stops by road, adds intermediate stops along those roads where people live, and estimates
who travels where with a gravity model. The result is a sim.Problem plus what describe() needs to draw it.

    python kelantan.py   -> downloads everything (first run: several minutes), then self-checks a Kota Bharu design
"""
import csv
import gzip
import io
import json
import heapq
import os
import re
import shutil
import struct
import urllib.request
import zlib
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

import routes
from sim import DWELL_MIN, FORK_KM, HEADWAYS, UTURN_MIN, Problem, _forks, evaluate

CACHE = Path(__file__).resolve().parent / "cache"
BOX = (101.2, 4.4, 102.8, 6.4)  # lng/lat box around Kelantan

# OSM road class -> (typical bus speed km/h, may a bus stop here to drop off / pick up?).
# Expressways and ramps: buses drive on them but never stop. Small roads (residential, unclassified, service, track)
# are left out entirely: too narrow for a 12 m bus. Calibration knob: add "unclassified": (30, True) for rural feeders.
# Speeds since 2026-12-12 (owner; score v4.2): BAS.MY's observed median km/h weighted by metres over 36 days of GPS,
# 2026-10-31 to 2026-12-10 (speeds.py, results/speeds/table.txt). With sim.DWELL_MIN 24 s, 12 and 13 of the 16 routes
# (out, back) run within 10% of the timetable on their traced lines (plan.md G4: 13; the old guesses 60/35/45/30/40/30/35/25
# with 30 s: 10 and 10), all of them a little fast: the small roads are not timed (results/speeds-route-minutes.py). With
# the small roads timed at their observed speed it is 15 and 14, and 21 of 32 within 10% of the real GPS trip, against 17
# (results/dwell_fair.py and .txt). Motorways: no Kelantan GPS, guesses kept.
ROADS = {
    "motorway": (80, False), "motorway_link": (40, False),
    "trunk": (57.3, True), "trunk_link": (51.1, False),
    "primary": (52.0, True), "primary_link": (35.7, False),
    "secondary": (45.8, True), "secondary_link": (26.9, False),
    "tertiary": (43.4, True), "tertiary_link": (24.4, False),
}
ACROSS_M = 60      # a stop pair: how far across a dual road the stop for the other direction may be (calibration knob)
JUNCTION_M = 30    # stops stay this far from junctions, roundabouts, bridges, tunnels and ramps
WALK_M = 500       # people within this distance of a stop count as covered
WALK_MIN_PER_KM = 17  # walking 4.5 km/h on streets about 1.3x longer than the straight line
WALK_CAP_MIN = 15  # farther (~900 m), people ride a motorbike or get dropped at the stop: in Kelantan's heat few walk
                   # longer to a bus (planner, 2026-10-09; was 30). Access counts as this
WALK_WEIGHT = 2.0  # a walking minute costs two riding minutes (heat, effort; transport studies use 1.5-2.5)
SPACING_M = ((2000, 400), (300, 800), (0, 1500))  # (people within PEOPLE_NEAR_M >=, metres since last stop)
MIN_PEOPLE = 50    # no intermediate stop where (almost) nobody lives
VOT_RM_H = 10.0    # value of passenger time per hour (bus costs per category: sim.CATEGORIES)
UNSERVED_RM = 100.0  # per trip left unserved: high on purpose, serving the area is the goal (a soft constraint). At 50
                     # the score tied a state network leaving 20.3% of trips without a bus with one leaving 8.5% (2026-10-18)
MAX_DETOUR = 1.5   # a route may take 1.5x the quickest drive between its two ends; each minute beyond costs (sim.evaluate):
                   # hooks into side roads and zigzags confuse riders and planners (planner, 2026-10-10)
TRANSFER_MIN = 10  # a change of bus feels like 10 riding minutes on top of the wait (studies: 10-15; Mandl's benchmark
                   # uses 5). At 5 the AI spread routes thin and sent riders to busy places by changing (2026-10-10)
MAX_TRANSFERS = 2  # a trip needing more changes counts as unserved: riders would not make it (planner, 2026-10-18; it was
                   # served, and 12-21% of the state network's trips needed 3+ changes)
PLACES = {  # daily trips a place pulls, against the others of its purpose (KINDS): planning assumptions, replace with surveys
    "university": 4000, "college": 800, "hospital": 2500, "clinic": 200, "school": 400,
    "marketplace": 1500, "mall": 2500, "supermarket": 400, "bus_station": 1500,
    "rail": 200, "airport": 4000, "park": 300, "stadium": 500, "beach": 1500, "office": 100,  # since 2026-10-29
}
# Real sizes where official data exists: a hospital attracts trips by its district's public beds (MOH), a school by its
# district's pupils (KPM), shared by the district's hospitals / schools in OSM. The rates keep the old totals
# (26 hospitals x 2,500, 427 schools x 400 trips/day): the data decides which places are big, not how many ride a bus.
TRIPS_PER_BED = 22.0
TRIPS_PER_PUPIL = 0.57
# Shops and markets attract trips by the footprint of the building OSM maps them in (planner, 2026-10-18: AEON Mall,
# the state's biggest, counted as much as a small bazaar). The rates keep each kind's old total over the places OSM
# sizes; one without a mapped building keeps PLACES. ponytail: footprint, not floor area (building:levels is on 1 in 6
# retail buildings in OSM); multiply by levels once OSM has them.
TRIPS_PER_M2 = {"mall": 0.24, "supermarket": 0.13, "marketplace": 0.75, "office": 1.0}  # office: 1 job per 10 m2
ALIASES = {"pasir putih": "pasir puteh", "lojing": "gua musang"}  # KPM spelling; OSM's Lojing district is in Gua Musang

# Who travels where (brain v2 Phase 1, 2026-10-29): person trips by every mode, by purpose. Each resident makes `rate`
# out trips a day for a purpose (home -> activity, back the same day), drawn to the places that pull that purpose (KINDS,
# by their "trips") by size and by road minutes (gravity, exp(-beta x minutes)), beta fitted so the purpose's mean trip
# takes `minutes`. Before, one beta spread every trip over the 150 key stops of the whole state and no trip could stay
# inside a key stop's area: 63% took over a 30-min drive (2026-10-28). The shares of out and back trips in each period
# of the day (PERIODS) set each route's buses per period (sim._share, Phase 3). All planning assumptions until a
# household survey exists.
PERIODS = (("morning peak", 6, 9), ("day", 9, 16), ("evening peak", 16, 19), ("night", 19, 24))  # service 6 am - 12 am
MUST_RUN = (True, True, True, False)  # per period: every route runs its minimum service; at night it may stop where its
# riders do not pay for the bus (planner, 2026-11-14, plan.md decision 2: equal vehicle-hours with BAS.MY, which runs 2
# buses at night, is impossible while every route must run all night). sim._share decides which, when a budget binds
PURPOSES = {  # name: (out trips a day per resident, mean minutes, out shares per period, back shares per period)
    "work": (None, 20, (0.75, 0.20, 0.05, 0.0), (0.0, 0.15, 0.65, 0.20)),      # rate: WORKERS
    "school": (None, 10, (0.95, 0.05, 0.0, 0.0), (0.0, 0.60, 0.40, 0.0)),      # rate: KPM's pupils in the district
    "study": (0.02, 25, (0.70, 0.30, 0.0, 0.0), (0.0, 0.40, 0.50, 0.10)),      # universities and colleges
    "health": (0.03, 20, (0.45, 0.50, 0.05, 0.0), (0.05, 0.75, 0.15, 0.05)),
    "shop": (0.25, 15, (0.10, 0.45, 0.20, 0.25), (0.05, 0.40, 0.25, 0.30)),
    "leisure": (0.08, 20, (0.10, 0.20, 0.45, 0.25), (0.0, 0.15, 0.35, 0.50)),  # parks, stadiums, beaches
    "travel": (0.02, 25, (0.30, 0.40, 0.20, 0.10), (0.20, 0.40, 0.25, 0.15)),  # bus and rail stations, airport, border
    "other": (0.50, 12, (0.15, 0.40, 0.25, 0.20), (0.05, 0.35, 0.30, 0.30)),   # visiting, mosque, errands: to homes
}
KINDS = {"school": "school", "university": "study", "college": "study", "hospital": "health", "clinic": "health",
         "mall": "shop", "supermarket": "shop", "marketplace": "shop", "park": "leisure", "stadium": "leisure",
         "beach": "leisure", "bus_station": "travel", "rail": "travel", "airport": "travel", "gateway": "travel"}
WORKERS = 0.35       # people with a job per resident
NEAR_HOME = {"work": 0.4, "shop": 0.5, "leisure": 0.5, "other": 1.0}  # share of a purpose's pull spread like the people,
# which OSM does not map: farms, fishing, trades, home shops, kedai runcit, padang and futsal courts, the neighbours.
# Without it the state's 120 mapped shops took every shopping trip (Pasar Besar Tanah Merah 29,000 visits a day, twice
# Siti Khadijah) and its 57 parks, stadiums and beaches every outing (Taman Tasik Krai 9,500): 2026-10-29
JOBS_PER_TRIP = 0.1  # jobs at a place per trip a day it pulls (a mall drawing 1,000 a day employs 100); offices: jobs only
M2_PER_JOB = {"commercial": 40, "retail": 40, "industrial": 100}  # building footprint per job on OSM's land use
GATEWAYS = {  # border crossings: (lat, lng of the town beyond, trips a day); they sit on the nearest Kelantan road
    "Rantau Panjang - Sungai Golok": (6.0216, 101.9765, 3000), "Terengganu border - Jerteh": (5.7381, 102.4972, 3000)}
ECRL = {  # East Coast Rail Link stations: (lat, lng, trips a day) of the sites OSM maps as under construction (so _kind
    # skips them), placed by the owner 2026-11-27. Trips: MRL's 2027 target, 1.4 million passengers = ~3,800 a day on the
    # whole line, 7,600 station visits a day over its 20 stations; the Kota Bharu terminus takes a quarter, Pasir Puteh
    # a twentieth: assumptions. Routes are not made to serve them: the riders they pull decide (sim.evaluate).
    # Sites corrected by the owner 2026-12-07 (were 6.05143, 102.23253 and 5.80648, 102.36769).
    "ECRL Kota Bharu": (6.05187, 102.23205, 1900), "ECRL Pasir Puteh": (5.80829, 102.36289, 400)}
ECRL_ON = os.environ.get("LAJU_ECRL", "1") != "0"  # on since 2026-11-27 (owner); LAJU_ECRL=0: the map without them
ZONES = 2000         # demand zones: weighted k-means over where people live
ACCESS_KMH = 20      # from a zone to the roads the network knows, and within a zone: small roads, motorbike or foot
# Riders choose (brain v2 Phase 2, sim.py score v3): every trip compares the bus with a motorbike or car, or for people
# without one a lift, and the score counts the riders plus the people a stop serves. Until Phase 2 a flat 2.3% of every
# trip was the bus's (BUS_SHARE), whatever the bus was like.
CAPTIVE = {"work": 0.1, "school": 0.6, "study": 0.3, "health": 0.3, "shop": 0.15, "leisure": 0.15, "travel": 0.3,
           "other": 0.15}  # share of each purpose's trips made by people without a motorbike or car for it (pupils,
                           # elderly patients, students, foreign workers): assumptions
CAR_FACTOR = 0.8     # a motorbike or car takes 0.8x the bus's minutes on a road (ROADS are bus speeds)
DRIVE_ACCESS_MIN = 2  # to and from where it is parked, each end
BUS_ASC = 323.3      # felt minutes the bus loses to a motorbike before any minute counts: with it BAS.MY's 16 routes at their
                     # official timetable (data.gov.my), on the same 150 key stops as LAJU's designs, carry 2,800 boardings a
                     # day, as BAS.MY reports (84,000 a month, Q4 2025; 2026-10-31; traced routes: 315 with buses all day,
                     # 301.1 with none at night). That large: in Kelantan the motorbike wins ~99.9% of trips today
BUSES = 64           # buses when the planner sets none: what BAS.MY owns in Kelantan (2026)
COVER_WEIGHT = 0.0   # score v4 (planner, 2026-11-08): only riders count; coverage is the floor MIN_COVER. Was 0.03 =
                     # 0.03 riders a person near a stop, three quarters of the score, so designs spread thin. Before:
                     # a person within STOP_M of a served stop counts as this many daily riders: "coverage first", the
                     # planner's pick (2026-10-29) from GA 5-min designs on 64 buses: 0 -> 6,316 riders a day, 20% of
                     # people near a stop; 0.01 -> 4,932, 25%; 0.03 -> 4,722, 28% and the best access tests
# Route ends and hubs (brain v2 Phase 3, 2026-10-29). A route ends only where a bus can turn, wait and its driver rest
# (planner, 2026-10-28): its bus drives on empty to the nearest rest place, waits there and comes back, every round trip;
# a route end farther than REST_RUN from one costs sim.REST_END.
# No college, hospital or university is a rest place (owner, 2026-12-04); the one exception, UiTM Kota Bharu, is in NEW_RESTS
REST_KINDS = ("bus_station", "rail", "mall", "stadium")  # places with room to wait
HUB_KINDS = ("bus_station", "rail")  # changes there are timed (sim.TIMED_MIN); bus stations are also where buses sleep
REST_M = 300         # a stop this near a rest place is at it (the exam; a station's stop is a hub)
# Mapped in OSM as bus stations but none on Street View (owner, 2026-11-30): places() drops them. (lat, lng)
NOT_STATIONS = ((5.83604, 102.40808),   # "stasyen kerata sewa", Pasir Puteh: a narrow lane
                (6.13225, 102.23820),   # "Bus #10 to PCB beach": a roadside shelter at Pasar Tengku Anis
                (6.11878, 102.19757),   # Wakaf Bharu: a roadside shelter by a school
                (5.76556, 102.22069),   # Machang: a taxi waiting area
                (5.76417, 102.21507))   # "Terminal Bas Ekspres Machang (Lama)": shops and parking (less certain)
# OSM's point is the middle of the airfield, on the runway: the airport's trips start at the terminal (2026-12-19).
DOORS = {"Lapangan Terbang Sultan Ismail Petra": (6.16993, 102.29284)}
# Not rest places: no room for a bus to wait, or not for one to use (owner's hand check, 2026-12-02; row numbers of
# results/rest-places-check.csv). rests() drops them; places() keeps them, so demand does not change. (lat, lng)
NOT_RESTS = (
    # car parks
    (6.12798, 102.23485),  # 149 multi-storey
    (6.09971, 102.28019), (6.09846, 102.28304), (6.09739, 102.28222),  # 150, 191, 192 USM and its hospital
    (5.75753, 102.27509), (5.75813, 102.27656),  # 152, 153 deep inside UiTM
    (6.11444, 102.23086),  # 154 Lotus KB
    (6.11219, 102.23901), (6.11046, 102.24014),  # 156, 185 state offices
    (6.12220, 102.24632),  # 157 Wisma
    (5.83785, 101.90633),  # 164 in front of a supermarket
    (6.04652, 102.14170),  # 165 inside SK Sultan Ibrahim 1
    (6.17066, 102.29112),  # 167 airport
    (6.19289, 102.16773),  # 170 small, Tumpat
    (6.13168, 102.24047),  # 172 Maahad Muhammadi
    (6.01784, 101.97400),  # 178 night market, Rantau Panjang
    (5.80875, 102.15756), (6.12401, 102.24506), (6.00691, 102.35913),  # 179, 184, 196 hospitals' car parks
    (6.10974, 102.23145), (6.07170, 102.23901),  # 187, 193 AEON, Mydin Tunjong
    (6.10501, 102.26148),  # 189 OUM
    (5.75794, 102.27361), (5.74525, 101.86305), (5.99728, 102.40256),  # 151, 195, 197 inside UiTM and UMK campuses (2026-12-04)
    # stadiums and sports centres
    (5.84920, 102.00627),  # 198 a small court, Felda Kemahang
    (6.13528, 102.24760), (6.13471, 102.24968), (6.13398, 102.24993),  # 199, 204, 212 Wakaf Mek Zainab schools, MSSK
    (6.11721, 102.20032),  # 200 N10, Wakaf Bharu: narrow road, looks abandoned
    (6.20586, 102.25387),  # 201 a bus cannot get through
    (6.15680, 102.29554),  # 202 inside MRSM Pengkalan Chepa
    (6.11039, 102.24334),  # 203 Dewan Badminton: narrow gate (NEW_RESTS has the lot in front)
    (6.00225, 102.29677),  # 206 Haslina Badminton: narrow lane (2015 image)
    (6.11975, 102.21815),  # 209 New Fort Gym: shop street
    (6.03150, 102.16638),  # 210 Nick Futsal
    (6.07573, 102.24338),  # 211 Orbit De Futsal: gone
    (5.83891, 102.37713),  # 213 Sinar Juara: roadside shops
    # 2026-12-03: second pass over the sheet (colleges, hospitals, malls, rail). The colleges, hospitals and universities
    # once listed here (rows 43, 62-69, 218, 221) need no entry since 2026-12-04: those kinds are not in REST_KINDS.
    # malls: rows 71, 72, 73, 74, 75, 77
    (6.13072, 102.23433), (6.13009, 102.23782), (6.13261, 102.23815), (6.12324, 102.23956),
    (6.12550, 102.23830), (4.89241, 101.97593),
    # rail: no room to wait: rows 81, 82, 83, 84, 85, 86, 87, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 103, 104, 105, 107, 108, 109, 111, 112, 113, 114, 115, 116, 117, 119, 120
    (5.15163, 102.04385), (5.14347, 102.04566), (5.37222, 102.08510), (5.89112, 102.15729),
    (6.09450, 102.17445), (5.99636, 102.14195), (4.83599, 102.00109), (5.17377, 102.00998),
    (6.06457, 102.15383), (5.32968, 102.12149), (5.33025, 102.20340), (6.16293, 102.20777),
    (5.02478, 102.03909), (5.30011, 102.02000), (5.39033, 102.06428), (5.52989, 102.20296),
    (4.78819, 102.01251), (5.39128, 102.23201), (5.47146, 102.22267), (4.96197, 102.01020),
    (6.02156, 101.97650), (5.23068, 102.01027), (5.26824, 102.00952), (5.91779, 102.15620),
    (4.98706, 102.01557), (5.58933, 102.17955), (5.03382, 102.05041), (5.21338, 102.01248),
    (5.80596, 102.14668), (5.70264, 102.15186), (6.19903, 102.16742), (5.30779, 102.15676),
    # rail: rows 91 Gua Musang, 106 Pasir Mas: the room to wait is nearby, not at the station (NEW_RESTS; owner, 2026-12-07)
    (4.87886, 101.96672), (6.04271, 102.14237))
NEW_RESTS = ((6.10993, 102.24395),  # the gravel lot in front of Dewan Badminton PBNK (owner, 2026-12-02), not in OSM
             (6.11534, 102.23085),  # UiTM Kota Bharu (sheet row 224: big car park outside; owner, 2026-12-04)
             # owner, 2026-12-07 (sheet rows 77, 91, 106):
             (4.89129, 101.97495),  # open space near G-Orange Mall Gua Musang (the mall itself is in NOT_RESTS)
             (4.87951, 101.96791),  # Muse Ecopark, behind Gua Musang station
             (6.04187, 102.14237),  # resting place by Pasir Mas station
             (6.11059, 102.22922))  # unused land behind AEON Mall Kota Bharu (sheet row 70; owner, 2026-12-08)
MIN_ROUTE_MIN = 15   # minutes one way a route should take at least (sim.SHORT): the GA and the AI made 2-8 min stubs for
                     # coverage (2026-11-07); BAS.MY's shortest runs 24
REST_RUN = 10        # minutes there and back a route end may lie from a rest place (5 min each way): GA 5 min on 64 buses
                     # with REST_M instead (2026-10-29): riders 2,907 vs 5,696, people near a stop 21% vs 25%
BUS_TURN_M = 25      # the room a 12 m bus needs to turn round in one go: its turning circle (_turn_rules; knob)
UTURN_FROM = 1.0     # minutes, both ways together, that make a detour at a key stop a turn back (build; knob)
BIG_PARK_M2 = 2500   # a car park this big (~100 cars) has room for a bus to wait
TOWN_PER_KM2 = 1000  # a home in a population hexagon this dense is "town"
STOP_M = (400, 800)  # town, rural: how near a stop counts as covered (planner, 2026-10-28)
MIN_COVER = 0.25    # share of the people in view who should live within STOP_M of a stop with a bus (sim.COVER_SHORT):
                    # what coverage first reached on 64 buses (Phase 3, GA). BAS.MY today reaches 30% partly with routes
                    # run 3 times a day, below the minimum service (sim.CATEGORIES); a 30% floor drove a GA design to 74
                    # buses and still 25% (2026-11-08)
ROAD_STOP_PEOPLE = 1000  # a stop-able road spot that brings this many more people within STOP_M of a stop becomes a key stop
                         # (road_stops): links ran only along the quickest road between key stops, so roads beside it, e.g.
                         # Jalan Pintu Geng, never had a bus; the whole state gets 86 more, people near the graph 57% -> 63%+
                         # (planner, 2026-11-08)
PEOPLE_NEAR_M = 485  # "people nearby" for intermediate stops: a circle as big as one population hexagon (H3, 0.74 km2)
OSM = "https://download.geofabrik.de/asia/malaysia-singapore-brunei-latest.osm.pbf"
KONTUR = "https://geodata-eu-central-1-kontur-public.s3.amazonaws.com/kontur_datasets/kontur_population_MY_20231101.gpkg.gz"
DOSM = "https://storage.dosm.gov.my/population/population_district.csv"
BEDS = "https://storage.data.gov.my/healthcare/hospital_beds.csv"  # MOH via data.gov.my, CC BY 4.0
PUPILS = "https://storage.data.gov.my/education/enrolment_school_district.csv"  # KPM via OpenDOSM, CC BY 4.0
BUILDINGS = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"  # Microsoft, ODbL


def _m(lat, lng):
    """Metres on a flat Kelantan (equirectangular at 5.5 N), good to <1% across the state."""
    return np.column_stack([np.asarray(lng, float) * 110_800, np.asarray(lat, float) * 110_570])


def _download(url, f, unzip=False):
    if not f.exists():
        CACHE.mkdir(exist_ok=True)
        part = f.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(part, "wb") as dst:
            shutil.copyfileobj(gzip.open(r) if unzip else r, dst)
        part.replace(f)
    return f


def _osm(layer, where):
    """One layer of the OpenStreetMap extract (GDAL OSM driver: tags without a column sit in other_tags)."""
    return gpd.read_file(_download(OSM, CACHE / "malaysia.osm.pbf"), layer=layer, where=where, bbox=BOX)


def _tags(other):
    return dict(re.findall(r'"([^"]+)"=>"([^"]*)"', other)) if isinstance(other, str) else {}


@lru_cache
def boundary():
    f = CACHE / "kelantan.geojson"
    if not f.exists():
        b = _osm("multipolygons", "boundary = 'administrative' AND admin_level = '4' AND name = 'Kelantan'")
        f.write_text(shapely.to_geojson(b.geometry.iloc[0]))
    return shapely.from_geojson(f.read_text())


@lru_cache
def roads():
    f = CACHE / "roads.npz"
    if not f.exists():
        g = _osm("lines", "highway IN (%s)" % ",".join(f"'{k}'" for k in ROADS))
        g = g[g.intersects(boundary())].reset_index(drop=True)
        tags = [_tags(t) for t in g["other_tags"]]
        allowed = np.array([t.get("access") not in ("no", "private") or "yes" in (t.get("bus"), t.get("psv")) for t in tags])
        g, tags = g[allowed].reset_index(drop=True), [t for t, a in zip(tags, allowed) if a]
        hw = g["highway"].to_numpy().astype(str)
        # Graph of OSM nodes: ways that share a node share its exact coordinates.
        xy = [np.asarray(line.coords)[:, :2] for line in g.geometry]
        key, node = np.unique(np.vstack(xy).round(7), axis=0, return_inverse=True)
        node, way = node.ravel(), np.repeat(np.arange(len(xy)), [len(c) for c in xy])
        a = np.flatnonzero(way[:-1] == way[1:])
        u, v, w = node[a], node[a + 1], way[a]
        oneway = np.array([t.get("oneway", "") for t in tags])
        roundabout = np.array([t.get("junction") in ("roundabout", "circular") for t in tags])
        fwd_only = np.isin(oneway, ["yes", "true", "1"]) | roundabout | (np.isin(hw, ["motorway", "motorway_link"]) & (oneway != "no"))
        f_, b_ = oneway[w] != "-1", ~fwd_only[w] | (oneway[w] == "-1")
        u, v, w = np.r_[u[f_], v[b_]], np.r_[v[f_], u[b_]], np.r_[w[f_], w[b_]]
        # Keep the largest strongly connected part: a bus must be able to get back.
        N = len(key)
        lab = connected_components(csr_matrix((np.ones(len(u)), (u, v)), shape=(N, N)), connection="strong")[1]
        big = lab == np.bincount(lab).argmax()
        keep = big[u] & big[v] & (u != v)
        new = np.cumsum(big) - 1
        u, v, w = new[u[keep]], new[v[keep]], w[keep]
        lng, lat = key[big, 0], key[big, 1]
        P = _m(lat, lng)
        km = np.hypot(*(P[v] - P[u]).T) / 1000
        cls = hw[w]
        minutes = km / np.array([ROADS[c][0] for c in cls]) * 60
        ok = np.array([ROADS[h][1] and not r and t.get("bridge", "no") == "no" and t.get("tunnel", "no") == "no"
                       for h, r, t in zip(hw, roundabout, tags)])[w]
        name = np.array([nm if isinstance(nm, str) else t.get("ref", "") for nm, t in zip(g["name"], tags)])[w]
        o = np.lexsort((minutes, v, u))  # parallel ways between two nodes: keep the quickest
        o = o[np.r_[True, (np.diff(u[o]) != 0) | (np.diff(v[o]) != 0)]]
        u, v, cls, km, minutes, ok, name = u[o], v[o], cls[o], km[o], minutes[o], ok[o], name[o]
        n = len(lat)
        # A bus may stop at a node in the middle of a stop-able road, away from anything that is not.
        good = np.ones(n, bool)
        np.logical_and.at(good, u, ok)
        np.logical_and.at(good, v, ok)
        pairs = np.unique(np.sort(np.column_stack([u, v]), 1), axis=0)
        good &= np.bincount(pairs.ravel(), minlength=n) == 2
        stop_ok = good & (cKDTree(P[~good]).query(P)[0] >= JUNCTION_M)
        node_cls, node_name = np.empty(n, cls.dtype), np.empty(n, name.dtype)
        node_cls[u], node_name[u] = cls, name
        np.savez_compressed(f, lat=lat, lng=lng, u=u, v=v, cls=cls, km=km, minutes=minutes, stop_ok=stop_ok,
                            node_cls=node_cls, node_name=node_name)
    R = dict(np.load(f))
    N = len(R["lat"])
    R["G"] = csr_matrix((R["minutes"], (R["u"], R["v"])), shape=(N, N))
    R["K"] = csr_matrix((R["km"], (R["u"], R["v"])), shape=(N, N))
    R["P"] = _m(R["lat"], R["lng"])
    signs, tight = _turn_rules(R)
    R["E"], R["link"] = turn_graph(R["u"], R["v"], R["minutes"], signs, tight)
    return R


def _fields(b):
    """(field, value) of a protobuf message: an int, or the bytes of anything longer."""
    i = 0

    def number():
        nonlocal i
        x = shift = 0
        while True:
            c = b[i]
            i, x, shift = i + 1, x | (c & 127) << shift, shift + 7
            if c < 128:
                return x

    while i < len(b):
        k = number()
        n = 0 if k & 7 == 0 else number() if k & 7 == 2 else 8 if k & 7 == 1 else 4
        yield k >> 3, b[i:i + n] if k & 7 else number()
        i += n


def _ints(b):
    out, x, shift = [], 0, 0
    for c in b:
        x, shift = x | (c & 127) << shift, shift + 7
        if c < 128:
            out.append(x)
            x = shift = 0
    return out


def _signs():
    """Every turn restriction of the OpenStreetMap extract: (tags, [(role, 0 node / 1 way, id)]). Read from the file itself:
    GDAL gives a relation's shape but not which road is the "from" and which the "to". Relations stand last in the file."""
    with open(_download(OSM, CACHE / "malaysia.osm.pbf"), "rb") as fh:
        blobs = []
        while h := fh.read(4):
            size = dict(_fields(fh.read(struct.unpack(">I", h)[0])))[3]
            blobs.append((fh.tell(), size))
            fh.seek(size, 1)
        for at, size in reversed(blobs):
            fh.seek(at)
            blob = dict(_fields(fh.read(size)))
            block = list(_fields(zlib.decompress(blob[3]) if 3 in blob else blob[1]))
            rel = [r for k, g in block if k == 2 for q, r in _fields(g) if q == 4]
            if not rel:
                return
            text = [x.decode() for _, x in _fields(next(x for k, x in block if k == 1))]
            for r in rel:
                r = defaultdict(bytes, _fields(r))
                tags = {text[k]: text[x] for k, x in zip(_ints(r[2]), _ints(r[3]))}
                if tags.get("type") == "restriction":
                    ids = np.cumsum([(x >> 1) ^ -(x & 1) for x in _ints(r[9])]).tolist()  # stored as zigzag steps
                    yield tags, list(zip([text[k] for k in _ints(r[8])], _ints(r[10]), ids))


def _turn_rules(R):
    """(signs, tight): the turns a bus may not make and the U-turns it has no room for, each the road nodes it runs over,
    from the one before the junction to the one after it. signs: OpenStreetMap's turn restrictions. tight: from one road
    back onto itself or its other carriageway, less than BUS_TURN_M beside where it came, at a junction with no roundabout.
    A sharp turn into another road, which leaves that strip, is not one."""
    f, size = CACHE / "turns.json", [len(R["lat"]), len(R["u"])]
    if not f.exists() or json.loads(f.read_text())["roads"] != size:  # node numbers are roads.npz's
        g = _osm("lines", "highway IN (%s)" % ",".join(f"'{k}'" for k in ROADS))
        number = {k: i for i, k in enumerate(zip(R["lng"].tolist(), R["lat"].tolist()))}
        line = {int(i): [number.get(tuple(c)) for c in np.asarray(x.coords)[:, :2].round(7).tolist()] for i, x in zip(g["osm_id"], g.geometry)}
        out, before = defaultdict(list), defaultdict(list)
        for a, b in zip(R["u"].tolist(), R["v"].tolist()):
            out[a].append(b)
            before[b].append(a)
        signs = set()
        for tags, members in _signs():
            kind = tags.get("restriction:bus", tags.get("restriction", ""))
            ways = {role: [line[i] for q, t, i in members if q == role and t == 1 and i in line] for role in ("from", "via", "to")}
            if not kind.startswith(("no_", "only_")) or {"bus", "psv"} & set(tags.get("except", "").split(";")) \
                    or len(ways["via"]) != sum(q == "via" and t == 1 for q, t, _ in members):
                continue
            for a in ways["from"]:
                for end, come in ((a[0], a[1]), (a[-1], a[-2])):
                    mid, left = [end], list(ways["via"])
                    while x := next((x for x in left if mid[-1] in (x[0], x[-1])), None):  # along the "via" roads
                        left.remove(x)
                        mid += (x if x[0] == mid[-1] else x[::-1])[1:]
                    after = {b[1] if b[0] == mid[-1] else b[-2] for b in ways["to"] if mid[-1] in (b[0], b[-1])}
                    if left or not after:
                        continue
                    if kind.startswith("only_"):  # no other way on
                        after = set(out[mid[-1]]) - after if len(mid) == 1 else ()
                    signs |= {(come, *mid, x) for x in after}
        ring = {n for i, t in zip(g["osm_id"], g["other_tags"]) if _tags(t).get("junction") in ("roundabout", "circular") for n in line[int(i)]}
        P, tight = R["P"], []
        head = lambda a, b: (P[b] - P[a]) / max(np.linalg.norm(P[b] - P[a]), 1e-9)

        def ahead(way, nx, far):  # the road straight on from the last link of `way`
            way, run = list(way), 0.0
            while run < far and (on := [x for x in nx[way[-1]] if x not in way]):
                way.append(max(on, key=lambda x: head(way[-1], x) @ head(way[-2], way[-1])))
                run += np.linalg.norm(P[way[-1]] - P[way[-2]])
            return shapely.LineString(P[way])

        for n in range(size[0]):  # from every way into a junction, on while it stays near, and back
            if n in ring or len({*out[n], *before[n]}) < 3:
                continue
            for a in before[n]:
                h, todo = head(a, n), [((a, n), 0.0)]
                while todo:
                    way, far = todo.pop()
                    at = way[-1]
                    for b in out[at]:
                        if b in way or b in ring:
                            continue
                        run, step = far + np.linalg.norm(P[b] - P[at]), P[b] - P[n]
                        if head(at, b) @ h < -0.7:
                            gone = ahead((at, b), out, 3 * BUS_TURN_M).interpolate(3 * BUS_TURN_M)
                            if gone.distance(ahead((n, a), before, 6 * BUS_TURN_M)) < BUS_TURN_M:
                                tight.append((*way, b))
                        elif run < 3 * BUS_TURN_M and abs(h[0] * step[1] - h[1] * step[0]) < BUS_TURN_M:
                            todo.append(((*way, b), run))
        f.write_text(json.dumps({"roads": size, "signs": sorted(x for x in signs if None not in x), "tight": tight}))
    d = json.loads(f.read_text())
    return d["signs"], d["tight"]


def turn_graph(u, v, minutes, signs=(), tight=()):
    """The roads as drives, so that where a bus comes from decides where it can go: (graph, link). A state is a road link
    just driven (the first len(u) states are the links u -> v), or such a link reached by the first part of one of the turns
    `signs` (never made) or `tight` (UTURN_MIN more), so the last part is known for what it is. Turning back on the spot is a
    tight U-turn everywhere, but never half way through a turn that a sign forbids: that would get round the sign.
    link: the road link each state has just driven."""
    first = np.searchsorted(u, np.arange(max(u.max(), v.max()) + 2))  # the links are sorted by where they start
    number = {k: i for i, k in enumerate(zip(u.tolist(), v.tolist()))}
    rules = {}
    for turns, cost in ((tight, UTURN_MIN), (signs, np.inf)):
        for t in turns:
            t = tuple(number.get(x, -1) for x in zip(t, t[1:]))
            if -1 not in t:
                rules[t] = cost
    part = {t[:k] for t in rules for k in range(2, len(t))}
    half = {t[:k] for t in rules if rules[t] == np.inf for k in range(2, len(t))}
    state = {t: len(u) + i for i, t in enumerate(sorted(part))}
    link = np.r_[np.arange(len(u)), [t[-1] for t in sorted(part)]].astype(int)
    n = first[v + 1] - first[v]
    a = np.repeat(np.arange(len(u)), n)
    b = first[v[a]] + np.arange(len(a)) - np.repeat(np.cumsum(n) - n, n)
    begins = {t[0] for t in rules}
    plain = ~np.isin(a, list(begins))
    a, b = a[plain], b[plain]
    w = minutes[b] + UTURN_MIN * (v[b] == u[a])
    more = []
    for t in [(x,) for x in begins] + list(state):
        for x in range(first[v[t[-1]]], first[v[t[-1]] + 1]):
            on = [(*t, x)[k:] for k in range(len(t))]  # what the bus has driven, ever less of it
            cost = max([rules.get(y, 0) for y in on] + [(np.inf if t in half else UTURN_MIN) if v[x] == u[t[-1]] else 0])
            if cost < np.inf:
                more.append((state.get(t, t[0]), next((state[y] for y in on if y in state), x), minutes[x] + cost))
    i, j, c = np.array(more, float).reshape(-1, 3).T
    S = len(link)
    return csr_matrix((np.r_[w, c], (np.r_[a, i.astype(int)], np.r_[b, j.astype(int)])), shape=(S, S)), link


def _district(name):
    """'<Jawi> / Bachok', 'Jajahan Kecil Lojing' -> 'bachok', 'lojing'."""
    words = str(name).split("/")[-1].lower().split()
    return " ".join(x for x in words if x not in ("jajahan", "daerah", "kecil", "district"))


def _district_keys(d, lng, lat, fill=""):
    """Each point's district key (d: districts with "key"), `fill` outside them."""
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lng, lat), crs=d.crs)
    j = gpd.sjoin(pts, d[["key", "geometry"]], predicate="within", how="left")
    return j[~j.index.duplicated()]["key"].fillna(fill).to_numpy()


def _dosm(lat, lng, pop):
    """Scale hexagons so each district matches DOSM's latest estimate, then the state total (districts OSM lacks)."""
    with urllib.request.urlopen(DOSM) as r:
        rows = [x for x in csv.DictReader(io.TextIOWrapper(r, "utf-8")) if x["state"] == "Kelantan"
                and x["sex"] == "both" and x["age"] == "overall" and x["ethnicity"] == "overall"]
    year = max(x["date"] for x in rows)
    dosm = {_district(x["district"]): float(x["population"]) * 1000 for x in rows if x["date"] == year}
    d = _osm("multipolygons", "boundary = 'administrative' AND admin_level = '6'")
    d = d.assign(key=d["name"].map(_district))
    d = d[d["key"].isin(dosm)]
    key = _district_keys(d, lng, lat)
    out = pop.copy()
    for k in set(key) - {""}:
        out[key == k] *= dosm[k] / pop[key == k].sum()
    return out * sum(dosm.values()) / out.sum(), year[:4]


@lru_cache
def population():
    """(lat, lng, people) per 400 m hexagon inside Kelantan, and the DOSM year it is scaled to."""
    f = CACHE / "population.npz"
    if not f.exists():
        gpkg = _download(KONTUR, CACHE / "kontur_MY.gpkg", unzip=True)
        poly = boundary()
        hexes = gpd.read_file(gpkg, bbox=tuple(gpd.GeoSeries([poly], crs=4326).to_crs(3857).total_bounds))
        c = hexes.geometry.centroid.to_crs(4326)
        inside = c.within(poly).to_numpy()
        lat, lng = c.y.to_numpy()[inside], c.x.to_numpy()[inside]
        pop, year = _dosm(lat, lng, hexes["population"].to_numpy()[inside])
        np.savez_compressed(f, lat=lat, lng=lng, pop=pop, year=year)
    d = np.load(f)
    return d["lat"], d["lng"], d["pop"], str(d["year"])


def _kind(t, name):
    """The kind of place (PLACES) an OSM feature's tags make it, or None. Parks count only when named (not every patch
    of grass); stations and their stop positions both count, places() keeps one."""
    a, s, leisure = t.get("amenity"), t.get("shop"), t.get("leisure")
    return (a if a in PLACES else s if s in PLACES else "rail" if t.get("railway") in ("station", "halt", "stop")
            else "airport" if t.get("aeroway") == "aerodrome" else "park" if leisure == "park" and name
            else "stadium" if leisure in ("stadium", "sports_centre") else "beach" if t.get("natural") == "beach"
            else "office" if t.get("office") or a == "townhall" else None)


@lru_cache
def places():
    """OSM places that pull trips, each with the trips a day it pulls ("trips", against the others of its purpose):
    PLACES; for hospitals and schools their share of their district's real beds / pupils; for shops, markets and offices
    their footprint ("m2"); border crossings (GATEWAYS) on the nearest Kelantan road. A place mapped twice (a point and
    an area, a station and its stop) counts once."""
    f = CACHE / "places.json"
    if not f.exists():
        pts = _osm("points", " OR ".join(f"other_tags LIKE '%{k}%'" for k in ("amenity", "shop", "railway", "leisure",
                                                                           "natural", "office", "aeroway")))
        areas = _osm("multipolygons", "amenity IS NOT NULL OR shop IS NOT NULL OR office IS NOT NULL OR aeroway = 'aerodrome'"
                                      " OR leisure IN ('park', 'stadium', 'sports_centre') OR natural = 'beach'"
                                      " OR building IN ('retail', 'commercial', 'supermarket', 'office', 'government', 'civic')")
        keys = ("amenity", "shop", "office", "aeroway", "leisure", "natural")
        found = [(p, nm, _tags(t)) for p, nm, t in zip(pts.geometry, pts["name"], pts["other_tags"])]
        found += [(p, nm, {k: v for k, v in zip(keys, t) if isinstance(v, str)})
                  for p, nm, *t in zip(areas.geometry.representative_point(), areas["name"], *(areas[k] for k in keys))]
        poly, rows, seen = boundary(), [], defaultdict(list)
        for p, nm, t in found:
            nm = nm if isinstance(nm, str) else ""
            kind, xy = _kind(t, nm), _m([p.y], [p.x])[0]
            if kind and poly.contains(p) and not (nm and any(np.hypot(*(xy - q)) < 500 for q in seen[kind, nm])):
                seen[kind, nm].append(xy)
                rows.append({"lat": p.y, "lng": p.x, "kind": kind, "name": nm})
        # Footprint of the shop, market or office building each place sits in, the smallest if several (a shop mapped
        # inside a mall gets its own); 0 where OSM maps none. Buildings only: many markets are mapped as open lots
        # (Pasar Awam Bukit Bunga's 15,000 m2 would have drawn 3x Pasar Besar Siti Khadijah).
        b = areas["building"]
        shops = areas[b.notna() & (areas["shop"].isin(TRIPS_PER_M2) | areas["amenity"].isin(TRIPS_PER_M2)
                                   | areas["office"].notna()
                                   | b.isin(["retail", "commercial", "supermarket", "office", "government", "civic"]))].geometry.to_numpy()
        m2 = shapely.area(shapely.transform(shops, lambda c: _m(c[:, 1], c[:, 0])))
        size = np.full(len(rows), np.inf)
        i, j = shapely.STRtree(shops).query(shapely.points([(x["lng"], x["lat"]) for x in rows]), predicate="within")
        np.minimum.at(size, i, m2[j])
        for x, s in zip(rows, size):
            x["m2"] = round(float(s)) if np.isfinite(s) else 0
        f.write_text(json.dumps(rows))
    rows = [x for x in json.loads(f.read_text()) if not (x["kind"] == "bus_station" and any(
        abs(x["lat"] - a) < 1e-4 and abs(x["lng"] - b) < 1e-4 for a, b in NOT_STATIONS))]  # within ~11 m
    for x in rows:
        x["lat"], x["lng"] = DOORS.get(x["name"], (x["lat"], x["lng"]))
    R = roads()
    for name, (lat, lng, _) in GATEWAYS.items():
        v = cKDTree(R["P"]).query(_m([lat], [lng]))[1][0]
        rows.append({"lat": float(R["lat"][v]), "lng": float(R["lng"][v]), "kind": "gateway", "name": name, "m2": 0})
    if ECRL_ON:  # on the nearest road a bus may stop on: the stations' own access roads (580-630 m) are not in OSM yet.
        ok = np.flatnonzero(R["stop_ok"])  # ponytail: assumes a bus reaches the door; drop the move once OSM maps them
        for name, (lat, lng, _) in ECRL.items():
            v = ok[cKDTree(R["P"][ok]).query(_m([lat], [lng]))[1][0]]
            rows.append({"lat": float(R["lat"][v]), "lng": float(R["lng"][v]), "kind": "rail", "name": name, "m2": 0})
    key = _district_keys(districts(), [x["lng"] for x in rows], [x["lat"] for x in rows])
    num, count = district_numbers(), Counter(zip(key, (x["kind"] for x in rows)))
    for k, x in zip(key, rows):
        x["trips"] = float(PLACES.get(x["kind"], 0))
        if x["kind"] == "hospital":  # no public beds in its district: a private hospital or a clinic tagged as one
            x["trips"] = TRIPS_PER_BED * num["beds"][k] / count[k, "hospital"] if num["beds"].get(k) else PLACES["clinic"]
        elif x["kind"] == "school" and num["pupils"].get(k):
            x["trips"] = TRIPS_PER_PUPIL * num["pupils"][k] / count[k, "school"]
        elif x["kind"] in TRIPS_PER_M2 and x["m2"]:
            x["trips"] = TRIPS_PER_M2[x["kind"]] * x["m2"]
        elif x["kind"] == "gateway":
            x["trips"] = float(GATEWAYS[x["name"]][2])
        elif ECRL_ON and x["name"] in ECRL:
            x["trips"] = float(ECRL[x["name"]][2])
    return rows


@lru_cache
def rests():
    """Where a route may end (metres (m, 2)): places with room for a bus to turn, wait and its driver rest: bus and rail
    stations, malls, stadiums (REST_KINDS) and car parks of BIG_PARK_M2 or more (from OSM, cached in parks.json), less
    NOT_RESTS, plus NEW_RESTS. No college, hospital or university except UiTM Kota Bharu (owner, 2026-12-04). Not
    roundabouts: a bus can turn there but not wait (owner, 2026-11-30)."""
    f = CACHE / "parks.json"
    if not f.exists():
        park = _osm("multipolygons", "amenity = 'parking'").geometry
        m2 = shapely.area(shapely.transform(park.to_numpy(), lambda c: _m(c[:, 1], c[:, 0])))
        pts = park[m2 >= BIG_PARK_M2].representative_point()
        f.write_text(json.dumps([[p.y, p.x] for p in pts if boundary().contains(p)]))
    pl = [(x["lat"], x["lng"]) for x in places() if x["kind"] in REST_KINDS] + json.loads(f.read_text())
    pl = [(a, b) for a, b in pl if not any(abs(a - c) < 1e-4 and abs(b - d) < 1e-4 for c, d in NOT_RESTS)]  # within ~11 m
    return _m(*np.array(pl + list(NEW_RESTS)).T)


@lru_cache
def bases():
    """Per road node (roads()): minutes to the nearest rest place (rests()) and back, the empty run a route that ends
    there makes every round trip; and km from the nearest depot (a bus station: where buses sleep) and back, the empty
    run each bus makes a day. ponytail: every bus station is a depot; the operator's real depots would replace them."""
    R = roads()
    near = lambda P: np.unique(cKDTree(R["P"]).query(P)[1])
    both = lambda G, src: dijkstra(G.T, indices=src, min_only=True) + dijkstra(G, indices=src, min_only=True)
    depots = [(x["lat"], x["lng"]) for x in places() if x["kind"] == "bus_station"]
    return both(R["G"], near(rests())), both(R["K"], near(_m(*np.array(depots).T)))


@lru_cache
def districts():
    """Kelantan's districts (OSM admin level 6) with the key that matches KPM / MOH data."""
    f = CACHE / "districts.geojson"
    if not f.exists():
        d = _osm("multipolygons", "boundary = 'administrative' AND admin_level = '6'")
        f.write_text(d[d.representative_point().within(boundary())][["name", "geometry"]].to_json())
    d = gpd.read_file(f)
    return gpd.GeoDataFrame({"key": [ALIASES.get(_district(x), _district(x)) for x in d["name"]]}, geometry=d.geometry)


@lru_cache
def main_towns():
    """The main town of each district (jajahan): the OSM city or town that has its name. -> [[name, lat, lng]]"""
    f = CACHE / "towns.json"
    if not f.exists():
        g, keys = _osm("points", "place IN ('city', 'town')"), set(districts().key)
        f.write_text(json.dumps([[n, q.y, q.x] for n, q in zip(g["name"], g.geometry) if str(n).lower() in keys and boundary().contains(q)]))
    return json.loads(f.read_text())


@lru_cache
def district_numbers():
    """{"beds": {district: public hospital beds}, "pupils": {district: government-school pupils}}, Kelantan, latest year."""
    f = CACHE / "district_numbers.json"
    if not f.exists():
        def latest(url, value, keep):
            with urllib.request.urlopen(url) as r:
                rows = [x for x in csv.DictReader(io.TextIOWrapper(r, "utf-8"))
                        if x["state"] == "Kelantan" and x["district"] != "All Districts" and keep(x)]
            year, out = max(x["date"] for x in rows), defaultdict(float)
            for x in rows:
                if x["date"] == year:
                    k = _district(x["district"])
                    out[ALIASES.get(k, k)] += float(x[value])
            return dict(out), year[:4]

        beds, beds_year = latest(BEDS, "beds", lambda x: x["type"] in ("hospital_moh", "hospital_non_moh"))
        pupils, pupils_year = latest(PUPILS, "students", lambda x: x["sex"] == "both")
        f.write_text(json.dumps({"beds": beds, "beds_year": beds_year, "pupils": pupils, "pupils_year": pupils_year}))
    return json.loads(f.read_text())


def _quadkey_box(qk):
    """lat/lng box (south, west, north, east) of a Bing Maps quadkey tile."""
    x = y = 0
    for ch in qk:
        x, y = 2 * x + (int(ch) & 1), 2 * y + (int(ch) >> 1)
    n = 2 ** len(qk)
    lat = lambda t: float(np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * t / n)))))
    return lat(y + 1), x / n * 360 - 180, lat(y), (x + 1) / n * 360 - 180


@lru_cache
def buildings():
    """(lat, lng, m2) of every building in Kelantan as seen from space (Microsoft Global ML Building Footprints, ODbL):
    downloaded once (~55 MB), kept as centroids and roof areas."""
    f = CACHE / "buildings.npz"
    if not f.exists():
        with urllib.request.urlopen(BUILDINGS) as r:
            links = [x.split(",") for x in r.read().decode().splitlines() if x.startswith("Malaysia,")]
        lat, lng, m2 = [], [], []
        for _, qk, url, *_ in links:
            s, w, n, e = _quadkey_box(qk)
            if s < BOX[3] and n > BOX[1] and w < BOX[2] and e > BOX[0]:
                with urllib.request.urlopen(url) as r:
                    for line in gzip.open(r):
                        ring = np.asarray(json.loads(line)["geometry"]["coordinates"][0])[:-1]
                        x, y = (ring[:, 0] - ring[0, 0]) * 110_800, (ring[:, 1] - ring[0, 1]) * 110_570
                        m2.append(abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2)
                        lng.append(ring[:, 0].mean())
                        lat.append(ring[:, 1].mean())
        lat, lng, m2 = np.array(lat), np.array(lng), np.array(m2)
        inside = shapely.contains_xy(boundary(), lng, lat)
        np.savez_compressed(f, lat=lat[inside], lng=lng[inside], m2=m2[inside])
    d = np.load(f)
    return d["lat"], d["lng"], d["m2"]


@lru_cache
def people():
    """(lat, lng, people) where people live: each population hexagon's people shared by the buildings in it, by roof
    area, so homes sit where the satellite saw them. A hexagon with people but no building seen keeps its centre."""
    lat, lng, pop, _ = population()
    blat, blng, m2 = buildings()
    d, h = cKDTree(_m(lat, lng)).query(_m(blat, blng))
    ok = d < 600  # in a populated hexagon (corners ~460 m from the centre); other roofs are farms, factories, empty
    roof = np.bincount(h[ok], weights=m2[ok], minlength=len(pop))
    alone = roof == 0
    return (np.r_[blat[ok], lat[alone]], np.r_[blng[ok], lng[alone]],
            np.r_[pop[h[ok]] * m2[ok] / roof[h[ok]], pop[alone]])


@lru_cache
def _people_tree():
    lat, lng, ppl = people()
    return cKDTree(_m(lat, lng)), ppl


def _walk_min(metres):
    return np.minimum(metres / 1000 * WALK_MIN_PER_KM, WALK_CAP_MIN)


def _kmeans(X, w, k, fixed, iters=30, seed=0):
    """Weighted k-means. `fixed` centres (planner stops) never move but still claim the points around them."""
    rng = np.random.default_rng(seed)
    k = min(k, int((w > 0).sum()))
    C = np.vstack([fixed, X[rng.choice(len(X), k, replace=False, p=w / w.sum())]])
    for _ in range(iters):
        lab = cKDTree(C).query(X)[1]
        sw = np.bincount(lab, weights=w, minlength=len(C))
        move = sw > 0
        move[: len(fixed)] = False
        for dim in (0, 1):
            C[move, dim] = np.bincount(lab, weights=w * X[:, dim], minlength=len(C))[move] / sw[move]
    return C


@lru_cache
def jobs():
    """(metres (n, 2), jobs (n,)): buildings on OSM's commercial, retail and industrial land, by footprint (Microsoft,
    M2_PER_JOB): the formal jobs besides the places' own staff (JOBS_PER_TRIP). Cached."""
    f = CACHE / "jobs.npz"
    if not f.exists():
        lu = _osm("multipolygons", "landuse IN ('commercial', 'retail', 'industrial')")
        lu = lu[lu.intersects(boundary())]
        blat, blng, m2 = buildings()
        i, j = shapely.STRtree(lu.geometry.to_numpy()).query(shapely.points(blng, blat), predicate="within")
        i, first = np.unique(i, return_index=True)  # a building on two overlapping lots counts once
        per = np.array([M2_PER_JOB[x] for x in lu["landuse"].to_numpy()[j[first]]])
        np.savez_compressed(f, lat=blat[i], lng=blng[i], jobs=m2[i] / per)
    d = np.load(f)
    return _m(d["lat"], d["lng"]), d["jobs"]


@lru_cache
def zones():
    """Demand zones for the whole state, cached: (metres (Z, 2), people (Z,), minutes between them (Z, Z)). ZONES
    weighted k-means centres over where people live; minutes = the quickest road between their nearest road nodes plus
    the way to those roads at ACCESS_KMH; within a zone, its people's mean distance from its centre at ACCESS_KMH."""
    f = CACHE / "zones.npz"
    if not f.exists():
        blat, blng, ppl = people()
        P = _m(blat, blng)
        C = _kmeans(P, ppl, ZONES, np.zeros((0, 2)))
        C = C[np.bincount(cKDTree(C).query(P)[1], ppl, minlength=len(C)) > 0]
        z = cKDTree(C).query(P)[1]
        pop = np.bincount(z, ppl, minlength=len(C))
        R = roads()
        to_road, node = cKDTree(R["P"]).query(C)
        T = np.zeros((len(C), len(C)), np.float32)
        for a in range(0, len(C), 100):  # 100 at a time: a whole-state matrix per source would not fit in memory
            T[a:a + 100] = dijkstra(R["G"], indices=node[a:a + 100], limit=240)[:, node]
        T += (to_road / 1000 / ACCESS_KMH * 60)[:, None] + (to_road / 1000 / ACCESS_KMH * 60)[None]
        np.fill_diagonal(T, np.bincount(z, ppl * np.hypot(*(P - C[z]).T), minlength=len(C)) / pop / 1000 / ACCESS_KMH * 60)
        np.savez_compressed(f, xy=C, pop=pop, T=T)
    d = np.load(f)
    return d["xy"], d["pop"], d["T"]


def _gravity(T, prod, attr, minutes):
    """Out trips from each zone (prod) to zones by attr x exp(-beta x T), beta fitted (bisection) so that the mean trip
    takes `minutes`. -> (trips (Z, Z), beta)"""
    lo, hi, t = 1e-3, 2.0, np.where(np.isfinite(T), T, 0)
    for _ in range(30):
        beta = float(np.sqrt(lo * hi))
        W = attr[None] * np.exp(-beta * T)
        out = W * (prod / np.maximum(W.sum(1), 1e-30))[:, None]
        lo, hi = (beta, hi) if (out * t).sum() > minutes * out.sum() else (lo, beta)
    return out, beta


@lru_cache
def demand():
    """Person trips a day between demand zones (zones()), every purpose, there and back, by period of the day: (trips
    (periods, Z, Z), the part made by people without a vehicle (CAPTIVE), {purpose: beta}, trip ends a day at homes per
    zone, at each place (places()), at each job building (jobs())). Homes count the trips their people make and the trips
    that come to them (visits, the jobs at or near home). A purpose's out trips fall in each period (PERIODS) by its out
    shares, the trips back by its back shares."""
    zP, zpop, T = zones()
    Z, pl = len(zP), places()
    pz = cKDTree(zP).query(_m([x["lat"] for x in pl], [x["lng"] for x in pl]))[1]
    pull = np.array([x["trips"] for x in pl])
    kind = np.array([KINDS.get(x["kind"]) for x in pl], object)
    jP, jn = jobs()
    jz = cKDTree(zP).query(jP)[1]
    key = _district_keys(districts(), zP[:, 0] / 110_800, zP[:, 1] / 110_570)  # _m backwards
    pupils = district_numbers()["pupils"]
    share = {k: pupils[k] / zpop[key == k].sum() for k in set(key) if k in pupils}
    avg = sum(pupils.values()) / zpop.sum()
    trips, beta = np.zeros((2, len(PERIODS), Z, Z), np.float32), {}  # all trips, the captive part
    ends = np.zeros(Z), np.zeros(len(pl)), np.zeros(len(jn))  # homes, places, job buildings
    for name, (rate, minutes, outs, backs) in PURPOSES.items():
        if name == "work":  # doors: (zone of each, its pull, which trip ends it gets, their index there)
            prod = WORKERS * zpop
            doors = [(jz, jn, 2, np.arange(len(jn))), (pz, JOBS_PER_TRIP * pull, 1, np.arange(len(pl)))]
        else:
            prod = np.array([share.get(k, avg) for k in key]) * zpop if name == "school" else rate * zpop
            mine = np.flatnonzero(kind == name)
            doors = [(pz[mine], pull[mine], 1, mine)]
        near, total = NEAR_HOME.get(name, 0.0), sum(float(w.sum()) for _, w, _, _ in doors) or 1.0
        doors = [(z, (1 - near) * w / total, e, i) for z, w, e, i in doors]
        if near:
            doors.append((np.arange(Z), near * zpop / zpop.sum(), 0, np.arange(Z)))
        attr = np.zeros(Z)
        for z, w, _, _ in doors:
            np.add.at(attr, z, w)
        out, beta[name] = _gravity(T, prod, attr, minutes)
        for k, (a, b) in enumerate(zip(outs, backs)):
            x = a * out + b * out.T
            trips[0, k] += x
            trips[1, k] += CAPTIVE[name] * x
        ends[0][:] += 2 * out.sum(1)  # out and back home
        into = out.sum(0)
        for z, w, e, i in doors:
            np.add.at(ends[e], i, 2 * into[z] * w / np.maximum(attr[z], 1e-30))
    return trips[0], trips[1], beta, *ends


def road_stops(R, nodes, mids, bP, bpop, rad, bbox):
    """Road nodes for key stops on populated roads no stop of the graph is near: greedily the stop-able spot within rad
    (STOP_M) of the most people not yet near a key stop or a link stop, until a spot adds fewer than ROAD_STOP_PEOPLE."""
    served = np.r_[np.asarray(nodes, int), [v for m in mids.values() for v in m]].astype(int)
    un = np.flatnonzero(cKDTree(R["P"][served]).query(bP)[0] > rad)
    s, w, n, e = bbox
    cand = np.flatnonzero(R["stop_ok"] & (R["lat"] >= s) & (R["lat"] <= n) & (R["lng"] >= w) & (R["lng"] <= e))
    if not len(un) or not len(cand):
        return np.zeros(0, int)
    by = defaultdict(list)  # candidate -> the far-off buildings it would bring near
    for h, cs in zip(un, cKDTree(R["P"][cand]).query_ball_point(bP[un], rad[un])):
        for c in cs:
            by[c].append(h)
    by = {c: np.array(h) for c, h in by.items()}
    heap = [(-bpop[h].sum(), c) for c, h in by.items()]
    heapq.heapify(heap)
    done, out = np.zeros(len(bP), bool), []
    while heap:  # lazy greedy: a spot's gain only falls as others are picked
        _, c = heapq.heappop(heap)
        g = bpop[by[c]][~done[by[c]]].sum()
        if g < ROAD_STOP_PEOPLE:
            continue
        if heap and g < -heap[0][0]:
            heapq.heappush(heap, (-g, c))
            continue
        out.append(cand[c])
        done[by[c]] = True
    return np.array(out, int)


def sides(R, nodes):
    """Both sides of the road at each key stop, (K, 2) road nodes: itself and, where its road runs one way there (one
    carriageway of a dual road), the nearest node of the same road class within ACROSS_M that runs the other way. Itself twice
    on a two-way road, on a one-way street with no road back beside it, or where another key stop already has that node."""
    G, P = R["G"], R["P"]
    one = np.flatnonzero(G.minimum(G.T).getnnz(1) == 0)  # nodes no bus passes both ways
    to = G.indices[G.indptr[one]]  # the first node after each
    head = (P[to] - P[one]) / np.maximum(np.linalg.norm(P[to] - P[one], axis=1), 1e-9)[:, None]
    at, tree, out, taken = {int(v): i for i, v in enumerate(one)}, cKDTree(P[one]), np.column_stack([nodes, nodes]), set(map(int, nodes))
    for k, v in enumerate(nodes):
        if int(v) in at:
            dd, oo = tree.query(P[v], k=min(60, len(one)), distance_upper_bound=ACROSS_M)
            w = next((int(one[i]) for i in oo[np.isfinite(dd)] if head[i] @ head[at[int(v)]] < -0.8
                      and R["node_cls"][one[i]] == R["node_cls"][v] and int(one[i]) not in taken), None)
            if w is not None:
                out[k, 1] = w
                taken.add(w)
    return out


def build(bbox, n_stops=60, forced=(), locked=(), headways=HEADWAYS, max_buses=0, max_km=0.0, max_route_min=0.0, spots=None,
          budget_vh=0.0, budget_km=0.0, must_run=MUST_RUN):
    """Stop graph for bbox = (south, west, north, east).

    forced: planner stops [{"lat", "lng", "name", "demand"}], kept but moved to the nearest place a bus may stop.
    locked: planner routes, each a list of such stops; returned as stop-index routes in net["locked"].
    spots: road nodes for the AI's key stops (a design whose stops were moved, improve_stops); None = place them.
    budget_vh, budget_km: vehicle-hours and bus-km a day the routes may run, 0 = no limit (plan.md T-A3: equal
    resources with BAS.MY); must_run: per period, whether every route must run then (MUST_RUN).
    """
    R, (lat, lng, pop, year) = roads(), population()
    s, w, n, e = bbox
    inb = (lat >= s) & (lat <= n) & (lng >= w) & (lng <= e)
    hP, hpop = _m(lat[inb], lng[inb]), pop[inb]
    blat, blng, bppl = people()  # the same people at their buildings: walking, coverage and stop spots use these
    inb = (blat >= s) & (blat <= n) & (blng >= w) & (blng <= e)
    bP, bpop = _m(blat[inb], blng[inb]), bppl[inb]
    if hpop.sum() <= 0 or bpop.sum() <= 0:
        raise ValueError("nobody lives in this area")
    plin = np.array([s <= x["lat"] <= n and w <= x["lng"] <= e for x in places()])
    pl = [x for x, k in zip(places(), plin) if k]
    plP = _m([x["lat"] for x in pl], [x["lng"] for x in pl])
    planner = list(forced) + [x for r in locked for x in r]
    # Walkers: every trip end walks from its own door (demand()): homes by their zone's trip ends at homes, shared by the
    # people there; each place and each job building by its own trip ends. Before 2026-10-29 places counted by an
    # estimate from their pull and the one trip rate.
    dP, dpop, _ = zones()
    dod, dcap, beta, home_ends, place_ends, job_ends = demand()
    per_person = home_ends / np.maximum(dpop, 1e-9)
    jP, _ = jobs()
    jin = (jP >= _m([s], [w])[0]).all(1) & (jP <= _m([n], [e])[0]).all(1)
    wP = np.vstack([bP, np.reshape(plP, (-1, 2)), jP[jin]])
    wpop = np.r_[bpop * per_person[cKDTree(dP).query(bP)[1]], place_ends[plin], job_ends[jin]]

    # 1. Key stops: where the trips start and end. A planner's stop goes to the nearest road spot a bus may stop on; an
    # AI stop goes to the spot (of the 40 nearest within 1 km) where the people around it walk least, judged from their
    # homes and the doors of the places they go to, the way an engineer would pick it on site.
    C = _m([x["lat"] for x in planner], [x["lng"] for x in planner]).reshape(-1, 2)  # planner stops: fixed centres
    if spots is None:  # weighted by trip ends: residents' (their zone's, per person) and the places'
        C = _kmeans(np.vstack([hP, plP]), np.r_[hpop * per_person[cKDTree(dP).query(hP)[1]], place_ends[plin]], n_stops, C)
    cand = np.flatnonzero(R["stop_ok"])
    tree = cKDTree(R["P"][cand])
    snap, j = tree.query(C) if len(C) else (np.zeros(0), np.zeros(0, int))
    if spots is None:
        near = cKDTree(C).query(wP)[1]
        for c in range(len(planner), len(C)):
            dd, oo = tree.query(C[c], k=40, distance_upper_bound=1000)
            opts, mine = oo[np.isfinite(dd)], near == c
            if len(opts) > 1 and mine.any():
                walked = _walk_min(np.linalg.norm(wP[mine][:, None] - R["P"][cand[opts]][None], axis=2))
                j[c] = opts[int(np.argmin(wpop[mine] @ walked))]
    pick = np.r_[cand[j[: len(planner)]], cand[j[len(planner):]] if spots is None else np.asarray(spots, int)]
    if ECRL_ON:  # a key stop at each station in view, so a route can go there (whether one does is the AI's call):
        # homes and places alone put the nearest key stop 1.7 and 2.4 km off
        pick = np.r_[pick, cand[tree.query(plP[np.array([x["name"] in ECRL for x in pl], bool)])[1]]]
    # And one in the centre of each main town that has none within a walk, so that a bus can join it to the others (step 8):
    # placed by trips alone, the nearest key stop to Gua Musang's centre was 2.2 km off (2026-12-19).
    tP = [x[1:] for x in main_towns() if s <= x[1] <= n and w <= x[2] <= e]
    tP = _m([x for x, _ in tP], [x for _, x in tP]).reshape(-1, 2)
    pick = np.r_[pick, cand[tree.query(tP[cKDTree(R["P"][pick]).query(tP)[0] > STOP_M[1]])[1]]]
    nodes = pick[np.sort(np.unique(pick, return_index=True)[1])]
    K, N = len(nodes), len(R["lat"])
    zone_of = np.full(N, -1)
    zone_of[nodes] = np.arange(K)
    planner_zone = zone_of[pick[: len(planner)]]

    town = (hpop / 0.74)[cKDTree(hP).query(bP)[1]] >= TOWN_PER_KM2  # H3 hexagons: 0.74 km2

    def graph(nodes):
        """Steps 2-3 for these key stops -> (T, paths, mids, km, uturn, dead). A key stop is served in either direction, on a
        dual road by a stop on each side (sides()): every link starts and ends with the quicker one."""
        K, two = len(nodes), sides(R, nodes)
        zone_of = np.full(N, -1)
        zone_of[two] = np.arange(K)[:, None]
        # 2. Neighbouring key stops (their road catchments touch) and the road between them.
        _, _, src = dijkstra(R["G"], indices=np.unique(two), min_only=True, return_predecessors=True, limit=60)
        cell = np.where(src >= 0, zone_of[np.maximum(src, 0)], -1)
        cu, cv = cell[R["u"]], cell[R["v"]]
        ok = (cu >= 0) & (cv >= 0) & (cu != cv)
        nb = defaultdict(set)
        for a, b in np.unique(np.sort(np.column_stack([cu[ok], cv[ok]]), 1), axis=0):
            nb[a].add(b)
            nb[b].add(a)
        # A bus passes a key stop by one of the road links into it, its doors: that is the way it faces, and so the way it
        # leaves (turn_graph). at: every state that is a drive through a door, the plain link first. A route starts at a key
        # stop facing any way (its layover has the time to turn): state S + a.
        doors, S = [np.flatnonzero(np.isin(R["v"], x)).tolist() for x in two], len(R["link"])
        wide = max(map(len, doors))
        late = defaultdict(list)
        for i in range(len(R["u"]), S):
            late[R["link"][i]].append(i)
        deep = 1 + max(len(late[x]) for d in doors for x in d)
        at = np.array([[([x, *late[x]] + [x] * deep)[:deep] for x in (d * wide)[:wide]] for d in doors])
        off, E = [np.flatnonzero(np.isin(R["u"], x)) for x in two], R["E"]
        E = csr_matrix((np.r_[E.data, R["minutes"][np.concatenate(off)]], np.r_[E.indices, np.concatenate(off)],
                        np.r_[E.indptr, E.nnz + np.cumsum([len(x) for x in off])]), shape=(S + K,) * 2)
        into, out, way = np.full((K, K, wide), np.inf), np.full((K, wide, K), np.inf), {}  # minutes a -> each door of b; each
        for a in range(K):                                                                 # door of a -> b; the road nodes a -> b
            dist, pred = dijkstra(E, indices=[S + a, *doors[a]], return_predecessors=True, limit=120)
            into[a], out[a, : len(doors[a])] = dist[0][at].min(-1), dist[1:, at].min((2, 3))
            # Neighbours and neighbours-of-neighbours: a key stop on a side road must not force a detour into it.
            for b in {c for x in nb[a] | {a} for c in nb[x]} - {a}:
                if np.isfinite(into[a, b]).any():
                    x, pth = at[b].ravel()[np.argmin(dist[0][at[b]])], []
                    while x < S:
                        pth.append(R["v"][R["link"][x]])
                        x, last = pred[0, x], x
                    way[a, b] = np.array([*pth, R["u"][R["link"][last]]][::-1])
        T, paths = into.min(2), {}
        np.fill_diagonal(T, 0)
        for a, b in sorted(way):  # one road a link: the quicker way's, unless it passes another key stop (a-x-b is the real link)
            if a < b and (b, a) in way:  # a bus drives back too: over 120 min one way is no link
                pth = way[a, b] if T[a, b] <= T[b, a] + 1e-9 else way[b, a][::-1]
                if not (zone_of[pth[1:-1]] >= 0).any():
                    paths[a, b] = pth
        # Going a -> b -> c, the bus comes into b by the link's own road, the one the map draws, and leaves b the way it then
        # faces: the minutes that adds over the two links alone. From UTURN_FROM there and back it is a turn back at b, which
        # the AI avoids. A way round into b by its other end, as quick or not, is no part of the link and does not count.
        # So is every route the map draws out of b over the road it came in by (on a dual road: beside it) for 2 x ACROSS_M or
        # more, though a bus may drive through for less: a link has one road, and one of its two ways may go by another.
        exits, line, start = defaultdict(list), {}, {}  # key stop -> its neighbours; (a, b) -> the road; its first metres from a
        for (a, b), pth in paths.items():
            exits[a].append(b)
            exits[b].append(a)
            for k, q in (((a, b), pth), ((b, a), pth[::-1])):
                line[k] = shapely.LineString(R["P"][q])
                start[k] = shapely.line_interpolate_point(line[k], np.linspace(0, 2 * ACROSS_M, 7))
        uturn, same = {}, {}
        for b, ex in exits.items():
            more = out[b][into[ex, b].argmin(1)][:, ex] - T[b, ex][None]
            more = np.minimum(more, 60.0)  # no way on within the two hours looked at
            on = shapely.distance(np.array([start[b, x] for x in ex])[None], np.array([line[b, x] for x in ex])[:, None, None])
            on = (on < ACROSS_M).all(2) & (shapely.length([line[b, x] for x in ex]) > 2 * ACROSS_M)
            same[b] = on & on.T
            for i, j in zip(*np.nonzero((more + more.T >= UTURN_FROM) | same[b])):
                if i != j:
                    uturn[ex[i], b, ex[j]] = float(more[i, j])

        # 3. Intermediate stops along each link: on stop-able road, spaced by how many people live there.
        ptree, ppl = _people_tree()
        reg, mids, km = set(nodes.tolist()), {}, np.full((K, K), np.inf)
        for (a, b), pth in sorted(paths.items()):
            cum = np.r_[0, np.cumsum(np.hypot(*np.diff(R["P"][pth], axis=0).T))]  # metres; not R["K"]: pth may run up a one-way road
            km[a, b] = km[b, a] = cum[-1] / 1000
            nearby = np.array([ppl[ix].sum() for ix in ptree.query_ball_point(R["P"][pth], PEOPLE_NEAR_M)])
            last, mids[a, b] = 0.0, []
            for k in range(1, len(pth) - 1):
                v, gap = int(pth[k]), next(g for p_, g in SPACING_M if nearby[k] >= p_)
                if v in reg or (R["stop_ok"][v] and nearby[k] >= MIN_PEOPLE and cum[k] - last >= gap and cum[-1] - cum[k] >= gap / 2):
                    reg.add(v)
                    mids[a, b].append(v)
                    last = cum[k]
        # 3b. Dead ends: from b on the bus drives back over the road it came in by. Only where one of the two links is short, all
        # that sim._forks asks.
        dead = frozenset((ex[i], b, ex[j]) for b, ex in exits.items() for i, j in zip(*np.nonzero(same[b]))
                         if i != j and min(km[ex[i], b], km[b, ex[j]]) < FORK_KM)
        return T, paths, mids, km, uturn, dead

    T, paths, mids, km, uturn, dead = graph(nodes)
    # 2b. Road stops: a populated road no link comes near (a road beside a quicker one, e.g. Jalan Pintu Geng) gets key
    # stops, so links run along it; the graph is then drawn again. Not part of `spots`: the same spots give the same ones.
    extra = road_stops(R, nodes, mids, bP, bpop, np.where(town, *STOP_M), bbox)
    if len(extra):
        nodes = np.r_[nodes, extra]
        K = len(nodes)
        T, paths, mids, km, uturn, dead = graph(nodes)

    time, n_mid = np.full((K, K), np.inf), np.zeros((K, K), int)
    for (a, b), m in mids.items():
        time[a, b], time[b, a] = T[a, b] + DWELL_MIN * len(m), T[b, a] + DWELL_MIN * len(m)
        n_mid[a, b] = n_mid[b, a] = len(m)

    zP = R["P"][nodes]
    zpop = np.bincount(cKDTree(zP).query(bP)[1], weights=bpop, minlength=K)

    # 5. Walking: a trip end walks between the key stop and the home or the place's door (walkers wP, wpop), or the
    # nearest stop on a link that ends there once a bus stops on that link. walk[z] = minutes per trip end in zone z;
    # walk_save[z, x] = minutes less while link (z, x) has a stopping bus. ponytail: each walker counts only its nearest
    # link stop, so serving a second nearby link saves nothing more; a per-walker walk to the nearest served stop would
    # cost a KD-tree query per evaluation. Before 2026-10-10 only homes walked: a stop 1 km from a hospital cost nothing.
    wm, wz = cKDTree(zP).query(wP)
    walk = np.bincount(wz, weights=wpop * _walk_min(wm), minlength=K)
    walk_save, cand = np.zeros((K, K)), defaultdict(list)  # zone -> [(other end, stop)] on the links ending there
    for (a, b), ms in mids.items():
        for v in ms:
            cand[a].append((b, v))
            cand[b].append((a, v))
    for z, c in cand.items():
        h = np.flatnonzero(wz == z)
        if len(h):
            d, j = cKDTree(R["P"][[v for _, v in c]]).query(wP[h])
            np.add.at(walk_save[z], [c[i][0] for i in j], wpop[h] * np.maximum(_walk_min(wm[h]) - _walk_min(d), 0))
    res = np.maximum(np.bincount(wz, weights=wpop, minlength=K), 1e-9)
    walk, walk_save = walk / res, walk_save / res[:, None]

    # 4. Trips: the state's person trips (demand()) whose demand zones both lie in view, each zone's shared over the key stops
    # its trip ends (the walkers) are nearest to; a trip within one demand zone or one key stop's area is a walk or a local
    # hop, not a bus trip. Before 2026-12-20 a whole zone went to the stop nearest its centre: the ECRL station's trips to one
    # 494 m off, with a key stop at its door. ponytail: one share a zone for every purpose and period, so a stop's daily total
    # is right but its homes and its shops send trips to the same places; shares by purpose need demand() to keep them apart.
    # Who of them rides is sim.py's
    # (score v3). A planner stop's own "demand" (the trips a day it makes, e.g. a new housing estate) goes to and from the
    # residents around it as visits would; before 2026-10-29 it was read as residents.
    dz = np.flatnonzero((dP >= _m([s], [w])[0]).all(1) & (dP <= _m([n], [e])[0]).all(1))
    ends = np.r_[wpop, np.full(len(dP), 1e-9)]  # each centre counts a hair: a zone with no walker in view goes to its nearest stop
    M = csr_matrix((ends, (np.r_[wz, cKDTree(zP).query(dP)[1]], np.r_[cKDTree(dP).query(wP)[1], np.arange(len(dP))])), shape=(K, len(dP)))[:, dz]
    M = csr_matrix(M / M.sum(0))
    between = ~np.eye(len(dz), dtype=bool)
    od, cap = (np.stack([(M @ (M @ (x[np.ix_(dz, dz)] * between)).T).T for x in X]).astype(float) for X in (dod, dcap))  # per period
    od[:, np.arange(K), np.arange(K)] = cap[:, np.arange(K), np.arange(K)] = 0
    for z, d in zip(planner_zone[: len(forced)], [float(x.get("demand", 0)) for x in forced]):
        g = zpop * np.exp(-beta["other"] * np.where(np.isfinite(T[:, z]), T[:, z], np.inf))
        g[z] = 0
        g *= d / 2 / max(g.sum(), 1e-9)
        for k, (a, b) in enumerate(zip(*PURPOSES["other"][2:])):  # visits: there by its out shares, back by its back shares
            od[k, :, z] += a * g
            od[k, z, :] += b * g
            cap[k, :, z] += CAPTIVE["other"] * a * g
            cap[k, z, :] += CAPTIVE["other"] * b * g

    # 6. Coverage (score v3): a home is covered while any stop within STOP_M (400 m in town, 800 m rural) has a bus: a
    # key stop on a route, or a stop between key stops on a link a bus stops on. Homes with the same stops near form
    # one cell, so a design's coverage is one sparse product (sim._v3).
    links = sorted(mids)
    items = defaultdict(list)  # stop road node -> what puts a bus there: key stop z, or link K + l
    for z, v in enumerate(nodes):
        items[int(v)].append(z)
    for i, ab in enumerate(links):
        for v in mids[ab]:
            items[int(v)].append(K + i)
    sv = np.array(list(items))
    cells = defaultdict(float)
    for h, close in enumerate(cKDTree(R["P"][sv]).query_ball_point(bP, np.where(town, *STOP_M))):
        if close:
            cells[tuple(sorted({i for j in close for i in items[int(sv[j])]}))] += bpop[h]
    rows = np.repeat(np.arange(len(cells)), [len(c) for c in cells])
    cover_cells = csr_matrix((np.ones(len(rows)), (rows, np.concatenate([np.asarray(c, int) for c in cells] or [[]]))),
                             shape=(len(cells), K + len(links)))

    # 7. Route ends, hubs and depots (Phase 3): the empty run from each key stop to the nearest rest place and back, the
    # key stops at a bus or rail station (timed transfers), the empty run from the nearest depot and back.
    rest_min, depot_km = bases()
    rest_end = rest_min[nodes] <= REST_RUN
    at = lambda kinds: cKDTree(_m(*np.array([(x["lat"], x["lng"]) for x in places() if x["kind"] in kinds]).T)).query(zP)[0] <= REST_M

    p = Problem(time=time, od=od.sum(0), xy=np.column_stack([R["lng"][nodes], R["lat"][nodes]]), km=km, min_len=2, max_len=15,
                headways=tuple(headways), mids=n_mid, walk=walk, walk_save=walk_save, walk_weight=WALK_WEIGHT, vot=VOT_RM_H / 60, unserved_cost=UNSERVED_RM,
                transfer_min=TRANSFER_MIN, max_transfers=MAX_TRANSFERS, service_hours=sum(b - a for _, a, b in PERIODS),
                max_buses=max_buses, max_km=max_km, max_route_min=max_route_min, min_route_min=MIN_ROUTE_MIN, max_detour=MAX_DETOUR, uturn=uturn, dead=dead,
                od_captive=cap.sum(0), asc=_asc(), budget=max_buses or BUSES, cover_cells=cover_cells,
                cover_pop=np.array(list(cells.values())), cover_links=np.array(links, int).reshape(-1, 2),
                cover_weight=COVER_WEIGHT, min_cover=MIN_COVER * float(bpop.sum()), period_h=tuple(b - a for _, a, b in PERIODS), od_k=od, captive_k=cap,
                hubs=at(HUB_KINDS), rail=at(("rail",)), rest_min=rest_min[nodes], rest_end=rest_end, depot_km=depot_km[nodes])
    p.budget_vh, p.budget_km, p.must_run = float(budget_vh), float(budget_km), tuple(must_run)
    two = sides(R, nodes)  # a car turns round where a bus cannot: the quickest road, whatever way it faces
    road = dijkstra(R["G"], indices=two.ravel())[:, two].reshape(K, 2, K, 2).min((1, 3))
    p.drive = CAR_FACTOR * road + 2 * DRIVE_ACCESS_MIN

    # 8. The main towns in view (one a district), which the network must join (sim.apart): the key stops a person in the
    # town centre can walk to, so a bus has to enter the town (the nearest one within twice that where there is none).
    # Only towns that roads in view join.
    part = connected_components(csr_matrix(np.isfinite(time)), connection="strong")[1]
    near = {n: np.hypot(*(zP - _m([lat], [lng])).T) for n, lat, lng in main_towns()}
    near = {n: np.flatnonzero(d <= max(STOP_M[1], d.min())) for n, d in near.items() if d.min() <= 2 * STOP_M[1]}
    most = Counter(part[g[0]] for g in near.values()).most_common(1)
    near = {n: [int(x) for x in g if part[x] == most[0][0]] for n, g in near.items()}
    p.towns = tuple(tuple(g) for g in near.values() if g)
    if len(p.towns) > 1 and max_route_min:  # each town's quickest route to another, where that is over the cap (Jeli: 94 min)
        _, mins, on, _ = routes._joiners(replace(p, max_route_min=0.0))
        quick = [float(mins[x > 0].min(initial=np.inf)) for x in on]
        p.town_min = tuple(t if max_route_min < t < np.inf else 0.0 for t in quick)

    # Planner routes: consecutive locked stops joined by the quickest stop-graph path.
    _, pred = routes.quickest(p)
    lk, i = [], len(forced)
    for no, r in enumerate(locked, 1):
        z = planner_zone[i: i + len(r)].tolist()
        i += len(r)
        seq = [z[0]]
        for a, b in zip(z, z[1:]):
            if a != b:
                if pred[a, b] < 0:
                    raise ValueError(f"locked route {no}: no road in view joins two of its stops")
                seq += routes.path(pred, a, b)[1:]
        if len(seq) < 2:
            raise ValueError(f"locked route {no}: its stops are all at the same place")
        lk.append(seq)

    named = [x for x in pl if x["name"]]
    near = cKDTree(_m([x["lat"] for x in named], [x["lng"] for x in named])).query(zP)[1] if named else None
    names = []
    for z, v in enumerate(nodes):
        given = [x.get("name") for x, pz in zip(planner, planner_zone) if pz == z and x.get("name")]
        close = near is not None and np.hypot(*(zP[z] - _m([named[near[z]]["lat"]], [named[near[z]]["lng"]])[0])) < 300
        names.append(given[0] if given else named[near[z]]["name"] if close else _road(R["node_name"][v]) or f"Stop {z + 1}")
    net = {"nodes": nodes, "spots": [int(v) for v in pick[len(planner):]], "paths": paths, "mids": mids, "names": names,
           "locked": lk, "hP": bP, "hpop": bpop, "wP": wP, "wpop": wpop,
           "planner_snap_m": snap[: len(planner)].round().tolist(), "people": float(bpop.sum()), "dosm_year": year,
           "trips": float(od.sum())}
    return p, net


def _asc():
    """BUS_ASC as calib.py last fitted it on today's graph (cache/calibration.json), else the constant (plan.md T-A2)."""
    try:
        return float(json.loads((CACHE / "calibration.json").read_text())["asc"])
    except (FileNotFoundError, KeyError, ValueError):
        return BUS_ASC


def _road(name):
    """A road's name; an unnamed road is known by its number (OSM ref): "8" reads "Route 8"."""
    name = str(name)
    return f"Route {name}" if name.isdigit() else name


def describe(p, net, rs, express=None):
    """Map-ready routes (road geometry + stop sequence) and stops (name, road class, key or intermediate).
    express: sim metrics["express"], links where the route skips the stops between key stops."""
    R, nodes = roads(), net["nodes"]
    stops, out = {}, []

    def stop(v, z=None):
        if v not in stops:
            stops[v] = {"id": f"s{v}", "lat": round(float(R["lat"][v]), 6), "lng": round(float(R["lng"][v]), 6),
                        "name": net["names"][z] if z is not None else _road(R["node_name"][v]) or "Unnamed road",
                        "road": f"{R['node_cls'][v]} road", "key": z is not None, "routes": []}
        return stops[v]

    for i, r in enumerate(rs):
        seq, line = [stop(int(nodes[r[0]]), r[0])], []
        for k, (a, b) in enumerate(zip(r, r[1:])):
            pth, mid = net["paths"][min(a, b), max(a, b)], net["mids"][min(a, b), max(a, b)]
            if a > b:
                pth, mid = pth[::-1], mid[::-1]
            pts = np.column_stack([R["lat"][pth], R["lng"][pth]]).round(6).tolist()
            line += pts[1:] if line and line[-1] == pts[0] else pts  # a dual road's two sides are two points
            seq += [stop(int(v)) for v in mid if not (express and express[i][k])] + [stop(int(nodes[b]), b)]
        for x in seq:
            if i not in x["routes"]:
                x["routes"].append(i)
        out.append({"stops": [x["id"] for x in seq], "path": line})
    served = np.array([[s["lat"], s["lng"]] for s in stops.values()]).reshape(-1, 2)
    near = cKDTree(_m(served[:, 0], served[:, 1])).query(net["hP"])[0] if len(served) else np.inf
    covered = float(net["hpop"][near <= WALK_M].sum() / net["people"])
    return {"routes": out, "stops": list(stops.values()), "coverage": covered}


def _repair(p, rs):
    """Routes kept running after a key stop moved: a link that no longer exists becomes the quickest path round it; a
    route cut where it would come back to one of its own stops."""
    D, pred = routes.quickest(p)
    out = []
    for r in rs:
        seq = [r[0]]
        for b in r[1:]:  # from the last stop kept: a stop the move cut off is skipped, not joined to the next one
            a = seq[-1]
            if np.isfinite(p.time[a, b]):
                seq.append(b)
            elif np.isfinite(D[a, b]):
                seq += routes.path(pred, a, b)[1:]
        keep = []
        for x in seq:
            if x in keep:
                break
            keep.append(x)
        keep = routes.trim(p, routes.unturn(p, keep))
        if len(keep) >= 2:
            out.append(keep)
    return out


def improve_stops(make, spots, rs, n_routes, stop=lambda: False, seconds=10.0, tries=3):
    """An engineer revising a design on site: move one AI key stop onto another road within 1 km (the best spot for its
    people's walk on each of the `tries` nearest such roads), re-plan the routes around it, keep the move if the whole
    network breaks fewer rules or gets cheaper (routes.rank): a main road may be worth a longer walk, a side road the
    other way round. A move that loses a route or a main town to join is not kept. A pass tries every
    AI stop, the one whose people walk most first; passes repeat until one keeps nothing (or stop() is true).
    make(spots) -> (p, net) builds the design for those spots, ValueError: they do not work (a locked route is cut); rs are its routes without the planner's locked ones.
    Yields (score, spots, routes, p, net, kept) after every try. ponytail: a full rebuild per try (~3 s for the whole
    state); an incremental rebuild of the moved stop's links would be faster."""
    import rl  # here: rl imports this module

    R = roads()
    cand = np.flatnonzero(R["stop_ok"])
    tree = cKDTree(R["P"][cand])
    spots, rs = [int(v) for v in spots], [list(r) for r in rs]
    p, net = make(spots)
    best = routes.rank(p, net["locked"], rs)

    def catchments():  # which key stop each home or place door walks to, and how long its people walk
        zm, zone = cKDTree(R["P"][net["nodes"]]).query(net["wP"])
        return zone, np.bincount(zone, weights=net["wpop"] * _walk_min(zm), minlength=len(net["nodes"]))

    while True:
        moved = False
        zone, burden = catchments()
        pos = {int(v): z for z, v in enumerate(net["nodes"])}
        for v in sorted((v for v in spots if v in pos), key=lambda v: -burden[pos[v]]):  # each AI stop once per pass
            i, z = spots.index(v), int(np.flatnonzero(net["nodes"] == v)[0])
            mine, used = zone == z, set(int(x) for x in net["nodes"])
            dd, oo = tree.query(R["P"][v], k=40, distance_upper_bound=1000)
            opts = [int(x) for x in cand[oo[np.isfinite(dd)]] if int(x) not in used]
            if not opts or not mine.any():
                continue
            walked = net["wpop"][mine] @ _walk_min(np.linalg.norm(net["wP"][mine][:, None] - R["P"][opts][None], axis=2))
            road, picks = lambda x: (str(R["node_name"][x]), str(R["node_cls"][x])), {}
            for x in np.argsort(walked):  # the stop already has the best spot on its own road: try the other roads
                if road(opts[x]) != road(v):
                    picks.setdefault(road(opts[x]), opts[x])
            for c in list(picks.values())[:tries]:
                if stop():
                    return
                trial = spots[:i] + [c] + spots[i + 1:]
                try:
                    p2, net2 = make(trial)
                except ValueError:
                    continue
                if not np.array_equal(net2["nodes"], np.where(net["nodes"] == v, c, net["nodes"])):
                    continue  # the move merged stops: their numbers no longer match the routes
                if len(p2.towns) < len(p.towns):
                    continue  # no stop near a main town any more: the rule to join it would be gone
                rs2 = _repair(p2, rs)
                s2 = routes.rank(p2, net2["locked"], rs2)
                if s2 >= best and s2[-1] < 1.02 * best[-1]:  # close: re-plan the routes around the moved stop before judging
                    try:
                        seeds = [rs2] + rl.samples(p2, n_routes, 4, net2["locked"])
                    except (FileNotFoundError, ValueError):  # no trained policy, or no legal route for it to draw
                        seeds = [rs2]
                    rs2 = routes.ga(p2, n_routes, net2["locked"], seconds, seeds=seeds)[len(net2["locked"]):]
                    s2 = routes.rank(p2, net2["locked"], rs2)
                kept = s2 < best and len(rs2) >= len(rs)
                if kept:
                    best, spots, rs, p, net, moved = s2, trial, rs2, p2, net2, True
                    zone, burden = catchments()  # homes now walk to the moved stop
                yield best[-1], spots, rs, p, net, kept
                if kept:
                    break
        if not moved:
            return


if __name__ == "__main__":
    import time as clock

    cut = np.full((3, 3), np.inf)
    cut[1, 2] = cut[2, 1] = 2.0  # stop 0 cut off from 1 and 2 (a moved stop split the road network)
    assert _repair(Problem(time=cut, od=np.ones((3, 3)), xy=np.zeros((3, 2))), [[0, 1, 2], [1, 2, 0]]) == [[1, 2]]

    t = clock.time()
    R, (lat, lng, pop, year) = roads(), population()
    print(f"roads: {len(R['lat'])} nodes, {len(R['u'])} edges, {R['stop_ok'].sum()} stop-able; "
          f"people: {pop.sum():,.0f} (DOSM {year}); places: {len(places())}; {clock.time() - t:.0f}s")
    assert 1.5e6 < pop.sum() < 2.5e6, "Kelantan has ~1.9 million people"
    assert not R["stop_ok"][np.isin(R["node_cls"], ["motorway", "motorway_link"])].any(), "never stop on an expressway"
    blat, blng, bppl = people()
    print(f"buildings: {len(buildings()[0]):,} seen from space; people placed on {len(bppl):,} points")
    assert abs(bppl.sum() - pop.sum()) < 1, "placing people on buildings keeps every person"
    hosp = sorted(x["trips"] for x in places() if x["kind"] == "hospital")
    assert hosp[-1] > 5 * hosp[0], "hospitals differ by their district's real beds"
    size = {x["name"]: x["trips"] for x in places() if x["kind"] == "mall"}
    assert size["AEON Mall Kota Bharu"] > 5 * size["Bazar Tuan Padang"], "malls differ by their footprint"
    kinds = Counter(x["kind"] for x in places())
    raw = Counter(x["kind"] for x in json.loads((CACHE / "places.json").read_text()))
    assert raw["bus_station"] - kinds["bus_station"] == len(NOT_STATIONS), (raw["bus_station"], kinds["bus_station"])
    n = len(rests())  # writes parks.json on a fresh cache
    osm = sum(kinds[k] for k in REST_KINDS) + len(json.loads((CACHE / "parks.json").read_text()))
    assert n == osm - len(NOT_RESTS) + len(NEW_RESTS), (n, osm)  # each entry drops exactly one
    assert kinds["rail"] >= 20 and kinds["airport"] >= 1 and kinds["gateway"] == len(GATEWAYS), kinds
    assert {x["name"]: (x["lat"], x["lng"]) for x in places() if x["name"] in DOORS} == DOORS, "the airport is its terminal"
    ecrl = [x["trips"] for x in places() if x["name"] in ECRL]
    assert ecrl == ([float(t) for *_, t in ECRL.values()] if ECRL_ON else []), "the ECRL stations unless LAJU_ECRL=0"
    assert all(abs(sum(o) - 1) < 1e-9 and abs(sum(b) - 1) < 1e-9 and len(o) == len(b) == len(PERIODS)
               for _, _, o, b in PURPOSES.values()), "period shares"
    assert sorted(x[0].lower() for x in main_towns()) == sorted(districts().key), "one main town a district (jajahan)"
    dP, dpop, T = zones()
    trips, captive, beta, *_ = demand()
    trips = trips.sum(0)  # the day's, all periods
    far = float(trips[T > 30].sum() / trips.sum())
    print(f"demand: {len(dP)} zones, {trips.sum():,.0f} person trips a day ({trips.sum() / dpop.sum():.1f} per person), "
          f"{far:.0%} over a 30-min drive; beta per purpose {({k: round(v, 3) for k, v in beta.items()})}; places {dict(kinds)}")
    assert far < 0.25, "trips stay mostly short (63% took over a 30-min drive before 2026-10-29)"

    # A dual road's stop is a pair: Jalan Tuan Guru Nik Abdul Aziz, where every bus back had to loop round (2026-12-19).
    v = np.flatnonzero(R["stop_ok"])[cKDTree(R["P"][R["stop_ok"]]).query(_m([6.1020], [102.2400]))[1]]
    one, other = sides(R, v)[0]
    back = lambda x: R["G"][x].indices[0]
    assert one != other and np.hypot(*(R["P"][one] - R["P"][other])) <= ACROSS_M, (one, other)
    assert (R["P"][back(one)] - R["P"][one]) @ (R["P"][back(other)] - R["P"][other]) < 0, "the pair runs both ways"
    two = sides(R, np.array([one, other]))
    assert two[0, 1] != other and two[1, 1] != one and two[0, 1] != two[1, 1], "two key stops never share a side"
    street = np.flatnonzero(R["stop_ok"] & (R["G"].minimum(R["G"].T).getnnz(1) == 2))[:5]
    assert (sides(R, street) == street[:, None]).all(), "a two-way road's stop serves both directions itself"

    # The whole state with fresh key stops, as the website and the training make it: every main town is on the map, and legal
    # routes join them all (2026-12-19: only maps with an old design's key stops were tried, and the first real design cut off two).
    w, s, e, n = boundary().bounds
    p, net = build((s, w, n, e), n_stops=60, max_route_min=90.0)
    bad = evaluate(p, routes.backbone(p))["violations"]
    assert len(p.towns) == len(main_towns()) and not any(bad[x] for x in ("towns", "short", "forks", "cap", "ends")), (len(p.towns), bad)
    print(f"whole state: {len(p.od)} key stops, {len(p.towns)} main towns, joined by {len(routes.backbone(p))} routes")
    door, booked = cKDTree(R["P"][net["nodes"]]), p.od.sum(0) + p.od.sum(1)  # trips start and end at the stop nearest the door
    for x, t in zip(places(), demand()[4]):
        if x["name"] in ECRL or x["name"] == "AEON Mall Kota Bharu":
            assert booked[door.query(_m([x["lat"]], [x["lng"]])[0])[1]] > 0.8 * t, (x["name"], "its trips are booked at another stop")

    forced = [{"lat": 6.1254, "lng": 102.2386, "name": "Kota Bharu Centre", "demand": 5000}]
    arms = [{"lat": 6.1086, "lng": 102.2312, "name": "AEON Mall"}, {"lat": 6.1122, "lng": 102.2311, "name": "Kolej Poly-Tech MARA"}]
    p, net = build((6.0, 102.15, 6.2, 102.35), n_stops=30, forced=forced + arms, locked=[forced + [{"lat": 6.099, "lng": 102.283}]])
    assert _forks(p, [1, 2, 0]) == 1 and not _forks(p, net["locked"][0]), "AEON and KPTM: two arms of one junction (2026-12-19)"
    assert net["names"][0] == "Kota Bharu Centre" and net["planner_snap_m"][0] < 500
    a, b = np.array(sorted(net["mids"])).T  # no bus is quicker than the road itself; where a turn is not allowed it is slower
    more = np.r_[p.time[a, b], p.time[b, a]] - DWELL_MIN * np.tile(p.mids[a, b], 2) - (np.r_[p.drive[a, b], p.drive[b, a]] - 2 * DRIVE_ACCESS_MIN) / CAR_FACTOR
    assert more.min() > -1e-6 and more.max() > 0.1, (more.min(), more.max())
    turn = np.array([p.uturn[a, b, c] + p.uturn[c, b, a] for a, b, c in p.uturn])
    print(f"turn backs: {len(turn)} ways through a key stop, {np.median(turn):.1f} minutes there and back at the median")
    assert min(p.uturn.values()) > -1e-6 and (turn >= UTURN_FROM).any(), "a turn back never saves time"
    assert net["locked"][0][0] == 0 and len(net["locked"][0]) >= 2 and routes.valid(p, net["locked"])
    rs = routes.ga(p, 6, locked=net["locked"], seconds=5)
    d = describe(p, net, rs)
    on_road = {f"s{v}" for v in np.flatnonzero(R["stop_ok"])}
    assert all(s["id"] in on_road for s in d["stops"]), "every stop is on a road where buses may stop"
    m = evaluate(p, rs, detail=True)
    print(f"Kota Bharu: {len(p.od)} key stops, {len(d['stops'])} stops, {net['trips']:,.0f} trips/day, "
          f"coverage {d['coverage']:.0%}, ATT {m['att']:.1f} min, fleet {m['fleet']}, unserved {m['unserved']:.1%}")
