import dataclasses
import json
import re
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import shapely
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

import experiments
import export
import kelantan
import routes
import sim
from sim import HEADWAYS, SCORE_VERSION, evaluate, explain, match

RESULTS = Path(__file__).resolve().parent.parent / "results"
RL_PROGRESS = Path(__file__).resolve().parent / "models" / "route_gnn.json"  # written by rl.train while the AI trains
RL_LIVE = Path(tempfile.gettempdir()) / "laju-rl-live.json"  # rl.train: its design of the Kelantan network right now
KELANTAN = (4.5, 101.3, 6.3, 102.7)  # south, west, north, east
CHECKPOINT_S = 60  # a training run is saved this often (and when paused): a crash loses at most this much
AI_EVERY_S = 600  # Train adds fresh designs from the deep-RL policy this often: the run gains what the AI learns meanwhile
app = FastAPI(title="LAJU engine")
jobs = {}  # run id -> {"thread", "stop", "train", "output", "error"?}: trainings started by this process
start_lock = threading.Lock()  # held while a button looks at what is working and starts, and while it writes its result into a run
busy = Counter()  # what works besides the trainings: "design", "range", ("simulate", run id)
RANGE = "a range check is running, try again in a few minutes"  # it moves sim's demand constants: a plan would be scored wrong


def _training(rid=None):
    """Is this run training (None: is any)?"""
    return any(j["thread"].is_alive() for i, j in list(jobs.items()) if rid in (None, i))


@contextmanager
def _claim(what, refuse):
    """A button at work. refuse() says why it may not start now, or gives None; it is asked and `what` is claimed in one step,
    so that no other button starts in between."""
    with start_lock:
        if why := refuse():
            raise HTTPException(409, why)
        busy[what] += 1
    try:
        yield
    finally:
        with start_lock:
            busy[what] -= 1


def _attach(f, what, value):
    """Write one result into a run as it is on disk now: another button may have saved since this one read it."""
    with start_lock:
        d = json.loads(f.read_text())
        d["output"][what] = value
        _save(f, d)
    return value


class Stop(BaseModel):
    lat: float = Field(ge=KELANTAN[0], le=KELANTAN[2])
    lng: float = Field(ge=KELANTAN[1], le=KELANTAN[3])
    name: str = Field("", max_length=100)
    demand: float = Field(0, ge=0, le=1_000_000)


Headway = Annotated[float, Field(ge=2, le=120)]


class DesignRequest(BaseModel):
    name: str = Field("", max_length=100)
    bbox: tuple[float, float, float, float]  # south, west, north, east: the planner's map view
    n_routes: int = Field(6, ge=0, le=60)  # 0 = the AI picks 8-40 (rl+ga only, T-F1 step 4)
    n_stops: int = Field(60, ge=5, le=150)  # key stops the AI places
    optimizer: Literal["baseline", "ga", "rl", "rl+ga"] = "ga"
    seconds: float = Field(20, ge=1, le=600)
    headways: tuple[Headway, Headway, Headway] = HEADWAYS  # shuttle, local, inter-town: a bus at least this often
    max_buses: int = Field(0, ge=0, le=5000)
    max_km: float = Field(0, ge=0, le=10_000)
    max_vh: float = Field(0, ge=0, le=100_000)  # vehicle-hours a day the routes may run, 0 = no limit (plan.md T-A3)
    max_bus_km: float = Field(0, ge=0, le=1_000_000)  # bus-km a day, 0 = no limit: with max_vh, BAS.MY's = equal resources
    rider_value: float = Field(0, ge=0, le=1000)  # RM a day a rider is worth: > 0 = price mode (sim.Problem.rider_value, T-F1)
    max_route_min: float = Field(90, ge=0, le=600)  # longest one-way trip of a route, 0 = no limit
    forced: list[Stop] = Field([], max_length=200)
    locked: list[list[Stop]] = Field([], max_length=60)
    spots: list[int] = Field([], max_length=200)  # road nodes of the AI's key stops once "Move stops" moved them; [] = AI places


def _path(rid):
    f = RESULTS / f"{rid}.json"
    if not re.fullmatch(r"run-\d{8}-\d{6}-\d{6}", rid) or not f.exists():
        raise HTTPException(404, "no such run")
    return f


def _save(f, d):
    """Write a run all or nothing: an engine stopped mid-save never leaves a broken file."""
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    for attempt in range(5):
        try:
            return tmp.replace(f)
        except PermissionError:  # Windows: a reader or OneDrive holds the file for a moment
            if attempt == 4:
                raise
            time.sleep(0.2 * 2 ** attempt)


def _run_named(name):
    """The newest saved run of that name (its whole file: input, output), or None."""
    return next((d for d in (json.loads(f.read_text()) for f in sorted(RESULTS.glob("run-*.json"), reverse=True))
                 if d["input"]["name"] == name), None)


def _problem(req):
    """The stop graph for a request: (sim.Problem, drawing data, number of routes, locked routes)."""
    s, w, n, e = req.bbox
    bbox = (max(s, KELANTAN[0]), max(w, KELANTAN[1]), min(n, KELANTAN[2]), min(e, KELANTAN[3]))
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise HTTPException(422, "the map view is outside Kelantan")
    if not all(0 <= v < len(kelantan.roads()["lat"]) for v in req.spots):
        raise HTTPException(422, "unknown stop spot")
    try:
        p, net = kelantan.build(bbox, req.n_stops, [x.model_dump() for x in req.forced],
                                [[x.model_dump() for x in r] for r in req.locked], req.headways, req.max_buses, req.max_km,
                                req.max_route_min, req.spots or None, req.max_vh, req.max_bus_km)
    except (ValueError, FileNotFoundError) as err:
        raise HTTPException(422, str(err))
    if req.rider_value:
        p = dataclasses.replace(p, rider_value=req.rider_value)  # a copy: kelantan.build may be cached
    return p, net, req.n_routes and max(req.n_routes, len(req.locked)), net["locked"]


def _routes(d, p, net, lk):
    """A saved run's free routes as key-stop indices on today's stop graph; routes it no longer allows are dropped."""
    key = {int(v): z for z, v in enumerate(net["nodes"])}
    now = [[key[int(s[1:])] for s in r["stops"] if int(s[1:]) in key] for r in d["output"]["routes"]][len(lk):]
    if any(not np.isfinite(p.time[a, b]) for r in now for a, b in zip(r, r[1:])):  # stops no longer neighbours (a road
        _, pred = routes.quickest(p)  # stop came between them, kelantan.road_stops): joined the quickest way, as locked
        now = [r[:1] + [x for a, b in zip(r, r[1:]) for x in (routes.path(pred, a, b)[1:] if pred[a, b] >= 0 else [b])]
               for r in now]
    return [r for r in now if len(r) >= p.min_len and len(set(r)) == len(r) and all(np.isfinite(p.time[a, b])
                                                                                   for a, b in zip(r, r[1:]))]


def _output(p, net, rs, req, why=True):
    """A design as the website shows it; why: also why each route exists (sim.explain: one evaluation per route, so
    training leaves it out of every improvement and adds it when paused)."""
    m = evaluate(p, rs, detail=True)
    nm = net["names"]
    out = {"why": [w | {"pairs": [[nm[a], nm[b], k] for a, b, k in w["pairs"]], "only": [nm[s] for s in w["only"]]}
                   for w in explain(p, rs, m)]} if why and "route_boardings" in m else {}
    m.pop("pairs", None)
    return out | kelantan.describe(p, net, rs, m.get("express")) | {
        "metrics": m, "score_version": SCORE_VERSION,
        "headways": list(req.headways), "max_route_min": req.max_route_min, "service_hours": p.service_hours,
        "periods": [list(x) for x in kelantan.PERIODS],  # (name, from, to hour): metrics["periods"] has a headway for each
        "people": net["people"], "trips": net["trips"], "dosm_year": net["dosm_year"],
        "planner_snap_m": net["planner_snap_m"],
        "model": {"lat": p.xy[:, 1].round(6).tolist(), "lng": p.xy[:, 0].round(6).tolist(), "od": p.od.round(2).tolist()},
    }


@app.get("/rl/training")
def rl_training(live: int = 0):
    """The deep-RL designer's own training (python rl.py <minutes>): best cost vs the baseline on maps it never trains on,
    and its design of the Kelantan network right now, when that is not the frame number `live` the website already has."""
    try:
        d = json.loads(RL_PROGRESS.read_text())
    except (FileNotFoundError, PermissionError, ValueError):
        d = {"running": False, "history": [], "updated": 0}
    try:
        v = json.loads(RL_LIVE.read_text())
        d["live"] = v if v["n"] != live else {"n": v["n"]}
    except (FileNotFoundError, PermissionError, ValueError):
        pass
    return d | {"running": d["running"] and time.time() - d["updated"] < 300}  # a killed training stops counting as running


@app.get("/kelantan")
def boundary():
    return json.loads(shapely.to_geojson(kelantan.boundary().simplify(0.002)))


@app.get("/basmy")
def basmy():
    """BAS.MY's 16 routes as they really run: official stops, roads traced from the GPS log (basmy_map.web)."""
    import basmy_map

    return basmy_map.web()


@lru_cache
def _route_codes():
    import gps

    return {k: v[0] for k, v in gps.timetable().items()}  # trip prefix "249_1" -> "D32"


@app.get("/basmy/live")
def basmy_live(minutes: float = 5):
    """Each BAS.MY bus's latest position in today's GPS log (gps.py adds one every 30 s), if under `minutes` old, with
    its route code (None: the bus sends no trip number). No buses when the logger is off."""
    import csv

    import gps

    f, now = gps.OUT / f"{date.today()}.csv", datetime.now()
    last = {}
    if f.exists():
        with open(f, newline="") as h:
            last = {r["bus"]: r for r in csv.DictReader(h)}
    codes = _route_codes()
    return {"time": now.isoformat(timespec="seconds"), "buses": [
        {"bus": b, "lat": float(r["lat"]), "lng": float(r["lng"]), "time": r["time"], "trip": r["trip"],
         "route": codes.get("_".join(r["trip"].split("_")[:2]))}
        for b, r in last.items() if r["time"] and (now - datetime.fromisoformat(r["time"])).total_seconds() < minutes * 60]}


@app.get("/budget")
def budget():
    """The Budget page's numbers, calculated beforehand (budget.py). current: the score version of today's code; when it is not
    the file's, the page says so."""
    f = RESULTS / "budget.json"
    if not f.exists():
        raise HTTPException(404, "the budget graphs are not calculated yet: run engine/budget.py")
    return json.loads(f.read_text()) | {"current": SCORE_VERSION}


@app.get("/budget/{n}")
def budget_design(n: int):
    """The LAJU network behind point n of the Budget page's graphs, drawn as a saved design is."""
    f = RESULTS / "budget" / budget()["score_version"] / f"net-{n}.json"
    if not f.exists():
        raise HTTPException(404, "no such budget design")
    return json.loads(f.read_text())


@app.post("/design")
@_claim("design", lambda: RANGE if busy["range"] else None)
def design(req: DesignRequest):
    t0, e0 = time.time(), sim.EVALS
    if not req.n_routes and req.optimizer != "rl+ga":  # checked before the map is built (k == 0 exactly when n_routes is 0)
        raise HTTPException(422, "n_routes 0 (the AI picks the count) needs rl+ga")
    p, net, k, lk = _problem(req)
    pl = routes.pool(p, lk) if req.optimizer == "ga" else None  # T-B3; None under 3 GB free
    try:
        if req.optimizer == "baseline":
            rs = routes.baseline(p, k, lk)
        elif req.optimizer == "ga":
            rs = routes.ga(p, k, lk, seconds=req.seconds, pool=pl)
        else:
            import rl

            if req.optimizer == "rl":
                rs = rl.design(p, k, lk, req.seconds)
            else:
                import search

                rs = search.design(p, k, lk, req.seconds)
    except (ValueError, FileNotFoundError) as err:
        raise HTTPException(422, str(err))
    finally:
        if pl:
            pl.terminate()
    out = _output(p, net, rs, req)
    RESULTS.mkdir(exist_ok=True)
    rid = f"run-{datetime.now():%Y%m%d-%H%M%S-%f}"
    m = out["metrics"]
    exp = experiments.record("design", req.model_dump(), {"run": rid} | {x: m.get(x) for x in (
        "score", "riders", "boardings", "covered", "fleet", "fleet_k", "bus_km_day", "vh_day", "over")},
        seeds={"ga": 0, "policy": 0}, evals=sim.EVALS - e0, start=t0)  # ponytail: evals include a Train thread's meanwhile
    _save(RESULTS / f"{rid}.json", {"input": req.model_dump(), "output": out, "exp": exp.stem})
    return {"id": rid, **out}


@app.get("/runs")
def runs():
    out = []
    for f in sorted(RESULTS.glob("run-*.json"), reverse=True):
        d = json.loads(f.read_text())
        m, r = d["output"]["metrics"], d["output"].get("robust")
        out.append({"id": f.stem, "name": d["input"]["name"], "optimizer": d["input"]["optimizer"],
                    "routes": len(d["output"]["routes"]), "stops": len(d["output"]["stops"]),
                    "coverage": d["output"]["coverage"], "trained_s": d.get("train", {}).get("seconds", 0),
                    "training": f.stem in jobs and jobs[f.stem]["thread"].is_alive()}
                   | {k: m[k] for k in ("score", "att", "unserved", "d0", "fleet", "total_km")}
                   | {k: m.get(k) for k in ("riders", "covered")}  # score v3 runs only
                   | {"robust": {k: r[k] for k in ("default", "low", "high")} if r else None})
    return out


@app.get("/runs/{rid}")
def run(rid: str):
    return json.loads(_path(rid).read_text())


@app.get("/runs/{rid}/geojson")
def run_geojson(rid: str):
    body = json.dumps(export.geojson(run(rid)["output"]))
    return Response(body, media_type="application/geo+json", headers={"Content-Disposition": f'attachment; filename="{rid}.geojson"'})


@app.get("/runs/{rid}/gtfs")
def run_gtfs(rid: str):
    body = export.gtfs(run(rid)["output"], rid)
    return Response(body, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{rid}-gtfs.zip"'})


@app.post("/runs/{rid}/simulate")
def simulate(rid: str, scale: float = 1.0):
    import traffic

    if not 0 < scale <= 10:
        raise HTTPException(422, "scale must be in (0, 10]")
    with _claim(("simulate", rid), lambda: "pause training first: its next save would overwrite the simulation" if _training(rid) else None):
        f = _path(rid)
        return _attach(f, "sumo", traffic.simulate(json.loads(f.read_text())["output"], scale))


@app.post("/runs/{rid}/robust")
@_claim("range", lambda: "pause training first" if _training() else "a range check is already running" if busy["range"]
        else "a design is being made, try again when it is done" if busy["design"] else None)
def robust_range(rid: str):
    """The run's gain over BAS.MY today in the 27 demand scenarios (as results/robust-e2.py), saved in the run."""
    # experiments.scenarios changes sim.THETA / sim.WAIT_WEIGHT while it runs: nothing else may score at the same time
    import exam

    f = _path(rid)
    d = json.loads(f.read_text())
    if "timetable" in d:
        raise HTTPException(422, "BAS.MY today is the base of every scenario")
    p, net, _, lk = _problem(DesignRequest(**d["input"]))
    rs = lk + _routes(d, p, net, lk)
    bp, _, brs, heads, _, _, _ = exam.load("BAS.MY today")
    out = experiments.scenarios((bp, brs, heads), [(d["input"]["name"] or rid, p, rs)])
    j = experiments.SCENARIOS.index((sim.THETA, sim.WAIT_WEIGHT, 1.0))
    g = (np.array(out["riders"][0]) / np.array(out["base_riders"])).round(3).tolist()  # gain over BAS.MY per scenario
    return _attach(f, "robust", {"default": g[j], "low": min(g), "high": max(g), "riders": out["riders"][0],
                                 "violation": out["violation"][0], "base_riders": out["base_riders"],
                                 "scenarios": out["scenarios"], "date": date.today().isoformat(), "score_version": SCORE_VERSION})


def _ai(p, net, k, lk, seed):
    """GA seeds from the deep-RL designer: 16 route sets from its saved policy, new ones for each seed, plus the best
    design python rl.py has drawn live for this map while it trains (RL_LIVE: the Kelantan network)."""
    out = []
    try:
        best = json.loads(RL_LIVE.read_text())["best"]
        if {x["id"] for x in best["stops"] if x["key"]} <= {f"s{v}" for v in net["nodes"]}:  # drawn on these key stops
            out.append(_routes({"output": best}, p, net, lk))
    except (FileNotFoundError, PermissionError, ValueError, KeyError):
        pass
    try:
        import rl

        return out + rl.samples(p, k, 16, lk, seed)
    except (FileNotFoundError, ValueError):  # no trained policy yet, or no legal route for it to draw: the GA goes on alone
        return out


def _job(work, name, j, *args):
    """A training thread's work; when it breaks, the planner is told."""
    try:
        work(*args, j)
    except Exception as err:
        j["error"] = f"{name} stopped: {err}"
        raise


def _redraw(d, j, p, net, rs, req, why=True):
    """The run's design drawn anew. While its routes and buses are the same, its traffic and range results still hold."""
    out, was = _output(p, net, rs, req, why), d["output"]
    buses = lambda x: ([r["stops"] for r in x["routes"]], x["metrics"].get("headway"))
    if buses(out) == buses(was):
        out |= {x: was[x] for x in ("sumo", "robust") if x in was}
    d["output"] = j["output"] = out


def _train(f, d, p, net, k, lk, req, j):
    """Training thread: the genetic algorithm keeps improving the run's routes until j["stop"] is set.
    Starts from the run's current routes, its saved population when resuming, and the deep-RL policy's designs, which it
    asks again every AI_EVERY_S: the policy keeps getting better while python rl.py trains. The routes it starts from
    are the master network (p.keep): a design that changes them must win enough to pay for it (sim.KEEP), and each of
    its routes keeps the number (and colour) of the master route it replaces (sim.match)."""
    tr, nodes = d["train"], net["nodes"].tolist()
    now = _routes(d, p, net, lk)
    p.keep = tuple(lk + now)
    seeds = (tr.get("population", []) if tr.get("nodes") == nodes else []) + [now]  # another map's stop numbers mean other stops
    h = tr["history"]  # [training seconds, best score]: the design it starts from, then every improvement; the score may go up
    best = routes.rank(p, lk, now)  # when a road rule is mended. By today's rules, which may have changed since
    if not h or abs(h[-1][1] - best[-1]) > 1e-6 * best[-1]:  # they did: the curve shows the jump, the panel today's numbers
        h.append([round(tr["seconds"], 1), best[-1]])
        _redraw(d, j, p, net, lk + now, req)
    t0, s0, saved = time.time(), tr["seconds"], time.time()
    try:
        while not j["stop"].is_set():
            asked = time.time()
            ai = _ai(p, net, k, lk, tr["generation"])
            for scored in routes.evolve(p, k, lk, seed=tr["generation"], seeds=[rs for rs in seeds + ai if routes.valid(p, rs)]):
                tr["generation"] += 1
                tr["seconds"] = s0 + time.time() - t0
                tr["population"], tr["nodes"] = [rs for _, rs in scored], nodes
                if scored[0][0] < best:
                    best = scored[0][0]
                    _redraw(d, j, p, net, lk + match(now, scored[0][1])[0], req, why=False)
                    h.append([round(tr["seconds"], 1), best[-1]])  # after the design: see _status
                if j["stop"].is_set() or time.time() - asked > AI_EVERY_S:
                    break
                if time.time() - saved > CHECKPOINT_S:
                    _save(f, d)
                    saved = time.time()
            seeds = tr["population"]
    finally:  # keep what it learned
        try:  # the best design, now with why each route exists
            _redraw(d, j, p, net, lk + _routes(d, p, net, lk), req)
        finally:
            _save(f, d)


def _improve(f, d, p, net, k, lk, req, j):
    """Stop-moving thread: kelantan.improve_stops moves the AI's key stops onto better roads and re-plans the routes,
    until paused or a whole pass keeps nothing. Each kept move is saved with its stop spots, so the run rebuilds moved."""
    tr, h = d["train"], d["train"]["history"]
    now = _routes(d, p, net, lk)
    s = evaluate(p, lk + now)["score"]  # by today's rules, which may have changed since
    if not h or abs(h[-1][1] - s) > 1e-6 * s:  # they did: the curve shows the jump, the panel today's numbers
        h.append([round(tr["seconds"], 1), s])
        _redraw(d, j, p, net, lk + now, req)
    t0, s0 = time.time(), tr["seconds"]

    def make(spots):
        try:
            return _problem(req.model_copy(update={"spots": spots}))[:2]
        except HTTPException as err:
            raise ValueError(err.detail)

    try:
        for s, spots, rs, p2, net2, kept in kelantan.improve_stops(make, net["spots"], now, k, stop=j["stop"].is_set):
            tr["generation"] += 1
            tr["seconds"] = s0 + time.time() - t0
            if kept:
                req = req.model_copy(update={"spots": spots})
                _redraw(d, j, p2, net2, net2["locked"] + rs, req)  # before the history: see _status
                d["input"] = req.model_dump()
                h.append([round(tr["seconds"], 1), s])
                _save(f, d)
    finally:  # keep what it found
        tr["seconds"] = s0 + time.time() - t0
        _save(f, d)


def _status(rid, since=None):
    """Training progress, plus the best design so far if the client asks `since` (its history length) and it is newer."""
    j = jobs.get(rid)
    d = j or json.loads(_path(rid).read_text())
    tr = d.get("train", {})
    h = tr.get("history", [])
    n = len(h)  # read before the design, which the trainer writes first: the design sent is never older than h[:n]
    out = {"running": bool(j and j["thread"].is_alive()), "mode": j["mode"] if j else "routes", "generation": tr.get("generation", 0),
           "seconds": tr.get("seconds", 0.0), "history": h[:n], "error": j and j.get("error")}
    return out | ({"design": d["output"]} if since is not None and n > since else {})


@app.post("/runs/{rid}/train")
def train(rid: str, stops: bool = False):
    """Start or resume training a saved run: the GA re-plans its routes or, with stops, the AI also moves its key stops
    onto better roads (slow: a rebuild per try). It runs until paused, however long that is."""
    with start_lock:
        if busy["range"]:
            raise HTTPException(409, RANGE)
        if busy["simulate", rid]:
            raise HTTPException(409, "the traffic simulation of this design is running, try again when it is done")
        if not _training(rid):
            f = _path(rid)
            d = json.loads(f.read_text())
            req = DesignRequest(**d["input"])
            p, net, k, lk = _problem(req)
            k = k or len(d["output"]["routes"])  # the AI picked the count (n_routes 0): the GA keeps the one it picked
            if k <= len(lk):
                raise HTTPException(422, "every route is locked: nothing to train")
            d["input"] = req.model_dump()  # older runs get today's defaults (the route-time cap) written down
            d.setdefault("train", {"generation": 0, "seconds": 0.0, "history": []})
            j = {"stop": threading.Event(), "train": d["train"], "output": d["output"], "mode": "stops" if stops else "routes"}
            work = (_improve, "moving stops") if stops else (_train, "training")
            j["thread"] = threading.Thread(target=_job, args=(*work, j, f, d, p, net, k, lk, req), daemon=True)
            jobs[rid] = j
            j["thread"].start()
    return _status(rid)


@app.get("/runs/{rid}/train")
def train_status(rid: str, since: int | None = None):
    return _status(rid, since)


@app.post("/runs/{rid}/pause")
def pause(rid: str, since: int | None = None):
    """Stop training; the run is saved with its best design and population, ready to resume."""
    if rid in jobs:
        jobs[rid]["stop"].set()
        jobs[rid]["thread"].join(60)
    return _status(rid, since)
