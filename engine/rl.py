"""Phase 5: deep-RL route designer. A graph neural network builds a route set one decision at a time: the stop a route
starts at, the stop it heads for next (the bus takes the quickest road path there), or that the route ends. The reward
is the sim.py score of the finished set: the same score the GA and the planner see. Routes start and end only where a bus
can wait (Problem.rest_end), and end only once they run Problem.min_route_min. The network reads the buses to share, so one policy serves any number of buses.

Training (T-F1 step 5, plan.md T-C3): imitate the best found. k route sets are sampled for one city; the best by
_rank goes into an archive (one entry per training map, models/archive.json, kept across nights) when it beats the
entry there; then one cross-entropy step makes the archive's design likelier (expert iteration, Anthony et al. 2017;
self-imitation, Oh et al. 2018). Since 2026-12-13 (plan.md T-C5) a few destroy-and-repair moves (search.lns's, T-B2)
also polish the archive's design, and the step also copies each winning repair as it was made (the kept routes locked);
the polished design itself is never copied from scratch (that made the brain worse, night 2026-12-14). The learning rate decays over the night (cosine, to a tenth: T-C1). Before 2026-12-08:
REINFORCE with a shared baseline (Kool et al. 2019; Kwon et al. 2020, POMO), which ranks by `score` (no price) and
plateaued. Cities: random planner map views of Kelantan, from a third of the state to all of it, at 8-40 routes, half
with a fleet of buses and half in price mode (kelantan.build, RM score), and random synthetic cities (minutes score,
like Mandl). No per-graph-size weights: a deep encoder reads the city once (road links, who travels
where), a one-layer decoder reads the design so far at every decision. One policy runs on 15 stops or 150.

Design time (active search, Bello et al. 2017; Hottung et al. 2022): the same update keeps running on the planner's own
map, so the policy learns that city while it searches. The answer is the best route set it has seen.

    python rl.py             -> self-check: "ok ..."
    python rl.py <minutes> [workers]   -> trains with 4 (or `workers`) processes, on from models/route_gnn.pt if there is
                                one (the first run of a score version builds its Kelantan training cities, cache/
                                rl_cities-<version>-product.pkl, 1-2 hours); replaces models/route_gnn.pt only when
                                better, saves a checkpoint every CHECKPOINT_MIN awake minutes, and leaves a record in
                                results/exp-*.json. 2 workers need about half the memory; a second copy exits.
    python rl.py --design    -> saves the policy + GA's design (5 min) of TARGET's map as the run "Phase 5: 64 buses"
    Train AI.bat             -> the night's run by double-click (the LAJU folder): trains, designs, then the exam
"""
import copy
import json
import math
import os
import pickle
import socket
import sys
import threading
import time
from multiprocessing import parent_process
from multiprocessing.managers import SyncManager
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay
from torch import nn

import routes
import sim
from sim import LAYOVER_MIN, Problem, _turns, evaluate

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "route_gnn.pt"
CHECKPOINTS = HERE / "models" / "checkpoints"  # the training network every CHECKPOINT_MIN awake minutes (plan.md T-A7)
CHECKPOINT_MIN = 30   # a crash, a closed window or a flat battery loses at most this much training
KEEP_CHECKPOINTS = 5  # the newest ones stay
FS, FD = 17, 14       # node features: per city (Graph.x) and per decision (Rollouts.features); FS 16 before 2026-12-08
SYNTHETIC = 0.2       # share of training cities that are synthetic (minutes score, keeps Mandl in reach)
ENTROPY = 0.01        # exploration bonus per decision
LNS_MOVES = 4         # destroy-and-repair moves on each visit's design; the winning repairs are imitated where made (T-C5); 0: T-C3 alone
CHUNK = 20_000        # nodes per batch when re-running the decisions with gradients (bounds memory)
CACHED = 30           # training cities each worker keeps prepared (Graph); more is faster, but ~1-7 MB each
LIVE_S = 10           # seconds between the live designs of the Kelantan network the website shows while the AI trains
TARGET = "Phase 3: 64 buses"  # the saved run whose map, routes and buses v2 is judged on: a held-out city, drawn live
BUS_KMH = 30.0        # km a bus covers in an hour of service, layovers included: turns a bus-km budget into buses (_fleet)
LOCK_PORT = 47614     # one training at a time: the one holding this local port


def _fleet(p):
    """The buses the policy is told it has: the fleet, or fewer when the day's vehicle-hours or bus-km (E2) pay for fewer.
    0 in price mode (T-F1): no fleet there, the value of a rider instead."""
    if p.rider_value:
        return 0.0
    h = sum(p.period_h) or p.service_hours
    return min([p.budget] + [b / h / v for b, v in ((p.budget_vh, 1.0), (p.budget_km, BUS_KMH)) if b])


def _rank(p, rs, m=None):
    """How good a whole plan is, smaller is better: (routes held twice, then sim.key). m: its metrics, if known."""
    return routes.twice(rs), *sim.key(m or evaluate(p, rs))


def _bus_min(p, r):
    """Minutes a bus takes to run route r there and back, as sim counts them."""
    return sum(p.time[a, b] + p.time[b, a] for a, b in zip(r, r[1:])) + _turns(p, r) + _turns(p, r[::-1]) + LAYOVER_MIN


class Graph:
    """One city, shared by every rollout on it: the quickest stop-to-stop paths (on[e, j] = stops a route gains heading
    from e to j), U-turns, where routes may end, the two propagation operators (road links, trips) and the per-city node
    features."""

    def __init__(self, p, n_routes, locked=()):
        n = self.n = len(p.od)
        D, self.pred = routes.quickest(p)
        self.p, self.R = p, n_routes
        self.lock(locked)
        U, M = np.zeros((n, n, n), bool), np.zeros((n, n, n), np.float32)  # where a bus turns back, and the minutes it takes
        for t, x in p.uturn.items():
            U[t], M[t] = True, x
        on, hops, first, turns = np.zeros((n, n, n), bool), np.zeros((n, n), int), np.full((n, n), -1), np.zeros((n, n))
        back = np.zeros((n, n))  # minutes of the same path driven the other way, its turns included
        E, J = np.nonzero(np.isfinite(D) & ~np.eye(n, dtype=bool))
        cur, nxt, live = J.copy(), np.full(len(J), -1), np.ones(len(J), bool)
        while live.any():  # walk every quickest path back at once
            i = np.flatnonzero(live)
            e, c, x = E[i], cur[i], nxt[i]
            on[e, J[i], c] = True
            hops[e, J[i]] += 1
            prv = self.pred[e, c]
            back[e, J[i]] += p.time[c, prv]
            t = x >= 0
            turns[e[t], J[i][t]] += M[prv[t], c[t], x[t]]
            back[e[t], J[i][t]] += M[x[t], c[t], prv[t]]
            end = prv == e
            first[e[end], J[i][end]] = c[end]
            nxt[i], cur[i] = c, prv
            live[i[end]] = False
        dem = p.od + p.od.T
        adj = np.isfinite(p.time)
        np.fill_diagonal(adj, False)
        A = adj + np.eye(n)
        tot = dem.sum(1) + 1e-9
        self.scale = float(p.max_route_min or D[np.isfinite(D)].max())  # minutes that make a long route
        self.per_route = float(dem.sum() / max(n_routes, 1)) + 1e-9
        xy = (p.xy - p.xy.min(0)) / (np.ptp(p.xy, 0) + 1e-9)
        walk = p.walk / 30 if p.walk is not None else np.zeros(n)  # kelantan.WALK_CAP_MIN
        none = np.zeros(n)
        near = none
        if p.cover_pop is not None:  # people a bus here would put near a stop: its own, plus the stops along its links
            near = p.cover_cells[:, :n].T @ p.cover_pop
            np.add.at(near, p.cover_links.ravel(), np.repeat(p.cover_cells[:, n:].T @ p.cover_pop, 2))
            near = near / max(near.max(), 1e-9)
        near_rest = none if p.rest_min is None else np.minimum(p.rest_min, 60) / 60
        hub, rail = (none if x is None else x.astype(float) for x in (p.hubs, p.rail))
        bud = _fleet(p)
        self.bus_min = bud * p.headways[1] if bud and p.headways else float("inf")  # buses x a route's minimum service
        city = [bool(p.headways), p.max_len / 15, (p.max_route_min or 0) / 120, n_routes / 30, bud / 100,
                bud / max(n_routes, 1) / 10, p.rider_value / 50]
        f = lambda a: torch.from_numpy(np.asarray(a, np.float32))
        self.A, self.T = f(A / A.sum(1, keepdims=True)), f(dem / tot[:, None])
        self.dem, self.tot = f(dem), f(tot)
        self.on, self.U, self.first, self.hops = torch.from_numpy(on), torch.from_numpy(U), torch.from_numpy(first), torch.from_numpy(hops)
        self.minutes = f(np.where(np.isfinite(D), D + turns, np.inf))
        self.turning = f(turns)  # the U-turns in them: they never help a route reach min_route_min (sim._stubs)
        self.back = f(back)
        fits = (self.hops > 0) & (self.hops + 1 <= p.max_len)
        if p.max_route_min:
            fits &= (self.minutes <= p.max_route_min) & (self.back <= p.max_route_min)
        long = fits & (self.minutes - self.turning >= p.min_route_min)
        anywhere = torch.ones(n, dtype=torch.bool)
        rest = anywhere if p.rest_end is None else torch.from_numpy(np.asarray(p.rest_end, bool))
        for ends, ok in ((rest, long), (rest, fits), (anywhere, fits)):  # no legal route on this map: a short one, or one that ends anywhere
            self.ends, self.can_start = ends, ends & (ok & ends).any(1)
            if self.can_start.any():
                break
        else:
            if len(self.locked) < n_routes:
                raise ValueError(f"no route fits this map: no two stops are joined by road within {p.max_len} stops"
                                 + (f" and {p.max_route_min:g} minutes each way" if p.max_route_min else ""))
        self.tail = None
        if not ends.all() or p.min_route_min:  # may a route that goes from e to j go on to the end z? clean[j, e, z]: yes, without
            z = self.z = torch.nonzero(ends).flatten()  # driving back through the way from e, or a U-turn at j. tail: the stops from j to z
            self.tail = self.on[:, z]
            meet = (self.on.transpose(0, 1).float() @ self.tail.float().transpose(1, 2)) > 0
            u = self.U[torch.from_numpy(self.pred.T.copy()).long().clamp(min=0)[:, :, None], torch.arange(n)[:, None, None],
                       self.first[:, z].clamp(min=0)[:, None]]
            self.clean = (self.hops[:, z] > 0)[:, None] & ~meet & ~u
        leave = lambda t: torch.where(ends, 0.0, t.float().masked_fill((self.hops == 0) | ~ends, float("inf")).amin(1))
        self.rest_hops, self.rest_mins = leave(self.hops), leave(self.minutes)  # to the nearest place a route may end
        self.x = f(np.column_stack([xy, tot / tot.max(), adj.sum(1) / adj.sum(1).max(), walk, ends.numpy(), near_rest, hub, rail, near,
                                    np.broadcast_to(city, (n, len(city)))]))


    def lock(self, have, rng=None):
        """Every route set on this city starts from the routes `have`, plus the ones that join the main towns they leave
        apart (routes.backbone): the policy draws the rest."""
        have = [list(r) for r in have]
        self.locked = have + routes.backbone(self.p, have, rng)[:self.R - len(have)]


class Rollouts:
    """k route sets under construction on one city, stepped together, after G's locked routes."""

    def __init__(self, G, k):
        n, given = G.n, G.locked
        self.G, self.k = G, k
        self.direct = torch.zeros(k, n, n, dtype=torch.bool)  # stop pairs one route already connects
        self.covered, self.inroute = torch.zeros(k, n, dtype=torch.bool), torch.zeros(k, n, dtype=torch.bool)
        self.end, self.prev = torch.full((k,), -1), torch.full((k,), -1)
        self.stops, self.mins, self.back, self.turned = (torch.zeros(k) for _ in range(4))  # back: the way back; turned: U-turn minutes in each
        self.meet, self.spent = torch.zeros(k, n), torch.zeros(k)  # routes at each stop (3 make a hub); finished routes' bus-minutes
        self.done = torch.full((k,), len(given))
        self.sets, self.cur = [[list(r) for r in given] for _ in range(k)], [[] for _ in range(k)]
        for r in given:
            ix = torch.tensor(r)
            self.direct[:, ix[:, None], ix] = True
            self.covered[:, ix] = True
            self.meet[:, ix] += 1
            self.spent += _bus_min(G.p, r)

    @property
    def alive(self):
        return self.done < self.G.R

    def mask(self):
        """(k, n + 1): stops to head for (or start at), and 'end the route'. A finished rollout may only 'end'."""
        G, n, p = self.G, self.G.n, self.G.p
        m = torch.zeros(self.k, n + 1, dtype=torch.bool)
        new = self.end < 0
        m[new, :n] = G.can_start
        r = ~new
        if r.any():
            e, pv = self.end[r], self.prev[r]
            ok = (G.hops[e] > 0) & ~(G.on[e] & self.inroute[r][:, None, :]).any(-1)  # never back through its own stops
            ok &= self.stops[r][:, None] + G.hops[e] + G.rest_hops <= p.max_len  # room left to reach a place to end
            go, back, turned = self.mins[r][:, None] + G.minutes[e], self.back[r][:, None] + G.back[e], self.turned[r][:, None] + G.turning[e]
            if p.max_route_min:
                ok &= (go + G.rest_mins <= p.max_route_min) & (back <= p.max_route_min)
            f = G.first[e]
            ok &= ~(G.U[pv.clamp(min=0)[:, None], e[:, None], f.clamp(min=0)] & (pv >= 0)[:, None])  # no U-turn at e
            may_end = (self.stops[r] >= p.min_len) & G.ends[e] & (self.mins[r] - self.turned[r] >= p.min_route_min)
            if G.tail is not None:  # only stops where the route may end, or from where one more leg takes it to a legal end
                z = G.z
                fin = G.clean[:, e].transpose(0, 1) & ~((G.tail.float() @ self.inroute[r].float().T) > 0).permute(2, 0, 1)
                fin &= (self.stops[r][:, None] + G.hops[e])[..., None] + G.hops[:, z] <= p.max_len
                fin &= (go - turned)[..., None] + (G.minutes - G.turning)[:, z] >= p.min_route_min
                if p.max_route_min:
                    fin &= (go[..., None] + G.minutes[:, z] <= p.max_route_min) & (back[..., None] + G.back[:, z] <= p.max_route_min)
                good = ok & ((G.ends & (go - turned >= p.min_route_min)) | fin.any(-1))
                ok = torch.where(good.any(1, keepdim=True) | may_end[:, None], good, ok)
            m[r, :n] = ok
            m[r, n] = may_end | ~ok.any(1)  # stuck: act cuts it back
        m[~self.alive] = False
        m[~self.alive, n] = True
        return m

    def features(self, m):
        G, n = self.G, self.G.n
        unmet = (G.dem * ~self.direct).sum(-1) / G.tot  # share of a stop's trips with no direct route yet
        gain, rel, mins, hops = (torch.zeros(self.k, n) for _ in range(4))
        r = self.end >= 0
        if r.any():
            e = self.end[r]
            on = G.on[e].float()  # (kr, n, n): stops each leg would add
            reach = (on + self.inroute[r][:, None, :].float()).clamp(max=1)
            g = ((on @ (G.dem * ~self.direct[r])) * reach).sum(-1) / G.per_route  # trips the leg would make direct
            gain[r] = g
            rel[r] = g / (g * m[r, :n]).amax(1, keepdim=True).clamp(min=1e-9)
            mins[r] = torch.where(torch.isfinite(G.minutes[e]), G.minutes[e], 0) / G.scale
            hops[r] = G.hops[e] / G.p.max_len
        isend = torch.zeros(self.k, n)
        isend[r, self.end[r]] = 1
        spent = (self.spent + (self.mins + self.back + LAYOVER_MIN) * r) / G.bus_min  # share of the buses the design has taken so far
        glob = torch.stack([self.stops / G.p.max_len, self.mins / G.scale, self.done / G.R, spent], -1)
        return torch.cat([torch.stack([self.covered.float(), self.inroute.float(), isend, m[:, :n].float(), unmet, gain, rel,
                                       mins, hops, self.meet / 3], -1), glob[:, None].expand(-1, n, -1)], -1)

    def act(self, a):
        G, n = self.G, self.G.n
        for i in np.flatnonzero(self.alive.numpy()):
            s, e = int(a[i]), int(self.end[i])
            if e < 0:  # a new route starts here
                self.cur[i] = [s]
                self.inroute[i, s], self.end[i], self.stops[i] = True, s, 1
            elif s == n:  # the route ends
                r = routes.settle(G.p, self.cur[i])  # one that got stuck: back to its last place to end
                self.sets[i].append(r)
                if len(r) < len(self.cur[i]):  # the stops cut off have no direct trips after all
                    self.direct[i] = False
                    for x in self.sets[i]:
                        self.direct[i, torch.tensor(x)[:, None], torch.tensor(x)] = True
                self.covered[i, r], self.inroute[i] = True, False
                self.meet[i, r] += 1
                self.spent[i] += _bus_min(G.p, r)
                self.end[i], self.prev[i], self.cur[i] = -1, -1, []
                self.stops[i] = self.mins[i] = self.back[i] = self.turned[i] = 0
                self.done[i] += 1
            else:  # head for s along the quickest path
                leg = routes.path(G.pred, e, s)[1:]
                self.cur[i] += leg
                ix = torch.tensor(self.cur[i])
                self.inroute[i, ix], self.direct[i, ix[:, None], ix] = True, True
                self.end[i], self.prev[i] = s, self.cur[i][-2]
                self.stops[i] += len(leg)
                self.mins[i] += G.minutes[e, s]
                self.back[i] += G.back[e, s]
                self.turned[i] += G.turning[e, s]


class Layer(nn.Module):
    """Message passing along road links (A) and along trips (T: who travels where), residual + layer norm."""

    def __init__(self, d):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, A, T):
        return self.norm(h + self.mlp(torch.cat([h, A @ h, T @ h], -1)))


class Net(nn.Module):
    def __init__(self, d=128, depth=6):
        super().__init__()
        self.inp, self.dyn = nn.Linear(FS, d), nn.Linear(FD, d)
        self.enc = nn.ModuleList(Layer(d) for _ in range(depth))
        self.dec = Layer(d)
        self.node, self.ctx, self.out = nn.Linear(d, d), nn.Linear(2 * d, d, bias=False), nn.Linear(d, 1)  # MLP([z, ctx])
        self.stop = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def encode(self, G):
        h = self.inp(G.x)
        for layer in self.enc:
            h = layer(h, G.A, G.T)
        return h

    def forward(self, H, G, x, end):
        """H (n, d) city encoding, x (b, n, FD) decision features, end (b,) current route end (-1: none) -> (b, n + 1)."""
        z = self.dec(H + self.dyn(x), G.A, G.T)
        ze = z[torch.arange(len(end)), end.clamp(min=0)] * (end >= 0)[:, None]
        ctx = torch.cat([ze, z.mean(1)], -1)  # the route's end and the whole design
        node = self.out(torch.relu(self.node(z) + self.ctx(ctx)[:, None])).squeeze(-1)
        return torch.cat([node, self.stop(ctx)], -1)


@torch.no_grad()
def rollout(net, G, k, greedy=False, gen=None, H=None):
    """k route sets (locked routes first) and the decisions that built them, to re-run with gradients."""
    H = net.encode(G) if H is None else H
    s, trace = Rollouts(G, k), []
    while s.alive.any():
        m = s.mask()
        x = s.features(m)
        logits = net(H, G, x, s.end).masked_fill(~m, -1e9)
        a = logits.argmax(-1) if greedy else torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(1)
        trace.append((x, s.end.clone(), m, a, s.alive.clone()))
        s.act(a)
    return s.sets, trace


def learn(net, opt, G, k=16, gen=None):
    """One REINFORCE step on one city. Returns the k sampled route sets and their metrics. The score decides between sets that
    break the same rules; one that breaks more (or holds a route twice) never counts as better than one that breaks less."""
    sets, trace = rollout(net, G, k, gen=gen)
    ms = [evaluate(G.p, rs) for rs in sets]
    c = np.log(np.maximum([m["score"] for m in ms], 1e-9))  # nobody travels: a score of 0
    rules = [_rank(G.p, rs, m)[:2] for rs, m in zip(sets, ms)]
    for x in sorted(set(rules))[1:]:
        more = np.array([v >= x for v in rules])
        c[more] += max(0.0, c[~more].max() + 0.05 - c[more].min())
    adv = torch.from_numpy((c.mean() - c) / max(c.std(), 0.05)).float()  # floor (plan.md T-C1): near-alike samples' luck stays small
    opt.zero_grad()
    H = net.encode(G)
    step = max(1, CHUNK // (k * G.n))
    for i in range(0, len(trace), step):
        x, end, m, a, live = (torch.cat(t) for t in zip(*trace[i: i + step]))
        logp = torch.log_softmax(net(H, G, x, end).masked_fill(~m, -1e9), -1)
        pick = logp.gather(1, a[:, None]).squeeze(1)
        ent = -(logp.exp() * logp).sum(-1)
        w = live.float()
        loss = -((adv.repeat(len(a) // k) * pick + ENTROPY * ent) * w).sum() / k
        loss.backward(retain_graph=i + step < len(trace))
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return sets, ms


def single(trace, b):
    """Rollout b's own decisions out of rollout()'s trace of k: the trace of that one route set (k = 1)."""
    return [(x[b: b + 1], e[b: b + 1], m[b: b + 1], a[b: b + 1], v[b: b + 1]) for x, e, m, a, v in trace if v[b]]


@torch.no_grad()
def replay(G, acts):
    """The decisions that build the route set the actions `acts` built on G (a trace, k = 1) and that set's routes
    (locked ones left out), or None if G's rules no longer allow one of them (plan.md rl.trace, T-C3)."""
    s, trace = Rollouts(G, 1), []
    for a in acts:
        m = s.mask()
        if not s.alive[0] or not m[0, a]:
            return None
        trace.append((s.features(m), s.end.clone(), m, torch.tensor([a]), s.alive.clone()))
        s.act(trace[-1][3])
    return None if s.alive[0] else (trace, s.sets[0][len(G.locked):])


@torch.no_grad()
def polish(net, G, key, rs, acts, moves, gen, rng, k=16):
    """plan.md T-C5: `moves` destroy-and-repair moves (search.lns, T-B2) on one design of G: drop 1-3 routes, the policy
    redraws them around the rest (k tries), the best try stays when it beats the design. A route's rules read only that
    route, so each route keeps the decisions that drew it and the result replays as it is (no guessing a trace from
    stops). rs, acts: the design's routes (G's locked ones, which stay, left out) and decisions, in the same order.
    -> (key, decisions, repairs) when a move won, else None. repairs: each winning move's decisions where they were made
    (the kept routes locked), the ones to imitate. Never imitate the result replayed from scratch: a kept route after a
    dropped one is then drawn after other routes than it was, and copying that made the brain worse (night 2026-12-14)."""
    cut = lambda a: np.split(np.asarray(a), np.flatnonzero(np.asarray(a) == G.n) + 1)[:-1]  # the decisions of each route
    rts, H, g, reps = list(zip(rs, cut(acts))), net.encode(G), copy.copy(G), []  # g: G with the kept routes locked
    for _ in range(moves if rts else 0):  # the routes joining the main towns can fill the whole design: none left to redraw
        drop = set(rng.choice(len(rts), int(rng.integers(1, min(3, len(rts)) + 1)), replace=False).tolist())
        kept = [x for j, x in enumerate(rts) if j not in drop]
        g.locked = G.locked + [r for r, _ in kept]
        sets, trace = rollout(net, g, k, gen=gen, H=H)
        keys = [_rank(G.p, x) for x in sets]
        c = min(range(k), key=keys.__getitem__)
        if keys[c] < key:  # ponytail: random routes to drop; search.lns's least-used-per-bus pick if moves rarely win
            key, rep = keys[c], single(trace, c)
            reps += rep
            rts = kept + list(zip(sets[c][len(g.locked):], cut([int(t[3]) for t in rep])))
    return (key, [int(a) for _, x in rts for a in x], reps) if reps else None


def imitate(net, opt, G, trace):
    """One cross-entropy step towards the decisions of one route set (plan.md T-C3: imitate the best found), with the
    entropy bonus. -> the loss per decision"""
    opt.zero_grad()
    H, step, total = net.encode(G), max(1, CHUNK // G.n), 0.0
    for i in range(0, len(trace), step):
        x, end, m, a, _ = (torch.cat(t) for t in zip(*trace[i: i + step]))
        logp = torch.log_softmax(net(H, G, x, end).masked_fill(~m, -1e9), -1)
        ent = -(logp.exp() * logp).sum(-1)
        loss = -(logp.gather(1, a[:, None]).squeeze(1) + ENTROPY * ent).sum() / len(trace)
        loss.backward(retain_graph=i + step < len(trace))
        total += float(loss.detach())
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return total


def _weights(w):
    """A saved network's weights (state dict); one from before the rider's value feature (FS 16, before 2026-12-08)
    reads it as a zero input, so it designs exactly as before."""
    i = w["inp.weight"]
    if i.shape[1] < FS:
        w["inp.weight"] = torch.cat([i, torch.zeros(len(i), FS - i.shape[1])], 1)
    return w


def _load(f=None):
    f = Path(f or MODEL)
    if not f.exists():
        raise FileNotFoundError(f"no trained policy at {f}; run: python rl.py")
    net = Net()
    net.load_state_dict(_weights(torch.load(f)))
    return net.eval()


@torch.no_grad()
def _samples(net, G, k, seed=0):
    """k route sets on G, locked routes included: the first greedy, the rest sampled."""
    H = net.encode(G)
    out = rollout(net, G, 1, greedy=True, H=H)[0]
    if k > 1:
        out += rollout(net, G, k - 1, gen=torch.Generator().manual_seed(seed), H=H)[0]
    return out


def samples(p, n_routes, k=16, locked=(), seed=0):
    """k route sets from the trained policy (the first one greedy), e.g. as GA seeds. Locked routes are left out."""
    if n_routes <= len(locked):
        return [[] for _ in range(k)]
    return [rs[len(locked):] for rs in _samples(_load(), Graph(p, n_routes, locked), k, seed)]


def design(p, n_routes, locked=(), seconds=0.0, k=32, lr=1e-3, seed=0):
    """Best route set (_rank: rules first): of k policy samples, or (seconds > 0) of everything active search samples while it
    keeps training the policy on this city for that long."""
    if n_routes <= len(locked):
        return [list(r) for r in locked]
    rs = [list(locked) + s for s in samples(p, n_routes, k, locked, seed)]
    best = min(((_rank(p, x), x) for x in rs), key=lambda t: t[0])
    if seconds > 0:
        torch.manual_seed(seed)
        net, G, gen = _load(), Graph(p, n_routes, locked), torch.Generator().manual_seed(seed)
        opt, end = torch.optim.Adam(net.parameters(), lr), time.time() + seconds
        while time.time() < end:
            best = min([best] + [(_rank(p, x, m), x) for x, m in zip(*learn(net, opt, G, 16, gen))], key=lambda t: t[0])
    return best[1]


def synthetic(rng, n_min=10, n_max=60):
    """Random city: Delaunay street graph thinned to Mandl-like density, gravity demand between lognormal populations."""
    n = int(rng.integers(n_min, n_max + 1))
    xy = rng.random((n, 2))
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    tri = {tuple(sorted((int(s[a]), int(s[b])))) for s in Delaunay(xy).simplices for a, b in ((0, 1), (1, 2), (0, 2))}
    med = np.median([d[e] for e in tri])
    mst = {tuple(sorted((int(a), int(b)))) for a, b in zip(*minimum_spanning_tree(d).nonzero())}  # keeps the city connected
    keep = {e for e in tri if d[e] <= 1.3 * med} | mst
    t = np.full((n, n), np.inf)
    for i, j in keep:
        t[i, j] = t[j, i] = round(1 + 30 * d[i, j])
    pop = rng.lognormal(0, 1, n) * (rng.random(n) > 0.1)
    D = routes.quickest(Problem(time=t, od=np.zeros((n, n)), xy=xy))[0]
    od = np.outer(pop, pop) * np.exp(-D / D[np.isfinite(D)].mean())
    np.fill_diagonal(od, 0)
    return Problem(time=t, od=np.round(od * 15570 / od.sum()), xy=xy, min_len=2, max_len=int(rng.integers(6, 16)))


def kelantan_cities(count, seed):
    """Random planner map views of Kelantan (T-F1 step 5, 2026-12-08): a third of the state to all of it (60-150 key
    stops), 8-40 routes (search.FREE); half with a fleet of 30-400 buses (3.5-10 a route), half in price mode at RM 10-60
    a rider a day with no fleet cap: [(Problem, number of routes)]. One city in 3 is the whole state at 150 key stops, the
    map v2 is judged on. 2026-11-07 to 12-08: 16 routes and 56-100 buses, as BAS.MY runs. Before that: a town to the
    state, 2-60 routes, 2-12 buses a route, which taught the AI to chop routes into stubs to fit too few buses (hence 3.5
    buses a route at least)."""
    import kelantan
    from search import FREE
    from server import KELANTAN

    rng = np.random.default_rng(seed)
    lat, lng, pop, _ = kelantan.population()
    w = np.sqrt(pop) / np.sqrt(pop).sum()  # where people live, rural areas included
    out, state = [], None
    while len(out) < count:
        i, half = rng.choice(len(pop), p=w), float(rng.uniform(0.3, 0.6))
        whole = rng.random() < 1 / 3
        box = KELANTAN if whole else (max(lat[i] - half, KELANTAN[0]), max(lng[i] - half, KELANTAN[1]),
                                      min(lat[i] + half, KELANTAN[2]), min(lng[i] + half, KELANTAN[3]))
        heads = kelantan.HEADWAYS
        try:
            if whole and state:
                p = copy.copy(state)  # the whole state builds the same map each time: built once, its own buses
            else:
                p, _ = kelantan.build(box, 150 if whole else int(rng.integers(60, 151)), headways=heads,
                                      max_route_min=90.0)
                state = p if whole else state
        except ValueError:
            continue
        if len(p.od) >= 40 and p.od.sum() > 0:
            k = int(rng.integers(FREE[0], FREE[1] + 1))
            if rng.random() < 0.5:  # any fleet; both set every time: the whole state's copies share one first map
                p.budget, p.rider_value = float(min(max(round(k * np.exp(rng.uniform(np.log(3.5), np.log(10)))), 30), 400)), 0.0
            else:  # any price
                p.budget, p.rider_value = 0.0, float(np.exp(rng.uniform(np.log(10), np.log(60))))
            out.append((p, k))
            print(f"city {len(out)}/{count}: {len(p.od)} stops, {k} routes, "
                  + (f"{p.budget:.0f} buses" if p.budget else f"RM {p.rider_value:.0f} a rider"), flush=True)
    return out


def changes(a, b):
    """What changed between two looks at a policy's designs (rl.train held_out), in words, for the planner."""
    out = []
    for k, what, f in (("riders", "riders a day", 1), ("covered", "people near a stop", 1),
                       ("d0", "direct trips", 100), ("unserved", "trips with no bus", 100), ("att", "average trip", 1),
                       ("walk", "walking per trip", 1), ("fleet", "buses", 1), ("total_km", "route km", 1)):
        x, y, unit = a[k] * f, b[k] * f, "%" if f == 100 else " min" if k in ("att", "walk") else ""
        if abs(y - x) >= max(0.01 * abs(x), 0.1):  # skip changes under 1%
            out.append(f"{what} {x:,.1f}{unit} -> {y:,.1f}{unit}")
    mix = [f"{c} {a[c]} -> {b[c]}" for c in ("shuttle", "local", "intertown") if a[c] != b[c]]
    return "; ".join(out + (["routes: " + ", ".join(mix)] if mix else [])) or "same kind of designs, slightly better"


def target():
    """The request of the map v2 is judged on: TARGET's key stops, routes and buses."""
    import server

    d = server._run_named(TARGET)
    return server.DesignRequest(**d["input"]) if d else server.DesignRequest(bbox=server.KELANTAN, n_stops=150, n_routes=16, max_buses=64)


def final(buses=64, seconds=300):
    """The trained policy's design of the target map, improved by the GA, saved as a run for the website and the exam."""
    import server

    out = server.design(target().model_copy(update={"name": f"Phase 5: {buses} buses", "optimizer": "rl+ga", "seconds": seconds,
                                                    "max_buses": buses}))
    m = out["metrics"]
    print(f"saved {out['id']} Phase 5: {buses} buses: {m['riders']:,.0f} riders a day, {m['covered']:,.0f} people near a stop, "
          f"score {m['score']:.4f}", flush=True)


def showcase():
    """TARGET's map: the one on which the website shows the AI designing live while it trains. -> (Graph, drawing data,
    request)"""
    import server

    req = target()
    p, net, k, lk = server._problem(req)
    return Graph(p, k, lk), net, req


def frame(net, show):
    """The policy's design of the showcase map right now, as the website draws it: the best of 8 (the first greedy, the
    rest with a fixed seed), so the lines only move when the policy has learned something."""
    import server

    G, info, req = show
    rank, rs = min(((_rank(G.p, rs), rs) for rs in _samples(net, G, 8)), key=lambda t: t[0])
    out = server._output(G.p, info, rs, req, why=False)
    del out["model"]  # the trip matrix, for SUMO: not drawn
    out["rank"] = list(rank)  # train compares by it
    return out


def _write(f, d, tries=10):
    """All or nothing, so the engine never reads half a file. -> written? (_swap)"""
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    return _swap(tmp, f, tries)


def _swap(tmp, f, tries=10):
    """tmp replaces f in one step, so nothing ever loads half a file; Windows refuses while OneDrive or the engine reads
    it: up to `tries` tries, 0.3 s apart. -> replaced? If not, tmp still holds it."""
    for _ in range(tries):
        try:
            tmp.replace(f)
            return True
        except PermissionError:
            time.sleep(0.3)
    return False


def cities_file(regime="free"):
    """The Kelantan training maps of today's score version (plan.md T-A6): built when missing, never mixed with maps
    pickled under older rules (each set is ~840 MB; older ones stay until the planner deletes them). Maps with the ECRL
    stations (kelantan.ECRL_ON) are a set of their own."""
    import kelantan

    return HERE / "cache" / f"rl_cities-{sim.SCORE_VERSION}-{regime}{'-ecrl' if kelantan.ECRL_ON else ''}.pkl"


def _checkpoint(net, s):
    """The training network after s awake seconds, kept with the newest KEEP_CHECKPOINTS (plan.md T-A7)."""
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    f = CHECKPOINTS / f"route_gnn-{time.strftime('%Y%m%d')}-{round(s / 60)}min.pt"
    torch.save(net.state_dict(), f.with_suffix(".part"))
    saved = _swap(f.with_suffix(".part"), f)  # one step: never half a file; Windows refuses while OneDrive reads it
    for old in sorted(CHECKPOINTS.glob("route_gnn-*.pt"), key=lambda x: x.stat().st_mtime)[:-KEEP_CHECKPOINTS]:
        old.unlink(missing_ok=True)
    print(f"        checkpoint {f}" if saved else f"        checkpoint NOT saved: {f} is in use", flush=True)
    return f


def _awake(on):
    """Ask Windows not to sleep on idle while training (plan.md T-A7: a sleeping laptop stopped a night's run). Closing
    the lid still sleeps it; the awake-minute clock handles that."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)  # continuous + system required


def _cost(p, m):
    """A design's cost for held-out maps. Lower is better and above 0: the score; in price mode the RM a day the buses
    cost plus the riders not won at the map's price (net value seen from the other side: trips are fixed), times
    1 + violation."""
    if not p.rider_value:
        return m["score"]
    return max(m["cost_day"] + p.rider_value * (p.od.sum() - m["riders"]), 1.0) * (1 + m["violation"])


def _grade(ps, ms, base):
    """A brain's grade from its design's metrics `ms` on each held-out map `ps`; the smaller tuple is the better brain:
    (rules broken, mean over the maps; cost against the baseline's, geometric mean: no map outweighs). Rules first, as in
    sim.key: the score alone does not see a T-shaped route (sim's `forks`), so it saved brains that draw them."""
    return (round(float(np.mean([m["violation"] for m in ms])), 6),
            float(np.exp(np.mean([np.log(_cost(p, m) / b) for p, m, b in zip(ps, ms, base)]))))


def _worker(rank, net, stop, lr, k, seed, threads, steps, evals, maps, archive, frac, moves):
    """One training process: per map, k samples; their best goes into the archive when it beats the entry there (T-C3);
    the archive's design gets `moves` destroy-and-repair moves (T-C5); one imitation step towards the archive's design
    from scratch plus the winning moves' decisions where they were made (synthetic cities: this visit's best, no
    archive). The archive keeps the brain's own samples only, never a polished design (see polish). A saved design is scored
    anew on this map: its key may be from other maps or rules. Ends by itself when the parent is gone."""
    parent = parent_process()
    torch.set_num_threads(threads)
    cities = pickle.loads(maps.read_bytes())
    rng, gen = np.random.default_rng(seed + rank), torch.Generator().manual_seed(seed + rank)
    opt, graphs, won, polished, counted = torch.optim.Adam(net.parameters(), lr), {}, [], [], sim.EVALS
    while not stop.is_set() and (parent is None or parent.is_alive()):
        for g in opt.param_groups:  # cosine decay over the night, to a tenth (plan.md T-C1)
            g["lr"] = lr * (0.1 + 0.45 * (1 + math.cos(math.pi * min(frac.value, 1.0))))
        i = None
        if rng.random() < SYNTHETIC:
            G = Graph(synthetic(rng), int(rng.integers(3, 9)))
        else:
            i = int(rng.integers(len(cities)))
            if i not in graphs and len(graphs) >= CACHED:
                graphs.pop(next(iter(graphs)))  # oldest out: a 16 GB laptop ran out of memory with all 300 kept
            G = graphs[i] if i in graphs else graphs.setdefault(i, Graph(*cities[i]))
        sets, trace = rollout(net, G, k, gen=gen)
        keys = [_rank(G.p, rs) for rs in sets]
        b = min(range(k), key=keys.__getitem__)
        key, tr, rs = keys[b], single(trace, b), sets[b][len(G.locked):]
        old = archive.get(i) if i is not None else None
        again = None if old is None else replay(G, old[1])
        was = _rank(G.p, G.locked + again[1]) if again else None
        won.append(again is not None and key < was)
        if again and not won[-1]:  # the archive's design is no worse: it is the one to polish and imitate
            key, (tr, rs) = was, again
        if i is not None:
            entry = key, [int(t[3]) for t in tr]
            with steps.get_lock():  # another worker may have saved this map since: the better one stays
                now = archive.get(i)
                if now != entry and (now == old or key < tuple(now[0])):
                    archive[i] = entry
        new = polish(net, G, key, rs, [int(t[3]) for t in tr], moves, gen, rng) if moves else None
        polished.append(new is not None)
        imitate(net, opt, G, tr + (new[2] if new else []))
        with steps.get_lock():
            steps.value += 1
        with evals.get_lock():  # this process's sim.evaluate calls, for the run's record
            evals.value += sim.EVALS - counted
        counted = sim.EVALS
        if rank == 0 and len(won) % 100 == 0:
            print(f"        worker 0: of its last 100 maps, {sum(won[-100:])} got a better design in the archive; "
                  f"LNS moves improved the design on {sum(polished[-100:])}", flush=True)


def _end_with_parent():
    """In the process that holds the archive: it ends when the training's own process is gone, even when that one was killed."""
    threading.Thread(target=lambda: (parent_process().join(), os._exit(0)), daemon=True).start()


def train(minutes=60.0, workers=4, lr=2e-4, k=16, seed=0, out=MODEL, start=None, awake=True, maps=None, moves=LNS_MOVES):
    """Train for `minutes` the computer is awake (from scratch, or from the weights file `start`): `workers` processes update one shared
    network (Hogwild, Recht et al. 2011), also imitating the winning repairs of `moves` LNS moves on each visit's design (T-C5). Saves the network to `out` whenever it beats the best so far (the file already
    there included) on held-out cities, best of 8 samples: fewer rules broken first, then lower cost (_grade). Progress for the website goes to out.with_suffix('.json'), and
    every LIVE_S seconds the policy's design of the Kelantan network to server.RL_LIVE (the website's AI training map).
    Every CHECKPOINT_MIN awake minutes the network also goes to CHECKPOINTS, and the archive of the best design per
    training map to archive.json beside `out` (kept for the next night while the maps and score version stay); awake:
    Windows does not sleep on idle meanwhile. The run ends with an experiment record (results/exp-*.json)."""
    from torch import multiprocessing

    mp = multiprocessing.get_context("spawn")  # Windows' way; Linux's default, fork, hangs the workers: 0 updates
    import experiments
    import search
    import server

    t0, maps = time.time(), maps or cities_file()
    config = {"minutes": minutes, "workers": workers, "lr": lr, "k": k, "seed": seed, "out": out, "start": start,
              "maps": maps, "regime": "free", "routes": search.FREE, "rule": "imitate the archive (T-C3) and the winning LNS repairs where made (T-C5), cosine lr (T-C1)",
              "lns_moves": moves, "synthetic": SYNTHETIC, "entropy": ENTROPY, "cached": CACHED, "target": TARGET, "checkpoint_min": CHECKPOINT_MIN}
    print(f"training maps: {maps}", flush=True)
    if not maps.exists():
        maps.with_suffix(".part").write_bytes(pickle.dumps(kelantan_cities(300, seed=1)))
        maps.with_suffix(".part").replace(maps)  # a run stopped while building leaves no half file
    torch.set_num_threads(2)
    vr = np.random.default_rng(999)
    val = [Graph(p, r) for p, r in kelantan_cities(6, seed=999)] + [Graph(synthetic(vr), int(vr.integers(3, 9))) for _ in range(3)]
    show, shown = showcase(), {"n": 0, "name": TARGET}
    val.append(show[0])
    base = [_cost(G.p, evaluate(G.p, routes.baseline(G.p, G.R))) for G in val]

    def held_out(net):
        """(its _grade, what its designs look like on the Kelantan maps: trip-weighted shares, totals)."""
        best_m = [evaluate(G.p, min(_samples(net, G, 8), key=lambda rs: _rank(G.p, rs))) for G in val]
        kel = [(G.p.od.sum(), m) for G, m in zip(val, best_m) if G.p.headways]
        w = np.array([t for t, _ in kel]) / sum(t for t, _ in kel)
        look = {k: float(np.dot(w, [m[k] for _, m in kel])) for k in ("d0", "unserved", "att", "walk")}
        look |= {k: float(sum(m[k] for _, m in kel)) for k in ("fleet", "total_km", "riders", "covered")}
        look |= {c: sum(m["category"].count(c) for _, m in kel) for c in ("shuttle", "local", "intertown")}
        return _grade([G.p for G in val], best_m, base), look

    best, seen = (np.inf, np.inf), None  # best: a _grade; seen: what the best policy's designs look like
    if out.exists():  # never replace a better policy
        try:
            old = Net()
            old.load_state_dict(_weights(torch.load(out)))
            best, seen = held_out(old)
        except RuntimeError:  # an older network design
            pass
    torch.manual_seed(seed)
    net = Net()
    if start:
        net.load_state_dict(_weights(torch.load(start)))
    net.share_memory()
    af, manager = out.with_name("archive.json"), SyncManager(ctx=mp)
    manager.start(_end_with_parent)
    a = json.loads(af.read_text()) if af.exists() else {}
    same = a.get("maps") == maps.name and a.get("score_version") == sim.SCORE_VERSION  # else its designs are of other maps
    archive = manager.dict({int(i): (tuple(e[0]), e[1]) for i, e in a["entries"].items()} if same else {})
    print(f"archive: {len(archive)} maps with a best design so far", flush=True)

    def keep_archive(tries=10):
        return _write(af, {"maps": maps.name, "score_version": sim.SCORE_VERSION, "saved": time.strftime("%Y-%m-%d %H:%M"),
                    "entries": {str(i): [list(e[0]), e[1]] for i, e in archive.items()}}, tries)

    steps, evals, stop, frac = mp.Value("i", 0), mp.Value("q", 0), mp.Event(), mp.Value("d", 0.0)
    procs = [mp.Process(target=_worker, args=(r, net, stop, lr, k, seed, max(1, 8 // workers), steps, evals, maps, archive, frac,
                                                   moves)) for r in range(workers)]
    for x in procs:
        x.start()
    log, live, s, last = {"cities": len(pickle.loads(maps.read_bytes())), "history": [], "found": []}, True, 0.0, time.time()
    checked, kept, replaced = -np.inf, 0.0, 0  # awake seconds at the last held-out check and checkpoint; saves to `out`
    part, waiting = out.with_suffix(".part"), False  # waiting: a better brain lies in `part`, as `out` was in use
    if awake:
        _awake(True)
    try:
        while live:
            live = any(x.is_alive() for x in procs)
            s, last = s + min(time.time() - last, 300), time.time()  # minutes awake: a longer gap is the laptop asleep
            frac.value = s / (60 * minutes)  # the workers' learning rate follows it
            if s >= 60 * minutes:
                stop.set()
            waiting = waiting and not _swap(part, out)
            snap = Net()
            snap.load_state_dict(net.state_dict())  # the workers keep changing net: score, show and save one frozen copy
            now = frame(snap, show)
            shown.update(n=shown["n"] + 1, seconds=round(s), now=now)
            if "best" not in shown or now["rank"] < shown["best"]["rank"]:
                shown.update(best=now, best_at=round(s))
            _write(server.RL_LIVE, shown)
            if s - kept >= 60 * CHECKPOINT_MIN:
                kept = s
                _checkpoint(snap, s)
                keep_archive()
            if s - checked >= 60 or not live:
                checked = s
                v, look = held_out(snap)
                print(f"{s / 60:5.1f} min  {steps.value} updates  best of 8/baseline on held-out cities {v[1]:.3f}  "
                      f"rules broken {v[0]:.4f}  "
                      f"Kelantan network score {now['metrics']['score']:.4f}", flush=True)
                if v < best or not log["history"]:
                    log["history"].append([round(s), round(min(v, best)[1], 4)])  # [seconds, cost of the best so far]; it may rise when that one breaks fewer rules
                if v < best:
                    if seen:
                        log["found"].append([round(s), changes(seen, look)])
                        print("        better because its designs changed:", log["found"][-1][1], flush=True)
                    best, seen, replaced = v, look, replaced + 1
                    out.parent.mkdir(exist_ok=True)
                    torch.save(snap.state_dict(), part)
                    waiting = not _swap(part, out)  # one step, so the engine never loads half a file; Windows refuses while it reads
                log.update(running=live, updates=steps.value, seconds=round(s), last=round(v[1], 4), broken=v[0], updated=time.time())
                _write(out.with_suffix(".json"), log)
            time.sleep(LIVE_S if live else 0)
    finally:
        if awake:
            _awake(False)
        stop.set()  # after an error too: the program cannot end while a worker trains
        for x in procs:
            x.join(120)
            if x.is_alive():
                x.terminate()
        if waiting and not _swap(part, out, 100):
            print(f"The best brain was NOT saved: {out} is in use. It is in {part}: rename it by hand.", flush=True)
        if not keep_archive(100):
            print(f"The best designs were NOT saved: {af} is in use. They are in {af.with_suffix('.tmp')}: rename it by hand.", flush=True)
    experiments.record("train", config, {"best": best[1], "broken": best[0], "replaced": replaced, "updates": steps.value, "awake_s": round(s),
                                         "history": log["history"], "archive": len(archive)},
                       seeds={"torch": seed, "workers": [seed + r for r in range(workers)], "maps": 1, "validation": 999},
                       evals=evals.value + sim.EVALS, start=t0)
    return best[1]


if __name__ == "__main__":
    if sys.argv[1:] == ["--design"]:
        final()
        sys.exit()
    if len(sys.argv) > 1:  # keep improving the saved policy (lr 1e-4 worked best for that), or start one
        lock = socket.socket()
        try:
            lock.bind(("127.0.0.1", LOCK_PORT))
        except OSError:
            print("The AI is already training (another window).")
            sys.exit()
        train(float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4, lr=1e-4 if MODEL.exists() else 2e-4,
              start=MODEL if MODEL.exists() else None)
        sys.exit()
    import bench  # self-check on Mandl with an untrained network: paths, rules, one learning step, locked routes

    torch.manual_seed(0)
    p = bench.problem()
    p.max_route_min = 25
    G, net = Graph(p, 6), Net()
    for e, j in zip(*np.nonzero(np.isfinite(routes.quickest(p)[0]) & ~np.eye(G.n, dtype=bool))):
        pth = routes.path(G.pred, e, j)
        assert G.hops[e, j] == len(pth) - 1 and set(np.flatnonzero(G.on[e, j].numpy())) == set(pth[1:]) and G.first[e, j] == pth[1]
    sets, ms = learn(net, torch.optim.Adam(net.parameters()), G, 8)
    score = [m["score"] for m in ms]
    for rs in sets:
        m = evaluate(p, rs)
        assert len(rs) == 6 and routes.valid(p, rs) and max(m["route_min"]) <= 25 and m["score"] in score, rs
    lock = [[0, 1, 2]]
    G = Graph(p, 3, lock)
    rs = rollout(net, G, 4, gen=torch.Generator().manual_seed(0))[0]
    assert all(r[0] == lock[0] and len(r) == 3 and routes.valid(p, r) for r in rs), rs
    assert all(np.isfinite(routes.quickest(synthetic(np.random.default_rng(s)))[0]).all() for s in range(20))  # connected
    p.rest_end = np.isin(np.arange(p.od.shape[0]), [0, 2, 4, 6, 8, 10, 12, 14])  # routes start and end only at these
    rs = [r for x in rollout(net, Graph(p, 6), 16, gen=torch.Generator().manual_seed(0))[0] for r in x]
    assert all(p.rest_end[r[0]] for r in rs) and sum(not p.rest_end[r[-1]] for r in rs) <= len(rs) // 20, rs  # too short to cut back: rare
    short = lambda: sum(evaluate(p, [r])["route_min"][0] < 15 for x in rollout(net, Graph(p, 6), 16, gen=torch.Generator().manual_seed(0))[0]
                        for r in x)
    free = short()
    p.min_route_min = 15.0  # a route ends only once it runs 15 min, unless stuck (then cut back: the score pays, sim.SHORT)
    assert short() < free, free
    p.min_route_min, p.headways, p.budget = 0.0, (30, 30, 60), 64.0
    G = Graph(p, 6)
    s = Rollouts(G, 2)
    assert s.features(s.mask()).shape == (2, G.n, FD)
    p.budget = 100.0
    assert not torch.equal(G.x, Graph(p, 6).x)  # the network reads the buses
    x, h = Graph(p, 6).x, p.service_hours
    p.budget_vh, p.budget_km = 200.0 * h, 200.0 * h * BUS_KMH  # enough for 200 buses: the 100 stay
    assert torch.equal(x, Graph(p, 6).x)
    p.budget_km = 40.0 * h * BUS_KMH  # E2: the km pay for 40 of the 100, and the network reads 40
    assert abs(_fleet(p) - 40) < 1e-9 and not torch.equal(x, Graph(p, 6).x)
    p.budget_vh = p.budget_km = 0.0
    p.rider_value = 25.0  # price mode: no fleet in the features, the rider's value instead
    x = Graph(p, 6).x
    assert x.shape[1] == FS and float(x[0, -1]) == 0.5 and not x[:, -3:-1].any(), x[0]
    p.rider_value = 0.0
    # T-C3: a sample's own decisions replay to the same features, imitating them makes them likelier, a forbidden one fails
    G = Graph(p, 6)
    sets, trace = rollout(net, G, 4, gen=torch.Generator().manual_seed(1))
    tr = single(trace, 1)
    rp, rr = replay(G, [int(t[3]) for t in tr])
    assert rr == sets[1] and len(rp) == len(tr) and all(torch.allclose(u[0], v[0], atol=1e-5) for u, v in zip(tr, rp))
    assert replay(G, [G.n]) is None  # "end the route" before one starts
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    l0 = imitate(net, opt, G, rp)
    for _ in range(5):
        l1 = imitate(net, opt, G, rp)
    assert l1 < l0, (l0, l1)
    # T-C5: moves beat a greedy design, and their decisions replay to the very routes and score; G stays unlocked
    (rs,), trace = rollout(net, G, 1, greedy=True)
    key = _rank(p, rs)
    new = polish(net, G, key, rs, [int(t[3]) for t in trace], 8, torch.Generator().manual_seed(0), np.random.default_rng(0))
    assert new is not None and new[0] < key, key
    rr = replay(G, new[1])[1]
    assert _rank(p, rr) == new[0] and len(rr) == 6 and routes.valid(p, rr) and G.locked == [], rr
    # the repairs to imitate are the moves' decisions where made: kept routes locked (feature -2: share of routes done)
    assert new[2] and float(new[2][0][0][0, 0, -2]) > 0, new[2][0][0][0, 0]
    l0 = imitate(net, opt, G, new[2])  # made on G with routes locked, imitated on G: the same city encoding
    for _ in range(5):
        l1 = imitate(net, opt, G, new[2])
    assert l1 < l0, (l0, l1)
    full = Graph(p, 1, lock)  # every route locked, as when the routes joining the main towns fill a design: nothing to redraw
    assert polish(net, full, _rank(p, lock), [], [], 2, torch.Generator(), np.random.default_rng(0)) is None
    # the judge that saves a brain: one with a T-shaped route loses to a clean one even at a better score, else cost decides
    clean, fork, worse = {"violation": 0.0, "score": 2.0}, {"violation": 0.05, "score": 1.0}, {"violation": 0.0, "score": 3.0}
    g = [_grade([p, p], [x, clean], [1.0, 1.0]) for x in (clean, worse, fork)]
    assert g[0] < g[1] < g[2] and g[2][1] < g[0][1] and abs(g[0][1] - 2.0) < 1e-9, g
    w = Net().state_dict()  # a brain from before the rider's value (FS 16) loads and reads it as zero
    w["inp.weight"] = w["inp.weight"][:, :16]
    w = _weights(w)
    assert w["inp.weight"].shape[1] == FS and not w["inp.weight"][:, 16:].any()
    a = {"riders": 900.0, "covered": 5000.0, "d0": 0.2, "unserved": 0.05, "att": 60.0, "walk": 15.0, "fleet": 100.0, "total_km": 500.0,
         "shuttle": 2, "local": 3, "intertown": 1}
    msg = changes(a, a | {"d0": 0.25, "att": 60.3, "local": 4})  # 0.3 min is under 1%: not mentioned
    assert msg == "direct trips 20.0% -> 25.0%; routes: local 3 -> 4", msg
    now, sim.SCORE_VERSION = sim.SCORE_VERSION, "v-test"  # new score rules: new training maps, the old file untouched
    import kelantan

    want = f"rl_cities-v-test-free{'-ecrl' if kelantan.ECRL_ON else ''}.pkl"
    assert cities_file().name == want and not cities_file().exists()
    sim.SCORE_VERSION = now
    print("ok", "untrained scores", np.round(np.sort(score), 2).tolist())
