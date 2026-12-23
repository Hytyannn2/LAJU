"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { flushSync } from "react-dom";
import Budget from "./Budget";
import { call } from "./call";
import type { Pad } from "./MapView";
import { Box, Control, Facts, Help, Seg, n0, type Fact, type Pick } from "./ui";

export type LatLng = [number, number];
export type BBox = [number, number, number, number]; // south, west, north, east
// BAS.MY as it runs today (engine /basmy): official stops, each way's road traced from a real bus's GPS ("road"; else
// "shape", the official stops joined straight). Its buses now (engine /basmy/live), from the GPS logger.
export type BasmyRoute = { code: string; name: string; color: string; ways: { direction: string; road?: LatLng[]; shape: LatLng[] }[] };
export type BasmyBus = { bus: string; lat: number; lng: number; time: string; trip: string; route: string | null };
type Stop = { id: string; lat: number; lng: number; name: string; road: string; key: boolean; routes: number[] };
type Metrics = {
  score: number;
  att: number;
  unserved: number;
  d0: number;
  d1: number;
  d2: number;
  dun: number;
  fleet: number;
  total_km: number;
  route_km: number[];
  route_min: number[];
  route_min_back: number[];
  peak_hour_load: number[];
  category: (keyof typeof CATEGORY)[];
  headway: number[]; // minutes between buses per route: the planner's headway, or less where a route is busy
  buses: number[];
  express: boolean[][]; // per route, per link between key stops: skips the stops between them
  walk: number; // minutes walked to and from stops, per trip (included in att)
  riders?: number; // score v3 (since 2026-10-29): bus trips a day, people near a served stop, the bus budget
  boardings?: number;
  covered?: number;
  budget?: number;
  periods?: (number | null)[][]; // Phase 3 (2026-10-29): per route, minutes between buses in each period (null = none then)
  fleet_k?: number[]; // buses on the road in each period
  hubs?: number[]; // key stops where changes are timed (buses meet)
  bus_km_day?: number; // km all buses drive in a day, empty runs included
  empty_km_day?: number; // empty runs from depots and back
  electric?: boolean[]; // an electric bus can run the route on its range plus charging in layovers
  changed?: number; // Phase 4 (2026-11-01): routes changed since training started (each 0-1)
  apart?: number; // score v4.4 (2026-12-19): share of the pairs of main towns, one a jajahan, that no trip with 2 changes joins
};
// Phase 4: why a route exists (engine sim.explain); names of key stops
type Why = {
  role: keyof typeof ROLE;
  boardings: number; // riders boarding it a day
  direct: number; // of them, riding it the whole way
  pairs: [string, string, number][]; // the busiest of those trips, both ways
  lost_riders: number; // without it (its buses on the other routes); below 0 = its buses would carry more elsewhere
  lost_covered: number; // people whose only stop near home it has
  only: string[]; // key stops no other route serves
};
export type Design = {
  id: string;
  routes: { stops: string[]; path: LatLng[] }[];
  stops: Stop[];
  coverage: number;
  metrics: Metrics;
  max_route_min: number; // 0 = no cap
  people: number;
  trips: number;
  dosm_year: string;
  periods?: [string, number, number][]; // name, from, to (hour of the day)
  why?: Why[]; // per route; left out while training (added when paused)
};
type Run = {
  id: string;
  name: string;
  optimizer: string;
  routes: number;
  stops: number;
  coverage: number;
  score: number;
  att: number;
  unserved: number;
  d0: number;
  fleet: number;
  total_km: number;
  riders?: number | null;
  covered?: number | null;
  robust?: { default: number; low: number; high: number } | null;
  trained_s: number;
  training: boolean;
};
type Form = {
  name: string;
  n_routes: number;
  n_stops: number;
  headways: number[]; // shuttle, local, inter-town
  max_route_min: number;
  optimizer: string;
  seconds: number;
  max_buses: number;
  max_km: number; // length of all lines, 0 = no limit
  max_bus_km: number; // km all buses may drive in a day, 0 = no limit
  max_vh: number; // hours all buses may drive in a day, 0 = no limit
};
type Train = {
  running: boolean;
  mode?: "routes" | "stops"; // what the running training changes: routes only, or stop spots too
  generation: number;
  seconds: number;
  history: [number, number][]; // [training seconds, best cost RM/trip]: generation 0, then every improvement
  error: string | null;
  design?: Omit<Design, "id">; // the best design so far, sent when newer than what we have
};
type School = {
  running: boolean;
  cities?: number;
  updates?: number;
  seconds?: number;
  last?: number; // latest check: AI cost / baseline cost on maps it never trains on
  history: [number, number][]; // [training seconds, best so far], every time the saved policy improves
  found?: [number, string][]; // [training seconds, how its designs changed], at each improvement
  live?: { n: number } & Partial<Live>; // just { n } when we already have frame n
};
// The AI's own design of the Kelantan network while it trains (engine rl.frame), redrawn every few seconds.
type Live = {
  n: number;
  name?: string; // the saved run whose map it designs (engine rl.TARGET); before 2026-11-07 the Kelantan network
  seconds: number;
  now: Omit<Design, "id">;
  best: Omit<Design, "id">;
  best_at: number;
};

const MapView = dynamic(() => import("./MapView"), {
  ssr: false,
  loading: () => <p className="grid h-full place-items-center">Loading the map…</p>,
});

const TABS = [
  ["budget", "Budget"],
  ["design", "Design"],
  ["result", "Result"],
  ["saved", "Saved"],
] as const;
type Tab = (typeof TABS)[number][0] | "ai"; // ai: the AI lab, opened from Design, Advanced
const KELANTAN: BBox = [4.5, 101.3, 6.3, 102.7]; // the whole state, as engine/server.py KELANTAN
const STATE_NETWORK = "Kelantan network"; // the saved run that stays on top of the Saved list
const COLORS = ["#60a5fa", "#f87171", "#4ade80", "#c084fc", "#1746c9", "#22d3ee", "#f472b6", "#e10069", // 16, one a route in a 16-route design:
  "#695aff", "#a8bf00", "#009600", "#c300d2", "#0087b4", "#87a587", "#a569a5", "#ff3cff"]; // two buses in one colour look like one route that forks. None is orange: that is BAS.MY today
const CATEGORY = { shuttle: "Shuttle", local: "Local", intertown: "Inter-town" }; // engine order: sim.CATEGORIES
const ROLE = {
  trunk: ["Trunk", "a main line: a bus every 15 min or better at its busiest"],
  feeder: ["Feeder", "brings riders to other buses: 30% or more of its riders change"],
  coverage: ["Coverage", "a bus for the people along it, even where few ride"],
} as const; // engine sim.TRUNK_MIN, sim.FEEDER_SHARE
function whyText(w: Why) {
  const pairs = w.pairs.map(([a, b]) => (a === b ? `along ${a}` : `${a} ↔ ${b}`));
  const only = [...new Set(w.only)];
  return (
    `${n0(w.boardings)} riders a day, ${n0(w.direct)} of them the whole way` +
    (pairs.length ? ` (most: ${pairs.join("; ")})` : "") +
    `. Without it: ${w.lost_riders >= 0 ? `${n0(w.lost_riders)} fewer riders` : `its buses would carry ${n0(-w.lost_riders)} more riders on other routes`}` +
    `, ${n0(w.lost_covered)} people lose their only stop near home` +
    (only.length ? `; no other bus at ${only.join(", ")}` : "") +
    "."
  );
}
const OPTIMIZERS: Record<string, string> = {
  "rl+ga": "AI and search",
  rl: "AI only",
  ga: "Search only",
  baseline: "Simple method",
};
const FORM: Form = { name: "", n_routes: 16, n_stops: 40, headways: [30, 30, 60], max_route_min: 90, optimizer: "rl+ga", seconds: 20, max_buses: 64, max_km: 0, max_bus_km: 0, max_vh: 0 };
// Fixed values, so the map does not redraw for a new empty list.
const NONE = new Set<number>();
const NO_ROUTES: BasmyRoute[] = [];
const NO_BUSES: BasmyBus[] = [];
const ALL = () => true;
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const when = (id: string) => `${+id.slice(10, 12)} ${MONTHS[+id.slice(8, 10) - 1]} ${id.slice(4, 8)}, ${id.slice(13, 15)}:${id.slice(15, 17)}`;
const dur = (s: number) =>
  s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.floor(s % 60)} s` : `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;

// A number to type, for the settings few people need. children: its "?".
function Num({ children, ...pick }: Pick & { children?: ReactNode }) {
  return (
    <div className="field">
      <span>
        {pick.label}
        {children}
      </span>
      <Box {...pick} />
    </div>
  );
}

// What the engine is doing now, with a clock, so a long wait never looks stuck.
function Busy({ label }: { label: string }) {
  const [from] = useState(Date.now);
  const [s, setS] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setS((Date.now() - from) / 1000), 1000);
    return () => clearInterval(id);
  }, [from]);
  return (
    <div className="status">
      <span role="status">{label}</span>
      <span className="shrink-0">{dur(s)}</span>
    </div>
  );
}

// Best cost so far over training time. A step line: the best only moves when the AI finds a better design. A rise means
// the rules changed and re-scored the design; only the part since then compares like with like, so only that is drawn.
function Curve({ h: all, seconds, fmt = (v) => `score ${v.toFixed(3)}`, what = "Best score" }: { h: [number, number][]; seconds: number; fmt?: (v: number) => string; what?: string }) {
  const [hover, setHover] = useState<number | null>(null);
  const h = all.slice(Math.max(0, all.findLastIndex(([, s], i) => i > 0 && s > all[i - 1][1])));
  const t0 = h[0][0];
  const T = Math.max(seconds, h[h.length - 1][0], t0 + 1);
  const hi = h[0][1];
  const lo = h[h.length - 1][1];
  const x = (t: number) => ((t - t0) / (T - t0)) * 300;
  const y = (s: number) => (hi > lo ? 6 + ((hi - s) / (hi - lo)) * 76 : 44);
  const points = h
    .flatMap(([t, s], i) => (i ? [[t, h[i - 1][1]], [t, s]] : [[t, s]]))
    .concat([[T, lo]])
    .map(([t, s]) => `${x(t)},${y(s)}`)
    .join(" ");
  const at = h[hover ?? h.length - 1];
  return (
    <figure className="flex flex-col gap-1">
      <svg
        viewBox="0 0 300 90"
        className="w-full touch-none"
        role="img"
        aria-label={`${what} went from ${fmt(hi)} to ${fmt(lo)} in ${dur(T - t0)}`}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const t = t0 + ((e.clientX - r.left) / r.width) * (T - t0);
          setHover(Math.max(0, h.findLastIndex(([ht]) => ht <= t)));
        }}
        onPointerLeave={() => setHover(null)}
      >
        <line x1="0" x2="300" y1="89.5" y2="89.5" stroke="var(--edge)" vectorEffect="non-scaling-stroke" />
        {hover !== null && <line x1={x(at[0])} x2={x(at[0])} y1="0" y2="90" stroke="var(--soft)" vectorEffect="non-scaling-stroke" />}
        <polyline points={points} fill="none" stroke="var(--laju)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
        <circle cx={x(hover === null ? T : at[0])} cy={y(at[1])} r={4} fill="var(--laju)" stroke="var(--panel)" strokeWidth={2} />
      </svg>
      <figcaption className="soft flex justify-between gap-2">
        <span>{hover === null ? `${fmt(hi)} to ${fmt(lo)}` : `${fmt(at[1])} at ${dur(at[0])}`}</span>
        <span>{dur(T)}</span>
      </figcaption>
      <details>
        <summary>Every improvement ({h.length})</summary>
        <div className="max-h-40 overflow-y-auto">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>{what}</th>
              </tr>
            </thead>
            <tbody>
              {h.map(([t, s], i) => (
                <tr key={i}>
                  <td>{dur(t)}</td>
                  <td>{fmt(s)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

export default function Designer() {
  const [view, setView] = useState<BBox | null>(null);
  const [focus, setFocus] = useState<BBox | null>(null); // where a new design is; null leaves the map where it is
  const [form, setForm] = useState<Form>(FORM);
  const [design, setDesign] = useState<Design | null>(null);
  const [locked, setLocked] = useState<Set<number>>(new Set());
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [runs, setRuns] = useState<Run[]>([]);
  const [listing, setListing] = useState(true); // the list of saved designs is on its way
  const [compare, setCompare] = useState<string[]>([]);
  const [train, setTrain] = useState<Train | null>(null);
  const [school, setSchool] = useState<School | null>(null);
  const [live, setLive] = useState<Live | null>(null);
  const [liveView, setLiveView] = useState<"now" | "best">("now");
  const [wide, setWide] = useState(false); // the panels are hidden
  const [streets, setStreets] = useState(false); // a street map in place of the satellite photo
  const [printing, setPrinting] = useState<BBox | null>(null); // the PDF report is being made, of this part of the map
  const [tab, setTab] = useState<Tab>("budget");
  const [drawn, setDrawn] = useState<Design | null>(); // the network the Budget page puts on the map; undefined: not known yet
  const [showBuses, setShowBuses] = useState(true);
  const [toast, setToast] = useState<string | null>(null);
  const [desktop, setDesktop] = useState<NotificationPermission | "">("");
  const [shown, setShown] = useState<{ id: string; routes: Set<number> } | null>(null); // route filter; another design = all

  const [basmy, setBasmy] = useState<BasmyRoute[]>([]);
  const [basmyLive, setBasmyLive] = useState<BasmyBus[] | null>(null); // null: not asked yet
  const [showBasmy, setShowBasmy] = useState<boolean | null>(null); // null: until the planner chooses, on only while no design is open
  const ours = tab === "budget" ? drawn : tab === "ai" && live ? live[liveView] : design; // the network on the map
  const basmyOn = tab === "budget" ? drawn === null : (showBasmy ?? !ours); // the Budget page shows BAS.MY or a new network, never both

  const set = (patch: Partial<Form>) => setForm({ ...form, ...patch });
  const refreshRuns = () => {
    setListing(true);
    return call<Run[]>("/engine/runs")
      .then(setRuns)
      .catch(() => {})
      .finally(() => setListing(false));
  };
  useEffect(() => {
    call<Run[]>("/engine/runs")
      .then(setRuns)
      .catch(() => {})
      .finally(() => setListing(false));
    call<BasmyRoute[]>("/engine/basmy").then(setBasmy).catch(() => {});
  }, []);

  // BAS.MY's buses where the GPS logger last saw them: every 30 s, as often as the feed updates.
  useEffect(() => {
    if (!basmyOn) return;
    const tick = () => call<{ buses: BasmyBus[] }>("/engine/basmy/live").then((d) => setBasmyLive(d.buses)).catch(() => setBasmyLive([]));
    tick();
    const id = window.setInterval(tick, 30000);
    return () => clearInterval(id);
  }, [basmyOn]);

  // Printing from the browser's own menu gives the same report as the PDF button.
  useEffect(() => {
    const before = () => flushSync(() => setPrinting((p) => p ?? view ?? KELANTAN));
    const after = () => setPrinting(null);
    window.addEventListener("beforeprint", before);
    window.addEventListener("afterprint", after);
    return () => {
      window.removeEventListener("beforeprint", before);
      window.removeEventListener("afterprint", after);
    };
  }, [view]);
  function print() {
    setPrinting(view ?? KELANTAN);
    window.setTimeout(() => window.print(), 1500); // the map needs a moment to load its photos at the new size
  }

  // The deep-RL designer's own training (python rl.py <minutes>), live: every 5 s while it trains, else every minute.
  // Each improvement while the page is open pops up, and on the desktop too once the planner allowed it.
  useEffect(() => {
    let alive = true;
    let timer = 0;
    let seen = -1; // improvements already shown
    let frame = 0; // the live design we have
    const tick = async () => {
      const s = await call<School>(`/engine/rl/training?live=${frame}`).catch(() => null);
      if (!alive) return;
      if (s) {
        if (seen > 0 && s.history.length > seen) {
          const what = s.found?.[s.found.length - 1]?.[1];
          const text = `The AI improved: ${s.history[seen - 1][1].toFixed(3)}× to ${s.history[s.history.length - 1][1].toFixed(3)}× the simple method's cost.${what ? ` Its designs changed: ${what}.` : ""}`;
          setToast(text);
          window.setTimeout(() => setToast((t) => (t === text ? null : t)), 30000);
          if (typeof Notification !== "undefined" && Notification.permission === "granted") new Notification("LAJU AI got better", { body: text });
        }
        seen = s.history.length;
        if (s.live) frame = s.live.n;
        if (s.live?.now) setLive(s.live as Live);
        setSchool(s);
      }
      timer = window.setTimeout(tick, s?.running ? 5000 : 60000);
    };
    tick();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, []);

  // While training runs, poll its progress; the map follows the best design so far.
  const runId = design?.id;
  const training = !!train?.running;
  useEffect(() => {
    if (!runId || !training) return;
    let since = 0;
    let alive = true;
    let timer = 0;
    const tick = async () => {
      try {
        const s = await call<Train>(`/engine/runs/${runId}/train?since=${since}`);
        if (!alive) return;
        since = s.history.length;
        if (s.design) setDesign({ id: runId, ...s.design });
        setTrain(s);
        if (s.running) timer = window.setTimeout(tick, 2000);
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : String(e));
      }
    };
    timer = window.setTimeout(tick, 500);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [runId, training]);

  async function run(label: string, fn: () => Promise<void>) {
    setBusy(label);
    setError("");
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  }

  function designNetwork() {
    const byId = new Map(design?.stops.map((s) => [s.id, s]));
    const keep = design ? [...locked].sort((a, b) => a - b).map((i) => design.routes[i]) : [];
    const lockedStops = keep.map((r) =>
      r.stops.flatMap((id) => {
        const s = byId.get(id);
        return s?.key ? [{ lat: s.lat, lng: s.lng, name: s.name }] : [];
      }),
    );
    run("Designing the network…", async () => {
      const d = await call<Design>("/engine/design", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...form,
          bbox: view,
          locked: lockedStops,
        }),
      });
      setDesign(d);
      setTab("result");
      setTrain(null);
      setLocked(new Set(lockedStops.map((_, i) => i)));
      refreshRuns();
    });
  }

  function startTraining(stops = false) {
    if (!design) return;
    run(stops ? "Getting ready to move stops, about 25 seconds…" : "Getting ready, about 20 seconds…", async () => {
      setTrain(await call<Train>(`/engine/runs/${design.id}/train${stops ? "?stops=true" : ""}`, { method: "POST" }));
      refreshRuns();
    });
  }

  function pauseTraining() {
    if (!design) return;
    run("Pausing and saving…", async () => {
      const s = await call<Train>(`/engine/runs/${design.id}/pause?since=-1`, { method: "POST" }); // always the design: why each route exists
      if (s.design) setDesign({ id: design.id, ...s.design });
      setTrain(s);
      refreshRuns();
    });
  }

  function load(id: string) {
    run("Opening the design…", async () => {
      const r = await call<{ input: Form & { bbox: BBox }; output: Omit<Design, "id"> }>(`/engine/runs/${id}`);
      const { bbox, ...rest } = r.input;
      setDesign({ id, ...r.output });
      setTab("result");
      setTrain(await call<Train>(`/engine/runs/${id}/train`));
      setLocked(new Set());
      setForm({ ...FORM, ...Object.fromEntries(Object.keys(FORM).map((k) => [k, rest[k as keyof Form] || FORM[k as keyof Form]])) }); // its own limits too, so designing again stays fair
      setFocus(bbox);
    });
  }

  const m = design?.metrics;
  const all = !shown || shown.id !== design?.id; // no filter set on this design
  const visible = useCallback((i: number) => !shown || shown.id !== runId || shown.routes.has(i), [shown, runId]);
  const nShown = design ? (all ? design.routes.length : shown.routes.size) : 0;
  const toggleRoute = (i: number) => {
    if (!design) return;
    const next = new Set(design.routes.map((_, k) => k).filter(visible));
    if (next.has(i)) next.delete(i);
    else next.add(i);
    setShown({ id: design.id, routes: next });
  };
  const pair = compare.map((id) => runs.find((r) => r.id === id)).filter((r): r is Run => !!r);
  const saved = [...runs].sort((a, b) => Number(b.name === STATE_NETWORK) - Number(a.name === STATE_NETWORK)); // the state network stays on top
  const shownName = live?.name ?? STATE_NETWORK; // the run whose map the AI lab draws
  const state = runs.find((r) => r.name === shownName);
  const quiet = train?.history.length ? train.seconds - train.history[train.history.length - 1][0] : 0; // training time since the last better design
  const keyStops = design ? new Map(design.stops.filter((s) => s.key).map((s) => [s.id, s.name])) : null;
  const ends = (r: Design["routes"][number]) => {
    const names = r.stops.flatMap((id) => keyStops?.get(id) ?? []);
    return `${names[0]} ↔ ${names[names.length - 1]}`;
  };
  // A whole number of the form, kept inside what the engine takes.
  const num = (k: "n_routes" | "n_stops" | "max_route_min" | "seconds" | "max_buses" | "max_km" | "max_bus_km" | "max_vh", min: number, max: number) => ({
    value: form[k],
    min,
    max,
    onChange: (v: number) => set({ [k]: Math.round(Math.min(max, Math.max(min, v))) }),
  });
  const open = (k: Tab) => {
    setTab(k);
    if (k === "saved" || k === "ai") refreshRuns();
    if (k === "ai" && live) setFocus([...KELANTAN]);
  };
  const pad: Pad = [80, tab === "budget" && !wide ? 480 : 30, 30, wide ? 30 : 440]; // MapView reads the numbers, not the array

  return (
    <main className={`app${wide ? " wide" : ""}${printing ? " printing" : ""}`}>
      <nav aria-label="Pages">
        <b>LAJU</b>
        {TABS.map(([k, label]) => (
          <button key={k} aria-current={tab === k || (tab === "ai" && k === "design") ? "page" : undefined} onClick={() => open(k)}>
            {label}
            {k === "result" && training && <i className="live" role="img" aria-label="improving now" />}
          </button>
        ))}
      </nav>

      <div className="map">
        <MapView
          design={ours ?? null}
          colors={COLORS}
          simple={tab === "budget"}
          streets={streets}
          locked={ours === design ? locked : NONE}
          showBuses={showBuses && tab !== "budget"}
          visible={ours === design ? visible : ALL}
          basmy={basmyOn ? basmy : NO_ROUTES}
          basmyLive={basmyOn ? (basmyLive ?? NO_BUSES) : NO_BUSES}
          focus={printing ?? (tab === "budget" ? KELANTAN : focus)}
          pad={pad}
          onView={setView}
        />
      </div>
      <div className="mapbar">
        <Seg
          label="Map"
          value={streets ? "streets" : "photo"}
          onChange={(k) => setStreets(k === "streets")}
          options={[
            ["photo", "Satellite"],
            ["streets", "Streets"],
          ]}
        />
        {tab !== "budget" && (
          <button aria-pressed={basmyOn} onClick={() => setShowBasmy(!basmyOn)}>
            <i style={{ background: "var(--basmy)" }} />
            BAS.MY today{basmyOn && basmyLive?.length ? `, ${basmyLive.length} buses now` : ""}
          </button>
        )}
        <button aria-pressed={wide} onClick={() => setWide(!wide)}>
          {wide ? "Show panel" : "Hide panel"}
        </button>
      </div>

      {/* always there, so its numbers stay when another page is opened */}
      <div hidden={tab !== "budget"}>
        <Budget onDraw={setDrawn} />
      </div>

      {tab === "design" && (
        <div className="left">
          <section className="card">
            <h1>Design a network</h1>
            <p className="soft">Move the map to the area you want. Zoom out for all of Kelantan.</p>
            <Control label="Bus routes" unit="routes" {...num("n_routes", 1, 60)} />
            <Control label="Buses" unit="buses" {...num("max_buses", 16, 400)} />
            {locked.size > 0 && <p>{locked.size === 1 ? "1 locked route stays" : `${locked.size} locked routes stay`} as in the open design.</p>}
            {(form.max_bus_km > 0 || form.max_vh > 0) && (
              <p className="field">
                Must stay under {[form.max_bus_km && `${n0(form.max_bus_km)} km`, form.max_vh && `${n0(form.max_vh)} bus-hours`].filter(Boolean).join(" and ")} a day.
                <button className="use shrink-0" onClick={() => set({ max_bus_km: 0, max_vh: 0 })}>
                  No limit
                </button>
              </p>
            )}
            <button className="go" disabled={!!busy || !view || training} onClick={designNetwork}>
              Design network for this map view
            </button>
            <p className="soft">
              {training ? "The AI is still improving the open design. Pause it on the Result page first." : `Takes about ${Math.max(2, Math.round((form.seconds + 80) / 60))} minutes.`}
            </p>
            <details>
              <summary>Advanced</summary>
              <div className="grid gap-2">
                <label className="field">
                  Name
                  <input value={form.name} onChange={(e) => set({ name: e.target.value })} placeholder="optional" />
                </label>
                <label className="field">
                  Designer
                  <select value={form.optimizer} onChange={(e) => set({ optimizer: e.target.value })}>
                    {Object.entries(OPTIMIZERS).map(([k, v]) => (
                      <option key={k} value={k}>
                        {v}
                      </option>
                    ))}
                  </select>
                </label>
                {form.optimizer !== "baseline" && (
                  <Num label="Search time, seconds" {...num("seconds", 1, 600)}>
                    <Help id="search-help">How long the AI looks for better routes. Reading the map and scoring add about 80 seconds more.</Help>
                  </Num>
                )}
                <Num label="AI key stops" {...num("n_stops", 5, 150)}>
                  <Help id="stops-help">The main stops the AI places where people live and travel. It adds smaller stops along the way, only on roads where a bus can stop safely.</Help>
                </Num>
                {Object.values(CATEGORY).map((label, c) => (
                  <Num
                    key={label}
                    label={`${label}: a bus every, min`}
                    value={form.headways[c]}
                    min={2}
                    max={120}
                    onChange={(v) => set({ headways: form.headways.map((h, k) => (k === c ? Math.round(Math.min(120, Math.max(2, v))) : h)) })}
                  >
                    {c === 0 && (
                      <Help id="kind-help">
                        <p>The longest wait allowed. Busy routes run more often.</p>
                        <p>Shuttle: under 20 km and 25 stops. Local: up to 40 km and 65 stops. Inter-town: longer.</p>
                      </Help>
                    )}
                  </Num>
                ))}
                <Num label="Longest route one way, min" {...num("max_route_min", 0, 600)} />
                <Num label="Total length of lines, km" {...num("max_km", 0, 10_000)}>
                  <Help id="length-help">The length of all lines on the map added up, not the km driven in a day.</Help>
                </Num>
                <Num label="Km a day, all buses" {...num("max_bus_km", 0, 1_000_000)} />
                <Num label="Bus-hours a day" {...num("max_vh", 0, 100_000)} />
                <p className="soft">In the last four, 0 means no limit.</p>
                <button className="use" onClick={() => open("ai")}>
                  AI lab{school?.running ? ": training now" : ""}
                </button>
              </div>
            </details>
          </section>
        </div>
      )}

      {tab === "ai" && (
        <div className="left">
          <section className="card">
            <div className="field">
              <h1>AI lab</h1>
              <button className="use" onClick={() => open("design")}>
                Back
              </button>
            </div>
            {!school?.history.length ? (
              <p>No AI training recorded yet.</p>
            ) : (
              <>
                <p>
                  The AI {school.running ? "is practising" : "has practised"} on {school.cities} Kelantan maps, {n0(school.updates ?? 0)} rounds so far. The best version designs your networks.
                </p>
                <Curve h={school.history} seconds={school.seconds ?? 0} fmt={(v) => `${v.toFixed(3)}×`} what="Cost against the simple method" />
                <p className="soft">1.000× is as good as the simple method. Lower is better.{school.running && school.last !== undefined && ` Latest check: ${school.last.toFixed(3)}×.`}</p>
                {!!school.found?.length && (
                  <details>
                    <summary>What it learned</summary>
                    <ul className="grid gap-1">
                      {school.found
                        .slice(-5)
                        .reverse()
                        .map(([t, what]) => (
                          <li key={t}>
                            <span className="soft">{dur(t)}:</span> {what}
                          </li>
                        ))}
                    </ul>
                  </details>
                )}
                {typeof Notification !== "undefined" && (
                  <button className="use" disabled={(desktop || Notification.permission) !== "default"} onClick={() => Notification.requestPermission().then(setDesktop)}>
                    {{ default: "Tell me when it improves", granted: "You will be told when it improves", denied: "Notifications are blocked in this browser" }[desktop || Notification.permission]}
                  </button>
                )}
              </>
            )}
          </section>
          {live && (
            <section className="card">
              <h2>Its own design, on the map now</h2>
              <Seg
                label="Which version"
                value={liveView}
                onChange={setLiveView}
                options={[
                  ["now", `Now, ${dur(live.seconds)}`],
                  ["best", `Best, at ${dur(live.best_at)}`],
                ]}
              />
              <Facts
                rows={[
                  ["Map", shownName],
                  ["Score, lower is better", live[liveView].metrics.score.toFixed(3) + (state ? ` (saved design ${state.score.toFixed(3)})` : "")],
                  ["Trips it cannot carry", pct(live[liveView].metrics.unserved) + (state ? ` (saved design ${pct(state.unserved)})` : "")],
                  ["Direct trips", pct(live[liveView].metrics.d0)],
                  ["Buses", String(live[liveView].metrics.fleet)],
                  ["People within 500 m", pct(live[liveView].coverage)],
                ]}
              />
            </section>
          )}
        </div>
      )}

      {tab === "result" && !(design && m) && (
        <div className="left">
          <section className="card">
            <h1>No design open yet</h1>
            <button className="go" onClick={() => open("design")}>
              Design a network
            </button>
            <button className="use" onClick={() => open("saved")}>
              Open a saved one
            </button>
          </section>
        </div>
      )}
      {tab === "result" && design && m && (
        <div className="left">
          <section className="plate">
            <p>{runs.find((r) => r.id === design.id)?.name || `Design of ${when(design.id)}`}</p>
            {m.riders !== undefined ? (
              <h1>
                {n0(m.riders)} riders <small>a day</small>
              </h1>
            ) : (
              <h1>
                RM {m.score.toFixed(2)}{" "}
                <small>a trip, old score</small>
              </h1>
            )}
            <dl>
              {[
                ["Buses on the road", n0(m.fleet)],
                ...(m.bus_km_day ? [["Km a day", n0(m.bus_km_day)]] : []),
                ["People near a stop", m.covered === undefined ? pct(design.coverage) : n0(m.covered)],
              ].map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
          </section>

          <section className="card">
            <button className="go noprint" disabled={!!busy} onClick={training ? pauseTraining : () => startTraining()}>
              {training ? "Pause and save" : "Improve this design"}
            </button>
            <div className="soft noprint">
              <span aria-live="polite">
                {!train?.history.length
                  ? training
                    ? "Getting ready…"
                    : "The AI keeps looking for better routes until you pause it."
                  : training
                    ? `${train.mode === "stops" ? "Moving stops" : "Improving"}: ${n0(train.generation)} tries, last better one ${dur(quiet)} ago.`
                    : `Improved for ${dur(train.seconds)}.`}
                {!!train?.history.length && quiet > Math.max(120, train.seconds / 2) && " More time rarely helps now. Try more routes or a smaller area."}
              </span>{" "}
              <Help id="improve-help">Better means a better score: riders, trip time, people reached and running cost together. So riders can dip a little while the design gets better.</Help>
            </div>
            {train?.error && <p className="bad">{train.error}</p>}
            <button className="use noprint" popoverTarget="download">
              Download
            </button>
            <div id="download" popover="auto" className="pop menu">
              <h2>Download</h2>
              <button className="use" popoverTarget="download" onClick={print}>
                Report as PDF
              </button>
              <a className="use" href={`/engine/runs/${design.id}/geojson`} download>
                Map for QGIS (GeoJSON)
              </a>
              <a className="use" href={`/engine/runs/${design.id}/gtfs`} download>
                Timetable (GTFS)
              </a>
            </div>
            <Facts
              rows={[
                ["Average trip", `${m.att.toFixed(0)} min`, `${m.walk.toFixed(0)} walking`],
                ["Direct trips", pct(m.d0), `${pct(m.d1)} with 1 change`],
                ["No bus within 2 changes", pct(m.dun), ""],
              ]}
            />
            <details>
              <summary>More numbers</summary>
              <Facts
                rows={[
                  ["Share of people near a stop", pct(m.covered === undefined ? design.coverage : m.covered / design.people), `of ${n0(design.people)}`],
                  ...(m.apart !== undefined ? ([["Main towns joined", pct(1 - m.apart), "of pairs"]] as Fact[]) : []),
                  ["Trips with 2 changes", pct(m.d2)],
                  ...(m.boardings !== undefined ? ([["Boardings a day", n0(m.boardings)]] as Fact[]) : []),
                  ...(m.budget !== undefined ? ([["Buses allowed", n0(m.budget)]] as Fact[]) : []),
                  ...Object.entries(CATEGORY)
                    .map(([k, label]): Fact => [`${label} buses`, n0(m.category.reduce((n, c, i) => n + (c === k ? m.buses[i] : 0), 0))])
                    .filter(([, n]) => n !== "0"),
                  ...(design.periods && m.fleet_k ? design.periods.map(([name, a, b], k): Fact => [`On the road, ${name}`, n0(m.fleet_k![k]), `${a}:00 to ${b}:00`]) : []),
                  ...(design.why
                    ? Object.entries(ROLE).map(([k, [label]]): Fact => [`${label} routes`, n0(design.why!.filter((w) => w.role === k).length)])
                    : []),
                  ["Stops", n0(design.stops.length)],
                  ["Total length of lines", `${n0(m.total_km)} km`],
                  ...(m.empty_km_day !== undefined ? ([["Empty km a day", n0(m.empty_km_day), "to and from depots"]] as Fact[]) : []),
                  ...(m.hubs ? ([["Stops with timed changes", n0(m.hubs.length)]] as Fact[]) : []),
                  ...(m.electric ? ([["Routes an electric bus can run", n0(m.electric.filter(Boolean).length)]] as Fact[]) : []),
                  ["Trips modelled a day", n0(design.trips)],
                  ["Score, lower is better", m.score.toFixed(3)],
                ]}
              />
              <p className="soft">Model estimates, not ticket counts. Population: DOSM {design.dosm_year}.</p>
            </details>
            <details className="noprint">
              <summary>Advanced</summary>
              <div className="grid gap-2">
                <div className="way">
                  <button className="use flex-1" disabled={!!busy || training} onClick={() => startTraining(true)}>
                    Move stops too
                  </button>
                  <Help id="move-help">Improves the design as above, and also moves stops onto better roads nearby. Slow: some seconds a try.</Help>
                </div>
                {train && train.history.length > 0 && <Curve h={train.history} seconds={train.seconds} />}
              </div>
            </details>
          </section>

          <section className="card">
            <div className="field">
              <h2>{design.routes.length} routes</h2>
              <Help id="route-help">
                <p>Tick a route to show it on the map. Open it to see why it exists.</p>
                <p>
                  <b>Lock</b> keeps a route as it is when you design again.
                </p>
                <p>
                  <b>Moving buses</b>: each yellow dot is a bus. 1 second on screen is 1 minute.
                </p>
              </Help>
            </div>
            <div className="legend noprint">
              <label className="tick">
                <input
                  type="checkbox"
                  checked={nShown === design.routes.length}
                  ref={(el) => {
                    if (el) el.indeterminate = nShown > 0 && nShown < design.routes.length;
                  }}
                  onChange={(e) => setShown(e.target.checked ? null : { id: design.id, routes: new Set() })}
                />
                Show all
              </label>
              <label className="tick">
                <input type="checkbox" checked={showBuses} onChange={(e) => setShowBuses(e.target.checked)} />
                Moving buses
              </label>
            </div>
            <ul className="list">
              {design.routes.map((r, i) => {
                const minutes = Math.round(Math.max(m.route_min[i], m.route_min_back[i]));
                const long = !!design.max_route_min && minutes > design.max_route_min;
                const why = design.why?.[i];
                return (
                  <li key={i}>
                    <input type="checkbox" className="noprint" aria-label={`Show route ${i + 1} on the map`} checked={visible(i)} onChange={() => toggleRoute(i)} />
                    <span className="mark">
                      <span className="badge">{i + 1}</span>
                      <i style={{ background: COLORS[i % COLORS.length] }} />
                    </span>
                    <details className="main" open={!!printing || undefined}>
                      <summary>
                        <span>
                          {ends(r)}
                          <small>
                            every {m.headway[i]} min, <span className={long ? "bad" : undefined}>{minutes} min one way</span>
                          </small>
                        </span>
                      </summary>
                      <Facts
                        rows={[
                          ["Kind", CATEGORY[m.category[i]] + (m.express[i].some(Boolean) ? `, express${m.express[i].every(Boolean) ? "" : " in parts"}` : "")],
                          ...(why ? ([["Job", ROLE[why.role][0]]] as Fact[]) : []),
                          ["Length", `${m.route_km[i].toFixed(1)} km`, `${r.stops.length} stops`],
                          ["Buses", n0(m.buses[i])],
                          ["Busiest hour", `${m.peak_hour_load[i]} riders`],
                          ...(design.periods && m.periods
                            ? design.periods.map(([name, a, b], k): Fact => [`${name}, ${a}:00 to ${b}:00`, m.periods![i][k] === null ? "no bus" : `every ${m.periods![i][k]} min`])
                            : []),
                        ]}
                      />
                      {long && <p className="bad">Longer than the {design.max_route_min} min limit.</p>}
                      {why ? <p>{whyText(why)}</p> : training && <p className="soft">Pause to see why this route exists.</p>}
                    </details>
                    <button
                      className="use noprint"
                      aria-pressed={locked.has(i)}
                      aria-label={`Lock route ${i + 1}`}
                      onClick={() => {
                        const next = new Set(locked);
                        if (next.has(i)) next.delete(i);
                        else next.add(i);
                        setLocked(next);
                      }}
                    >
                      {locked.has(i) ? "Locked" : "Lock"}
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        </div>
      )}

      {tab === "saved" && (
        <div className="left">
          {pair.length === 2 && (
            <section className="card">
              <div className="field">
                <h2>Compare</h2>
                <button className="use" onClick={() => setCompare([])}>
                  Close
                </button>
              </div>
              <table>
                <thead>
                  <tr>
                    <th />
                    {pair.map((r) => (
                      <th key={r.id}>{r.name || when(r.id)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(
                    [
                      ["Riders a day", (r) => (r.riders == null ? "–" : n0(r.riders))],
                      ["People near a stop", (r) => (r.covered == null ? "–" : n0(r.covered))],
                      ["Near any stop on the map", (r) => pct(r.coverage)],
                      ["Buses on the road", (r) => n0(r.fleet)],
                      ["Average trip", (r) => `${r.att.toFixed(0)} min`],
                      ["Direct trips", (r) => pct(r.d0)],
                      ["Trips it cannot carry", (r) => pct(r.unserved)],
                      ["Total length of lines", (r) => `${n0(r.total_km)} km`],
                      ["Routes", (r) => n0(r.routes)],
                      ["Stops", (r) => n0(r.stops)],
                      ["Designer", (r) => OPTIMIZERS[r.optimizer] ?? r.optimizer],
                      ["Score, lower is better", (r) => r.score.toFixed(3)],
                    ] as [string, (r: Run) => string][]
                  ).map(([label, f]) => (
                    <tr key={label}>
                      <td>{label}</td>
                      {pair.map((r) => (
                        <td key={r.id}>{f(r)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
          <section className="card">
            <div className="field">
              <h1>Saved designs</h1>
              <Help id="saved-help">
                <p>Every design is saved here by itself. Tick two to compare them.</p>
                <p>
                  <b>How sure?</b> tests a design with 27 guesses of how people choose to travel, and shows its riders against BAS.MY today: the middle, the worst and the best. It takes 1 to 3 minutes.
                </p>
              </Help>
            </div>
            {listing && !runs.length && <div className="wait" role="status" aria-label="Loading the list" />}
            {!listing && !runs.length && <p>None yet. Every design you make is saved here.</p>}
            <ul className="list" aria-busy={listing}>
              {saved.map((r) => (
                <li key={r.id}>
                  <input type="checkbox" aria-label={`Compare ${r.name || when(r.id)}`} checked={compare.includes(r.id)} onChange={(e) => setCompare(e.target.checked ? [...compare, r.id].slice(-2) : compare.filter((x) => x !== r.id))} />
                  <div className="main">
                    <b>{r.name || `${r.routes} routes`}</b>
                    <small>
                      {[when(r.id), r.riders != null && `${n0(r.riders)} riders`, r.training ? "improving now" : r.trained_s > 0 && `improved ${dur(r.trained_s)}`].filter(Boolean).join(", ")}
                    </small>
                    {r.robust ? (
                      <small>
                        {r.robust.default.toFixed(2)}× BAS.MY, from {r.robust.low.toFixed(2)}× to {r.robust.high.toFixed(2)}×
                      </small>
                    ) : (
                      r.name !== "BAS.MY today" && (
                        <button
                          className="link"
                          disabled={!!busy || runs.some((x) => x.training)}
                          onClick={() =>
                            run("Testing 27 guesses, 1 to 3 minutes…", async () => {
                              await call(`/engine/runs/${r.id}/robust`, { method: "POST" });
                              refreshRuns();
                            })
                          }
                        >
                          How sure?
                        </button>
                      )
                    )}
                  </div>
                  <button className="use" disabled={!!busy} onClick={() => load(r.id)}>
                    Open
                  </button>
                </li>
              ))}
            </ul>
          </section>
        </div>
      )}

      <div className="notes">
        {toast && (
          <div className="status" role="status">
            {toast}
            <button onClick={() => setToast(null)}>Close</button>
          </div>
        )}
        {error && (
          <div className="status failed" role="alert">
            {error}
            <button onClick={() => setError("")}>Close</button>
          </div>
        )}
        {busy && <Busy key={busy} label={busy} />}
      </div>
    </main>
  );
}
