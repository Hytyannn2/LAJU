"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { at, drive, extraCost, fit, kmMost, limits, solve, today, type Data, type Mode, type Net } from "./budgetMath";
import { call } from "./call";
import type { Design } from "./Designer";
import { Control, Facts, Help, Seg, n0, type Fact } from "./ui";

const NETS: Record<Net, { short: string; other: string; color: string }> = {
  laju: { short: "LAJU network", other: "a LAJU network", color: "var(--laju)" },
  basmy: { short: "Today's routes", other: "today's routes", color: "var(--basmy)" },
};
const MODES: Record<Mode, [string, string]> = {
  both: ["Both", "Drive today's buses more first. Add buses only when no more are free at the busiest time."],
  km: ["Km only", "Keep today's buses and drive them more."],
  buses: ["Buses only", "Add buses, but keep today's km a day in total."],
};
const NET_KEYS = Object.keys(NETS) as Net[];
const to100 = (x: number) => n0(Math.round(x / 100) * 100);
const times = (x: number) => `${x.toFixed(2)}×`;
const last = <T,>(x: T[]) => x[x.length - 1];
const plural = (n: number, what: string) => `${n0(n)} ${what}${n === 1 ? "" : "es"}`;

type Line = { net: Net; pts: [number, number][]; band?: [number, number] }; // band: the range around it, as factors
type Row = { net: Net; times: number; riders: number; people: number };

// Riders, as times BAS.MY today, over km a day or over buses. Point at it, tap it or use the arrow keys to read every line there.
function Chart({ title, note, height: H = 240, unit, from, to, ticks, top, lines, start, here, target, read, none }: {
  title: string;
  note: string;
  height?: number;
  unit: string;
  from: number;
  to: number;
  ticks: number[];
  top: number;
  lines: Line[];
  start: number; // where BAS.MY today is
  here: [number, number]; // the chosen budget
  target: number | null;
  read: (x: number) => Row[];
  none: (x: number) => string; // why there is no line at x
}) {
  const [w, setW] = useState(360);
  const [x, setX] = useState<number | null>(null);
  const watch = useRef<ResizeObserver | null>(null);
  const box = useCallback((el: HTMLDivElement | null) => {
    watch.current?.disconnect();
    if (!el) return;
    watch.current = new ResizeObserver(([e]) => {
      if (e.contentRect.width) setW(e.contentRect.width); // 0 while its tab is hidden
    });
    watch.current.observe(el);
  }, []);
  const [L, R, T, B] = [34, 14, 14, 30];
  const px = (v: number) => L + ((v - from) / (to - from)) * (w - L - R);
  const py = (v: number) => H - B - (v / top) * (H - T - B);
  const path = (p: [number, number][]) => p.map(([a, b], i) => `${i ? "L" : "M"}${px(a).toFixed(1)},${py(Math.min(b, top)).toFixed(1)}`).join("");
  const clamp = (v: number) => Math.round(Math.min(to, Math.max(from, v)));
  const move = (e: PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    setX(clamp(from + ((e.clientX - r.left - L) / (w - L - R)) * (to - from)));
  };
  const rows = x === null ? [] : read(x);
  return (
    <figure className="flex flex-col gap-1">
      <figcaption>
        <b>{title}</b>
        <span className="block text-(--soft)">{note}</span>
      </figcaption>
      <div ref={box} className="relative">
        <svg
          width={w}
          height={H}
          tabIndex={0}
          role="img"
          aria-label={`${title}, ${note}. Use the arrow keys to read the lines.`}
          className="block touch-pan-y"
          onPointerMove={move}
          onPointerDown={move}
          onPointerLeave={(e) => e.pointerType === "mouse" && setX(null)}
          onBlur={() => setX(null)}
          onKeyDown={(e) => {
            if (e.key === "Escape") setX(null);
            const way = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
            if (!way) return;
            e.preventDefault();
            setX(clamp((x ?? here[0]) + (way * (to - from)) / 40));
          }}
        >
          {Array.from({ length: top + 1 }, (_, i) => (
            <g key={i}>
              <line x1={L} x2={w - R} y1={py(i)} y2={py(i)} stroke={i ? "var(--hair)" : "var(--edge)"} />
              <text x={L - 6} y={py(i) + 6} textAnchor="end" fill="var(--soft)">
                {i}×
              </text>
            </g>
          ))}
          {ticks.map((t) => (
            <text key={t} x={px(t)} y={H - 7} textAnchor={t === to ? "end" : "middle"} fill="var(--soft)">
              {n0(t)}
            </text>
          ))}
          {target !== null && target <= top && (
            <>
              <line x1={L} x2={w - R} y1={py(target)} y2={py(target)} stroke="var(--soft)" strokeWidth={1.5} strokeDasharray="6 4" />
              <text x={w - R} y={py(target) + 19} textAnchor="end" fill="var(--ink)">
                Target {times(target)}
              </text>
            </>
          )}
          {lines.map(({ net, pts, band }) => (
            <g key={net}>
              {band && pts.length > 0 && (
                <path
                  d={`${path(pts.map(([a, b]) => [a, b * band[1]]))}${path([...pts].reverse().map(([a, b]) => [a, b * band[0]])).replace("M", "L")}Z`}
                  fill={NETS[net].color}
                  opacity={0.2}
                />
              )}
              <path d={path(pts)} fill="none" stroke={NETS[net].color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
            </g>
          ))}
          <circle cx={px(start)} cy={py(1)} r={5} fill="var(--soft)" stroke="var(--panel)" strokeWidth={2} />
          <text x={px(start) + 6} y={py(1) + 20} fill="var(--ink)">
            BAS.MY today
          </text>
          <circle cx={px(here[0])} cy={py(here[1])} r={7} fill="var(--ink)" stroke="var(--panel)" strokeWidth={2} />
          {x !== null && <line x1={px(x)} x2={px(x)} y1={T} y2={H - B} stroke="var(--soft)" />}
          {x !== null && rows.map((r) => <circle key={r.net} cx={px(x)} cy={py(r.times)} r={4} fill={NETS[r.net].color} stroke="var(--panel)" strokeWidth={2} />)}
        </svg>
        {x !== null && (
          <div
            role="status"
            className="pointer-events-none absolute top-1 z-10 w-52 rounded-md border border-(--edge) bg-(--panel) p-2.5 shadow-lg"
            style={px(x) > w / 2 ? { right: w - px(x) + 10 } : { left: px(x) + 10 }}
          >
            <div className="text-(--soft)">
              {n0(x)} {unit}
            </div>
            {rows.map((r) => (
              <div key={r.net} className="mt-1.5">
                <div className="text-(--soft)">
                  <i style={{ background: NETS[r.net].color }} />
                  {NETS[r.net].short}
                </div>
                <b>
                  {times(r.times)} · {n0(r.riders)} riders
                </b>
                <div className="text-(--soft)">{to100(r.people)} near a stop</div>
              </div>
            ))}
            {!rows.length && <div className="text-(--soft)">{none(x)}</div>}
          </div>
        )}
      </div>
    </figure>
  );
}

// Riders, buses and km a day are one choice seen three ways: what is chosen, and what it brings. No styling here.
// onDraw: the network the map should show, null for BAS.MY's own.
function useBudget(onDraw: (d: Design | null) => void) {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState("");
  const [net, setNet] = useState<Net>("laju");
  const [mode, setMode] = useState<Mode>("both");
  const [price, setPrice] = useState("");
  const [asked, setAsked] = useState<{ times: number } | { buses: number; km: number }>({ times: 2 }); // the last thing asked for
  useEffect(() => {
    call<Data>("/engine/budget")
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  const rm = price.trim() && Number(price) >= 0 ? Number(price) : null;
  const plans = useMemo(() => {
    if (!data) return null;
    const plan = (n: Net) => ("times" in asked ? solve(data, n, mode, rm, asked.times) : fit(data, n, asked.buses, asked.km));
    return { laju: plan("laju"), basmy: plan("basmy") };
  }, [data, asked, mode, rm]);

  // The map: the network designed for the nearest calculated budget. Today's routes: nothing drawn, BAS.MY's own lines show.
  const n = net === "laju" ? (plans?.laju.cell[6] ?? -1) : -1;
  const ready = !!plans;
  const drawings = useRef(new Map<number, Design>());
  useEffect(() => {
    if (!ready) return; // still loading: the map waits, so BAS.MY's lines do not flash up first
    let alive = true;
    const have = drawings.current.get(n);
    if (n < 0 || have) onDraw(have ?? null);
    else
      call<Omit<Design, "id">>(`/engine/budget/${n}`)
        .then((d) => {
          drawings.current.set(n, { id: `budget-${n}`, ...d });
          if (alive) onDraw(drawings.current.get(n)!);
        })
        .catch(() => alive && onDraw(null));
    return () => {
      alive = false;
    };
  }, [ready, n, onDraw]);

  const graphs = useMemo(() => {
    if (!data || !plans) return null;
    const t = today(data);
    const most = last(data.kms);
    const row = (g: Net, buses: number, km: number): Row[] => {
      const c = drive(data, g, buses, km);
      return c ? [{ net: g, times: c[0] / t.riders, riders: c[0], people: c[4] }] : [];
    };
    const { buses } = plans[net];
    const ends = Object.fromEntries(NET_KEYS.map((g) => [g, at(data, g, buses, most) ? kmMost(data, g, buses) : 0])) as Record<Net, number>;
    const band = (g: Net) => (g === "laju" ? data.range : undefined);
    const byKm = NET_KEYS.map((g) => ({
      net: g,
      band: band(g),
      pts: data.kms.flatMap((k): [number, number][] => {
        const c = at(data, g, buses, k);
        return c ? [[k > t.km ? c[1] : k, c[0] / t.riders]] : [];
      }),
    }));
    const byBus = NET_KEYS.map((g) => ({ net: g, band: band(g), pts: data.buses.flatMap((b) => row(g, b, most).map((r): [number, number] => [b, r.times])) }));
    return {
      byKm,
      byBus,
      ends,
      to: [40_000, 60_000, 90_000].find((k) => k >= Math.max(...Object.values(ends))) ?? most,
      top: Math.ceil(Math.max(...byBus.flatMap((l) => l.pts.map((p) => p[1] * (l.band?.[1] ?? 1))))),
      readKm: (x: number) => NET_KEYS.flatMap((g) => (x <= ends[g] ? row(g, buses, x) : [])),
      readBus: (x: number) => NET_KEYS.flatMap((g) => row(g, x, most)),
    };
  }, [data, plans, net]);

  if (!data || !plans || !graphs) return { error, b: null };

  const t = today(data);
  const { buses, km, cell } = plans[net];
  const x = cell[0] / t.riders;
  const lim = limits(data, net, buses);
  const most = kmMost(data, net, buses);
  const driven = Math.min(km, most);
  const target = "times" in asked ? asked.times : null;
  const set = (b: number, k: number) => setAsked(fit(data, net, b, k));

  const extra = (g: Net) => {
    const p = plans[g];
    return { km: Math.max(0, p.km - t.km), buses: Math.max(0, p.buses - t.buses), rm: Math.max(0, extraCost(data, p.cell, p.buses, rm)) };
  };
  // "add 2,000 km a day and 6 buses, about RM 8,000 more a day"
  const adds = (g: Net) => {
    const e = extra(g);
    const more = [e.km > 0 && `${to100(e.km)} km a day`, e.buses > 0 && plural(e.buses, "bus")].filter(Boolean);
    return more.length
      ? `add ${more.join(" and ")}${e.buses ? "" : ", no new buses"}, about RM ${to100(e.rm)} more a day` +
          (e.buses && rm === null ? ", plus the price of the new buses" : "")
      : "";
  };
  const answer = (g: Net) => {
    const p = plans[g];
    const got = p.cell[0] / t.riders;
    if (target === null)
      return `With ${p.buses} buses and ${n0(Math.min(p.km, kmMost(data, g, p.buses)))} km a day: about ${to100(p.cell[0])} riders a day, ${times(got)} today.`;
    if (p.short) return `${times(target)} cannot be reached ${mode === "both" ? "in this graph" : `with ${MODES[mode][0].toLowerCase()}`}. The most is ${times(got)}${adds(g) ? `: ${adds(g)}` : ""}.`;
    return adds(g) ? `For ${times(target)} today's riders: ${adds(g)}.` : `Nothing to add: today's ${t.buses} buses and ${n0(t.km)} km a day already bring ${times(got)}.`;
  };
  // What a plan adds to BAS.MY today, a line each.
  const changes = (g: Net): Fact[] => {
    const e = extra(g);
    return [
      ["Km a day", e.km ? `+${to100(e.km)}` : "no change"],
      ["Buses", e.buses ? `+${n0(e.buses)}` : "no change"],
      ["Cost a day", e.rm >= 50 ? `+RM ${to100(e.rm)}` : "no change"],
    ];
  };
  const other: Net = net === "laju" ? "basmy" : "laju";
  const enough = data.buses.find((b) => b > buses && b <= lim.to && kmMost(data, net, b) >= km); // buses that can drive that km
  const designed = net === "laju" ? data.points[cell[6]] : null;
  const pickMode = (k: Mode) => {
    setMode(k);
    if (target === null) setAsked({ times: x }); // the switch is about the riders asked for
  };
  const ask = (v: number) => setAsked({ times: v });
  const cost = cell[5] + (rm ?? 0) * Math.max(0, buses - t.buses);
  const shown = target !== null && !plans[net].short ? target : Number(x.toFixed(2)); // riders, as the box shows them
  return { error, b: { data, graphs, plans, net, setNet, mode, pickMode, price, setPrice, rm, t, buses, km, cell, x, lim, most, driven, target, shown, set, ask, extra, changes, answer, other, enough, designed, cost } };
}
type BudgetState = NonNullable<ReturnType<typeof useBudget>["b"]>;
type B = { b: BudgetState };

// The two graphs: riders by km a day for the chosen buses, or riders by buses that drive all they can.
function Graph({ b: { data, graphs, t, buses, driven, x, target }, by, height }: { b: BudgetState; by: "km" | "buses"; height?: number }) {
  return by === "km" ? (
    <Chart
      title="Riders by km a day"
      note={`With ${buses} buses. A line stops where those buses cannot drive more.`}
      height={height}
      unit="km a day"
      from={data.kms[0]}
      to={graphs.to}
      ticks={[1, 2, 3].map((i) => i * (graphs.to > 60_000 ? 30_000 : 20_000)).filter((k) => k <= graphs.to)}
      top={graphs.top}
      lines={graphs.byKm}
      start={t.km}
      here={[driven, x]}
      target={target}
      read={graphs.readKm}
      none={(v) => (v > t.km ? `${buses} buses cannot drive this much.` : "Too few km to run every route.")}
    />
  ) : (
    <Chart
      title="Riders by number of buses"
      note="If the buses drive as many km as they can."
      height={height}
      unit="buses"
      from={data.buses[0]}
      to={last(data.buses)}
      ticks={[50, 100, 150, 200]}
      top={graphs.top}
      lines={graphs.byBus}
      start={t.buses}
      here={[buses, x]}
      target={target}
      read={graphs.readBus}
      none={() => "Too few buses to run every route."}
    />
  );
}

// Buses and km that do not fit each other: say so, and offer the number that does.
function Hint({ b: { data, net, t, buses, km, most, target, enough, set } }: B) {
  if (target !== null) return null;
  if (km > most * 1.03)
    return (
      <p className="flex items-center justify-between gap-2">
        {buses} buses can drive only about {to100(most)} km a day.
        {enough && (
          <button className="use shrink-0" onClick={() => set(enough, km)}>
            Use {enough} buses
          </button>
        )}
      </p>
    );
  if (km < most * 0.97)
    return (
      <p className="flex items-center justify-between gap-2">
        {buses} buses can drive up to {to100(most)} km a day: {times(at(data, net, buses, last(data.kms))![0] / t.riders)}.
        <button className="use shrink-0" onClick={() => set(buses, most)}>
          Use {to100(most)} km
        </button>
      </p>
    );
  return null;
}

function Table({ b: { data, graphs, buses } }: B) {
  return (
    <>
      {[
        { head: `Km a day, ${buses} buses`, xs: data.kms.filter((k) => k <= Math.max(...Object.values(graphs.ends))), read: graphs.readKm },
        { head: "Buses, as many km as they can", xs: data.buses, read: graphs.readBus },
      ].map(({ head, xs, read }) => (
        <table key={head} className="mb-4">
          <thead>
            <tr>
              <th>{head}</th>
              <th>LAJU</th>
              <th>Today&apos;s routes</th>
            </tr>
          </thead>
          <tbody>
            {xs.map((v) => (
              <tr key={v}>
                <td>{n0(v)}</td>
                {NET_KEYS.map((g) => {
                  const r = read(v).find((q) => q.net === g);
                  return <td key={g}>{r ? `${n0(r.riders)} (${times(r.times)})` : "–"}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      ))}
      <p className="text-(--soft)">
        {data.runs} AI designs of {Math.round(data.seconds / 60)} minutes each, score {data.score_version}, {data.made}. RM {data.rm_km} a km, empty runs from the depot included. Near a stop: within 500 m.
      </p>
    </>
  );
}

function Plot({ b }: B) {
  const [by, setBy] = useState<"km" | "buses">("km");
  return (
    <section className="plot">
      <Seg label="Graph" value={by} onChange={setBy} options={[["km", "By km a day"], ["buses", "By buses"]]} />
      <Graph b={b} by={by} height={210} />
      <p className="legend">
        {NET_KEYS.map((g) => (
          <span key={g}>
            <i style={{ background: NETS[g].color }} />
            {NETS[g].short}
          </span>
        ))}
        <span>
          <i className="dot" />
          Your choice
        </span>
        <span>
          <i style={{ background: "color-mix(in srgb, var(--laju) 20%, transparent)", height: 13 }} />
          Likely range
        </span>
      </p>
      <details>
        <summary>Numbers as a table</summary>
        <Table b={b} />
      </details>
    </section>
  );
}

// The Budget page: a road sign with the answer, three linked controls, and the graphs.
export default function Budget({ onDraw }: { onDraw: (d: Design | null) => void }) {
  const { error, b } = useBudget(onDraw);
  if (!b)
    return (
      <div className="left">
        {error ? (
          <p className="card bad" role="alert">
            The graphs did not load: {error}. Start the LAJU engine, then reload this page.
          </p>
        ) : (
          <div className="card" role="status" aria-label="Loading the graphs">
            {[90, 60, 75, 50].map((w) => (
              <div key={w} className="wait" style={{ width: `${w}%` }} />
            ))}
          </div>
        )}
      </div>
    );
  const { data, graphs, plans, net, setNet, mode, pickMode, price, setPrice, rm, t, buses, km, cell, lim, x, driven, target, shown, set, ask, extra, changes, answer, other, designed, cost } = b;
  const e = extra(net);
  const short = target !== null && plans[net].short;
  const rival = plans[other];
  const facts: Fact[] = [
    ["People near a stop", to100(cell[4]), `today ${to100(data.today[4])}`],
    ["Cost a day", `RM ${to100(cost)}`, `today RM ${to100(data.today[5])}`],
    ["Buses out at peak time", `${n0(cell[2])} of ${buses}`, `today ${data.today[2]} of ${t.buses}`],
  ];
  if (net === "laju") facts.unshift(["Likely range", `${to100(cell[0] * data.range[0])} to ${to100(cell[0] * data.range[1])}`, "riders a day", <Help key="range" id="range-help">The AI drew a network many times for the same buses and km. 19 of 20 tries land in this range.</Help>]);

  return (
    <>
      <div className="left">
        <section className="plate" aria-live="polite" aria-label={answer(net)}>
          <p>{target === null ? `${buses} buses, ${n0(driven)} km a day` : short ? `${times(target)} is out of reach. The most:` : "To reach"}</p>
          <h1>
            {times(target !== null && !short ? target : x)} riders{" "}
            <small>{to100(cell[0])} a day</small>
          </h1>
          <dl>
            {changes(net).map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          {e.buses > 0 && rm === null && <p className="plus">plus the price of {plural(e.buses, "bus")}</p>}
        </section>

        <section className="card">
          <Seg
            label="Which network"
            value={net}
            onChange={setNet}
            options={NET_KEYS.map((g) => [
              g,
              <span key={g}>
                <i style={{ background: NETS[g].color }} />
                {NETS[g].short}
              </span>,
            ])}
          />
          <Control label="Riders" unit="× today" value={shown} show={(v) => v.toFixed(2)} min={1} max={graphs.top} step={0.05} onChange={ask} />
          <div className="way">
            <Seg label="How to reach the riders" value={mode} onChange={pickMode} options={(Object.keys(MODES) as Mode[]).map((k) => [k, MODES[k][0]])} />
            <Help id="way-help">
              {(Object.keys(MODES) as Mode[]).map((k) => (
                <p key={k}>
                  <b>{MODES[k][0]}.</b> {k === "both" && rm !== null ? "The cheapest mix of km and buses." : MODES[k][1]}
                </p>
              ))}
            </Help>
          </div>
          <Control label="Buses" unit="buses" value={buses} min={lim.from} max={lim.to} onChange={(v) => set(v, km)} />
          <Control
            label="Km a day"
            unit="km"
            help={<Help id="km-help">Km a day is the distance all buses drive in one day, added up. BAS.MY today: {n0(t.km)} km. The cost also counts empty runs from the depot.</Help>}
            value={km}
            min={lim.km}
            max={last(data.kms)}
            step={100}
            onChange={(v) => set(buses, v)}
          />
          <div className="field">
            <span>
              <label htmlFor="price">RM per new bus a day</label>
              <Help id="price-help">
                {rm === null ? "Nobody knows this price yet, so new buses look free here. Type one and Both changes to the cheapest mix." : `Counted for every bus above today's ${t.buses}.`}
              </Help>
            </span>
            <input id="price" inputMode="decimal" value={price} placeholder="not set" onChange={(ev) => setPrice(ev.target.value.replace(/[^\d.]/g, ""))} />
          </div>
          <Hint b={b} />
        </section>
      </div>

      <div className="right card">
        <Plot b={b} />
        <Facts rows={facts} />
        <section>
          <h2>
            <i style={{ background: NETS[other].color }} />
            {target === null ? "Same buses" : rival.short ? "The most" : "Same riders"} with {NETS[other].other}
          </h2>
          <Facts
            rows={
              target === null || rival.short
                ? [["Riders a day", to100(rival.cell[0]), times(rival.cell[0] / t.riders)], ...(target === null ? [] : changes(other))]
                : changes(other)
            }
          />
          {target !== null && extra(other).buses > 0 && rm === null && <p className="soft">plus the price of {plural(extra(other).buses, "bus")}</p>}
        </section>
        <p className="soft">
          Model estimates, not ticket counts.
          {designed && ` The map shows the design for ${designed.buses} buses and ${designed.km > last(data.kms) ? "all the km they can drive" : `${n0(designed.km)} km a day`}.`}
        </p>
        {data.current && data.current !== data.score_version && (
          <p className="bad">
            These graphs use score {data.score_version}, but designs now use {data.current}. They need calculating again.
          </p>
        )}
      </div>
    </>
  );
}
