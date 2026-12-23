// The Budget page's arithmetic, on the points engine/budget.py calculated beforehand. No drawing here.
// Check: node src/app/budgetMath.check.mts (from web/), on the real results/budget.json.

export type Net = "laju" | "basmy"; // a new LAJU network, or more trips on BAS.MY's own routes
export type Mode = "km" | "buses" | "both";
// [riders, bus-km driven, buses out at the busiest time, vehicle-hours, people near a stop, RM a day, LAJU only: its drawing]
export type Cell = number[];
export type Data = {
  score_version: string;
  current?: string; // the engine's score version now (engine /budget)
  made: string;
  seconds: number;
  runs: number;
  people: number;
  rm_km: number;
  owned: number; // buses BAS.MY has
  today: Cell; // BAS.MY's real timetable
  buses: number[];
  kms: number[];
  laju: (Cell | null)[][]; // [bus][km]; null = cannot be run, or not calculated
  basmy: (Cell | null)[][];
  range: [number, number]; // 19 of 20 AI runs land between these two times the line
  points: { buses: number; km: number; riders: number[] }[];
};
export type Plan = { buses: number; km: number; cell: Cell; short?: boolean }; // short: the riders asked for cannot be reached this way

const last = <T,>(x: T[]) => x[x.length - 1];

// The calculated values on each side of x, and how far x is between them. Outside them: nothing, a line is never stretched.
function beside(xs: number[], x: number): [number, number, number] | null {
  if (!(x >= xs[0] && x <= last(xs))) return null;
  const j = xs.findIndex((v) => v >= x);
  const i = xs[j] === x ? j : j - 1;
  return [i, j, i === j ? 0 : (x - xs[i]) / (xs[j] - xs[i])];
}

// The network at a budget: straight between the calculated points around it.
export function at(d: Data, net: Net, buses: number, km: number): Cell | null {
  const b = beside(d.buses, buses);
  const k = beside(d.kms, km);
  if (!b || !k) return null;
  const [p, q, r, s] = [d[net][b[0]][k[0]], d[net][b[0]][k[1]], d[net][b[1]][k[0]], d[net][b[1]][k[1]]];
  if (!p || !q || !r || !s) return null;
  const mix = (x: number, y: number, f: number) => x + (y - x) * f;
  const out = p.slice(0, 6).map((_, i) => mix(mix(p[i], q[i], k[2]), mix(r[i], s[i], k[2]), b[2]));
  const near = b[2] < 0.5 ? (k[2] < 0.5 ? p : q) : k[2] < 0.5 ? r : s;
  return near.length > 6 ? [...out, near[6]] : out; // the drawing: the nearest point's
}

export const today = (d: Data) => ({ riders: d.today[0], km: d.kms.find((k) => k >= d.today[1])!, buses: d.owned });

// Fewest and most buses there are points for, and the least km those buses can keep a timetable with.
export function limits(d: Data, net: Net, buses = d.owned) {
  const some = d.buses.filter((_, i) => last(d[net][i]));
  const b = Math.min(Math.max(Math.round(buses), some[0]), last(some));
  return { from: some[0], to: last(some), buses: b, km: d.kms.find((k) => at(d, net, b, k)) ?? last(d.kms) };
}

// Km a day these buses can usefully drive: past it no route takes another trip.
export const kmMost = (d: Data, net: Net, buses: number) => Math.round(at(d, net, buses, last(d.kms))![1]);

// What these buses bring when they really drive `km` a day, or as much of it as they can. A timetable rarely uses up its
// km limit (22,000 allowed on BAS.MY's own routes: 21,516 driven), so the limit that makes them drive that far is looked for.
export function drive(d: Data, net: Net, buses: number, km: number): Cell | null {
  if (km <= today(d).km || !at(d, net, buses, km)) return at(d, net, buses, km);
  return at(d, net, buses, least(Math.round(km), last(d.kms), (k) => Math.round(at(d, net, buses, k)![1]) >= Math.round(km)));
}

// A budget typed or slid, kept inside what was calculated.
export function fit(d: Data, net: Net, buses: number, km: number): Plan {
  const l = limits(d, net, buses);
  const k = Math.round(Math.min(Math.max(km, l.km), last(d.kms)));
  return { buses: l.buses, km: k, cell: drive(d, net, l.buses, k)! };
}

// RM a day more than BAS.MY today. A bus above the ones owned costs `price` a day; not given, it is left out.
export const extraCost = (d: Data, cell: Cell, buses: number, price: number | null) =>
  cell[5] - d.today[5] + (price ?? 0) * Math.max(0, buses - d.owned);

function least(lo: number, hi: number, ok: (x: number) => boolean) {
  while (lo < hi) {
    const m = Math.floor((lo + hi) / 2);
    if (ok(m)) hi = m;
    else lo = m + 1;
  }
  return lo;
}

// The smallest budget, never below today's, that brings `times` BAS.MY's riders. Riders only rise with buses and km
// (engine budget.best_below), so halving finds it. "both": today's buses first, more only when those cannot drive enough;
// with a price per bus, the cheapest mix instead. Its km is what the buses then drive: a timetable rarely uses up its last km.
export function solve(d: Data, net: Net, mode: Mode, price: number | null, times: number): Plan {
  const t = today(d);
  const { to } = limits(d, net);
  const top = Math.floor((last(d.kms) - t.km) / 100);
  const km = (i: number) => t.km + 100 * i; // whole hundreds: the model is no finer than that
  const riders = (b: number, k: number) => at(d, net, b, k)?.[0] ?? 0;
  const most = mode === "km" ? riders(t.buses, km(top)) : mode === "buses" ? riders(to, t.km) : riders(to, km(top));
  const want = Math.min(times * t.riders, most);
  const short = times * t.riders > most + 0.005 * t.riders; // the page shows two decimals
  const plan = (b: number, k: number): Plan => {
    const cell = at(d, net, b, k)!;
    return { buses: b, km: k > t.km ? Math.round(cell[1]) : k, cell, short };
  };
  if (mode === "buses") return plan(least(t.buses, to, (b) => riders(b, t.km) >= want), t.km);
  const kmFor = (b: number) => km(least(0, top, (i) => riders(b, km(i)) >= want));
  if (mode === "km") return plan(t.buses, kmFor(t.buses));
  const first = least(t.buses, to, (b) => riders(b, km(top)) >= want);
  let best = plan(first, kmFor(first));
  if (price !== null)
    for (let b = first + 1; b <= to; b++) {
      const p = plan(b, kmFor(b));
      if (extraCost(d, p.cell, b, price) < extraCost(d, best.cell, best.buses, price) - 1) best = p;
    }
  return best;
}
