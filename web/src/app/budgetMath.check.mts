// node src/app/budgetMath.check.mts (from web/): the Budget page's controls agree with each other, on the real numbers.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
// @ts-expect-error -- node needs the .ts ending; the bundler never loads this file
import { at, extraCost, fit, kmMost, limits, solve, today, type Data, type Mode, type Net } from "./budgetMath.ts";

const d: Data = JSON.parse(readFileSync(new URL("../../../results/budget.json", import.meta.url), "utf8"));
const t = today(d);
const near = (x: number, y: number, tol: number) => assert.ok(Math.abs(x - y) <= tol, `${x} is not within ${tol} of ${y}`);

// BAS.MY today is a point of its own graph
near(at(d, "basmy", t.buses, t.km)![0], t.riders, 1);
near(t.km, d.today[1], 1);

let asked = 0;
for (const net of ["laju", "basmy"] as Net[]) {
  // more buses or more km never shows fewer riders
  const l = limits(d, net);
  for (let b = l.from; b <= l.to; b++) {
    let before = 0;
    for (let km = limits(d, net, b).km; km <= d.kms[d.kms.length - 1]; km += 500) {
      const r = at(d, net, b, km)![0];
      assert.ok(r >= before - 1e-6 && r >= (at(d, net, b - 1, km)?.[0] ?? 0) - 1e-6, `${net} ${b} buses ${km} km: fewer riders`);
      before = r;
    }
  }
  for (const mode of ["km", "buses", "both"] as Mode[])
    for (const price of [null, 0, 300, 1500])
      for (let x = 1; x < 6; x += 0.05) {
        const p = solve(d, net, mode, price, x);
        const c = p.cell;
        asked++;
        const back = fit(d, net, p.buses, p.km); // question 1's answer, put into 2 and 3
        assert.deepEqual([back.buses, back.km], [p.buses, p.km]);
        near(back.cell[0], c[0], 0.006 * t.riders); // the page shows two decimals
        near(extraCost(d, c, p.buses, null), (p.km - t.km) * d.rm_km, 1500 + 0.02 * c[5]); // km and RM in one sentence belong together; the RM also pays empty runs from depots
        assert.ok(p.short || c[0] >= x * t.riders * 0.995, `${net} ${mode} ${x}: ${c[0]}`);
        if (mode === "km") assert.equal(p.buses, t.buses);
        if (mode === "buses") assert.equal(p.km, t.km);
        if (mode === "both" && price) {
          const first = solve(d, net, mode, null, x);
          assert.ok(extraCost(d, c, p.buses, price) <= extraCost(d, first.cell, first.buses, price) + 1);
        }
      }
}
assert.equal(at(d, "laju", d.buses[0] - 1, t.km), null); // never past what was calculated
const two = solve(d, "laju", "both", null, 2);
console.log(`ok ${asked} answers; 2x with a LAJU network: ${two.buses} buses, ${two.km} km; 64 buses can drive ${kmMost(d, "laju", 64)} km`);
