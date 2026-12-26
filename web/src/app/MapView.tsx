"use client";

import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { MapContainer, Marker, Pane, Polygon, Polyline, Popup, TileLayer, Tooltip, ZoomControl, useMap, useMapEvents } from "react-leaflet";
import type { BasmyBus, BasmyRoute, BBox, Design, LatLng } from "./Designer";

export type Pad = [number, number, number, number]; // px of the map under the panels: top, right, bottom, left

type Drawn = Omit<Design, "id">; // the AI lab draws designs that are not saved yet

// A live BAS.MY bus: a pulsing orange dot (globals.css .basmy-bus), bigger than a design's simulated buses.
// ponytail: it jumps to each new position every 30 s; glide between them if that looks too jerky.
const liveBus = L.divIcon({ className: "basmy-bus", iconSize: [16, 16] });

const WIDE = 1100; // px: from here the panels lie over the map (globals.css has the same number)
export const KELANTAN: BBox = [4.55, 101.3, 6.29, 102.7];
// The map cannot leave this box: Kelantan, with room around it for the panels that lie over the map.
const AROUND: [LatLng, LatLng] = [
  [3.6, 97],
  [7.2, 108],
];
const WORLD: LatLng[] = [
  [-85, -180],
  [-85, 180],
  [85, 180],
  [85, -180],
];
const NIGHT = "#0e1a24"; // the shade over everything outside Kelantan
// Most useful name first: a name with no free room is left out until the map is zoomed in.
const TOWNS: [string, number, number, "l" | "r", number?][] = [
  ["Kota Bharu", 6.1254, 102.2386, "r", -24], ["Gua Musang", 4.8844, 101.9682, "r", 12], ["Kuala Krai", 5.5308, 102.2019, "r"], ["Tanah Merah", 5.8087, 102.1471, "l", 17],
  ["Pasir Puteh", 5.8358, 102.4078, "r"], ["Rantau Panjang", 6.0225, 101.9752, "l"], ["Bachok", 6.0636, 102.3964, "r"], ["Tumpat", 6.1978, 102.171, "l", -10],
  ["Machang", 5.7656, 102.2207, "r"], ["Jeli", 5.7011, 101.8431, "l"], ["Pasir Mas", 6.0494, 102.1397, "l"],
];

// Keeps `focus` inside the part of the map no panel covers, and tells the page which part that is.
function Events({ onView, focus, pad }: { onView: (b: BBox) => void; focus: BBox | null; pad: Pad }) {
  const map = useMap();
  const [top, right, bottom, left] = pad;
  const shown = useRef<{ focus: BBox | null; at: string } | null>(null);
  useEffect(() => {
    const pads = () => (map.getSize().x < WIDE ? [64, 12, 40, 12] : [top, right, bottom, left]); // on a phone only the map buttons and the credit line lie over it
    const where = () => `${map.getCenter().lat.toFixed(4)} ${map.getCenter().lng.toFixed(4)} ${map.getZoom()}`;
    const tell = () => {
      const { x, y } = map.getSize();
      const [t, r, b, l] = pads();
      const nw = map.containerPointToLatLng([l, t]);
      const se = map.containerPointToLatLng([x - r, y - b]);
      onView([se.lat, nw.lng, nw.lat, se.lng]);
    };
    // Leaflet measures its box once; re-measure whenever the layout (stylesheet, panel) resizes it. It runs once at the start too.
    const ro = new ResizeObserver(() => {
      const still = !shown.current || shown.current.at === where(); // nobody has moved the map since it was last fitted
      const fresh = focus && focus !== shown.current?.focus;
      map.invalidateSize({ pan: false });
      if (!map.getSize().x) return;
      const box = focus ?? shown.current?.focus ?? KELANTAN;
      if (fresh || still) {
        const [t, r, b, l] = pads();
        map.fitBounds([[box[0], box[1]], [box[2], box[3]]], { paddingTopLeft: [l, t], paddingBottomRight: [r, b], animate: false });
        shown.current = { focus: box, at: where() };
      }
      tell();
    });
    ro.observe(map.getContainer());
    map.on("moveend", tell);
    return () => {
      ro.disconnect();
      map.off("moveend", tell);
    };
  }, [map, onView, focus, top, right, bottom, left]);
  return null;
}

function OutsideKelantan() {
  const [rings, setRings] = useState<LatLng[][]>([]);
  useEffect(() => {
    fetch("/engine/kelantan")
      .then((r) => (r.ok ? r.json() : null))
      .then((g) => {
        if (!g) return;
        const polys: number[][][][] = g.type === "Polygon" ? [g.coordinates] : g.coordinates;
        setRings(polys.map((p) => p[0].map(([lng, lat]) => [lat, lng] as LatLng)));
      })
      .catch(() => {});
  }, []);
  if (!rings.length) return null;
  return (
    <Polygon
      positions={[WORLD, ...rings]}
      interactive={false}
      pathOptions={{ color: "#fff", weight: 1.5, opacity: 0.8, dashArray: "7 5", fillColor: NIGHT, fillOpacity: 0.55 }}
    />
  );
}

type Rect = [number, number, number, number]; // left, top, right, bottom, in screen px
const gap = (a: Rect, b: Rect) => Math.max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3]); // below 0: they overlap

// Which town names fit at this zoom without covering each other.
function place(map: L.Map, zoom: number) {
  const taken: Rect[] = [];
  const free = (box: Rect) => Math.min(12, ...taken.map((t) => gap(box, t)));
  return TOWNS.filter(([name, lat, lng, side, down = 0]) => {
    const at = map.project([lat, lng], zoom);
    const [x, y] = [at.x, at.y + down];
    const w = name.length * 8 + 28;
    const box: Rect = side === "l" ? [x - w, y - 13, x - 4, y + 13] : [x + 4, y - 13, x + w, y + 13];
    const fits = free(box) > 1;
    if (fits) taken.push(box);
    return fits;
  });
}

// Town names (the satellite photo has none). Zoomed in, the map's own place names take over.
function Names() {
  const map = useMap();
  const [zoom, setZoom] = useState(() => map.getZoom());
  useMapEvents({ zoomend: () => setZoom(map.getZoom()) });
  const towns = useMemo(() => place(map, zoom), [map, zoom]);
  return (
    <>
      {zoom < 11 && // where the name tiles below take over: Leaflet drops a layer's tiles below its minZoom
        towns.map(([name, lat, lng, side, down = 0]) => (
          <Marker key={name} position={[lat, lng]} interactive={false} zIndexOffset={900} icon={L.divIcon({ className: "", iconSize: [0, 0], html: `<span class="town town-${side}" style="top:${down}px">${name}</span>` })} />
        ))}
    </>
  );
}

// The stops, to click. Leaflet draws them itself: 575 React components, each with a tooltip and a popup, made every change slow.
function Stops({ design, visible, colors }: { design: Drawn; visible: (i: number) => boolean; colors: string[] }) {
  const map = useMap();
  const [picked, setPicked] = useState<Drawn["stops"][number] | null>(null);
  const names = useMemo(() => new Map(design.stops.map((s) => [s.id, s.name])), [design]);
  const color = (i: number) => colors[i % colors.length];
  useEffect(() => {
    const dots = L.layerGroup().addTo(map);
    for (const s of design.stops) {
      const first = s.routes.find(visible);
      if (first === undefined) continue;
      L.circleMarker([s.lat, s.lng], {
        pane: "stops",
        radius: s.key ? 6 : 3.5,
        bubblingMouseEvents: false,
        color: colors[first % colors.length],
        weight: s.key ? 3 : 2,
        fillColor: s.key ? "#fff" : "#111",
        fillOpacity: 1,
      })
        .bindTooltip(
          () => {
            const tip = document.createElement("div"); // text, never HTML: the names come from OpenStreetMap
            const name = tip.appendChild(document.createElement("b"));
            name.textContent = s.name;
            tip.append(` · ${s.key ? "key stop" : "stop"} on a ${s.road}`, document.createElement("br"), `Route ${s.routes.map((r) => r + 1).join(", ")}`);
            return tip;
          },
          { direction: "bottom" },
        )
        .on("click", (e) => {
          e.target.closeTooltip(); // it says the same as the popup
          setPicked(s);
        })
        .addTo(dots);
    }
    return () => void dots.remove();
  }, [map, design, visible, colors]);
  const s = picked && design.stops.includes(picked) && picked.routes.some(visible) ? picked : null;
  if (!s) return null;
  return (
    // No auto-pan: react-leaflet re-runs it on every re-render (training polls every 2 s), dragging the map back here.
    <Popup key={s.id} pane="popupPane" position={[s.lat, s.lng]} autoPan={false} maxWidth={360} maxHeight={320} eventHandlers={{ remove: () => setPicked((p) => (p === s ? null : p)) }}>
      <b>{s.name}</b> · {s.key ? "key stop" : "stop"} on a {s.road}
      {s.routes.map((i) => {
        const r = design.routes[i];
        const at = r.stops.flatMap((id, k) => (id === s.id ? [k + 1] : [])); // twice on a route that comes back past it
        return (
          <div key={i} className="mt-1">
            <span className="mr-1 inline-block h-2.5 w-2.5 rounded-full" style={{ background: color(i) }} />
            <b>Route {i + 1}</b> ({names.get(r.stops[0])} to {names.get(r.stops[r.stops.length - 1])}): stop {at.join(" and ")} of{" "}
            {r.stops.length} · a bus every {design.metrics.periods?.[i].map((h) => h ?? "–").join(" / ") ?? design.metrics.headway[i]} min
            {design.periods && ` (${design.periods.map(([name]) => name).join(" / ")})`}, {design.metrics.buses[i]} buses on the route
          </div>
        );
      })}
      {s.routes.length > 1 && (
        <div className="mt-1">
          All its routes: about {Math.round(s.routes.reduce((n, i) => n + 60 / design.metrics.headway[i], 0))} buses an hour each way
        </div>
      )}
    </Popup>
  );
}

const busCanvas = L.canvas({ pane: "buses" }); // the moving arrows: a canvas above the routes and stops

// Point at `d` metres along a path, given its cumulative metres `cum`.
function along(path: LatLng[], cum: number[], d: number): LatLng {
  let [lo, k] = [0, cum.length - 1]; // cum[lo] < d <= cum[k]
  while (k - lo > 1) {
    const mid = (lo + k) >> 1;
    if (cum[mid] < d) lo = mid;
    else k = mid;
  }
  const f = cum[k] > cum[k - 1] ? (d - cum[k - 1]) / (cum[k] - cum[k - 1]) : 0;
  return [path[k - 1][0] + f * (path[k][0] - path[k - 1][0]), path[k - 1][1] + f * (path[k][1] - path[k - 1][1])];
}

const metres = (a: LatLng, b: LatLng) => Math.hypot((b[0] - a[0]) * 110570, (b[1] - a[1]) * 110800);
const pixel = (zoom: number) => (40075017 * Math.cos((5.5 * Math.PI) / 180)) / (256 * 2 ** zoom); // metres a pixel covers in Kelantan

// An arrowhead `size` px long from its middle to its tip, at `at`, pointing from `from` to `to`.
function arrow(map: L.Map, zoom: number, at: LatLng, from: LatLng, to: LatLng, size: number): LatLng[] {
  const [c, a, b] = [at, from, to].map((p) => map.project(p, zoom));
  const way = Math.atan2(b.y - a.y, b.x - a.x);
  return ([[1, 0], [-0.8, 0.8], [-0.35, 0], [-0.8, -0.8]] as const).map(([x, y]) => {
    const p = map.unproject([c.x + size * (x * Math.cos(way) - y * Math.sin(way)), c.y + size * (x * Math.sin(way) + y * Math.cos(way))], zoom);
    return [p.lat, p.lng];
  });
}

const arrowCanvas = L.canvas({ pane: "arrows" });

// White arrows along each route, from its first stop to its last. One layer, only what is in view, drawn again after each move.
function Arrows({ design, visible }: { design: Drawn; visible: (i: number) => boolean }) {
  const map = useMap();
  useEffect(() => {
    const layer = L.polygon([], { pane: "arrows", renderer: arrowCanvas, interactive: false, smoothFactor: 0, fillRule: "nonzero", color: "#000", weight: 1, fillColor: "#fff", fillOpacity: 1 }).addTo(map);
    const draw = () => {
      const zoom = map.getZoom();
      const px = pixel(zoom);
      const view = map.getBounds().pad(0.1);
      const out: LatLng[][][] = [];
      design.routes.forEach((r, i) => {
        if (!visible(i)) return;
        let next = 45 * px; // metres to the next arrow; then one every 90 px
        for (let k = 1; k < r.path.length; k++) {
          const [a, b] = [r.path[k - 1], r.path[k]];
          const len = metres(a, b);
          for (; next <= len; next += 90 * px) {
            const f = next / len;
            const at: LatLng = [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])];
            if (view.contains(at)) out.push([arrow(map, zoom, at, a, b, 7)]);
          }
          next -= len;
        }
      });
      layer.setLatLngs(out);
    };
    draw();
    map.on("moveend", draw);
    return () => {
      map.off("moveend", draw);
      layer.remove();
    };
  }, [map, design, visible]);
  return null;
}

// Buses driving each route out and back at its planned minutes, spaced by its headway. 1 s on screen = 1 min. They move also when the
// system asks for less motion (Windows "Animation effects" off): the owner's laptop does, and "Moving buses" is the switch for it.
// One layer moved by a timer, not a React component a bus. ponytail: no layover and no traffic; the engine's SUMO run (POST
// /simulate) is the realistic one.
function Buses({ design, visible }: { design: Drawn; visible: (i: number) => boolean }) {
  const map = useMap();
  useEffect(() => {
    const m = design.metrics;
    const lines = design.routes.flatMap((r, i) => {
      if (!visible(i) || r.path.length < 2) return [];
      const cum = [0];
      for (let k = 1; k < r.path.length; k++) cum.push(cum[k - 1] + metres(r.path[k - 1], r.path[k]));
      const [out, back] = [Math.max(m.route_min[i], 1), Math.max(m.route_min_back[i], 1)];
      return [{ path: r.path, cum, out, back, n: Math.max(1, Math.round((out + back) / m.headway[i])) }];
    });
    const layer = L.polygon([], { pane: "buses", renderer: busCanvas, interactive: false, smoothFactor: 0, fillRule: "nonzero", color: "#000", weight: 2, fillColor: "#ffcb05", fillOpacity: 1 }).addTo(map); // bus yellow: stands out on any route colour
    const draw = () => {
      if (document.hidden) return;
      const zoom = map.getZoom();
      const px = pixel(zoom);
      const view = map.getBounds().pad(0.1);
      const t = performance.now() / 1000;
      const shapes: LatLng[][][] = [];
      for (const { path, cum, out, back, n } of lines) {
        const len = cum[cum.length - 1];
        for (let k = 0; k < n; k++) {
          const p = (t + (k * (out + back)) / n) % (out + back); // minutes into this bus's round trip
          const d = p < out ? (p / out) * len : (1 - (p - out) / back) * len;
          const at = along(path, cum, d);
          if (!view.contains(at)) continue;
          const [behind, ahead] = [along(path, cum, Math.max(0, d - 4 * px)), along(path, cum, Math.min(len, d + 4 * px))];
          shapes.push([p < out ? arrow(map, zoom, at, behind, ahead, 12) : arrow(map, zoom, at, ahead, behind, 12)]);
        }
      }
      layer.setLatLngs(shapes);
    };
    draw();
    const id = window.setInterval(draw, 100);
    return () => {
      clearInterval(id);
      layer.remove();
    };
  }, [map, design, visible]);
  return null;
}

function MapView({
  design,
  colors,
  streets,
  locked,
  showBuses,
  visible,
  basmy,
  basmyLive,
  focus,
  pad,
  onView,
}: {
  design: Drawn | null;
  colors: string[];
  streets: boolean; // street map instead of the satellite photo
  locked: Set<number>;
  showBuses: boolean;
  visible: (i: number) => boolean; // route filter: only these routes, their stops and buses are drawn
  basmy: BasmyRoute[]; // drawn under any design
  basmyLive: BasmyBus[];
  focus: BBox | null;
  pad: Pad;
  onView: (b: BBox) => void;
}) {
  const drawn = design?.routes.flatMap((r, i) => (visible(i) ? [{ r, i }] : [])) ?? [];
  return (
    <MapContainer
      bounds={[[KELANTAN[0], KELANTAN[1]], [KELANTAN[2], KELANTAN[3]]]}
      zoomSnap={0.1}
      fadeAnimation={false} // a fade waits for the next painted frame, so a page opened in the background kept a dark map
      zoomDelta={1}
      minZoom={7}
      maxZoom={18}
      maxBounds={AROUND}
      maxBoundsViscosity={1}
      zoomControl={false}
      className="h-full w-full"
    >
      {streets ? (
        <TileLayer
          key="streets"
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          className="tiles-streets"
          noWrap
        />
      ) : (
        <>
          {/* Esri World Imagery + place names: free with attribution while developing; selling LAJU needs a licence (PLAN section 6). */}
          <TileLayer
            key="photo"
            attribution="Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community"
            url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            maxNativeZoom={17}
            className="tiles-photo"
            noWrap
          />
          <TileLayer key="places" url="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}" minZoom={11} maxNativeZoom={17} noWrap />
        </>
      )}
      <ZoomControl position="bottomleft" />
      <Events onView={onView} focus={focus} pad={pad} />
      <Pane name="outside" style={{ zIndex: 350 }}>
        <OutsideKelantan />
      </Pane>
      {/* BAS.MY first, so a design's routes draw over it. Dashed: no bus logged on it yet, its stops joined straight. */}
      <Pane name="basmy" style={{ zIndex: 380 }}>
        {basmy.flatMap((r) =>
          r.ways.map((w) => (
            <Polyline key={`basmy-${r.code}-${w.direction}`} positions={w.road ?? w.shape} pathOptions={{ color: r.color, weight: 3, opacity: 0.8, dashArray: w.road ? undefined : "4 6" }}>
              <Tooltip sticky>
                BAS.MY <b>{r.code}</b> {r.name} ({w.direction === "1" ? "back" : "out"})
              </Tooltip>
            </Polyline>
          )),
        )}
      </Pane>
      {drawn.map(({ r, i }) => (
        <Polyline key={`r${i}`} positions={r.path} pathOptions={{ color: colors[i % colors.length], weight: 5, opacity: 0.85, dashArray: locked.has(i) ? "10 6" : undefined }}>
          <Tooltip sticky>Route {i + 1}</Tooltip>
        </Polyline>
      ))}
      <Pane name="arrows" style={{ zIndex: 410, pointerEvents: "none" }}>
        {design && <Arrows design={design} visible={visible} />}
      </Pane>
      <Pane name="stops" style={{ zIndex: 420 }}>
        {design && <Stops design={design} visible={visible} colors={colors} />}
      </Pane>
      {/* Click-through: the bus canvas covers the whole map, so it would take every click and hover meant for the stops. */}
      <Pane name="buses" style={{ zIndex: 450, pointerEvents: "none" }}>
        {showBuses && design && <Buses design={design} visible={visible} />}
      </Pane>
      {!streets && <Names />}
      {basmyLive.map((b) => (
        <Marker key={`live-${b.bus}`} position={[b.lat, b.lng]} icon={liveBus} zIndexOffset={800} keyboard={false}>
          <Tooltip>
            BAS.MY {b.route ?? "(no trip number)"} · bus {b.bus} · {b.time.slice(11, 16)}
          </Tooltip>
        </Marker>
      ))}
    </MapContainer>
  );
}

export default memo(MapView); // the page around it changes on every key typed and every map move
