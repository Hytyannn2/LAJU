"use client";

import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useEffect, useMemo, useRef, useState } from "react";
import { CircleMarker, MapContainer, Marker, Pane, Polygon, Polyline, Popup, TileLayer, Tooltip, ZoomControl, useMap, useMapEvents } from "react-leaflet";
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
const NIGHT = "#0e1a24"; // the dark edge that keeps a coloured line readable on the satellite photo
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
const ALONG = Array.from({ length: 41 }, (_, i) => 0.5 + ((i % 2 ? 1 : -1) * Math.ceil(i / 2)) / 42); // from the middle of a route outwards

// Which town names and route numbers fit at this zoom without covering each other, and where. Short routes choose first.
function place(map: L.Map, zoom: number, design: Drawn | null, visible: (i: number) => boolean) {
  const taken: Rect[] = [];
  const free = (box: Rect) => Math.min(12, ...taken.map((t) => gap(box, t)));
  const towns = TOWNS.filter(([name, lat, lng, side, down = 0]) => {
    const at = map.project([lat, lng], zoom);
    const [x, y] = [at.x, at.y + down];
    const w = name.length * 8 + 28;
    const box: Rect = side === "l" ? [x - w, y - 13, x - 4, y + 13] : [x + 4, y - 13, x + w, y + 13];
    const fits = free(box) > 1;
    if (fits) taken.push(box);
    return fits;
  });
  const size = (path: LatLng[]) => Math.max(...path.map((q) => Math.hypot(q[0] - path[0][0], q[1] - path[0][1])));
  const numbers: { i: number; at: LatLng }[] = [];
  const routes = [...(design?.routes ?? []).entries()].filter(([i, r]) => visible(i) && r.path.length);
  for (const [i, { path }] of routes.sort((a, b) => size(a[1].path) - size(b[1].path))) {
    const spots = ALONG.map((f) => {
      const at = path[Math.round(f * (path.length - 1))];
      const { x, y } = map.project(at, zoom);
      const box: Rect = [x - 16, y - 16, x + 16, y + 16];
      return { at, box, room: free(box) };
    });
    const best = spots.reduce((a, b) => (b.room > a.room ? b : a));
    if (best.room < -5) continue;
    taken.push(best.box);
    numbers.push({ i, at: best.at });
  }
  return { towns, numbers };
}

// Town names (the satellite photo has none) and route numbers. Zoomed in, the map's own place names take over.
function Names({ design, visible, towns: own }: { design: Drawn | null; visible: (i: number) => boolean; towns: boolean }) {
  const map = useMap();
  const [zoom, setZoom] = useState(() => map.getZoom());
  useMapEvents({ zoomend: () => setZoom(map.getZoom()) });
  const { towns, numbers } = useMemo(() => place(map, zoom, design, visible), [map, zoom, design, visible]);
  return (
    <>
      {numbers.map(({ i, at }) => (
        <Marker key={i} position={at} interactive={false} zIndexOffset={850} icon={L.divIcon({ className: "", iconSize: [0, 0], html: `<span class="badge on-map">${i + 1}</span>` })} />
      ))}
      {own &&
        zoom < 11 && // where the name tiles below take over: Leaflet drops a layer's tiles below its minZoom
        towns.map(([name, lat, lng, side, down = 0]) => (
          <Marker key={name} position={[lat, lng]} interactive={false} zIndexOffset={900} icon={L.divIcon({ className: "", iconSize: [0, 0], html: `<span class="town town-${side}" style="top:${down}px">${name}</span>` })} />
        ))}
    </>
  );
}

// The stops, to click. Far out only the key stops, small, so the dots do not hide the routes.
function Stops({ design, visible, colors }: { design: Drawn; visible: (i: number) => boolean; colors: string[] }) {
  const map = useMap();
  const [near, setNear] = useState(() => map.getZoom() >= 11);
  useMapEvents({ zoomend: () => setNear(map.getZoom() >= 11) });
  const names = useMemo(() => new Map(design.stops.map((s) => [s.id, s.name])), [design]);
  const color = (i: number) => colors[i % colors.length];
  return design.stops.map((s) => {
    const first = s.key || near ? s.routes.find(visible) : undefined;
    return (
      first !== undefined && (
        <CircleMarker
          key={s.id}
          center={[s.lat, s.lng]}
          radius={s.key ? (near ? 6 : 4) : 3.5}
          bubblingMouseEvents={false}
          pathOptions={{ color: s.key ? NIGHT : color(first), weight: 2, fillColor: s.key ? "#fff" : NIGHT, fillOpacity: 1 }}
        >
          <Tooltip direction="bottom">
            <b>{s.name}</b> · {s.key ? "key stop" : "stop"} on a {s.road}
            <br />
            Route {s.routes.map((r) => r + 1).join(", ")}
          </Tooltip>
          {/* No auto-pan: react-leaflet re-runs it on every re-render (training polls every 2 s), dragging the map back here. */}
          <Popup autoPan={false} maxWidth={360} maxHeight={320}>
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
        </CircleMarker>
      )
    );
  });
}

const busCanvas = L.canvas({ pane: "buses" }); // hundreds of moving dots: one canvas, above the routes and stops

// Point at `d` metres along a path, given its cumulative metres `cum`.
function along(path: LatLng[], cum: number[], d: number): LatLng {
  let k = 1;
  while (k < cum.length - 1 && cum[k] < d) k++;
  const f = cum[k] > cum[k - 1] ? (d - cum[k - 1]) / (cum[k] - cum[k - 1]) : 0;
  return [path[k - 1][0] + f * (path[k][0] - path[k - 1][0]), path[k - 1][1] + f * (path[k][1] - path[k - 1][1])];
}

// Buses driving each route out and back at its planned minutes, spaced by its headway. 1 s on screen = 1 min.
// ponytail: no layover and no traffic; the engine's SUMO run (POST /simulate) is the realistic one.
function Buses({ design, visible }: { design: Drawn; visible: (i: number) => boolean }) {
  const [t, setT] = useState(0);
  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return; // each bus is shown, standing still
    const t0 = performance.now();
    const id = window.setInterval(() => setT((performance.now() - t0) / 1000), 100);
    return () => clearInterval(id);
  }, []);
  const cums = useMemo(
    () =>
      design.routes.map((r) =>
        r.path.reduce<number[]>((c, p, k) => {
          const q = r.path[k - 1];
          c.push(k ? c[k - 1] + Math.hypot((p[0] - q[0]) * 110570, (p[1] - q[1]) * 110800) : 0);
          return c;
        }, []),
      ),
    [design],
  );
  const m = design.metrics;
  return design.routes.flatMap((r, i) => {
    if (!visible(i) || r.path.length < 2) return [];
    const out = Math.max(m.route_min[i], 1);
    const back = Math.max(m.route_min_back[i], 1);
    const n = Math.max(1, Math.round((out + back) / m.headway[i]));
    const cum = cums[i];
    const len = cum[cum.length - 1];
    return Array.from({ length: n }, (_, k) => {
      const p = (t + (k * (out + back)) / n) % (out + back); // minutes into this bus's round trip
      const d = p < out ? (p / out) * len : (1 - (p - out) / back) * len;
      return (
        <CircleMarker
          key={`b${i}-${k}`}
          center={along(r.path, cum, d)}
          radius={5}
          interactive={false}
          renderer={busCanvas}
          pathOptions={{ color: "#000", weight: 2, fillColor: "#ffcb05", fillOpacity: 1 }} // bus yellow: stands out on any route colour
        />
      );
    });
  });
}

export default function MapView({
  design,
  colors,
  simple,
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
  simple: boolean; // the Budget page: one colour, no stops to click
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
  const color = (i: number) => (simple ? "#0b5cad" : colors[i % colors.length]);
  const drawn = design?.routes.flatMap((r, i) => (visible(i) ? [{ r, i }] : [])) ?? [];
  const width = simple ? 4 : 4.5;
  const behind = !!design && !simple; // BAS.MY steps back once a design is on the map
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
        {!behind && basmy.flatMap((r) => r.ways.map((w) => <Polyline key={`casing-${r.code}-${w.direction}`} positions={w.road ?? w.shape} interactive={false} pathOptions={{ color: "#fff", weight: 6, opacity: w.road ? 0.95 : 0.5 }} />))}
        {basmy.flatMap((r) =>
          r.ways.map((w) => (
            <Polyline key={`basmy-${r.code}-${w.direction}`} positions={w.road ?? w.shape} pathOptions={{ color: behind ? "#f08a45" : "#c2500a", weight: behind ? 2 : 3.5, dashArray: w.road ? undefined : "5 6" }}>
              <Tooltip sticky>
                BAS.MY <b>{r.code}</b> {r.name} ({w.direction === "1" ? "back" : "out"})
              </Tooltip>
            </Polyline>
          )),
        )}
      </Pane>
      {/* Every casing lies under every line, also when one route is hidden and shown again: a pane of its own. */}
      <Pane name="casing" style={{ zIndex: 390 }}>
        {drawn.map(({ r, i }) => (
          <Polyline key={`c${i}`} positions={r.path} interactive={false} pathOptions={{ color: simple ? "#fff" : NIGHT, weight: width + 3.5, opacity: simple ? 1 : 0.9 }} />
        ))}
      </Pane>
      {drawn.map(({ r, i }) => (
        <Polyline key={`r${i}`} positions={r.path} interactive={!simple} pathOptions={{ color: color(i), weight: width, dashArray: locked.has(i) ? "10 6" : undefined }}>
          {!simple && <Tooltip sticky>Route {i + 1}</Tooltip>}
        </Polyline>
      ))}
      <Pane name="stops" style={{ zIndex: 420 }}>
        {!simple && design && <Stops design={design} visible={visible} colors={colors} />}
      </Pane>
      {/* Click-through: the bus canvas covers the whole map, so it would take every click and hover meant for the stops. */}
      <Pane name="buses" style={{ zIndex: 450, pointerEvents: "none" }}>
        {showBuses && design && <Buses design={design} visible={visible} />}
      </Pane>
      <Names design={design} visible={visible} towns={!streets} />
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
