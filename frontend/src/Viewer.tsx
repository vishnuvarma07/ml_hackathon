import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import type { LoadedVolume, Provenance } from "./api";
import { type Cursor, type Plane, type Shape, type WindowName, WINDOWS, clampCursor, normalAxis } from "./geometry";
import {
  CHANGE_DOWN, CHANGE_FULL, CHANGE_MIN, CHANGE_UP, ERROR_COLOR, ERROR_FULL, ERROR_MIN, type Overlay, SlicePanel,
} from "./SlicePanel";
import { type Bounds, type CutAxis, SurfaceView, resetView, useSurfaceLink } from "./Surfaces3D";

export type OverlayKind = "none" | "change" | "error";

export type Column = {
  key: string;
  title: string;
  badge?: { text: string; tone: "real" | "warn" | "muted" };
  volume: LoadedVolume | null;
  status?: React.ReactNode; // shown instead of the image when there is no volume
  fov?: LoadedVolume | null; // hatch where this scan has no data
  overlays?: Partial<Record<Exclude<OverlayKind, "none">, Overlay>>;
  surface?: { geometry: THREE.BufferGeometry | null; status: React.ReactNode; color: number };
};

type Props = {
  columns: Column[];
  shape: Shape;
  spacing: [number, number, number]; // x, y, z mm
  origin: [number, number, number]; // x, y, z mm (LPS) of voxel (0,0,0)
  mask: LoadedVolume | null;
  initialCursor: Cursor;
  mode: "slices" | "3d";
};

const PLANES: Plane[] = ["axial", "coronal", "sagittal"];
// Plane → physical axis of its normal (x=0, y=1, z=2); cursor is z/y/x.
const PHYSICAL_AXIS: Record<Plane, CutAxis> = { axial: 2, coronal: 1, sagittal: 0 };

export function Viewer({ columns, shape, spacing, origin, mask, initialCursor, mode }: Props) {
  const [cursor, setCursor] = useState<Cursor>(initialCursor);
  const [layout, setLayout] = useState<Plane | "all">("all");
  const [windowName, setWindowName] = useState<WindowName>("Lung");
  const [showMask, setShowMask] = useState(false);
  const [overlay, setOverlay] = useState<OverlayKind>("none");
  const [activePlane, setActivePlane] = useState<Plane>("axial");
  const [clip, setClip] = useState(true);
  const link = useSurfaceLink();
  useEffect(() => setCursor(initialCursor), [initialCursor]);

  const available = (kind: Exclude<OverlayKind, "none">) => columns.some((c) => c.overlays?.[kind]);
  useEffect(() => {
    if (overlay !== "none" && !available(overlay)) setOverlay("none");
  }); // eslint-disable-line react-hooks/exhaustive-deps

  const bounds = useMemo<Bounds>(() => {
    const [Z, Y, X] = shape;
    const min = new THREE.Vector3(...origin);
    const max = new THREE.Vector3(origin[0] + (X - 1) * spacing[0], origin[1] + (Y - 1) * spacing[1],
      origin[2] + (Z - 1) * spacing[2]);
    return { min, max };
  }, [shape, spacing, origin]);
  const surfacesReady = columns.map((c) => (c.surface?.geometry ? "1" : "0")).join("");
  useEffect(() => {
    if (mode === "3d") resetView(link, bounds);
  }, [mode, bounds, link, surfacesReady]);

  // Arrow keys / PageUp / PageDown step the slice of the active plane (axial by default).
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) return;
      const step = { ArrowUp: 1, ArrowDown: -1, PageUp: 5, PageDown: -5 }[event.key];
      if (step == null) return;
      event.preventDefault();
      stepPlane(activePlane, step);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }); // eslint-disable-line react-hooks/exhaustive-deps

  const update = (next: Cursor) => setCursor(clampCursor(next, shape));
  const stepPlane = (plane: Plane, step: number) => setCursor((c) => {
    const next = [...c] as Cursor;
    next[normalAxis[plane]] += step;
    return clampCursor(next, shape);
  });
  const valueAt = (volume: LoadedVolume | null) => {
    if (!volume) return null;
    const [oz, oy, ox] = volume.meta.offset_zyx;
    const [nz, ny, nx] = volume.meta.shape_zyx;
    const [z, y, x] = [cursor[0] - oz, cursor[1] - oy, cursor[2] - ox];
    if (z < 0 || y < 0 || x < 0 || z >= nz || y >= ny || x >= nx) return "outside crop";
    return `${volume.data[(z * ny + y) * nx + x]} HU`;
  };

  const cutAxis = PHYSICAL_AXIS[activePlane];
  const cutMm = origin[cutAxis] + cursor[normalAxis[activePlane]] * spacing[cutAxis];
  const slicePlanes = mode === "3d" ? [activePlane] : layout === "all" ? PLANES : [layout];

  const slice = (plane: Plane, column: Column) => (
    <div key={`${plane}-${column.key}`} className="cell" onPointerDown={() => setActivePlane(plane)}>
      {column.volume ? (
        <SlicePanel
          plane={plane}
          volume={column.volume}
          mask={showMask ? mask : null}
          fov={column.fov ?? null}
          overlay={overlay === "none" ? null : column.overlays?.[overlay] ?? null}
          shape={shape}
          spacing={spacing}
          cursor={cursor}
          window={WINDOWS[windowName]}
          onCursor={update}
        />
      ) : (
        <div className="placeholder">{column.status ?? "Not available"}</div>
      )}
    </div>
  );

  return (
    <div className="viewer">
      <div className="toolbar">
        {mode === "slices" ? (
          <div className="group">
            <span>Layout</span>
            {(["all", ...PLANES] as const).map((p) => (
              <button key={p} className={layout === p ? "on" : ""} onClick={() => setLayout(p)}>
                {p === "all" ? "All planes" : p}
              </button>
            ))}
          </div>
        ) : (
          <div className="group">
            <span>Cut plane</span>
            {PLANES.map((p) => (
              <button key={p} className={activePlane === p ? "on" : ""} onClick={() => setActivePlane(p)}>{p}</button>
            ))}
            <label className="group"><input type="checkbox" checked={clip} onChange={(e) => setClip(e.target.checked)} />
              Cut surfaces</label>
            <button onClick={() => resetView(link, bounds)}>Reset view</button>
          </div>
        )}
        <div className="group">
          <span>Window</span>
          {(Object.keys(WINDOWS) as WindowName[]).map((name) => (
            <button key={name} className={windowName === name ? "on" : ""} onClick={() => setWindowName(name)}>
              {name}
            </button>
          ))}
        </div>
        <div className="group">
          <span>Overlay</span>
          <button className={overlay === "none" ? "on" : ""} onClick={() => setOverlay("none")}>None</button>
          <button className={overlay === "change" ? "on" : ""} disabled={!available("change")}
            title="Signed difference from the earlier scan" onClick={() => setOverlay("change")}>Change vs earlier</button>
          <button className={overlay === "error" ? "on" : ""} disabled={!available("error")}
            title={available("error") ? "|forecast − actual| inside the follow-up's coverage"
              : "Needs a forecast and an actual follow-up"}
            onClick={() => setOverlay("error")}>Forecast error</button>
        </div>
        {mask && (
          <label className="group">
            <input type="checkbox" checked={showMask} onChange={(e) => setShowMask(e.target.checked)} />
            Lung mask outline
          </label>
        )}
      </div>
      <div className="toolbar sliders">
        {PLANES.map((plane, axis) => (
          <label key={plane} className={`group ${mode === "3d" && plane === activePlane ? "active" : ""}`}>
            <span>{plane}</span>
            <input
              type="range" min={0} max={shape[axis] - 1} value={cursor[axis]}
              onChange={(e) => {
                const next = [...cursor] as Cursor;
                next[axis] = Number(e.target.value);
                update(next);
                setActivePlane(plane);
              }}
            />
            <span className="num">{cursor[axis] + 1}/{shape[axis]}</span>
          </label>
        ))}
        <div className="hint">
          {mode === "3d"
            ? "Drag: rotate · right-drag: pan · scroll: zoom (all panels) · Alt + drag/scroll: move cut plane · ↑/↓: step"
            : `Click/drag: crosshair · ↑/↓ or PgUp/PgDn: step ${activePlane} slice · Alt + scroll: slice`}
        </div>
      </div>
      {overlay !== "none" && <OverlayLegend kind={overlay} />}

      <div className="grid" style={{ gridTemplateColumns: `repeat(${columns.length}, minmax(0, 1fr))` }}>
        {columns.map((column) => (
          <div key={column.key} className="column-head">
            <h3>{column.title}</h3>
            {column.badge && <span className={`badge ${column.badge.tone}`}>{column.badge.text}</span>}
            <div className="probe">
              voxel z{cursor[0]} y{cursor[1]} x{cursor[2]} · {valueAt(column.volume) ?? "—"}
            </div>
          </div>
        ))}
        {mode === "3d" && columns.map((column) => (
          <div key={`3d-${column.key}`} className="cell surface-cell">
            {column.surface?.geometry ? (
              <>
                <SurfaceView link={link} geometry={column.surface.geometry} color={column.surface.color}
                  bounds={bounds} axis={cutAxis} cutMm={cutMm} clip={clip}
                  onCutStep={(steps) => stepPlane(activePlane, steps)} />
                <span className="surface-tag">Lung surface (automatic mask) · inspect findings in the CT slice below</span>
              </>
            ) : (
              <div className="placeholder">{column.surface?.status ?? "No lung surface for this column"}</div>
            )}
          </div>
        ))}
        {slicePlanes.map((plane) => columns.map((column) => slice(plane, column)))}
      </div>
    </div>
  );
}

function OverlayLegend({ kind }: { kind: Exclude<OverlayKind, "none"> }) {
  const rgb = (c: number[]) => `rgb(${c.join(",")})`;
  if (kind === "change") {
    return (
      <div className="legend">
        <span>Change vs earlier (HU):</span>
        <span className="scale-label">−{CHANGE_FULL}</span>
        <span className="scale" style={{ background: `linear-gradient(to right, ${rgb(CHANGE_DOWN)}, transparent 40%, transparent 60%, ${rgb(CHANGE_UP)})` }} />
        <span className="scale-label">+{CHANGE_FULL}</span>
        <span>blue = darker, orange = brighter than earlier · no tint within ±{CHANGE_MIN} HU · clipped to
          [-1000, 400] · visual aid, not a metric</span>
      </div>
    );
  }
  return (
    <div className="legend">
      <span>Forecast error |forecast − actual| (HU):</span>
      <span className="scale-label">{ERROR_MIN}</span>
      <span className="scale" style={{ background: `linear-gradient(to right, transparent, ${rgb(ERROR_COLOR)})` }} />
      <span className="scale-label">{ERROR_FULL}+</span>
      <span>shown only inside the follow-up's coverage · on the forecast or copy-forward column · visual aid, not a metric</span>
    </div>
  );
}

export function provenanceBadge(p: Provenance | undefined, caseSynthetic = false): Column["badge"] {
  switch (p?.source) {
    case "live_model":
      return p.input_synthetic || caseSynthetic
        ? { text: `Model run on SYNTHETIC input · ${p.checkpoint}`, tone: "warn" }
        : { text: `Live forecast · ${p.checkpoint} · ${p.seconds}s on ${p.device}`, tone: "real" };
    case "precomputed":
      if (caseSynthetic) return { text: "Forecast file on SYNTHETIC test case — not a real prediction", tone: "warn" };
      return { text: `Precomputed forecast${p.checkpoint ? ` · ${p.checkpoint}` : ""}`, tone: "real" };
    case "synthetic_fixture":
      return { text: "SYNTHETIC TEST FIXTURE — not a model output", tone: "warn" };
    case "copy_baseline":
      return { text: "Copy-forward of the earlier scan — baseline, not a prediction", tone: "muted" };
    default:
      return { text: "Unknown provenance", tone: "warn" };
  }
}
