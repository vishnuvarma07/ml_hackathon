import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import type { LoadedVolume, Provenance } from "./api";
import { type Cursor, type Plane, type Shape, type WindowName, WINDOWS, clampCursor, normalAxis } from "./geometry";
import {
  CHANGE_DOWN, CHANGE_FULL, CHANGE_MIN, CHANGE_UP, ERROR_COLOR, ERROR_FULL, ERROR_MIN, type Overlay, SlicePanel,
} from "./SlicePanel";
import { type Bounds, type CutAxis, type RenderLayer, SurfaceView, resetView, useSurfaceLink, webglAvailable } from "./Surfaces3D";
import { Tip } from "./Tip";

export type OverlayKind = "none" | "change" | "error";

export type Column = {
  key: string;
  title: string;
  badge?: { text: string; tone: "real" | "warn" | "muted" };
  volume: LoadedVolume | null;
  status?: React.ReactNode; // shown instead of the image when there is no volume
  fov?: LoadedVolume | null; // hatch where this scan has no data
  overlays?: Partial<Record<Exclude<OverlayKind, "none">, Overlay>>;
  anatomy?: { layers: RenderLayer[]; tag: string; notes: React.ReactNode[]; empty: React.ReactNode };
};

type Props = {
  columns: Column[];
  shape: Shape;
  spacing: [number, number, number]; // x, y, z mm
  origin: [number, number, number]; // x, y, z mm (LPS) of voxel (0,0,0)
  mask: LoadedVolume | null;
  initialCursor: Cursor;
  mode: "slices" | "3d";
  errorLabel: string; // "Forecast error" or "Copy-forward error"
  errorUnavailable: string | null; // why the error overlay is disabled, if it is
  layersDrawer?: React.ReactNode;
  resetToken: string; // camera resets when this changes (new case)
};

const PLANES: Plane[] = ["axial", "coronal", "sagittal"];
// Plane → physical axis of its normal (x=0, y=1, z=2); cursor is z/y/x.
const PHYSICAL_AXIS: Record<Plane, CutAxis> = { axial: 2, coronal: 1, sagittal: 0 };

export function Viewer(props: Props) {
  const { columns, shape, spacing, origin, mask, initialCursor, mode, errorLabel, errorUnavailable } = props;
  const [cursor, setCursor] = useState<Cursor>(initialCursor);
  const [layout, setLayout] = useState<Plane | "all">("all");
  const [windowName, setWindowName] = useState<WindowName>("Lung");
  const [showMask, setShowMask] = useState(false);
  const [overlay, setOverlay] = useState<OverlayKind>("none");
  const [activePlane, setActivePlane] = useState<Plane>("axial");
  const [clip, setClip] = useState(true);
  const [webglError, setWebglError] = useState<string | null>(webglAvailable() ? null
    : "3D view unavailable: this browser could not start WebGL. CT slices still work.");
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
  useEffect(() => {
    if (mode === "3d") resetView(link, bounds);
  }, [mode, bounds, link, props.resetToken]);

  // Arrow keys / PageUp / PageDown step the slice of the active plane (axial by default).
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && ["INPUT", "SELECT", "TEXTAREA", "BUTTON", "SUMMARY"].includes(target.tagName)) return;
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
  const show3d = mode === "3d" && !webglError;

  return (
    <div className="viewer">
      <div className="toolbar">
        {mode === "slices" ? (
          <div className="group" role="group" aria-label="Planes shown">
            <span>Planes</span>
            {(["all", ...PLANES] as const).map((p) => (
              <button key={p} className={`cap ${layout === p ? "on" : ""}`} aria-pressed={layout === p} onClick={() => setLayout(p)}>
                {p === "all" ? "All three" : p}
              </button>
            ))}
          </div>
        ) : (
          <div className="group" role="group" aria-label="Cut plane">
            <Tip text="The yellow plane in 3D is at the same physical position as the CT slice under it.">
              <span>Cut plane</span>
            </Tip>
            {PLANES.map((p) => (
              <button key={p} className={`cap ${activePlane === p ? "on" : ""}`} aria-pressed={activePlane === p}
                onClick={() => setActivePlane(p)}>{p}</button>
            ))}
            <label className="group"><input type="checkbox" checked={clip} onChange={(e) => setClip(e.target.checked)} />
              Cut anatomy at plane</label>
            <button onClick={() => resetView(link, bounds)} aria-label="Reset 3D camera to anterior view">Reset view</button>
          </div>
        )}
        <div className="group" role="group" aria-label="Overlay">
          <span>Overlay</span>
          <button className={overlay === "none" ? "on" : ""} aria-pressed={overlay === "none"} onClick={() => setOverlay("none")}>None</button>
          <Tip text="Where this scan is brighter or darker than the earlier scan.">
            <button className={overlay === "change" ? "on" : ""} aria-pressed={overlay === "change"}
              disabled={!available("change")} onClick={() => setOverlay("change")}>Change vs baseline</button>
          </Tip>
          <Tip text={errorUnavailable ?? `How far the ${errorLabel === "Forecast error" ? "forecast" : "copy-forward"} differs from the actual follow-up.`}>
            <button className={overlay === "error" ? "on" : ""} aria-pressed={overlay === "error"}
              disabled={!available("error")} onClick={() => setOverlay("error")}>{errorLabel}</button>
          </Tip>
          {errorUnavailable && <span className="muted">({errorUnavailable})</span>}
        </div>
      </div>
      <div className="toolbar sliders">
        {PLANES.map((plane, axis) => (
          <label key={plane} className={`group ${plane === activePlane ? "active" : ""}`}>
            <span>{plane}</span>
            <input
              type="range" min={0} max={shape[axis] - 1} value={cursor[axis]} aria-label={`${plane} slice`}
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
      </div>

      <details className="more">
        <summary>Display options and keyboard help</summary>
        <div className="toolbar">
          <div className="group" role="group" aria-label="Window preset">
            <span>Window</span>
            {(Object.keys(WINDOWS) as WindowName[]).map((name) => (
              <button key={name} className={windowName === name ? "on" : ""} aria-pressed={windowName === name}
                onClick={() => setWindowName(name)}>{name}</button>
            ))}
          </div>
          {mask && (
            <label className="group">
              <input type="checkbox" checked={showMask} onChange={(e) => setShowMask(e.target.checked)} />
              Lung mask outline
            </label>
          )}
        </div>
        <ul className="help">
          <li>CT: click or drag to move the shared crosshair. ↑/↓ step one slice, PgUp/PgDn five, along the last
            plane used. Alt/Option + scroll also steps.</li>
          <li>3D: drag to rotate, right-drag to pan, scroll to zoom; all panels move together. Alt/Option + drag
            or scroll moves the cut plane.</li>
          <li>Hatching: purple = outside a cropped volume; brown = outside the follow-up scan's coverage. Neither
            is air.</li>
          <li>Probe: {columns.map((c) => `${c.title}: ${valueAt(c.volume) ?? "—"}`).join(" · ")} at voxel
            z{cursor[0]} y{cursor[1]} x{cursor[2]}.</li>
        </ul>
      </details>

      {overlay !== "none" && <OverlayLegend kind={overlay} errorLabel={errorLabel} />}
      {mode === "3d" && props.layersDrawer}
      {mode === "3d" && webglError && <div className="banner warn" role="status">{webglError}</div>}

      <div className="grid" style={{ "--cols": columns.length } as React.CSSProperties}>
        {columns.map((column) => (
          <section key={column.key} className="column" aria-label={column.title}>
            <div className="column-head">
              <h3>{column.title}</h3>
              {column.badge && <span className={`badge ${column.badge.tone}`}>{column.badge.text}</span>}
            </div>
            {show3d && (
              <div className="cell surface-cell">
                {column.anatomy && column.anatomy.layers.length ? (
                  <>
                    <SurfaceView link={link} layers={column.anatomy.layers} bounds={bounds} axis={cutAxis}
                      cutMm={cutMm} clip={clip} label={`${column.title}: 3D anatomy`}
                      onCutStep={(steps) => stepPlane(activePlane, steps)}
                      onError={(m) => setWebglError(`${m} CT slices still work.`)} />
                    <div className="surface-tag">{column.anatomy.tag}</div>
                  </>
                ) : (
                  <div className="placeholder">{column.anatomy?.empty ?? "No anatomy for this column"}</div>
                )}
                {column.anatomy && column.anatomy.notes.length > 0 && (
                  <ul className="surface-notes" aria-label="Layer notes">
                    {column.anatomy.notes.map((n, i) => <li key={i}>{n}</li>)}
                  </ul>
                )}
              </div>
            )}
            {slicePlanes.map((plane) => (
              <div key={plane} className="cell" onPointerDown={() => setActivePlane(plane)}>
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
                  <div className="placeholder" role="status">{column.status ?? "Not available"}</div>
                )}
              </div>
            ))}
          </section>
        ))}
      </div>
    </div>
  );
}

function OverlayLegend({ kind, errorLabel }: { kind: Exclude<OverlayKind, "none">; errorLabel: string }) {
  const rgb = (c: number[]) => `rgb(${c.join(",")})`;
  if (kind === "change") {
    return (
      <div className="legend">
        <span>Change vs baseline (HU, same scale in every pane):</span>
        <span className="scale-label">−{CHANGE_FULL}</span>
        <span className="scale" aria-hidden="true" style={{ background: `linear-gradient(to right, ${rgb(CHANGE_DOWN)}, transparent 40%, transparent 60%, ${rgb(CHANGE_UP)})` }} />
        <span className="scale-label">+{CHANGE_FULL}</span>
        <span>blue = darker, orange = brighter than the earlier scan · no tint within ±{CHANGE_MIN} HU · clipped to
          [-1000, 400] · visual aid, not a metric</span>
      </div>
    );
  }
  return (
    <div className="legend">
      <span>{errorLabel} |{errorLabel === "Forecast error" ? "forecast" : "copy-forward"} − actual| (HU):</span>
      <span className="scale-label">{ERROR_MIN}</span>
      <span className="scale" aria-hidden="true" style={{ background: `linear-gradient(to right, transparent, ${rgb(ERROR_COLOR)})` }} />
      <span className="scale-label">{ERROR_FULL}+</span>
      <span>painted only where both scans have data (inside the follow-up's coverage) · middle pane only · visual aid,
        not a metric</span>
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
