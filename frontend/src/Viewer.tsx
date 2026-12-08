import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import type { LoadedVolume, Provenance } from "./api";
import {
  type Finding, type Grid, type Jump, NORMAL_CONVENTION, formatMm, isIdentity, isOnSlice, jumpTo, offPlaneMm,
} from "./findings";
import { type Cursor, type Plane, type Shape, type WindowName, WINDOWS, clampCursor, normalAxis, sample } from "./geometry";
import {
  CHANGE_DOWN, CHANGE_FULL, CHANGE_MIN, CHANGE_UP, ERROR_COLOR, ERROR_FULL, ERROR_MIN, type Overlay, SlicePanel, type SliceMarker,
} from "./SlicePanel";
import { type Bounds, type CutAxis, type RenderLayer, SurfaceView, resetView, useSurfaceLink, webglAvailable } from "./Surfaces3D";
import type { LayerId } from "./api";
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
  // Which nodule markers this column draws: its own baseline or follow-up markers, or the baseline
  // marker as a labeled reference (forecast / copy-forward). Follow-up markers never go on a forecast.
  markerRole?: "baseline" | "reference" | "actual";
};

type Props = {
  columns: Column[];
  shape: Shape;
  spacing: [number, number, number]; // x, y, z mm
  origin: [number, number, number]; // x, y, z mm (LPS) of voxel (0,0,0)
  mask: LoadedVolume | null;
  initialCursor: Cursor;
  mode: "slices" | "3d";
  errorLabel: string;
  compareErrors: boolean;
  errorUnavailable: string | null; // why the error overlay is disabled, if it is
  layersDrawer?: React.ReactNode;
  resetToken: string; // camera resets when this changes (new case)
  findings?: Finding[];
  onAutoContour?: (point: [number, number, number]) => void;
  contourBusy: boolean;
  contourMessage: string | null;
  onJumpRole: (role: "baseline" | "actual") => void;
  vesselAvailable: boolean;
  isolation: LayerId | null;
  onIsolate: (id: LayerId | null) => void;
  grid?: Grid;
  // Follow-up valid coverage: undefined = no mask supplied, null = still loading.
  followUpCoverage?: LoadedVolume | null;
};

const PLANES: Plane[] = ["axial", "coronal", "sagittal"];
// Plane → physical axis of its normal (x=0, y=1, z=2); cursor is z/y/x.
const PHYSICAL_AXIS: Record<Plane, CutAxis> = { axial: 2, coronal: 1, sagittal: 0 };

export function Viewer(props: Props) {
  const { columns, shape, spacing, origin, mask, initialCursor, mode, errorLabel, errorUnavailable } = props;
  const [cursor, setCursor] = useState<Cursor>(initialCursor);
  const [layout, setLayout] = useState<Plane | "all">("axial");
  const [windowName, setWindowName] = useState<WindowName>("Lung");
  const [showMask, setShowMask] = useState(false);
  const [overlay, setOverlay] = useState<OverlayKind>("none");
  const [activePlane, setActivePlane] = useState<Plane>("axial");
  const [clip, setClip] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(webglAvailable() ? null
    : "3D view unavailable: this browser could not start WebGL. CT slices still work.");
  const link = useSurfaceLink();
  useEffect(() => setCursor(initialCursor), [initialCursor]);

  // ---- Nodule findings (shared location: a jump moves every panel to the same physical point) ----
  const findings = props.findings ?? [];
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const selected = findings.find((f) => f.id === selectedId) ?? findings[0];
  const grid = props.grid;
  const navigable = !!grid && isIdentity(grid.direction);
  const coverage = props.followUpCoverage;
  const followUpCovered = (z: number, y: number, x: number) =>
    coverage === undefined ? true : coverage === null ? null : sample(coverage, z, y, x) > 0;
  const jumps: Record<"baseline" | "actual", Jump> | null = grid && selected ? {
    baseline: jumpTo(selected.baseline, grid),
    actual: jumpTo(selected.actual, grid, followUpCovered),
  } : null;
  const jump = (role: "baseline" | "actual", target: Jump) => {
    if (!target.ok) return;
    props.onJumpRole(role);
    setCursor(target.cursorZyx as Cursor);
  };
  const markersFor = (column: Column, plane: Plane): SliceMarker[] => {
    if (!grid || !navigable || !column.markerRole) return [];
    const role = column.markerRole === "actual" ? "actual" : "baseline";
    const out: SliceMarker[] = [];
    for (const finding of findings) {
      const marker = finding[role];
      if (!marker) continue;
      const placed = jumpTo(marker, grid);   // in-grid voxel for drawing; coverage does not hide a marker
      if (!placed.ok) continue;
      const distance = offPlaneMm(marker.xyzMm, plane, cursor, grid);
      const what = column.markerRole === "reference" ? "Baseline marker shown as a reference (not a forecast detection)"
        : column.markerRole === "actual" ? "Observed follow-up marker (registered to the baseline grid)" : "Baseline marker";
      out.push({ key: finding.id, voxelZyx: placed.cursorZyx as Cursor, onSlice: isOnSlice(distance, plane, grid),
        distance: formatMm(distance), tone: column.markerRole, selected: finding === selected,
        title: `${finding.id} · ${what} · ${marker.label}` });
    }
    return out;
  };

  const available = (kind: Exclude<OverlayKind, "none">) => columns.some((c) => c.overlays?.[kind]);
  const hasError = available("error");
  useEffect(() => {
    if (props.compareErrors && hasError) setOverlay("error");
  }, [props.compareErrors, hasError]);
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
  const slicePlanes = mode === "3d" ? [activePlane] : layout === "all" ? PLANES : [activePlane];
  const show3d = mode === "3d" && !webglError;

  return (
    <div className="viewer">
      <div className="toolbar">
        {jumps?.baseline.ok && <button className="on" onClick={() => jump("baseline", jumps.baseline)}>Jump to nodule</button>}
        {mode === "slices" ? (
          <div className="group" role="group" aria-label="Planes shown">
            <span>Planes</span>
            {(["all", ...PLANES] as const).map((p) => (
              <button key={p} className={`cap ${(layout === "all" ? p === "all" : activePlane === p) ? "on" : ""}`} aria-pressed={layout === "all" ? p === "all" : activePlane === p} onClick={() => { setLayout(p); if (p !== "all") setActivePlane(p); }}>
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
              Cut at slice</label>
            <button disabled={!props.vesselAvailable} aria-pressed={props.isolation === "pulmonary_vessels"}
              onClick={() => props.onIsolate("pulmonary_vessels")}>Vessels only</button>
            {props.isolation && <button onClick={() => props.onIsolate(null)}>Exit isolation</button>}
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
          <Tip text={errorUnavailable ?? "Absolute difference from the actual follow-up on a shared HU scale."}>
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

      {findings.length > 0 && selected && jumps && grid && (
        <details className="more findings-drawer"><summary>Findings</summary><div className="findings" role="group" aria-label="Nodule findings">
          <Tip text="Verified point markers from the data package, for inspection only. A marker is not a segmented nodule, a measurement or a forecast detection.">
            <span><b>Findings</b></span>
          </Tip>
          {findings.length > 1 ? (
            <select value={selected.id} onChange={(e) => setSelectedId(e.target.value)} aria-label="Finding">
              {findings.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.id.startsWith("AI-") ? f.baseline?.label : f.id}{f.linked ? "" : f.baseline ? " · baseline only" : " · follow-up only"}
                </option>
              ))}
            </select>
          ) : <span>{selected.id}</span>}
          {props.onAutoContour && selected.baseline && <button disabled={props.contourBusy || !jumps.baseline.ok}
            onClick={() => selected.baseline && props.onAutoContour?.(selected.baseline.xyzMm)}>
            {props.contourBusy ? "Working…" : "Generate baseline contour"}
          </button>}
          {props.contourMessage && <span role="alert">{props.contourMessage}</span>}
          {(["baseline", "actual"] as const).map((role) => {
            const target = jumps[role];
            const name = role === "baseline" ? "baseline" : "observed";
            const help = target.ok
              ? `Moves every panel to the ${role === "baseline" ? "baseline" : "observed follow-up"} marker on the shared grid (voxel x${target.voxelXyz[0]} y${target.voxelXyz[1]} z${target.voxelXyz[2]}).`
              : `Unavailable: ${target.reason}.`;
            return (
              <Tip key={role} text={help}>
                <button disabled={!target.ok} onClick={() => jump(role, target)}>Jump to {name} nodule</button>
              </Tip>
            );
          })}
          <Tip text="Every panel shows the same physical slice. A follow-up marker can sit off a baseline-centred slice because of alignment or real change; use its own jump to land on it.">
            <span className="muted">Shared location</span>
          </Tip>
          {navigable ? (
            <span className="distances" role="status">
              Distance from the current {activePlane} slice ({NORMAL_CONVENTION[activePlane]}):{" "}
              {(["baseline", "actual"] as const).map((role, i) => {
                const marker = selected[role];
                const label = role === "baseline" ? "baseline marker" : "follow-up marker";
                if (!marker) return <span key={role}>{i ? " · " : ""}{label}: none</span>;
                const mm = offPlaneMm(marker.xyzMm, activePlane, cursor, grid);
                return <span key={role}>{i ? " · " : ""}{label} <b>{formatMm(mm)}</b>{" "}
                  ({isOnSlice(mm, activePlane, grid) ? "on this slice" : "off this slice"})</span>;
              })}
              {!jumps.actual.ok && selected.actual && <> · follow-up jump unavailable: {jumps.actual.reason}</>}
            </span>
          ) : (
            <span className="distances warn-text" role="status">
              Jumps and distances are off: this scan's direction is not the identity matrix, which this release
              does not support.
            </span>
          )}
          <span className="marker-key muted">
            <span className="swatch-ring baseline" /> baseline · <span className="swatch-ring reference" /> baseline
            reference on the forecast · <span className="swatch-ring actual" /> observed follow-up. Solid ring = on this
            slice; dashed = projected from another slice (selected finding shows its distance).
          </span>
          <p className="muted">No verified size measurements are provided by these marker files.</p>
        </div></details>
      )}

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
            or scroll moves the cut plane. Click a nodule marker or surface to jump to its CT location.</li>
          <li>Hatching: purple = outside a cropped volume; brown = outside the follow-up scan's coverage. Neither
            is air.</li>
          <li>Probe: {columns.map((c) => `${c.title}: ${valueAt(c.volume) ?? "—"}`).join(" · ")} at voxel
            z{cursor[0]} y{cursor[1]} x{cursor[2]}.</li>
        </ul>
      </details>

      {overlay !== "none" && <OverlayLegend kind={overlay} errorLabel={errorLabel} />}
      {mode === "3d" && props.layersDrawer && <details className="more" open><summary>Layers</summary>{props.layersDrawer}</details>}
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
                      onNodulePick={(point) => {
                        if (!grid) return;
                        const role = column.markerRole === "actual" ? "actual" : "baseline";
                        const target = jumpTo({ xyzMm: point, label: "Selected nodule" }, grid,
                          role === "actual" ? followUpCovered : undefined);
                        if (!target.ok) return;
                        const finding = findings.find((item) =>
                          item[role]?.xyzMm.every((coordinate, i) => coordinate === point[i]));
                        if (finding) setSelectedId(finding.id);
                        setCursor(target.cursorZyx);
                        document.getElementById("ct-slice-" + column.key)?.scrollIntoView({ block: "nearest" });
                      }}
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
              <div key={plane} id={plane === activePlane ? "ct-slice-" + column.key : undefined} className={show3d ? "cell ct-strip" : "cell"} onPointerDown={() => setActivePlane(plane)}>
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
                    markers={markersFor(column, plane)}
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
      <span>{errorLabel} · absolute difference from actual (HU):</span>
      <span className="scale-label">{ERROR_MIN}</span>
      <span className="scale" aria-hidden="true" style={{ background: `linear-gradient(to right, transparent, ${rgb(ERROR_COLOR)})` }} />
      <span className="scale-label">{ERROR_FULL}+</span>
      <span>painted only where both scans have data (inside the follow-up's coverage) · same scale in every pane · visual aid,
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
