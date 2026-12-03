import { useEffect, useState } from "react";
import type { LoadedVolume, Provenance } from "./api";
import { type Cursor, type Plane, type Shape, type WindowName, WINDOWS, clampCursor } from "./geometry";
import { SlicePanel } from "./SlicePanel";

export type Column = {
  key: string;
  title: string;
  badge?: { text: string; tone: "real" | "warn" | "muted" };
  volume: LoadedVolume | null;
  status?: React.ReactNode; // shown instead of the image when there is no volume
};

type Props = {
  columns: Column[];
  shape: Shape;
  spacing: [number, number, number];
  mask: LoadedVolume | null;
  initialCursor: Cursor;
};

const PLANES: Plane[] = ["axial", "coronal", "sagittal"];

export function Viewer({ columns, shape, spacing, mask, initialCursor }: Props) {
  const [cursor, setCursor] = useState<Cursor>(initialCursor);
  const [layout, setLayout] = useState<Plane | "all">("all");
  const [windowName, setWindowName] = useState<WindowName>("Lung");
  const [showMask, setShowMask] = useState(false);
  useEffect(() => setCursor(initialCursor), [initialCursor]);

  const planes = layout === "all" ? PLANES : [layout];
  const update = (next: Cursor) => setCursor(clampCursor(next, shape));
  const valueAt = (volume: LoadedVolume | null) => {
    if (!volume) return null;
    const [oz, oy, ox] = volume.meta.offset_zyx;
    const [nz, ny, nx] = volume.meta.shape_zyx;
    const [z, y, x] = [cursor[0] - oz, cursor[1] - oy, cursor[2] - ox];
    if (z < 0 || y < 0 || x < 0 || z >= nz || y >= ny || x >= nx) return "outside crop";
    return `${volume.data[(z * ny + y) * nx + x]} HU`;
  };

  return (
    <div className="viewer">
      <div className="toolbar">
        <div className="group">
          <span>View</span>
          {(["all", ...PLANES] as const).map((p) => (
            <button key={p} className={layout === p ? "on" : ""} onClick={() => setLayout(p)}>
              {p === "all" ? "All planes" : p}
            </button>
          ))}
        </div>
        <div className="group">
          <span>Window</span>
          {(Object.keys(WINDOWS) as WindowName[]).map((name) => (
            <button key={name} className={windowName === name ? "on" : ""} onClick={() => setWindowName(name)}>
              {name}
            </button>
          ))}
        </div>
        {mask && (
          <label className="group">
            <input type="checkbox" checked={showMask} onChange={(e) => setShowMask(e.target.checked)} />
            Lung mask outline
          </label>
        )}
        <div className="hint">Click or drag to move the crosshair · Option/Alt + scroll to change slice</div>
      </div>
      <div className="toolbar sliders">
        {PLANES.map((plane, axis) => (
          <label key={plane} className="group">
            <span>{plane}</span>
            <input
              type="range" min={0} max={shape[axis] - 1} value={cursor[axis]}
              onChange={(e) => {
                const next = [...cursor] as Cursor;
                next[axis] = Number(e.target.value);
                update(next);
              }}
            />
            <span className="num">{cursor[axis] + 1}/{shape[axis]}</span>
          </label>
        ))}
      </div>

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
        {planes.map((plane) =>
          columns.map((column) => (
            <div key={`${plane}-${column.key}`} className="cell">
              {column.volume ? (
                <SlicePanel
                  plane={plane}
                  volume={column.volume}
                  mask={showMask ? mask : null}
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
          )),
        )}
      </div>
    </div>
  );
}

export function provenanceBadge(p: Provenance | undefined, caseSynthetic = false): Column["badge"] {
  switch (p?.source) {
    case "live_model":
      return p.input_synthetic || caseSynthetic
        ? { text: `Model run on SYNTHETIC input · ${p.checkpoint}`, tone: "warn" }
        : { text: `Model forecast · ${p.checkpoint} · ${p.seconds}s on ${p.device}`, tone: "real" };
    case "precomputed":
      if (caseSynthetic) return { text: "Forecast file on SYNTHETIC test case — not a real prediction", tone: "warn" };
      return { text: `Model forecast (precomputed)${p.checkpoint ? ` · ${p.checkpoint}` : ""}`, tone: "real" };
    case "synthetic_fixture":
      return { text: "SYNTHETIC TEST FIXTURE — not a model output", tone: "warn" };
    case "copy_baseline":
      return { text: "Copy of earlier scan — baseline, not a prediction", tone: "muted" };
    default:
      return { text: "Unknown provenance", tone: "warn" };
  }
}
