import { useEffect, useRef } from "react";
import type { LoadedVolume } from "./api";
import { type Cursor, type Plane, type Shape, normalAxis, pixelToRef, planeSize, refToPixel, sample } from "./geometry";

type Props = {
  plane: Plane;
  volume: LoadedVolume | null;
  mask: LoadedVolume | null; // optional outline overlay (e.g. lung)
  fov?: LoadedVolume | null; // where 0, this scan has no data (outside the follow-up's field of view)
  overlay?: Overlay | null; // colour overlay (visual aid only, never a metric)
  shape: Shape; // reference grid
  spacing: [number, number, number];
  cursor: Cursor;
  window: { width: number; level: number };
  onCursor: (cursor: Cursor) => void;
  markers?: SliceMarker[];
};

/** A nodule marker drawn on this slice: solid ring on the slice, dashed ring when projected. */
export type SliceMarker = {
  key: string;
  voxelZyx: Cursor; // rounded reference-grid voxel of the marker
  onSlice: boolean;
  distance: string; // signed off-plane distance, e.g. "+9.1 mm"
  tone: "baseline" | "reference" | "actual";
  selected: boolean;
  title: string;
};

/**
 * Overlays compare scans in the model's clipped HU range [-1000, 400].
 * change: signed (this − earlier); no tint below CHANGE_MIN, full tint at CHANGE_FULL.
 * error:  |this − actual|, only inside the follow-up's coverage; ramps from ERROR_MIN to ERROR_FULL.
 */
export const CHANGE_MIN = 100;
export const CHANGE_FULL = 500;
export const ERROR_MIN = 50;
export const ERROR_FULL = 400;
export const CHANGE_UP: [number, number, number] = [255, 120, 30];
export const CHANGE_DOWN: [number, number, number] = [40, 140, 255];
export const ERROR_COLOR: [number, number, number] = [230, 40, 230];
export type Overlay =
  | { kind: "change"; ref: LoadedVolume }
  | { kind: "error"; ref: LoadedVolume; coverage: LoadedVolume | null };
const clip = (v: number) => Math.max(-1000, Math.min(400, v));

/** One plane of one volume, drawn on the reference grid with a synchronized crosshair. */
export function SlicePanel({ plane, volume, mask, fov, overlay, shape, spacing, cursor, window, onCursor, markers }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { w, h, mmW, mmH } = planeSize(plane, shape, spacing);

  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const image = ctx.createImageData(w, h);
    const low = window.level - window.width / 2;
    const inMask = new Uint8Array(w * h);
    for (let row = 0; row < h; row++) {
      for (let col = 0; col < w; col++) {
        const [z, y, x] = pixelToRef(plane, col, row, cursor, shape);
        const value = volume ? sample(volume, z, y, x) : NaN;
        const i = (row * w + col) * 4;
        const noData = fov != null && !(sample(fov, z, y, x) > 0);
        if (Number.isNaN(value)) {
          // Outside this volume (e.g. a 3D crop): purple hatching, never black like air.
          const stripe = (col + row) % 8 < 4 ? 34 : 22;
          image.data[i] = stripe; image.data[i + 1] = stripe - 6; image.data[i + 2] = stripe + 14;
        } else if (noData) {
          // Outside the scan's field of view: brown hatching, so missing data does not read as air.
          const stripe = (col - row + 1024) % 8 < 4 ? 46 : 28;
          image.data[i] = stripe; image.data[i + 1] = stripe - 10; image.data[i + 2] = stripe - 20;
        } else {
          const g = Math.max(0, Math.min(255, ((value - low) / window.width) * 255));
          let r = g, gr = g, b = g;
          if (overlay) {
            const ref = sample(overlay.ref, z, y, x);
            let a = 0;
            let tint = ERROR_COLOR;
            if (!Number.isNaN(ref)) {
              const d = clip(value) - clip(ref);
              if (overlay.kind === "change" && Math.abs(d) >= CHANGE_MIN) {
                a = Math.min(1, Math.abs(d) / CHANGE_FULL) * 0.75;
                tint = d > 0 ? CHANGE_UP : CHANGE_DOWN;
              } else if (overlay.kind === "error" && Math.abs(d) >= ERROR_MIN
                && (!overlay.coverage || sample(overlay.coverage, z, y, x) > 0)) {
                a = Math.min(1, (Math.abs(d) - ERROR_MIN) / (ERROR_FULL - ERROR_MIN)) * 0.8;
              }
            }
            if (a > 0) {
              r = r * (1 - a) + tint[0] * a; gr = gr * (1 - a) + tint[1] * a; b = b * (1 - a) + tint[2] * a;
            }
          }
          image.data[i] = r; image.data[i + 1] = gr; image.data[i + 2] = b;
        }
        image.data[i + 3] = 255;
        if (mask && sample(mask, z, y, x) > 0) inMask[row * w + col] = 1;
      }
    }
    if (mask) {
      for (let row = 1; row < h - 1; row++) {
        for (let col = 1; col < w - 1; col++) {
          const k = row * w + col;
          if (inMask[k] && (!inMask[k - 1] || !inMask[k + 1] || !inMask[k - w] || !inMask[k + w])) {
            const i = k * 4;
            image.data[i] = 0; image.data[i + 1] = 220; image.data[i + 2] = 255;
          }
        }
      }
    }
    ctx.putImageData(image, 0, 0);
    const [cx, cy] = refToPixel(plane, cursor, shape);
    ctx.strokeStyle = "rgba(255, 200, 0, 0.55)";
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    ctx.moveTo(cx + 0.5, 0); ctx.lineTo(cx + 0.5, h);
    ctx.moveTo(0, cy + 0.5); ctx.lineTo(w, cy + 0.5);
    ctx.stroke();
  }, [plane, volume, mask, fov, overlay, shape, cursor, window, w, h]);

  // Alt/Option + wheel scrolls slices along this plane's normal; a plain wheel still scrolls the page.
  const latest = useRef({ cursor, onCursor });
  latest.current = { cursor, onCursor };
  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    const handler = (event: WheelEvent) => {
      if (!event.altKey) return;
      event.preventDefault();
      const axis = normalAxis[plane];
      const next = [...latest.current.cursor] as Cursor;
      next[axis] = Math.max(0, Math.min(shape[axis] - 1, next[axis] + (event.deltaY > 0 ? -1 : 1)));
      latest.current.onCursor(next);
    };
    element.addEventListener("wheel", handler, { passive: false });
    return () => element.removeEventListener("wheel", handler);
  }, [plane, shape]);

  const pick = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (event.type === "pointermove" && event.buttons !== 1) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const col = Math.floor(((event.clientX - rect.left) / rect.width) * w);
    const row = Math.floor(((event.clientY - rect.top) / rect.height) * h);
    if (col < 0 || row < 0 || col >= w || row >= h) return;
    onCursor(pixelToRef(plane, col, row, cursor, shape));
  };

  const axis = normalAxis[plane];
  return (
    <div className="slice">
      <canvas
        ref={canvas}
        width={w}
        height={h}
        style={{ aspectRatio: `${mmW} / ${mmH}` }}
        onPointerDown={pick}
        onPointerMove={pick}
      />
      <div className="slice-label">
        {plane} {cursor[axis] + 1}/{shape[axis]}
      </div>
      {markers?.map((m) => {
        const [col, row] = refToPixel(plane, m.voxelZyx, shape);
        return (
          <div key={m.key} role="img" aria-label={`${m.title}: ${m.onSlice ? "on this slice" : `${m.distance} off this slice`}`}
            title={m.title}
            className={`marker ${m.tone} ${m.onSlice ? "on" : "off"} ${m.selected ? "selected" : ""}`}
            style={{ left: `${((col + 0.5) / w) * 100}%`, top: `${((row + 0.5) / h) * 100}%` }}>
            {!m.onSlice && m.selected && <span className="marker-distance">{m.distance}</span>}
          </div>
        );
      })}
    </div>
  );
}
