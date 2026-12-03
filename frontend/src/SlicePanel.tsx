import { useEffect, useRef } from "react";
import type { LoadedVolume } from "./api";
import { type Cursor, type Plane, type Shape, normalAxis, pixelToRef, planeSize, refToPixel, sample } from "./geometry";

type Props = {
  plane: Plane;
  volume: LoadedVolume | null;
  mask: LoadedVolume | null; // optional outline overlay (e.g. lung)
  shape: Shape; // reference grid
  spacing: [number, number, number];
  cursor: Cursor;
  window: { width: number; level: number };
  onCursor: (cursor: Cursor) => void;
};

/** One plane of one volume, drawn on the reference grid with a synchronized crosshair. */
export function SlicePanel({ plane, volume, mask, shape, spacing, cursor, window, onCursor }: Props) {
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
        if (Number.isNaN(value)) {
          // Outside this volume (e.g. a 3D crop): hatched, never black like air.
          const stripe = (col + row) % 8 < 4 ? 34 : 22;
          image.data[i] = stripe; image.data[i + 1] = stripe - 6; image.data[i + 2] = stripe + 14;
        } else {
          const g = Math.max(0, Math.min(255, ((value - low) / window.width) * 255));
          image.data[i] = image.data[i + 1] = image.data[i + 2] = g;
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
  }, [plane, volume, mask, shape, cursor, window, w, h]);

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
    </div>
  );
}
