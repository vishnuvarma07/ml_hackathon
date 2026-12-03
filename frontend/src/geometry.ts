// Plane geometry on the case reference grid (the earlier scan, Z/Y/X, LPS).
//
// Display conventions (radiological): axial shows anterior at the top and patient
// left on the screen right; coronal and sagittal show superior at the top.
// Arrays are LPS (x → patient left, y → posterior, z → superior).

import type { LoadedVolume } from "./api";

export type Plane = "axial" | "coronal" | "sagittal";
export type Cursor = [number, number, number]; // z, y, x on the reference grid
export type Shape = [number, number, number];

export function planeSize(plane: Plane, shape: Shape, spacingXyz: [number, number, number]) {
  const [Z, Y, X] = shape;
  const [sx, sy, sz] = spacingXyz;
  if (plane === "axial") return { w: X, h: Y, mmW: X * sx, mmH: Y * sy };
  if (plane === "coronal") return { w: X, h: Z, mmW: X * sx, mmH: Z * sz };
  return { w: Y, h: Z, mmW: Y * sy, mmH: Z * sz };
}

/** Reference-grid index for a pixel of the given plane at the cursor. */
export function pixelToRef(plane: Plane, col: number, row: number, cursor: Cursor, shape: Shape): Cursor {
  const Z = shape[0];
  if (plane === "axial") return [cursor[0], row, col];
  if (plane === "coronal") return [Z - 1 - row, cursor[1], col];
  return [Z - 1 - row, col, cursor[2]];
}

/** Crosshair position (col, row) of the cursor in the given plane. */
export function refToPixel(plane: Plane, cursor: Cursor, shape: Shape): [number, number] {
  const Z = shape[0];
  if (plane === "axial") return [cursor[2], cursor[1]];
  if (plane === "coronal") return [cursor[2], Z - 1 - cursor[0]];
  return [cursor[1], Z - 1 - cursor[0]];
}

export const normalAxis: Record<Plane, 0 | 1 | 2> = { axial: 0, coronal: 1, sagittal: 2 };

/** Sample a (possibly cropped) volume at a reference index. NaN = outside the volume. */
export function sample(volume: LoadedVolume, z: number, y: number, x: number): number {
  const [oz, oy, ox] = volume.meta.offset_zyx;
  const [nz, ny, nx] = volume.meta.shape_zyx;
  const lz = z - oz, ly = y - oy, lx = x - ox;
  if (lz < 0 || ly < 0 || lx < 0 || lz >= nz || ly >= ny || lx >= nx) return NaN;
  return volume.data[(lz * ny + ly) * nx + lx];
}

export function clampCursor(cursor: Cursor, shape: Shape): Cursor {
  return cursor.map((v, i) => Math.max(0, Math.min(shape[i] - 1, Math.round(v)))) as Cursor;
}

export const WINDOWS = {
  Lung: { width: 1500, level: -600 },
  Mediastinum: { width: 400, level: 40 },
  Bone: { width: 1800, level: 400 },
} as const;
export type WindowName = keyof typeof WINDOWS;
