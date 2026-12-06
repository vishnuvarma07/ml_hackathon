// Nodule finding navigation on the shared reference grid (see docs/NODULE-VIEWER-HANDOFF.md).
//
// Pure functions, no runtime imports: tests run with `npm test` (node --test).
// Conventions: points are LPS millimetres; `direction` columns are the physical directions of
// the voxel X, Y, Z axes (as in Kai's src/mesh.py: point = direction · (index ∘ spacing) + origin);
// the viewer cursor is [z, y, x].

export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3]; // rows
export type Plane = "axial" | "coronal" | "sagittal";
export type Role = "baseline" | "actual";

export type Grid = {
  shapeZyx: Vec3;
  spacingXyz: Vec3;
  originXyz: Vec3;
  direction: Mat3;
};

export type Marker = { xyzMm: Vec3; label: string };
export type Finding = { id: string; linked: boolean; baseline?: Marker; actual?: Marker };

/** Plane → voxel axis of its normal in X/Y/Z order (sagittal = X, coronal = Y, axial = Z). */
export const PLANE_AXIS_XYZ: Record<Plane, 0 | 1 | 2> = { sagittal: 0, coronal: 1, axial: 2 };

/** Stated sign convention of the signed off-plane distance for identity direction (LPS). */
export const NORMAL_CONVENTION: Record<Plane, string> = {
  axial: "+ = superior (LPS +Z)",
  coronal: "+ = posterior (LPS +Y)",
  sagittal: "+ = patient left (LPS +X)",
};

export function isIdentity(direction: Mat3 | undefined, tolerance = 1e-4): boolean {
  if (!direction) return false;
  return direction.every((row, i) => row.every((v, j) => Math.abs(v - (i === j ? 1 : 0)) <= tolerance));
}

/** Continuous voxel coordinates (X, Y, Z) of an LPS point: inverse(direction) · (p − origin) ÷ spacing. */
export function lpsToVoxelXyz(point: Vec3, grid: Grid): Vec3 {
  const d = [0, 1, 2].map((i) => point[i] - grid.originXyz[i]);
  const inverse = invert3(grid.direction);
  return [0, 1, 2].map((i) =>
    (inverse[i][0] * d[0] + inverse[i][1] * d[1] + inverse[i][2] * d[2]) / grid.spacingXyz[i]) as Vec3;
}

/** LPS position of a voxel index (X, Y, Z). */
export function voxelXyzToLps(index: Vec3, grid: Grid): Vec3 {
  const scaled = [0, 1, 2].map((i) => index[i] * grid.spacingXyz[i]);
  return [0, 1, 2].map((r) => grid.originXyz[r]
    + grid.direction[r][0] * scaled[0] + grid.direction[r][1] * scaled[1] + grid.direction[r][2] * scaled[2]) as Vec3;
}

export type Jump =
  | { ok: true; cursorZyx: Vec3; voxelXyz: Vec3 }
  | { ok: false; reason: string };

/**
 * Cursor for jumping to a marker. XYZ is rounded once, then reordered to the viewer's Z/Y/X.
 * `covered(z, y, x)` is the role's valid-data test; it returns null while coverage is unknown.
 * Never snaps an out-of-range point to the nearest voxel.
 */
export function jumpTo(marker: Marker | undefined, grid: Grid,
  covered?: (z: number, y: number, x: number) => boolean | null): Jump {
  if (!marker) return { ok: false, reason: "no marker for this scan" };
  if (!isIdentity(grid.direction)) {
    return { ok: false, reason: "this release supports jumps only for scans with identity direction" };
  }
  const voxelXyz = lpsToVoxelXyz(marker.xyzMm, grid).map((v) => Math.round(v)) as Vec3;
  const [x, y, z] = voxelXyz;
  const [Z, Y, X] = grid.shapeZyx;
  if (x < 0 || y < 0 || z < 0 || x >= X || y >= Y || z >= Z) {
    return { ok: false, reason: "marker is outside the scan grid" };
  }
  if (covered) {
    const inside = covered(z, y, x);
    if (inside === null) return { ok: false, reason: "coverage still loading" };
    if (!inside) return { ok: false, reason: "marker is outside this scan's valid coverage" };
  }
  return { ok: true, cursorZyx: [z, y, x], voxelXyz };
}

/**
 * Signed distance (mm) from the plane's current slice to the point, along the plane's physical
 * normal (the direction column of its voxel axis). Positive in the +axis direction; see
 * NORMAL_CONVENTION for identity direction.
 */
export function offPlaneMm(point: Vec3, plane: Plane, cursorZyx: Vec3, grid: Grid): number {
  const axis = PLANE_AXIS_XYZ[plane];
  const normal = [0, 1, 2].map((r) => grid.direction[r][axis]);
  const slicePoint = voxelXyzToLps([cursorZyx[2], cursorZyx[1], cursorZyx[0]], grid);
  return [0, 1, 2].reduce((sum, i) => sum + (point[i] - slicePoint[i]) * normal[i], 0);
}

/** A marker is drawn as on-slice when it lies within half a voxel of the slice. */
export function isOnSlice(distanceMm: number, plane: Plane, grid: Grid): boolean {
  return Math.abs(distanceMm) <= grid.spacingXyz[PLANE_AXIS_XYZ[plane]] / 2 + 1e-6;
}

export const formatMm = (mm: number) => `${mm >= 0 ? "+" : "−"}${Math.abs(mm).toFixed(1)} mm`;

/**
 * Groups baseline and follow-up markers into findings. Markers sharing a finding_id are linked;
 * markers without one become single-scan findings and are never paired by position.
 */
export function buildFindings(
  baseline: { xyz_mm: Vec3; label: string; finding_id?: string }[],
  actual: { xyz_mm: Vec3; label: string; finding_id?: string }[],
): Finding[] {
  const byId = new Map<string, Finding>();
  const add = (role: Role, points: typeof baseline) => points.forEach((p, i) => {
    const id = p.finding_id ?? `${role === "baseline" ? "baseline" : "follow-up"} marker ${i + 1}`;
    const finding = byId.get(id) ?? { id, linked: false };
    finding[role] = { xyzMm: p.xyz_mm, label: p.label };
    finding.linked = !!p.finding_id && !!finding.baseline && !!finding.actual;
    byId.set(id, finding);
  });
  add("baseline", baseline);
  add("actual", actual);
  return [...byId.values()];
}

function invert3(m: Mat3): Mat3 {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) throw new Error("direction matrix is singular");
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
}
