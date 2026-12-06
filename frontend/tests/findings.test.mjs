// Synthetic acceptance case from docs/NODULE-VIEWER-HANDOFF.md. Run: npm test
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildFindings, isOnSlice, jumpTo, lpsToVoxelXyz, offPlaneMm, voxelXyzToLps,
} from "../src/findings.ts";

const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const grid = { shapeZyx: [32, 32, 32], spacingXyz: [2, 2, 2], originXyz: [0, 0, 0], direction: I };
const baseline = { xyzMm: [20.0, 20.0, 20.0], label: "baseline" };
const actual = { xyzMm: [24.4, 29.1, 24.8], label: "actual" };
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);

test("baseline jump selects XYZ [10, 10, 10]", () => {
  const jump = jumpTo(baseline, grid);
  assert.equal(jump.ok, true);
  assert.deepEqual(jump.voxelXyz, [10, 10, 10]);
  assert.deepEqual(jump.cursorZyx, [10, 10, 10]);
});

test("actual jump selects XYZ [12, 15, 12], reordered to Z/Y/X", () => {
  const jump = jumpTo(actual, grid);
  assert.deepEqual(jump.voxelXyz, [12, 15, 12]);
  assert.deepEqual(jump.cursorZyx, [12, 15, 12]);
});

test("coronal distance: +9.1 mm from the baseline slice, -0.9 mm after its own jump", () => {
  const atBaseline = jumpTo(baseline, grid).cursorZyx;
  close(offPlaneMm(actual.xyzMm, "coronal", atBaseline, grid), 9.1);
  assert.equal(isOnSlice(9.1, "coronal", grid), false);
  const atActual = jumpTo(actual, grid).cursorZyx;
  close(offPlaneMm(actual.xyzMm, "coronal", atActual, grid), -0.9);
  assert.equal(isOnSlice(-0.9, "coronal", grid), true);
});

test("switching plane keeps the 3D cursor and recomputes the distance", () => {
  const cursor = jumpTo(baseline, grid).cursorZyx;
  close(offPlaneMm(actual.xyzMm, "axial", cursor, grid), 4.8);     // Z: 24.8 - 20
  close(offPlaneMm(actual.xyzMm, "sagittal", cursor, grid), 4.4);  // X: 24.4 - 20
  assert.deepEqual(cursor, [10, 10, 10]);
});

test("missing marker, outside the grid and outside coverage are unavailable, never snapped", () => {
  assert.equal(jumpTo(undefined, grid).ok, false);
  const outside = jumpTo({ xyzMm: [70, 20, 20], label: "" }, grid);   // x = 35 >= 32
  assert.deepEqual(outside, { ok: false, reason: "marker is outside the scan grid" });
  assert.equal(jumpTo({ xyzMm: [-1.2, 20, 20], label: "" }, grid).ok, false);  // rounds to x = -1
  const uncovered = jumpTo(actual, grid, (z) => z < 12);
  assert.deepEqual(uncovered, { ok: false, reason: "marker is outside this scan's valid coverage" });
  assert.equal(jumpTo(actual, grid, () => null).reason, "coverage still loading");
  assert.equal(jumpTo(actual, grid, () => true).ok, true);
});

test("non-identity direction disables jumps in this release", () => {
  const flipped = { ...grid, direction: [[-1, 0, 0], [0, 1, 0], [0, 0, 1]] };
  assert.equal(jumpTo(baseline, flipped).ok, false);
});

test("flipped fixture: inverse affine and signed distance follow the direction", () => {
  const flipped = { ...grid, originXyz: [62, 0, 0], direction: [[-1, 0, 0], [0, 1, 0], [0, 0, 1]] };
  const v = lpsToVoxelXyz([20, 20, 20], flipped);                    // x index = (62 - 20) / 2
  [21, 10, 10].forEach((e, i) => close(v[i], e));
  voxelXyzToLps(v, flipped).forEach((e, i) => close(e, [20, 20, 20][i]));
  // Sagittal normal is the voxel X axis = LPS -X, so a point further patient-left is negative.
  close(offPlaneMm([18, 20, 20], "sagittal", [10, 10, 21], flipped), 2);
});

test("oblique fixture: 30 degree rotation about Z round-trips and measures along the rotated normal", () => {
  const c = Math.cos(Math.PI / 6), s = Math.sin(Math.PI / 6);
  const oblique = { ...grid, originXyz: [5, -3, 7], direction: [[c, -s, 0], [s, c, 0], [0, 0, 1]] };
  const point = voxelXyzToLps([7, 9, 4], oblique);
  lpsToVoxelXyz(point, oblique).forEach((e, i) => close(e, [7, 9, 4][i]));
  // Coronal normal = rotated Y axis; one voxel along it is 2 mm.
  close(offPlaneMm(point, "coronal", [4, 8, 7], oblique), 2);
  close(offPlaneMm(point, "axial", [4, 8, 7], oblique), 0);
});

test("findings link only by finding_id, never by position", () => {
  const findings = buildFindings(
    [{ xyz_mm: [1, 2, 3], label: "a", finding_id: "F1" }, { xyz_mm: [9, 9, 9], label: "b" }],
    [{ xyz_mm: [1, 2, 4], label: "a", finding_id: "F1" }, { xyz_mm: [9, 9, 9], label: "c" }],
  );
  assert.equal(findings.length, 3);
  const f1 = findings.find((f) => f.id === "F1");
  assert.equal(f1.linked, true);
  assert.ok(f1.baseline && f1.actual);
  assert.ok(findings.filter((f) => f.id !== "F1").every((f) => !f.linked && !(f.baseline && f.actual)));
});
