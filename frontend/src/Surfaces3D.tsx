// Linked 3D lung-surface panels (three.js). All panels share ONE camera, so rotate, pan and
// zoom stay identical. A cut plane at the CT cursor clips every surface at the same physical
// position (LPS mm) as the linked CT slice shown under it.
//
// Coordinates: Kai's PLY vertices are LPS millimetres (x → patient left, y → posterior,
// z → superior), the same frame as the CT reference grid (identity direction).

import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";

export type Bounds = { min: THREE.Vector3; max: THREE.Vector3 };
export type CutAxis = 0 | 1 | 2; // physical x, y, z

export type SurfaceLink = {
  camera: THREE.PerspectiveCamera;
  target: THREE.Vector3;
  controls: Set<OrbitControls>;
  renders: Set<() => void>;
  syncing: boolean;
};

export function parsePly(buffer: ArrayBuffer): THREE.BufferGeometry {
  const geometry = new PLYLoader().parse(buffer);
  geometry.computeVertexNormals();
  return geometry;
}

export function useSurfaceLink(): SurfaceLink {
  const link = useRef<SurfaceLink>();
  if (!link.current) {
    link.current = {
      camera: new THREE.PerspectiveCamera(30, 1, 1, 10000),
      target: new THREE.Vector3(),
      controls: new Set(),
      renders: new Set(),
      syncing: false,
    };
  }
  return link.current;
}

export const renderAll = (link: SurfaceLink) => link.renders.forEach((render) => render());

/** Anterior view, superior up, patient left on screen right (radiological convention). */
export function resetView(link: SurfaceLink, bounds: Bounds) {
  const center = bounds.min.clone().add(bounds.max).multiplyScalar(0.5);
  const size = bounds.max.clone().sub(bounds.min).length();
  link.camera.up.set(0, 0, 1);
  link.camera.position.copy(center).add(new THREE.Vector3(0, -size * 1.25, 0));
  link.target.copy(center);
  link.syncing = true;
  link.controls.forEach((c) => { c.target.copy(center); c.update(); });
  link.syncing = false;
  link.camera.lookAt(center);
  renderAll(link);
}

const DIRECTIONS: [string, THREE.Vector3][] = [
  ["R", new THREE.Vector3(-1, 0, 0)], ["L", new THREE.Vector3(1, 0, 0)],
  ["A", new THREE.Vector3(0, -1, 0)], ["P", new THREE.Vector3(0, 1, 0)],
  ["I", new THREE.Vector3(0, 0, -1)], ["S", new THREE.Vector3(0, 0, 1)],
];

type Props = {
  link: SurfaceLink;
  geometry: THREE.BufferGeometry;
  color: number;
  bounds: Bounds;
  axis: CutAxis;
  cutMm: number;
  clip: boolean;
  onCutStep: (steps: number) => void; // Alt + drag / Alt + wheel moves the cut plane
};

export function SurfaceView({ link, geometry, color, bounds, axis, cutMm, clip, onCutStep }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const labels = useRef<(HTMLSpanElement | null)[]>([]);
  const parts = useRef<{ material: THREE.MeshStandardMaterial; plane: THREE.Plane; quad: THREE.Group;
    render: () => void } | null>(null);
  const stepRef = useRef(onCutStep);
  stepRef.current = onCutStep;

  // Build renderer, scene and controls once per geometry.
  useEffect(() => {
    const element = container.current;
    if (!element) return;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.localClippingEnabled = true;
    renderer.setClearColor(0x05070a);
    element.prepend(renderer.domElement);

    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x223344, 0.9));
    const light = new THREE.DirectionalLight(0xffffff, 1.6);
    scene.add(light);

    const plane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
    const material = new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.0,
      side: THREE.DoubleSide, clippingPlanes: [plane] });
    scene.add(new THREE.Mesh(geometry, material));

    const quad = new THREE.Group();
    const quadGeometry = new THREE.PlaneGeometry(1, 1);
    quad.add(new THREE.Mesh(quadGeometry, new THREE.MeshBasicMaterial({ color: 0xffc800, transparent: true,
      opacity: 0.16, side: THREE.DoubleSide, depthWrite: false })));
    quad.add(new THREE.LineSegments(new THREE.EdgesGeometry(quadGeometry),
      new THREE.LineBasicMaterial({ color: 0xffc800 })));
    scene.add(quad);

    const controls = new OrbitControls(link.camera, renderer.domElement);
    controls.target.copy(link.target);
    controls.update();
    link.controls.add(controls);

    const render = () => {
      const w = element.clientWidth, h = element.clientHeight;
      if (!w || !h) return;
      const size = renderer.getSize(new THREE.Vector2());
      if (size.x !== w || size.y !== h) renderer.setSize(w, h, false);
      link.camera.aspect = w / h;
      link.camera.updateProjectionMatrix();
      light.position.copy(link.camera.position);
      renderer.render(scene, link.camera);
      const center = bounds.min.clone().add(bounds.max).multiplyScalar(0.5);
      const half = bounds.max.clone().sub(bounds.min).multiplyScalar(0.62);
      const view = link.target.clone().sub(link.camera.position).normalize();
      DIRECTIONS.forEach(([, dir], i) => {
        const span = labels.current[i];
        if (!span) return;
        const p = center.clone().add(dir.clone().multiply(half)).project(link.camera);
        // Hide labels pointing (almost) along the line of sight; they would sit on top of each other.
        const visible = p.z < 1 && Math.abs(p.x) < 0.95 && Math.abs(p.y) < 0.95 && Math.abs(dir.dot(view)) < 0.85;
        span.style.display = visible ? "block" : "none";
        span.style.left = `${((p.x + 1) / 2) * w}px`;
        span.style.top = `${((1 - p.y) / 2) * h}px`;
      });
    };
    link.renders.add(render);
    parts.current = { material, plane, quad, render };

    const onChange = () => {
      if (link.syncing) return;
      link.syncing = true;
      link.target.copy(controls.target);
      link.controls.forEach((c) => { if (c !== controls) { c.target.copy(controls.target); c.update(); } });
      link.syncing = false;
      renderAll(link);
    };
    controls.addEventListener("change", onChange);

    // Alt + drag or Alt + wheel moves the cut plane instead of the camera.
    let dragY: number | null = null;
    const onDown = (event: PointerEvent) => {
      if (!event.altKey) return;
      event.stopPropagation(); event.preventDefault();
      dragY = event.clientY;
      element.setPointerCapture(event.pointerId);
    };
    const onMove = (event: PointerEvent) => {
      if (dragY == null) return;
      const steps = Math.trunc((dragY - event.clientY) / 4);
      if (steps) { dragY -= steps * 4; stepRef.current(steps); }
    };
    const onUp = () => { dragY = null; };
    const onWheel = (event: WheelEvent) => {
      if (!event.altKey) return;
      event.stopPropagation(); event.preventDefault();
      stepRef.current(event.deltaY > 0 ? -1 : 1);
    };
    element.addEventListener("pointerdown", onDown, { capture: true });
    element.addEventListener("pointermove", onMove);
    element.addEventListener("pointerup", onUp);
    element.addEventListener("wheel", onWheel, { capture: true, passive: false });
    const observer = new ResizeObserver(render);
    observer.observe(element);
    render();

    return () => {
      observer.disconnect();
      element.removeEventListener("pointerdown", onDown, { capture: true });
      element.removeEventListener("pointermove", onMove);
      element.removeEventListener("pointerup", onUp);
      element.removeEventListener("wheel", onWheel, { capture: true });
      controls.removeEventListener("change", onChange);
      controls.dispose();
      link.controls.delete(controls);
      link.renders.delete(render);
      material.dispose();
      quadGeometry.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      parts.current = null;
    };
  }, [geometry, color, link, bounds]);

  // Move the cut plane and its outline; clip keeps the part on one side of it.
  useEffect(() => {
    const p = parts.current;
    if (!p) return;
    const { min, max } = bounds;
    const center = min.clone().add(max).multiplyScalar(0.5);
    const extent = max.clone().sub(min).multiplyScalar(1.08);
    p.quad.rotation.set(0, 0, 0);
    p.quad.scale.set(1, 1, 1);
    if (axis === 2) {          // axial: keep everything inferior to the cut
      p.plane.set(new THREE.Vector3(0, 0, -1), cutMm);
      p.quad.position.set(center.x, center.y, cutMm);
      p.quad.scale.set(extent.x, extent.y, 1);
    } else if (axis === 1) {   // coronal: keep everything posterior to the cut
      p.plane.set(new THREE.Vector3(0, 1, 0), -cutMm);
      p.quad.rotation.x = Math.PI / 2;
      p.quad.position.set(center.x, cutMm, center.z);
      p.quad.scale.set(extent.x, extent.z, 1);
    } else {                   // sagittal: keep everything to the patient's left of the cut
      p.plane.set(new THREE.Vector3(1, 0, 0), -cutMm);
      p.quad.rotation.y = Math.PI / 2;
      p.quad.position.set(cutMm, center.y, center.z);
      p.quad.scale.set(extent.z, extent.y, 1);
    }
    p.material.clippingPlanes = clip ? [p.plane] : [];
    p.material.needsUpdate = true;
    p.render();
  }, [axis, cutMm, clip, bounds, geometry]);

  return (
    <div ref={container} className="surface-view">
      {DIRECTIONS.map(([letter], i) => (
        <span key={letter} ref={(el) => { labels.current[i] = el; }} className="dir-label">{letter}</span>
      ))}
    </div>
  );
}
