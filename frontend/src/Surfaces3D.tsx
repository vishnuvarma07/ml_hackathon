// Linked 3D anatomy panels (three.js). All panels share ONE camera, so rotate, pan and zoom
// stay identical. A cut plane at the CT cursor clips every mesh at the same physical position
// (LPS mm) as the linked CT slice shown under it.
//
// Coordinates: Kai's PLY vertices and marker points are LPS millimetres (x → patient left,
// y → posterior, z → superior), the CT reference frame. Nothing is centred or normalised per mesh.

import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";

export type Bounds = { min: THREE.Vector3; max: THREE.Vector3 };
export type CutAxis = 0 | 1 | 2; // physical x, y, z
export type MarkerPoint = { xyz_mm: [number, number, number]; label: string };

/** One drawable layer in one panel. Exactly one of geometry / points is set. */
export type RenderLayer = {
  id: string;
  color: number;
  opacity: number;
  geometry?: THREE.BufferGeometry;
  points?: MarkerPoint[];
};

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

let webglChecked: boolean | null = null;
export function webglAvailable(): boolean {
  if (webglChecked == null) {
    try {
      const canvas = document.createElement("canvas");
      webglChecked = !!(canvas.getContext("webgl2") ?? canvas.getContext("webgl"));
    } catch {
      webglChecked = false;
    }
  }
  return webglChecked;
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
const MARKER_RADIUS_MM = 3;

type Props = {
  link: SurfaceLink;
  layers: RenderLayer[];
  bounds: Bounds;
  axis: CutAxis;
  cutMm: number;
  clip: boolean;
  label: string; // accessible name of the 3D panel
  onNodulePick: (point: MarkerPoint["xyz_mm"]) => void;
  onCutStep: (steps: number) => void; // Alt + drag / Alt + wheel moves the cut plane
  onError: (message: string) => void; // WebGL could not start
};

type Scene = {
  scene: THREE.Scene;
  group: THREE.Group;
  plane: THREE.Plane;
  quad: THREE.Group;
  render: () => void;
};

export function SurfaceView({ link, layers, bounds, axis, cutMm, clip, label, onNodulePick, onCutStep, onError }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const labels = useRef<(HTMLSpanElement | null)[]>([]);
  const parts = useRef<Scene | null>(null);
  const stepRef = useRef(onCutStep);
  stepRef.current = onCutStep;
  const pickRef = useRef(onNodulePick);
  pickRef.current = onNodulePick;
  const errorRef = useRef(onError);
  errorRef.current = onError;

  // Renderer, scene, controls and cut-plane outline: once per panel and case geometry.
  useEffect(() => {
    const element = container.current;
    if (!element) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch (error) {
      errorRef.current(`3D view unavailable: WebGL could not start (${error instanceof Error ? error.message : error}).`);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.localClippingEnabled = true;
    renderer.setClearColor(0x141a1c);
    renderer.domElement.setAttribute("aria-label", label);
    renderer.domElement.setAttribute("role", "img");
    element.prepend(renderer.domElement);

    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x223344, 0.9));
    const light = new THREE.DirectionalLight(0xffffff, 1.6);
    scene.add(light);
    const group = new THREE.Group();
    scene.add(group);

    const plane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
    const quad = new THREE.Group();
    const quadGeometry = new THREE.PlaneGeometry(1, 1);
    const quadMaterials = [
      new THREE.MeshBasicMaterial({ color: 0xe6b56d, transparent: true, opacity: 0.14, side: THREE.DoubleSide,
        depthWrite: false }),
      new THREE.LineBasicMaterial({ color: 0xe6b56d }),
    ];
    const edges = new THREE.EdgesGeometry(quadGeometry);
    quad.add(new THREE.Mesh(quadGeometry, quadMaterials[0]));
    quad.add(new THREE.LineSegments(edges, quadMaterials[1]));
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
    parts.current = { scene, group, plane, quad, render };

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
    let clickStart: { id: number; x: number; y: number } | null = null;
    const ray = new THREE.Raycaster();
    const canvas = renderer.domElement;
    const onDown = (event: PointerEvent) => {
      clickStart = event.target === canvas && event.isPrimary && event.button === 0 && !event.altKey
        ? { id: event.pointerId, x: event.clientX, y: event.clientY } : null;
      if (!event.altKey) return;
      event.stopPropagation(); event.preventDefault();
      dragY = event.clientY;
      element.setPointerCapture(event.pointerId);
    };
    const onMove = (event: PointerEvent) => {
      if (clickStart && Math.hypot(event.clientX - clickStart.x, event.clientY - clickStart.y) > 5) {
        clickStart = null;
      }
      if (dragY == null) return;
      const steps = Math.trunc((dragY - event.clientY) / 4);
      if (steps) { dragY -= steps * 4; stepRef.current(steps); }
    };
    const cancelPick = () => { dragY = null; clickStart = null; };
    const onUp = (event: PointerEvent) => {
      const start = clickStart;
      cancelPick();
      if (!start || start.id !== event.pointerId || event.altKey ||
        Math.hypot(event.clientX - start.x, event.clientY - start.y) > 5) return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      link.camera.aspect = rect.width / rect.height;
      link.camera.updateProjectionMatrix();
      ray.setFromCamera(new THREE.Vector2(
        2 * (event.clientX - rect.left) / rect.width - 1,
        1 - 2 * (event.clientY - rect.top) / rect.height,
      ), link.camera);
      const hit = ray.intersectObjects(group.children.filter((mesh) => mesh.userData.nodule), false)
        .find((item) => !item.object.userData.clipped || plane.distanceToPoint(item.point) >= 0);
      if (hit) pickRef.current(hit.object.userData.markerCenter ?? hit.point.toArray());
    };
    const onWheel = (event: WheelEvent) => {
      if (!event.altKey) return;
      event.stopPropagation(); event.preventDefault();
      stepRef.current(event.deltaY > 0 ? -1 : 1);
    };
    element.addEventListener("pointerdown", onDown, { capture: true });
    element.addEventListener("pointermove", onMove);
    element.addEventListener("pointerup", onUp);
    element.addEventListener("pointercancel", cancelPick);
    element.addEventListener("wheel", onWheel, { capture: true, passive: false });
    const observer = new ResizeObserver(render);
    observer.observe(element);

    return () => {
      observer.disconnect();
      element.removeEventListener("pointerdown", onDown, { capture: true });
      element.removeEventListener("pointermove", onMove);
      element.removeEventListener("pointerup", onUp);
      element.removeEventListener("pointercancel", cancelPick);
      element.removeEventListener("wheel", onWheel, { capture: true });
      controls.removeEventListener("change", onChange);
      controls.dispose();
      link.controls.delete(controls);
      link.renders.delete(render);
      clearGroup(group);
      quadMaterials.forEach((m) => m.dispose());
      quadGeometry.dispose();
      edges.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      parts.current = null;
    };
  }, [link, bounds, label]);

  // Layers: rebuild meshes when the selection, opacity or clipping changes. Geometries belong
  // to the parent's cache (disposed there); materials and marker spheres are owned here.
  useEffect(() => {
    const p = parts.current;
    if (!p) return;
    clearGroup(p.group);
    const planes = clip ? [p.plane] : [];
    for (const layer of layers) {
      const transparent = layer.opacity < 1;
      const material = new THREE.MeshStandardMaterial({
        color: layer.color, roughness: 0.55, metalness: 0, side: THREE.DoubleSide,
        clippingPlanes: planes, transparent, opacity: layer.opacity, depthWrite: !transparent,
      });
      if (layer.geometry) {
        const mesh = new THREE.Mesh(layer.geometry, material);
        mesh.renderOrder = transparent ? 2 : 1;
        mesh.userData.ownsGeometry = false;
        mesh.userData.nodule = layer.id === "nodule_surface";
        mesh.userData.clipped = clip;
        p.group.add(mesh);
      } else if (layer.points) {
        const sphere = new THREE.SphereGeometry(MARKER_RADIUS_MM, 16, 12);
        for (const point of layer.points) {
          const mesh = new THREE.Mesh(sphere, material);
          mesh.position.set(...point.xyz_mm);
          mesh.userData.ownsGeometry = true;
          mesh.userData.nodule = layer.id === "nodule_markers" || layer.id === "nodule_candidates";
          mesh.userData.markerCenter = point.xyz_mm;
          mesh.userData.clipped = clip;
          p.group.add(mesh);
        }
      } else {
        material.dispose();
      }
    }
    p.render();
  }, [layers, clip, bounds, link, label]);

  // Move the cut plane and its outline; clipping keeps the part on one side of it.
  useEffect(() => {
    const p = parts.current;
    if (!p) return;
    const { min, max } = bounds;
    const center = min.clone().add(max).multiplyScalar(0.5);
    const extent = max.clone().sub(min).multiplyScalar(1.08);
    p.quad.rotation.set(0, 0, 0);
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
    p.render();
  }, [axis, cutMm, bounds, layers, clip]);

  return (
    <div ref={container} className="surface-view">
      {DIRECTIONS.map(([letter], i) => (
        <span key={letter} ref={(el) => { labels.current[i] = el; }} className="dir-label" aria-hidden="true">
          {letter}
        </span>
      ))}
    </div>
  );
}

function clearGroup(group: THREE.Group) {
  const sharedSpheres = new Set<THREE.BufferGeometry>();
  for (const child of [...group.children]) {
    group.remove(child);
    if (child instanceof THREE.Mesh) {
      (child.material as THREE.Material).dispose();
      if (child.userData.ownsGeometry) sharedSpheres.add(child.geometry);
    }
  }
  sharedSpheres.forEach((g) => g.dispose());
}
