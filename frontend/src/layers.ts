// Anatomy layer catalogue, selection state and an on-demand asset cache.
import { useEffect, useRef, useState } from "react";
import type * as THREE from "three";
import { api, type ForecastScope, type LayerId, type MeshKind } from "./api";
import { type MarkerPoint, parsePly } from "./Surfaces3D";

/** Same colour for a layer in every panel; scan provenance is given in text, not colour. */
export const LAYER_INFO: Record<LayerId, { label: string; short: string; color: number }> = {
  lung_surface: { label: "Lung surface", short: "Lung surface", color: 0xa7b3b2 },
  airways: { label: "Airways", short: "Airways", color: 0x9ed4be },
  pulmonary_vessels: { label: "Pulmonary vessels", short: "Vessels", color: 0xdd807b },
  nodule_surface: { label: "Nodule surface", short: "Nodule surface", color: 0xe6b56d },
  nodule_candidates: { label: "AI nodule candidates", short: "AI candidates", color: 0xdd807b },
  nodule_markers: { label: "Verified nodule markers", short: "Nodule markers", color: 0xffd23f },
  ribs_spine: { label: "Ribs and spine", short: "Ribs/spine", color: 0xe8e2d0 },
};
export const LAYER_ORDER = Object.keys(LAYER_INFO) as LayerId[];
export const hex = (color: number) => `#${color.toString(16).padStart(6, "0")}`;

export type LayerSelection = { visible: Record<LayerId, boolean>; lungOpacity: number };
export const DEFAULT_SELECTION: LayerSelection = {
  visible: { lung_surface: true, airways: true, pulmonary_vessels: true, nodule_surface: true, nodule_markers: false, nodule_candidates: true, ribs_spine: false },
  lungOpacity: 0.25,
};

export type Asset =
  | { status: "loading" }
  | { status: "error"; error: string }
  | { status: "ready"; geometry?: THREE.BufferGeometry; points?: MarkerPoint[] };

export const assetKey = (role: MeshKind, layer: LayerId) => `${role}/${layer}`;

/**
 * Fetches the wanted (role, layer) assets for one case revision. Changing the case or revision
 * aborts in-flight requests, drops their results and disposes cached geometries, so layers from a
 * previous case or forecast run can never appear. Hidden layers are not fetched until wanted.
 */
export function useLayerAssets(caseId: string | null, forecast: ForecastScope, wanted: [MeshKind, LayerId][], refresh: string | number = 0) {
  const scopeId = `${caseId}|${forecast.forecast}|${forecast.revision}|${refresh}`;
  const [state, setState] = useState<{ scope: string; map: Record<string, Asset> }>({ scope: "", map: {} });
  const scope = useRef<{ id: string; controller: AbortController; cache: Record<string, Asset> } | null>(null);

  useEffect(() => {
    const current = { id: scopeId, controller: new AbortController(), cache: {} as Record<string, Asset> };
    scope.current = current;
    setState({ scope: scopeId, map: {} });
    return () => {
      current.controller.abort();
      disposeAll(current.cache);
      if (scope.current === current) scope.current = null;
    };
  }, [scopeId]);

  const wantedKey = wanted.map(([r, l]) => assetKey(r, l)).sort().join(",");
  useEffect(() => {
    const current = scope.current;
    if (!caseId || !current || current.id !== scopeId) return;
    for (const [role, layer] of wanted) {
      const key = assetKey(role, layer);
      if (current.cache[key]) continue;
      current.cache[key] = { status: "loading" };
      setState({ scope: current.id, map: { ...current.cache } });
      api.layer(caseId, role, layer, current.controller.signal, forecast)
        .then((asset): Asset => (asset.geometry === "mesh"
          ? { status: "ready", geometry: parsePly(asset.buffer) }
          : { status: "ready", points: asset.points }))
        .catch((error): Asset => ({ status: "error", error: error instanceof Error ? error.message : String(error) }))
        .then((asset) => {
          if (scope.current !== current) {   // stale: case or forecast changed meanwhile
            if (asset.status === "ready") asset.geometry?.dispose();
            return;
          }
          current.cache[key] = asset;
          setState({ scope: current.id, map: { ...current.cache } });
        });
    }
  }, [caseId, scopeId, wantedKey]); // eslint-disable-line react-hooks/exhaustive-deps

  return state.scope === scopeId ? state.map : {};
}

function disposeAll(cache: Record<string, Asset>) {
  for (const asset of Object.values(cache)) {
    if (asset.status === "ready") asset.geometry?.dispose();
  }
}
