// Typed client for the LungTwin backend (see docs/integration-contract.md).

export type Provenance = {
  source?: "live_model" | "precomputed" | "synthetic_fixture" | "copy_baseline" | string;
  checkpoint?: string | null;
  checkpoint_sha256?: string | null;
  device?: string;
  seconds?: number;
  input_synthetic?: boolean;
  note?: string;
};

export type VolumeMeta = {
  shape_zyx: [number, number, number];
  spacing_xyz_mm: [number, number, number];
  origin_xyz_mm: [number, number, number];
  offset_zyx: [number, number, number];
  dtype: "int16" | "uint8";
  unit: "HU" | "mask";
  provenance: Provenance;
};

export type MetricBlock = {
  baseline_lung_mae_hu?: number;
  model_lung_mae_hu?: number;
  baseline_overlap_mae_hu?: number;
  model_overlap_mae_hu?: number;
  patients?: number;
};

export type MeasuredMetrics = {
  source: string;
  checkpoint: string | null;
  case: MetricBlock;
  cohort: MetricBlock;
} | null;

export type CaseSummary = { case_id: string; label: string; synthetic: boolean; error?: string };

export type CaseDetail = CaseSummary & {
  description: string;
  reference: VolumeMeta | undefined;
  volumes: Partial<Record<VolumeKind, VolumeMeta>>;
  volume_errors: Partial<Record<VolumeKind, string>>;
  measured_metrics: MeasuredMetrics;
  meshes: Partial<Record<MeshKind, MeshMeta>>;
  mesh_errors: Partial<Record<MeshKind, string>>;
  layers: Partial<Record<MeshKind, Partial<Record<LayerId, MeshMeta>>>>;
  layer_errors: Partial<Record<MeshKind, Partial<Record<LayerId, string>>>>;
};

export type MeshKind = "earlier" | "predicted" | "actual";
export type LayerId = "lung_surface" | "airways" | "pulmonary_vessels" | "nodule_markers" | "ribs_spine";
export type MeshMeta = {
  kind: MeshKind;
  layer: LayerId;
  label: string;
  geometry: "mesh" | "points";
  units: string;
  vertices?: number;
  faces?: number;
  points?: number;
  baseline_reference: boolean;
  provenance: { segmentation?: string; forecast_revision?: string; derived_from?: string; checkpoint_sha256?: string;
    note?: string };
};
export type LayerAsset =
  | { geometry: "mesh"; buffer: ArrayBuffer }
  | { geometry: "points"; points: { xyz_mm: [number, number, number]; label: string }[] };

export type VolumeKind = "earlier" | "predicted" | "actual" | "baseline" | "lung" | "covered";

export type ModelStatus = {
  available: boolean;
  reason?: string;
  checkpoint?: string;
  device?: string;
  busy?: boolean;
};

export type Health = { status: string; disclaimer: string; cases: number; model: ModelStatus };

export type ReportedRow = {
  endpoint: string;
  metric: string;
  count: string;
  copy: string;
  copy_label?: string;
  model: string;
  other: string;
  other_label?: string;
  outcome: "better" | "not better" | "inconclusive" | "limitation" | string;
  detail: string;
};

export type ReportedResults = {
  source: string;
  measured_by: string;
  model: string;
  columns: { count: string; copy: string; model: string; other: string };
  rows: ReportedRow[];
  notes: string[];
  verified_against_report: boolean;
};

export type Results = {
  reported: ReportedResults;
  imported: ({ source: string; checkpoint: string | null } & MetricBlock) | null;
};

export type LoadedVolume = { meta: VolumeMeta; data: Int16Array | Uint8Array };

export class ApiError extends Error {
  constructor(public code: string, message: string, public status: number) {
    super(message);
  }
}

async function failure(response: Response): Promise<ApiError> {
  try {
    const body = await response.json();
    if (body?.error?.message) return new ApiError(body.error.code, body.error.message, response.status);
  } catch {
    /* not JSON */
  }
  if (response.status === 502 || response.status === 504 || response.status === 500) {
    return new ApiError("backend_unreachable",
      `Backend error or unreachable (HTTP ${response.status}). Is the API running on port 8000?`, response.status);
  }
  return new ApiError("http_error", `Request failed with HTTP ${response.status}`, response.status);
}

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError("network", "Cannot reach the backend. Start it with the command in docs/HANDOFF.md.", 0);
  }
  if (!response.ok) throw await failure(response);
  return response.json() as Promise<T>;
}

export const api = {
  health: () => getJson<Health>("/api/health"),
  results: () => getJson<Results>("/api/results"),
  cases: () => getJson<{ cases: CaseSummary[] }>("/api/cases"),
  detail: (id: string) => getJson<CaseDetail>(`/api/cases/${encodeURIComponent(id)}`),
  predict: (id: string) =>
    getJson<{ status: string; volume: VolumeMeta }>(`/api/cases/${encodeURIComponent(id)}/predict`, {
      method: "POST",
    }),
  async layer(id: string, kind: MeshKind, layer: LayerId, signal?: AbortSignal): Promise<LayerAsset> {
    let response: Response;
    try {
      response = await fetch(`/api/cases/${encodeURIComponent(id)}/meshes/${kind}/${layer}`, { signal });
    } catch (error) {
      if (signal?.aborted) throw error;
      throw new ApiError("network", "Cannot reach the backend.", 0);
    }
    if (!response.ok) throw await failure(response);
    if ((response.headers.get("content-type") ?? "").includes("application/json")) {
      const body = await response.json();
      return { geometry: "points", points: body.points };
    }
    return { geometry: "mesh", buffer: await response.arrayBuffer() };
  },
  async mesh(id: string, kind: MeshKind): Promise<ArrayBuffer> {
    let response: Response;
    try {
      response = await fetch(`/api/cases/${encodeURIComponent(id)}/meshes/${kind}`);
    } catch {
      throw new ApiError("network", "Cannot reach the backend.", 0);
    }
    if (!response.ok) throw await failure(response);
    return response.arrayBuffer();
  },
  async volume(id: string, kind: VolumeKind): Promise<LoadedVolume> {
    let response: Response;
    try {
      response = await fetch(`/api/cases/${encodeURIComponent(id)}/volumes/${kind}`);
    } catch {
      throw new ApiError("network", "Cannot reach the backend.", 0);
    }
    if (!response.ok) throw await failure(response);
    const header = response.headers.get("X-Volume-Meta");
    if (!header) throw new ApiError("bad_response", "Volume response is missing X-Volume-Meta", 0);
    const meta = JSON.parse(header) as VolumeMeta;
    const buffer = await response.arrayBuffer();
    const count = meta.shape_zyx[0] * meta.shape_zyx[1] * meta.shape_zyx[2];
    const data = meta.dtype === "uint8" ? new Uint8Array(buffer) : new Int16Array(buffer);
    if (data.length !== count) {
      throw new ApiError("bad_response", `Volume ${kind} has ${data.length} voxels, expected ${count}`, 0);
    }
    return { meta, data };
  },
};
