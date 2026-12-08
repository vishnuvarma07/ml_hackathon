import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError, api, type CaseDetail, type ForecastScope, type ForecastSource, type CaseSummary, type Health, type LayerId, type LoadedVolume,
  type MarkerJson, type MeasuredMetrics, type MeshKind, type Results, type VolumeKind,
} from "./api";
import { type Grid, type Vec3, buildFindings } from "./findings";
import type { Cursor, Shape } from "./geometry";
import {
  DEFAULT_SELECTION, LAYER_INFO, LAYER_ORDER, type LayerSelection, assetKey, hex, useLayerAssets,
} from "./layers";
import type { RenderLayer } from "./Surfaces3D";
import { Tip } from "./Tip";
import { type Column, Viewer, provenanceBadge } from "./Viewer";

type Loaded = Partial<Record<VolumeKind, LoadedVolume>>;
type Errors = Partial<Record<VolumeKind, string>>;
const PAIRINGS = [
  { id: "baseline-forecast", label: "Baseline vs. forecast", scans: ["earlier", "predicted"] },
  { id: "forecast-actual", label: "Forecast vs. actual", scans: ["predicted", "actual"] },
  { id: "baseline-actual", label: "Baseline vs. actual", scans: ["earlier", "actual"] },
  { id: "copy-forecast", label: "Copy-forward vs. forecast", scans: ["baseline", "predicted"] },
  { id: "baseline-copy", label: "Baseline vs. copy-forward", scans: ["earlier", "baseline"] },
] as const;
type Pairing = typeof PAIRINGS[number]["id"];

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
const ROLE_NAME: Record<MeshKind, string> = { earlier: "baseline", predicted: "forecast", actual: "follow-up" };

const DEMO_CASES = new Set(["verified-growth", "stable-control"]);
const isBranch = (id: LayerId) => id === "airways" || id === "pulmonary_vessels";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [caseId, setCaseId] = useState<string | null>(null);
  const [detail, setDetail] = useState<CaseDetail | null>(null);
  const [volumes, setVolumes] = useState<Loaded>({});
  const [errors, setErrors] = useState<Errors>({});
  const [importOpen, setImportOpen] = useState(false);
  const [importFile, setImportFile] = useState<File | null>(null);
  const [importLabel, setImportLabel] = useState("");
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [fatal, setFatal] = useState<string | null>(null);
  const [pairing, setPairing] = useState<Pairing>("baseline-forecast");
  const [isolation, setIsolation] = useState<LayerId | null>(null);
  const copyForward = pairing === "baseline-copy";
  const compareErrors = pairing === "copy-forecast";
  const needsCopy = copyForward || compareErrors;
  const [mode, setMode] = useState<"slices" | "3d">("3d");
  const [showReferenceCases, setShowReferenceCases] = useState(false);
  const [baselineBranches, setBaselineBranches] = useState(true);
  const [contourRefresh, setContourRefresh] = useState(0);
  const [contourJob, setContourJob] = useState(false);
  const [contourError, setContourError] = useState<string | null>(null);
  const [branchJob, setBranchJob] = useState(false);
  const [branchError, setBranchError] = useState<string | null>(null);
  const [detecting, setDetecting] = useState(false);
  const [detectorError, setDetectorError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);
  const [results, setResults] = useState<Results | null>(null);
  const [resultsError, setResultsError] = useState<string | null>(null);
  const [selection, setSelection] = useState<LayerSelection>(DEFAULT_SELECTION);
  const current = useRef<{ caseId: string | null; revision: string | null }>({ caseId: null, revision: null });

  const refreshHealth = useCallback(() => api.health().then(setHealth).catch((e) => setFatal(message(e))), []);

  useEffect(() => {
    refreshHealth();
    api.results().then(setResults).catch((e) => setResultsError(message(e)));
    api.cases()
      .then(({ cases }) => {
        setCases(cases);
        const firstReal = cases.find((c) => c.case_id === "verified-growth" && !c.error)
          ?? cases.find((c) => c.imported && !c.error)
          ?? cases.find((c) => !c.synthetic && !c.error) ?? cases[0];
        setCaseId(firstReal?.case_id ?? null);
      })
      .catch((e) => setFatal(message(e)));
  }, [refreshHealth]);

  const load = useCallback(async (id: string, kind: VolumeKind, scope?: ForecastScope) => {
    // Results that arrive after the case or the forecast run changed are dropped.
    const stillCurrent = () => current.current.caseId === id
      && (kind !== "predicted" || current.current.revision === (scope?.revision ?? null));
    try {
      const volume = await api.volume(id, kind, scope);
      if (!stillCurrent()) return;
      setVolumes((v) => ({ ...v, [kind]: volume }));
      setErrors((e) => ({ ...e, [kind]: undefined }));
    } catch (error) {
      if (stillCurrent()) setErrors((e) => ({ ...e, [kind]: message(error) }));
    }
  }, []);

  const scopeOf = (d: CaseDetail | null): ForecastScope =>
    ({ forecast: d?.forecast.source ?? undefined, revision: d?.forecast.revision ?? undefined });

  /** Applies new case details; reloads the forecast volume only if the shown run changed. */
  const applyDetail = useCallback((id: string, d: CaseDetail, reloadAll: boolean) => {
    const revisionChanged = current.current.revision !== d.forecast.revision;
    current.current = { caseId: id, revision: d.forecast.revision };
    setDetail(d);
    setErrors((e) => ({ ...(reloadAll ? {} : e), predicted: undefined, ...d.volume_errors }));
    if (revisionChanged || reloadAll) {
      setVolumes((v) => (reloadAll ? {} : { ...v, predicted: undefined }));
    }
    const kinds: VolumeKind[] = reloadAll ? ["earlier", "actual", "predicted", "lung", "covered"]
      : revisionChanged ? ["predicted"] : [];
    for (const kind of kinds) {
      if (d.volumes[kind]) load(id, kind, kind === "predicted" ? scopeOf(d) : undefined);
    }
  }, [load]);

  useEffect(() => {
    if (!caseId) return;
    let cancelled = false;
    current.current = { caseId, revision: null };
    setDetail(null); setVolumes({}); setErrors({}); setPredictError(null); setBaselineBranches(true);
    api.detail(caseId)
      .then((d) => { if (!cancelled) applyDetail(caseId, d, true); })
      .catch((e) => !cancelled && setFatal(message(e)));
    return () => { cancelled = true; };
  }, [caseId, applyDetail]);

  /** "latest" = newest live run if any, else the packaged forecast. Server state decides; no local copy. */
  const showForecast = async (choice: "latest" | ForecastSource) => {
    if (!caseId) return;
    try {
      const d = await api.detail(caseId, choice === "latest" ? undefined : choice);
      if (current.current.caseId === caseId) applyDetail(caseId, d, false);
    } catch (error) {
      setPredictError(`Could not switch forecast: ${message(error)}`);
    }
  };

  useEffect(() => {
    if (caseId && detail?.case_id === caseId && needsCopy && !volumes.baseline && !errors.baseline) load(caseId, "baseline");
  }, [caseId, detail?.case_id, needsCopy, volumes.baseline, errors.baseline, load]);

  const autoContour = async (point: MarkerJson["xyz_mm"]) => {
    if (!caseId || !detail || contourJob) return;
    const revision = detail.forecast.revision;
    setContourJob(true);
    setContourError(null);
    try {
      await api.autoContour(caseId, point);
      if (current.current.caseId !== caseId || current.current.revision !== revision) return;
      const updated = await api.detail(caseId, detail.forecast.source ?? undefined);
      if (current.current.caseId !== caseId || current.current.revision !== revision) return;
      applyDetail(caseId, updated, false);
      setContourRefresh((value) => value + 1);
      setSelection((previous) => ({ ...previous, visible: { ...previous.visible, nodule_surface: true } }));
      setIsolation(null);
      setPairing("baseline-forecast");
      setMode("3d");
    } catch (error) {
      if (current.current.caseId === caseId) setContourError(message(error));
    } finally {
      setContourJob(false);
    }
  };

  const attachContour = async (role: "earlier" | "predicted", file: File) => {
    if (!caseId || !detail || contourJob) return;
    const revision = detail.forecast.revision;
    setContourJob(true);
    setContourError(null);
    try {
      await api.attachContour(caseId, role, file, role === "predicted" ? revision ?? undefined : undefined);
      if (current.current.caseId !== caseId || current.current.revision !== revision) return;
      const updated = await api.detail(caseId, detail.forecast.source ?? undefined);
      if (current.current.caseId !== caseId || current.current.revision !== revision) return;
      applyDetail(caseId, updated, false);
      setIsolation(null);
      setContourRefresh((value) => value + 1);
      setSelection((previous) => ({ ...previous, visible: { ...previous.visible, nodule_surface: true } }));
    } catch (error) {
      if (current.current.caseId === caseId) setContourError(message(error));
    } finally {
      setContourJob(false);
    }
  };

  const baselinePending = detail?.baseline_branches === "queued" || detail?.baseline_branches === "running";
  useEffect(() => {
    if (!baselinePending || !caseId || detail?.case_id !== caseId) return;
    let cancelled = false;
    let timer: number;
    const check = async () => {
      const revision = current.current.revision;
      try {
        const updated = await api.detail(caseId, detail.forecast.source ?? undefined);
        if (!cancelled && current.current.caseId === caseId && current.current.revision === revision) {
          applyDetail(caseId, updated, false);
        }
      } catch {
        // The next poll can recover a transient local server interruption.
      }
      if (!cancelled) timer = window.setTimeout(check, 2500);
    };
    timer = window.setTimeout(check, 2500);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [baselinePending, caseId, detail?.case_id, detail?.forecast.source, applyDetail]);

  const buildBranches = async (role: "earlier" | "predicted") => {
    if (!caseId || !detail || branchJob || predicting) return;
    const revision = detail.forecast.revision;
    setBranchJob(true);
    setBranchError(null);
    try {
      await api.buildAnatomy(caseId, role, role === "predicted" ? revision ?? undefined : undefined);
      if (current.current.caseId !== caseId || current.current.revision !== revision) return;
      const updated = await api.detail(caseId, detail.forecast.source ?? undefined);
      if (current.current.caseId === caseId && current.current.revision === revision) {
        applyDetail(caseId, updated, false);
        setSelection((previous) => ({ ...previous, visible: {
          ...previous.visible, airways: true, pulmonary_vessels: true,
        } }));
      }
    } catch (error) {
      if (current.current.caseId === caseId) setBranchError(message(error));
    } finally {
      setBranchJob(false);
    }
  };

  const detectNodules = async () => {
    if (!caseId || detecting) return;
    const id = caseId;
    const revision = current.current.revision;
    setDetecting(true);
    setDetectorError(null);
    try {
      await api.detectNodules(id);
      const updated = await api.detail(id, detail?.forecast.source ?? undefined);
      if (current.current.caseId === id && current.current.revision === revision) applyDetail(id, updated, false);
    } catch (error) {
      if (current.current.caseId === id) setDetectorError(message(error));
    } finally {
      setDetecting(false);
    }
  };

  const runForecast = async () => {
    if (!caseId) return;
    setPredicting(true); setPredictError(null);
    try {
      const id = caseId;
      await api.predict(id);
      const d = await api.detail(id);       // latest = the run just published
      if (current.current.caseId === id) {
        applyDetail(id, d, false);           // new revision: forecast volume and anatomy refetch
      }

      setPairing((value) => value === "forecast-actual" ? value : "baseline-forecast");
    } catch (error) {
      setPredictError(error instanceof ApiError && error.code === "model_unavailable"
        ? error.message : `Forecast failed: ${message(error)}. The previous view is unchanged.`);
    } finally {
      setPredicting(false);
      refreshHealth();
    }
  };

  // ---- Columns and their anatomy roles ----
  const pair = PAIRINGS.find(({ id }) => id === pairing) ?? PAIRINGS[0];
  const scanKeys = pair.scans as readonly VolumeKind[];
  const roles: MeshKind[] = pair.scans.map((scan) => scan === "baseline" ? "earlier" : scan);
  const shown = (id: LayerId) => isolation ? id === isolation : selection.visible[id];

  const catalogLayers = useMemo(() => {
    const ids = new Set<LayerId>(["nodule_surface"]);
    for (const source of [detail?.layers, detail?.layer_errors]) {
      for (const byRole of Object.values(source ?? {})) Object.keys(byRole ?? {}).forEach((k) => ids.add(k as LayerId));
    }
    return LAYER_ORDER.filter((id) => ids.has(id));
  }, [detail]);

  const sourceRole = (role: MeshKind, id: LayerId): MeshKind =>
    role === "predicted" && baselineBranches && isBranch(id) ? "earlier" : role;
  const layerMeta = (role: MeshKind, id: LayerId) => {
    const meta = detail?.layers[sourceRole(role, id)]?.[id];
    return role === "predicted" && !baselineBranches && isBranch(id) && meta?.baseline_reference
      ? undefined : meta;
  };
  const wanted = new Map<string, [MeshKind, LayerId]>();
  // Plan fetches only when the details belong to the selected case: right after a case switch
  // one render still holds the previous case's catalogue.
  if (mode === "3d" && detail && detail.case_id === caseId) {
    for (const role of new Set(roles)) {
      for (const id of catalogLayers) {
        if (role === "predicted" && !detail.volumes.predicted) continue;   // no forecast, no forecast anatomy
        if (shown(id) && layerMeta(role, id)) {
          const source = sourceRole(role, id);
          wanted.set(assetKey(source, id), [source, id]);
        }
      }
    }
  }
  const assets = useLayerAssets(caseId, scopeOf(detail), [...wanted.values()], `${contourRefresh}|${detail?.candidate_search?.revision}`);

  // Nodule markers for finding navigation: baseline and observed follow-up only, fetched in both
  // view modes. Forecast markers are never used for navigation.
  const [markers, setMarkers] = useState<{ caseId: string; baseline: MarkerJson[]; actual: MarkerJson[] } | null>(null);
  const markerSources = detail && detail.case_id === caseId
    ? `${!!detail.layers.earlier?.nodule_markers}|${!!detail.layers.actual?.nodule_markers}|${detail.candidate_search?.revision}|${selection.visible.nodule_candidates}` : null;
  useEffect(() => {
    if (!caseId || !detail || detail.case_id !== caseId) return;
    const controller = new AbortController();
    const fetchRole = (role: "earlier" | "actual") => (detail.layers[role]?.nodule_markers
      ? api.layer(caseId, role, "nodule_markers", controller.signal)
        .then((asset) => (asset.geometry === "points" ? asset.points : []))
        .catch(() => [] as MarkerJson[])   // the panel notes already show why a marker layer failed
      : Promise.resolve([] as MarkerJson[]));
    const candidates = selection.visible.nodule_candidates && detail.layers.earlier?.nodule_candidates
      ? api.layer(caseId, "earlier", "nodule_candidates", controller.signal)
          .then((asset) => asset.geometry === "points" ? asset.points : []).catch(() => [] as MarkerJson[])
      : Promise.resolve([] as MarkerJson[]);
    Promise.all([fetchRole("earlier"), fetchRole("actual"), candidates]).then(([verified, actual, detected]) => {
      const baseline = [...verified, ...detected];
      if (!controller.signal.aborted) setMarkers({ caseId, baseline, actual });
    });
    return () => controller.abort();
  }, [caseId, markerSources]); // eslint-disable-line react-hooks/exhaustive-deps
  const findings = useMemo(() => (markers && markers.caseId === caseId
    ? buildFindings(markers.baseline, markers.actual) : []), [markers, caseId]);


  const anatomyFor = (role: MeshKind, copy = false): Column["anatomy"] => {
    if (role === "predicted" && !detail?.volumes.predicted) {
      return { layers: [], notes: [], tag: "", empty: "No forecast for this case yet, so no forecast anatomy" };
    }
    const layers: RenderLayer[] = [];
    let forecastDerived = 0;
    const notes: React.ReactNode[] = [];

    let loading = false;
    for (const id of catalogLayers) {
      if (!shown(id)) continue;
      const info = LAYER_INFO[id];
      const source = sourceRole(role, id);
      const meta = layerMeta(role, id);
      if (!meta) {
        const reason = detail?.layer_errors[source]?.[id];
        notes.push(<span className="note-missing">{reason ?? (id === "nodule_surface" ? (role === "predicted" ? "No usable forecast nodule contour" : "No verified nodule contour for this scan") : `${info.label} unavailable for ${source !== role ? "the baseline anatomy reference" : ROLE_NAME[role]}`)}</span>);
        continue;
      }
      const asset = assets[assetKey(source, id)];
      if (!asset || asset.status === "loading") {
        loading = true;
        notes.push(<><span className="spinner" />Loading {info.short.toLowerCase()}…</>);
        continue;
      }
      if (asset.status === "error") { notes.push(<span className="error">{info.label}: {asset.error}</span>); continue; }
      layers.push({ id, color: info.color, opacity: id === "lung_surface" ? selection.lungOpacity : 1,
        geometry: asset.geometry, points: asset.points });
      if (!meta.baseline_reference && source === role) forecastDerived += 1;
      if (meta.baseline_reference || source !== role) notes.push(`${info.label}: baseline reference, not forecast-derived`);
      if (id === "nodule_surface") notes.push(`${meta.label}: ${meta.provenance.segmentation ?? "Contour-derived"}`);
      if (id === "nodule_markers") notes.push(`${meta.label}: ${asset.points?.length ?? 0} marker(s), display only`);
    }
    const origin = copy ? "Baseline anatomy (copy-forward assumes no change)"
      : role === "earlier" ? "Baseline"
      : role === "predicted" ? (forecastDerived ? "Forecast-derived" : "Baseline reference only, no forecast-derived layer")
      : "Observed follow-up";
    return {
      layers,
      notes,
      tag: `Anatomy · ${origin}${role === "predicted" ? (baselineBranches ? " · Airways and vessels: Baseline anatomy reference" : " · Airways and vessels: Forecast-derived") : ""}${detail?.synthetic ? " · SYNTHETIC" : ""}`,
      empty: loading ? <><span className="spinner" />Loading anatomy…</>
        : catalogLayers.length === 0 ? "No anatomy assets for this case"
        : "No selected layer is available for this panel",
    };
  };

  const reference = detail?.reference;
  const grid: Grid | undefined = reference ? {
    shapeZyx: reference.shape_zyx, spacingXyz: reference.spacing_xyz_mm, originXyz: reference.origin_xyz_mm,
    direction: (reference.direction_xyz ?? [[NaN, 0, 0], [0, NaN, 0], [0, 0, NaN]]) as [Vec3, Vec3, Vec3],
  } : undefined;
  const shape = reference?.shape_zyx as Shape | undefined;
  const initialCursor = useMemo<Cursor>(
    () => (shape ? [Math.floor(shape[0] / 2), Math.floor(shape[1] / 2), Math.floor(shape[2] / 2)] : [0, 0, 0]),
    [shape?.[0], shape?.[1], shape?.[2]], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const statusFor = (kind: VolumeKind, fallback: string) =>
    errors[kind] ? <span className="error">{errors[kind]}</span>
      : detail?.volumes[kind] ? <><span className="spinner" />Loading…</> : fallback;

  const model = health?.model;
  const predictedMeta = detail?.volumes.predicted;
  const earlier = volumes.earlier ?? null;
  const actual = volumes.actual ?? null;
  const covered = volumes.covered ?? null;
  const errorOverlay = actual && (!detail?.volumes.covered || covered) ? { error: { kind: "error" as const, ref: actual, coverage: covered } } : {};

  const copyColumn: Column = {
      key: "baseline", title: "Copy-forward · Same baseline anatomy", volume: volumes.baseline ?? null,
      badge: provenanceBadge({ source: "copy_baseline" }), status: statusFor("baseline", "Loading…"),
      overlays: errorOverlay, anatomy: anatomyFor("earlier", true), markerRole: "reference",
    };
  const forecastColumn: Column = {
      key: "predicted", title: "12-month model forecast", volume: volumes.predicted ?? null,
      badge: predicting && predictedMeta ? { text: "Previous run shown while the new forecast runs", tone: "warn" }
        : predictedMeta ? withRunTime(provenanceBadge(predictedMeta.provenance, detail?.synthetic), detail)
        : { text: "No forecast yet", tone: "muted" },
      status: predicting && !volumes.predicted ? <><span className="spinner" />Running forecast…</>
        : statusFor("predicted", model?.available ? "No forecast yet. Press “Run forecast”."
          : "Model unavailable — no forecast to show."),
      overlays: { ...(earlier ? { change: { kind: "change" as const, ref: earlier } } : {}), ...errorOverlay },
      anatomy: anatomyFor("predicted"), markerRole: "reference",
    };

  const baselineColumn: Column = {
    key: "earlier", title: "Baseline CT · Month 0", volume: earlier,
    badge: { text: "Earlier scan · model input", tone: "muted" }, status: statusFor("earlier", "Missing"),
    anatomy: anatomyFor("earlier"), markerRole: "baseline",
  };
  const actualColumn: Column = {
    key: "actual", title: "Actual follow-up CT", volume: actual, fov: covered,
    overlays: earlier ? { change: { kind: "change", ref: earlier } } : undefined,
    badge: { text: covered ? "Observed CT · hatched areas lack coverage" : "Observed CT · aligned to baseline", tone: "muted" },
    status: statusFor("actual", "No observed follow-up CT is available for this case."),
    anatomy: anatomyFor("actual"), markerRole: "actual",
  };
  const columns = pair.scans.map((scan) => scan === "earlier" ? baselineColumn
    : scan === "actual" ? actualColumn : scan === "baseline" ? copyColumn : forecastColumn);

  const layersDrawer = catalogLayers.length > 0 && (
    <>
      {roles.includes("predicted") && detail?.volumes.predicted && catalogLayers.some(isBranch) && (
        <label className="group">Forecast airway and vessel source
          <select value={baselineBranches ? "baseline" : "forecast"}
            onChange={(event) => setBaselineBranches(event.target.value === "baseline")}>
            <option value="forecast">Forecast-derived anatomy</option>
            <option value="baseline">Baseline anatomy reference</option>
          </select>
        </label>
      )}
        {mode === "3d" && detail?.imported && (
          <div className="group" aria-label="Build branch surfaces">
            {baselinePending && <span role="status">Preparing baseline airways and vessels…</span>}
            {detail.baseline_branches === "failed" && <span role="status">Baseline branches unavailable. CT stays available.</span>}
            {!baselinePending && !detail.layers.earlier?.airways && (
              <button disabled={branchJob || predicting} onClick={() => buildBranches("earlier")}>{detail.baseline_branches === "failed" ? "Retry baseline branches" : "Build airway and vessel layers"}</button>
            )}
            {!baselineBranches && detail.forecast.source === "live" && !detail.layers.predicted?.airways && (
              <button disabled={branchJob || predicting} onClick={() => buildBranches("predicted")}>Build forecast-derived branches</button>
            )}
            {branchJob && <span role="status">Segmenting airways and vessels…</span>}
            {branchError && <span role="alert">{branchError}</span>}
          </div>
        )}
      {detail?.imported && <details className="more">
        <summary>Add a nodule contour</summary>
        <p className="muted">Use a prepared binary contour NPZ for this exact CT. Markers do not contain a contour.</p>
        {(["earlier", "predicted"] as const).filter((role) => role === "earlier" || detail.forecast.source === "live").map((role) => (
          <label key={role} className="group">{role === "earlier" ? "Baseline contour" : "Forecast contour"}
            <input type="file" accept=".npz" disabled={contourJob || branchJob || predicting}
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void attachContour(role, file);
                event.target.value = "";
              }} />
          </label>
        ))}
        {contourJob && <p role="status">Building nodule surface…</p>}
        {contourError && <p role="alert">{contourError}</p>}
      </details>}
      <LayersDrawer layers={catalogLayers} roles={roles} selection={selection} onChange={setSelection} isolation={isolation} onIsolate={setIsolation}
        available={(role, id) => !!layerMeta(role, id)} />
    </>
  );

  const openCase = (id: string) => {
    setPairing("baseline-forecast");
    setIsolation(null);
    setBranchError(null);
    setDetectorError(null);
    setContourError(null);
    setCaseId(id);
  };

  const importScan = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!importFile || importing) return;
    setImportError(null);
    if (!importFile.name.toLowerCase().endsWith(".npz")) {
      setImportError("Choose a prepared .npz CT file.");
      return;
    }
    if (importFile.size > 128 * 1024 * 1024) {
      setImportError("Choose a file of 128 MiB or smaller.");
      return;
    }
    setImporting(true);
    try {
      const added = await api.importScan(importFile, importLabel);
      setCases((previous) => [...previous, added]);
      setImportFile(null);
      setImportLabel("");
      setImportOpen(false);
      openCase(added.case_id);
    } catch (error) {
      setImportError(message(error));
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <h1>LungTwin</h1>
          <span className="disclaimer">Research demo · not for clinical use</span>
        </div>
        <div className="header-controls">
          <label className="group">
            <span>Case</span>
            <select value={caseId ?? ""} onChange={(e) => openCase(e.target.value)} disabled={!cases.length}
              aria-describedby="case-description">
              {[false, true].map((imported) => {
                const group = cases.filter((c) => !!c.imported === imported &&
                  (imported || DEMO_CASES.has(c.case_id) || showReferenceCases || c.case_id === caseId));
                return group.length > 0 && <optgroup key={String(imported)} label={imported ? "Imported scans" : "Demo cases"}>
                  {group.map((c) => <option key={c.case_id} value={c.case_id} disabled={!!c.error}>
                    {c.case_id === "verified-growth" ? "Nodule grew" : c.case_id === "stable-control" ? "Nodule stayed stable" : c.label}{c.synthetic && !/synthetic/i.test(c.label) ? " · SYNTHETIC" : ""}{c.error ? " (invalid)" : ""}
                  </option>)}
                </optgroup>;
              })}
            </select>
          </label>
          <button aria-expanded={importOpen} aria-controls="scan-import" onClick={() => setImportOpen((value) => !value)}>Import scan</button>
          <button className="primary" onClick={runForecast} disabled={!detail || predicting || branchJob || !model?.available}>
            {predicting ? <><span className="spinner" />Running forecast…</> : detail?.imported ? "Run 12-month forecast" : "Run forecast"}
          </button>
          <span className={`model-status ${model?.available ? "ok" : "off"}`} role="status">
            {model == null ? (fatal ? "Model status unknown (backend unreachable)" : "Checking model…")
              : model.available ? `Model connected · ${model.checkpoint} on ${model.device}`
              : `Model unavailable: ${model.reason}`}
          </span>
        </div>
      </header>

      {importOpen && <form id="scan-import" className="scan-import" onSubmit={importScan}>
        <h2>Import a baseline CT</h2>
        <p className="muted">Prepared .npz · 2 mm isotropic · LPS · up to 128 MiB. Files stay on this computer.</p>
        <div className="header-controls">
          <label className="group">CT file <input type="file" accept=".npz" required disabled={importing}
            onChange={(e) => { setImportFile(e.target.files?.[0] ?? null); setImportError(null); }} /></label>
          <label className="group">Display name <input type="text" maxLength={80} value={importLabel}
            placeholder="Imported baseline CT" disabled={importing} onChange={(e) => setImportLabel(e.target.value)} /></label>
          <button type="submit" disabled={!importFile || importing}>{importing ? "Validating scan…" : "Import baseline"}</button>
        </div>
        {importing && <p role="status">Validating the CT and preparing its 3D lung surface…</p>}
        {importError && <p role="alert">{importError}</p>}
      </form>}
      {detail?.imported && reference && <p className="import-review num" role="status">
        Baseline CT ready · {reference.shape_zyx.join(" × ")} voxels (Z/Y/X) · {reference.spacing_xyz_mm.join(" × ")} mm · LPS
      </p>}
      {detail && !detail.synthetic && <div className="group">
        <button onClick={detectNodules} disabled={detecting || predicting || branchJob || baselinePending}>
          {detecting ? "Searching baseline CT…" : "Find nodule candidates"}
        </button>
        {detail.candidate_search && <span role="status">{detail.candidate_search.count}
          {" AI candidates on the baseline CT · research output"}</span>}
        {detectorError && <span role="alert">{detectorError}</span>}
      </div>}
      {fatal && <div className="banner error" role="alert">{fatal}</div>}
      {predictError && <div className="banner error" role="alert">{predictError}</div>}
      {!cases.length && !fatal && (
        <div className="banner">No cases found. Run <code>python scripts/make_synthetic_case.py</code> in backend/.</div>
      )}
      {detail?.synthetic && (
        <div className="banner warn">
          SYNTHETIC TEST DATA — not a patient scan. Nothing shown for this case is a real prediction or a real
          measurement.
        </div>
      )}
      {detail?.description && <p id="case-description" className="muted case-description">{detail.description}</p>}

      <section className="comparison" aria-label="Scan comparison">
        <div><h2>Nodule comparison</h2><p className="muted">Baseline CT and 12-month forecast</p></div>
        <label className="group">Compare
          <select value={pairing} onChange={(event) => setPairing(event.target.value as Pairing)}>
            {PAIRINGS.filter(({ id, scans }) => id === "copy-forecast"
              ? detail?.volumes.actual && detail.volumes.baseline && detail.volumes.predicted
              : !scans.some((scan) => scan === "actual") || detail?.volumes.actual)
              .map(({ id, label }) => <option value={id} key={id}>{label}</option>)}
          </select>
        </label>
      </section>

      {compareErrors && detail && <CaseScores metrics={detail.measured_metrics} synthetic={detail.synthetic}
        liveShown={predictedMeta?.provenance.source === "live_model"} />}

      <section className="viewer-bar" aria-label="Viewer mode">
        <div className="group" role="group" aria-label="View">
          <span>View</span>
          <button className={mode === "slices" ? "on" : ""} aria-pressed={mode === "slices"} onClick={() => setMode("slices")}>CT slices</button>
          <button className={mode === "3d" ? "on" : ""} aria-pressed={mode === "3d"} onClick={() => setMode("3d")}>3D + slices</button>
        </div>
        {detail?.forecast.live && detail.forecast.precomputed_available && (
          <div className="group" role="group" aria-label="Forecast shown">
            <span>Forecast</span>
            <Tip text="The newest forecast from “Run forecast”, with a lung surface made from that same run.">
              <button className={detail.forecast.source === "live" ? "on" : ""} aria-pressed={detail.forecast.source === "live"}
                disabled={predicting} onClick={() => showForecast("latest")}>Latest run</button>
            </Tip>
            <Tip text="The forecast packaged with this case. The case scores above describe this one.">
              <button className={detail.forecast.source === "precomputed" ? "on" : ""}
                aria-pressed={detail.forecast.source === "precomputed"}
                disabled={predicting} onClick={() => showForecast("precomputed")}>Packaged</button>
            </Tip>
          </div>
        )}
      </section>
      {detail?.forecast.error && (
        <div className="banner error" role="alert">Forecast record problem: {detail.forecast.error}</div>
      )}

      {detail && shape && reference ? (
        <Viewer
          shape={shape}
          spacing={reference.spacing_xyz_mm}
          origin={reference.origin_xyz_mm}
          mask={volumes.lung ?? null}
          initialCursor={initialCursor}
          mode={mode}
          columns={columns}
          errorLabel={compareErrors ? "Error vs. actual" : copyForward ? "Copy-forward error" : "Forecast error"}
          compareErrors={compareErrors}
          errorUnavailable={detail.volumes.actual ? null : "needs an actual follow-up scan"}
          layersDrawer={layersDrawer}
          resetToken={caseId ?? ""}
          findings={findings}
          onAutoContour={detail.auto_contour_available ? autoContour : undefined}
          contourBusy={contourJob || predicting || branchJob}
          contourMessage={contourError}
          onJumpRole={(role) => {
            const required = role === "baseline" ? "earlier" : "actual";
            if (!scanKeys.includes(required)) setPairing(detail.volumes.actual ? "baseline-actual" : "baseline-forecast");
          }}
          vesselAvailable={roles.some((role) => !!layerMeta(role, "pulmonary_vessels"))}
          isolation={isolation}
          onIsolate={setIsolation}
          grid={grid}
          followUpCoverage={detail.volumes.covered ? (volumes.covered ?? null) : undefined}
        />
      ) : (
        caseId && !fatal && <div className="banner" role="status">{detail ? "This case has no valid earlier scan."
          : <><span className="spinner" />Loading case…</>}</div>
      )}

      <details className="more metrics-drawer">
        <summary>Metrics and definitions</summary>
        <label className="group"><input type="checkbox" checked={showReferenceCases}
          onChange={(event) => setShowReferenceCases(event.target.checked)} />Show reference and test cases</label>
        <p className="muted">Only the annual forecast is available. Observed change and forecast error require a real follow-up.</p>
        {results && <Headline results={results} />}
        {detail && <CaseScores metrics={detail.measured_metrics} synthetic={detail.synthetic}
          liveShown={predictedMeta?.provenance.source === "live_model"} />}
        <HowToRead />
        <EvaluationResults results={results} error={resultsError} />
      </details>
    </div>
  );
}

function LayersDrawer({ layers, roles, selection, onChange, available, isolation, onIsolate }: {
  layers: LayerId[]; roles: MeshKind[]; selection: LayerSelection;
  available: (role: MeshKind, id: LayerId) => boolean;
  isolation: LayerId | null;
  onIsolate: (id: LayerId | null) => void;
  onChange: (s: LayerSelection) => void;
}) {
  const set = (id: LayerId, value: boolean) => onChange({ ...selection, visible: { ...selection.visible, [id]: value } });
  const isolate = (id: LayerId) => onIsolate(isolation === id ? null : id);
  const uniqueRoles = [...new Set(roles)];
  return (
    <section className="layers" aria-label="Anatomy layers">
      <div className="layers-head">
        <h2>Layers</h2>
        <Tip text="Outline estimated from the CT by an automatic method. Labels under each panel say whether it is baseline, observed follow-up or forecast-derived anatomy.">
          <span className="muted">Automatic anatomy ⓘ</span>
        </Tip>
        <button onClick={() => { onIsolate(null); onChange(DEFAULT_SELECTION); }}>Reset layers</button>
        {!selection.visible.lung_surface && layers.includes("lung_surface") && (
          <button onClick={() => set("lung_surface", true)}>Show lung surface</button>
        )}
        <label className="group">
          <span>Lung surface opacity</span>
          <input type="range" min={0.1} max={1} step={0.05} value={selection.lungOpacity}
            aria-label="Lung surface opacity"
            onChange={(e) => onChange({ ...selection, lungOpacity: Number(e.target.value) })} />
          <span className="num">{Math.round(selection.lungOpacity * 100)}%</span>
        </label>
      </div>
      <ul className="layer-list">
        {layers.map((id) => {
          const info = LAYER_INFO[id];
          const where = uniqueRoles.map((role) => `${ROLE_NAME[role]} ${available(role, id) ? "✓" : "—"}`).join(" · ");
          const present = uniqueRoles.some((role) => available(role, id));
          return (
            <li key={id}>
              <label className="group">
                <input type="checkbox" checked={isolation ? isolation === id : selection.visible[id]} disabled={!!isolation || !present} onChange={(e) => set(id, e.target.checked)} />
                <span className="swatch" style={{ background: hex(info.color) }} aria-hidden="true" />
                {info.label}
              </label>
              <button disabled={!present} onClick={() => isolate(id)} aria-pressed={isolation === id} aria-label={`Isolate ${info.label}`}>Isolate</button>
              <span className="muted">{present ? where : id === "nodule_surface" ? "No contour available" : "Unavailable"}</span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

const HOW_TO_READ: [string, string][] = [
  ["Typical example", "A held-out case selected near the median model improvement over copy-forward."],
  ["Copy-forward performed better", "A held-out case where copying the earlier scan had lower error than the model."],
  ["Copy-forward", "Use the earlier scan as the forecast. Assumes no change."],
  ["Change vs baseline", "Where this scan is brighter or darker than the earlier scan (signed HU, same limits in every pane)."],
  ["Forecast error", "How far the forecast differs from the actual follow-up (absolute HU), painted only where both have data. Shown as “Copy-forward error” when the middle pane is copy-forward."],
  ["Automatic anatomy", "Outline estimated from the CT. Each panel says whether it is Baseline, Observed follow-up or Forecast-derived anatomy; a baseline layer shown with the forecast is labeled as a baseline reference."],
  ["Hatching", "Purple: outside a cropped volume. Brown: outside the follow-up scan's coverage. Neither is air."],
  ["Timeline", "Only Baseline and 12 months have model outputs and evaluation. 3 and 6 months are disabled; nothing is interpolated."],
];

function HowToRead() {
  return (
    <details className="how">
      <summary>How to read this</summary>
      <dl>
        {HOW_TO_READ.map(([term, text]) => (<div key={term}><dt>{term}</dt><dd>{text}</dd></div>))}
      </dl>
      <p className="muted">Research comparison tool. It makes no clinical recommendations and no statement about any
        finding.</p>
    </details>
  );
}

/** One-line headline: the whole-lung endpoint, quoted with its count. */
function Headline({ results }: { results: Results }) {
  const row = results.reported.rows[0];
  if (!row || !results.reported.verified_against_report) return null;
  return (
    <div className="headline">
      <b>Held-out result · {row.endpoint}</b> ({row.metric}, {row.count}, lower is better): forecast{" "}
      <b className="good">{row.model}</b> vs copy-forward <b>{row.copy}</b>. {row.detail}.
    </div>
  );
}

/** Adds when the shown live run was made, so two runs are never confused. */
function withRunTime(badge: Column["badge"], detail: CaseDetail | null): Column["badge"] {
  const live = detail?.forecast.source === "live" ? detail.forecast.live : null;
  if (!badge || !live?.created) return badge;
  const time = new Date(live.created);
  const when = Number.isNaN(time.getTime()) ? live.created : time.toLocaleTimeString();
  return { ...badge, text: `${badge.text} · revision ${detail?.forecast.revision} · run at ${when}` };
}

function CaseScores({ metrics, synthetic, liveShown }: { metrics: MeasuredMetrics; synthetic: boolean; liveShown: boolean }) {
  const copy = metrics?.case.baseline_lung_mae_hu;
  const forecast = metrics?.case.model_lung_mae_hu;
  if (copy == null || forecast == null) {
    return <div className="case-summary muted">This case: no saved scores. The app does not compute scores.</div>;
  }
  return (
    <div className="case-summary">
      <b>This case</b> · lung MAE, lower is better: copy-forward <b>{copy.toFixed(2)} HU</b> · forecast{" "}
      <b className={forecast < copy ? "good" : ""}>{forecast.toFixed(2)} HU</b>
      {forecast > copy && <> · <b>copy-forward had lower error on this case</b></>}
      <div className="muted">
        {synthetic ? "SYNTHETIC test values, not measurements. "
          : `Scores for the packaged precomputed forecast (${metrics?.source}${metrics?.checkpoint ? `, ${metrics.checkpoint}` : ""}). `}
        {liveShown && <b className="warn-text">They do not describe the live run currently shown.</b>}
      </div>
    </div>
  );
}

function EvaluationResults({ results, error }: { results: Results | null; error: string | null }) {
  if (error) return <div className="banner error" role="alert">Could not load evaluation results: {error}</div>;
  if (!results) return null;
  const r = results.reported;
  const cell = (value: string, label?: string) => (
    <><span className="num-cell">{value || "—"}</span>{label && <div className="cell-note">{label}</div>}</>);
  return (
    <details className="results">
      <summary>Evaluation results <span className="muted">· held-out, {r.model}, with test counts</span></summary>
      {!r.verified_against_report && (
        <div className="banner warn">These numbers could not be matched to {r.source}. Do not present them.</div>
      )}
      <div className="table-scroll">
        <table>
          <thead>
            <tr><th>Endpoint</th><th>{r.columns.count}</th><th>{r.columns.copy}</th><th>{r.columns.model}</th>
              <th>{r.columns.other}</th><th>Outcome</th></tr>
          </thead>
          <tbody>
            {r.rows.map((row) => (
              <tr key={row.endpoint}>
                <td>{row.endpoint}<div className="cell-note">{row.metric}</div></td>
                <td>{row.count}</td>
                <td>{cell(row.copy, row.copy_label)}</td>
                <td className={row.outcome === "better" ? "good" : ""}>{cell(row.model, row.model ? undefined : "not evaluated")}</td>
                <td>{cell(row.other, row.other_label)}</td>
                <td><span className={`outcome ${row.outcome.replace(" ", "-")}`}>{row.outcome}</span>
                  <div className="cell-note">{row.detail}</div></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul>
        {r.notes.map((n) => <li key={n}>{n}.</li>)}
        <li>Measured by {r.measured_by}; quoted from <code>{r.source}</code>. This app computes no metrics.</li>
        {results.imported && (
          <li>Imported metrics file <code>{results.imported.source}</code>
            {results.imported.checkpoint ? ` (${results.imported.checkpoint})` : ""}: lung MAE copy{" "}
            {results.imported.baseline_lung_mae_hu?.toFixed(2) ?? "—"} / model{" "}
            {results.imported.model_lung_mae_hu?.toFixed(2) ?? "—"} HU over {results.imported.patients ?? "?"} patients.</li>
        )}
      </ul>
    </details>
  );
}
