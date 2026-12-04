import { useCallback, useEffect, useMemo, useState } from "react";
import type * as THREE from "three";
import {
  ApiError, api, type CaseDetail, type CaseSummary, type Health, type LoadedVolume, type MeasuredMetrics,
  type MeshKind, type MetricBlock, type Results, type VolumeKind,
} from "./api";
import type { Cursor, Shape } from "./geometry";
import { parsePly } from "./Surfaces3D";
import { type Column, Viewer, provenanceBadge } from "./Viewer";

type Loaded = Partial<Record<VolumeKind, LoadedVolume>>;
type Errors = Partial<Record<VolumeKind, string>>;
type Surfaces = Partial<Record<MeshKind, THREE.BufferGeometry | "loading" | { error: string }>>;
type Horizon = "baseline" | "3mo" | "6mo" | "12mo";

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
const COLORS: Record<MeshKind, number> = { earlier: 0x8fb3d9, predicted: 0x7fd18b, actual: 0xd9b38f };

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [caseId, setCaseId] = useState<string | null>(null);
  const [detail, setDetail] = useState<CaseDetail | null>(null);
  const [volumes, setVolumes] = useState<Loaded>({});
  const [errors, setErrors] = useState<Errors>({});
  const [surfaces, setSurfaces] = useState<Surfaces>({});
  const [fatal, setFatal] = useState<string | null>(null);
  const [copyForward, setCopyForward] = useState(false);
  const [horizon, setHorizon] = useState<Horizon>("12mo");
  const [mode, setMode] = useState<"slices" | "3d">("slices");
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);
  const [results, setResults] = useState<Results | null>(null);
  const [resultsError, setResultsError] = useState<string | null>(null);

  const refreshHealth = useCallback(() => api.health().then(setHealth).catch((e) => setFatal(message(e))), []);

  useEffect(() => {
    refreshHealth();
    api.results().then(setResults).catch((e) => setResultsError(message(e)));
    api.cases()
      .then(({ cases }) => {
        setCases(cases);
        const firstReal = cases.find((c) => !c.synthetic && !c.error) ?? cases[0];
        setCaseId(firstReal?.case_id ?? null);
      })
      .catch((e) => setFatal(message(e)));
  }, [refreshHealth]);

  const load = useCallback(async (id: string, kind: VolumeKind) => {
    try {
      const volume = await api.volume(id, kind);
      setVolumes((v) => ({ ...v, [kind]: volume }));
      setErrors((e) => ({ ...e, [kind]: undefined }));
    } catch (error) {
      setErrors((e) => ({ ...e, [kind]: message(error) }));
    }
  }, []);

  const loadSurface = useCallback(async (id: string, kind: MeshKind) => {
    setSurfaces((s) => ({ ...s, [kind]: "loading" }));
    try {
      const geometry = parsePly(await api.mesh(id, kind));
      setSurfaces((s) => ({ ...s, [kind]: geometry }));
    } catch (error) {
      setSurfaces((s) => ({ ...s, [kind]: { error: message(error) } }));
    }
  }, []);

  useEffect(() => {
    if (!caseId) return;
    setDetail(null); setVolumes({}); setErrors({}); setSurfaces({}); setPredictError(null); setCopyForward(false);
    api.detail(caseId)
      .then((d) => {
        setDetail(d);
        setErrors(d.volume_errors);
        for (const kind of ["earlier", "actual", "predicted", "lung", "covered"] as VolumeKind[]) {
          if (d.volumes[kind]) load(caseId, kind);
        }
      })
      .catch((e) => setFatal(message(e)));
  }, [caseId, load]);

  useEffect(() => {
    if (caseId && copyForward && !volumes.baseline) load(caseId, "baseline");
  }, [caseId, copyForward, volumes.baseline, load]);

  // Lung surfaces load only when the 3D view is opened.
  useEffect(() => {
    if (mode !== "3d" || !caseId || !detail) return;
    for (const kind of Object.keys(detail.meshes) as MeshKind[]) {
      if (!surfaces[kind]) loadSurface(caseId, kind);
    }
  }, [mode, caseId, detail, surfaces, loadSurface]);

  const runForecast = async () => {
    if (!caseId) return;
    setPredicting(true); setPredictError(null);
    try {
      await api.predict(caseId);
      const d = await api.detail(caseId);
      setDetail(d);
      setSurfaces((s) => ({ ...s, predicted: undefined }));
      await load(caseId, "predicted");
      setCopyForward(false);
      setHorizon("12mo");
    } catch (error) {
      setPredictError(error instanceof ApiError && error.code === "model_unavailable"
        ? error.message : `Forecast failed: ${message(error)}`);
    } finally {
      setPredicting(false);
      refreshHealth();
    }
  };

  const reference = detail?.reference;
  const shape = reference?.shape_zyx as Shape | undefined;
  const initialCursor = useMemo<Cursor>(
    () => (shape ? [Math.floor(shape[0] / 2), Math.floor(shape[1] / 2), Math.floor(shape[2] / 2)] : [0, 0, 0]),
    [shape?.[0], shape?.[1], shape?.[2]], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const statusFor = (kind: VolumeKind, fallback: string) =>
    errors[kind] ? <span className="error">{errors[kind]}</span>
      : detail?.volumes[kind] ? <><span className="spinner" />Loading…</> : fallback;

  const surfaceFor = (kind: MeshKind): Column["surface"] => {
    const s = surfaces[kind];
    const geometry = s && s !== "loading" && !("error" in s) ? s : null;
    const status = detail?.mesh_errors[kind] ? <span className="error">{detail.mesh_errors[kind]}</span>
      : s === "loading" ? <><span className="spinner" />Loading lung surface…</>
      : s && typeof s === "object" && "error" in s ? <span className="error">{s.error}</span>
      : kind === "predicted" ? "No forecast lung surface for this case" : "No lung surface for this case";
    return { geometry, status, color: COLORS[kind] };
  };

  const model = health?.model;
  const predictedMeta = detail?.volumes.predicted;
  const earlier = volumes.earlier ?? null;
  const actual = volumes.actual ?? null;
  const covered = volumes.covered ?? null;

  const middleColumn: Column = copyForward
    ? {
      key: "baseline", title: "Copy-forward (no change)", volume: volumes.baseline ?? null,
      badge: provenanceBadge({ source: "copy_baseline" }), status: statusFor("baseline", "Loading…"),
      overlays: actual ? { error: { kind: "error", ref: actual, coverage: covered } } : undefined,
      surface: { geometry: null, status: "Copy-forward has the same lung surface as the earlier scan", color: 0 },
    }
    : {
      key: "predicted", title: "12-month forecast", volume: volumes.predicted ?? null,
      badge: predictedMeta ? provenanceBadge(predictedMeta.provenance, detail?.synthetic)
        : { text: "No forecast yet", tone: "muted" },
      status: predicting ? <><span className="spinner" />Running forecast…</> : statusFor("predicted",
        model?.available ? "No forecast yet. Press “Run forecast”." : "Model unavailable — no forecast to show."),
      overlays: {
        ...(earlier ? { change: { kind: "change" as const, ref: earlier } } : {}),
        ...(actual ? { error: { kind: "error" as const, ref: actual, coverage: covered } } : {}),
      },
      surface: surfaceFor("predicted"),
    };

  const columns: Column[] = [
    {
      key: "earlier", title: "Earlier CT (baseline)", volume: earlier,
      badge: { text: "Model input", tone: "muted" }, status: statusFor("earlier", "Missing"),
      surface: surfaceFor("earlier"),
    },
  ];
  if (horizon === "12mo") {
    columns.push(middleColumn);
    if (detail?.volumes.actual || errors.actual) {
      columns.push({
        key: "actual", title: "Actual 12-month follow-up", volume: actual,
        fov: covered,
        overlays: earlier ? { change: { kind: "change", ref: earlier } } : undefined,
        badge: { text: covered ? "Rigidly aligned to earlier grid · hatched = outside its coverage"
          : "Rigidly aligned to earlier grid", tone: "muted" },
        status: statusFor("actual", "No follow-up scan for this case"),
        surface: surfaceFor("actual"),
      });
    }
  }

  return (
    <div className="app">
      <header>
        <div>
          <h1>LungTwin</h1>
          <p className="sub">Forecasting next-year chest CT from an earlier screening scan</p>
        </div>
        <div className="disclaimer">Research demo · not for clinical use</div>
      </header>

      {fatal && <div className="banner error">{fatal}</div>}

      <section className="controls">
        <label>
          Case{" "}
          <select value={caseId ?? ""} onChange={(e) => setCaseId(e.target.value)} disabled={!cases.length}>
            {cases.map((c) => (
              <option key={c.case_id} value={c.case_id} disabled={!!c.error}>
                {c.label}{c.error ? " (invalid)" : ""}
              </option>
            ))}
          </select>
        </label>
        <button className="primary" onClick={runForecast} disabled={!caseId || predicting}>
          {predicting ? <><span className="spinner" />Running forecast…</> : "Run forecast"}
        </button>
        <span className={`model-status ${model?.available ? "ok" : "off"}`}>
          {model == null ? (fatal ? "Model status unknown (backend unreachable)" : "Checking model…")
            : model.available ? `Model connected · ${model.checkpoint} on ${model.device}`
            : `Model unavailable: ${model.reason}`}
        </span>
      </section>

      <section className="controls">
        <div className="group timeline">
          <span>Time</span>
          <button className={horizon === "baseline" ? "on" : ""} onClick={() => setHorizon("baseline")}>Baseline</button>
          <button disabled title="No model output or evaluation exists for 3 months">3 mo (unavailable)</button>
          <button disabled title="No model output or evaluation exists for 6 months">6 mo (unavailable)</button>
          <button className={horizon === "12mo" ? "on" : ""} onClick={() => setHorizon("12mo")}>12 mo</button>
        </div>
        <div className="group">
          <span>View</span>
          <button className={mode === "slices" ? "on" : ""} onClick={() => setMode("slices")}>CT slices</button>
          <button className={mode === "3d" ? "on" : ""} onClick={() => setMode("3d")}>3D + slices</button>
        </div>
        <button className={copyForward ? "on" : ""} disabled={horizon !== "12mo"}
          title="Replace the forecast with the earlier scan carried forward (the baseline)"
          onClick={() => setCopyForward((v) => !v)}>Copy-forward</button>
      </section>

      {results && <Headline results={results} />}
      {predictError && <div className="banner error">{predictError}</div>}
      {!cases.length && !fatal && (
        <div className="banner">No cases found. Run <code>python scripts/make_synthetic_case.py</code> in backend/.</div>
      )}
      {detail?.synthetic && (
        <div className="banner warn">
          SYNTHETIC TEST DATA — not a patient scan. Nothing shown for this case is a real prediction or a real
          measurement.
        </div>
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
        />
      ) : (
        caseId && !fatal && <div className="banner">{detail ? "This case has no valid earlier scan." : "Loading case…"}</div>
      )}
      {detail?.description && <p className="muted">{detail.description}</p>}

      <div className="metrics-row">
        {detail && <CaseMetrics metrics={detail.measured_metrics} synthetic={detail.synthetic} />}
        <ResultsPanel results={results} error={resultsError} />
      </div>
    </div>
  );
}

/** One-line headline beside the views: the first (whole-lung) endpoint, quoted with its count. */
function Headline({ results }: { results: Results }) {
  const row = results.reported.rows[0];
  if (!row || !results.reported.verified_against_report) return null;
  return (
    <div className="headline">
      <b>{row.endpoint}</b> ({row.metric}, {row.count}): forecast <b className="good">{row.model}</b> vs
      copy-forward <b>{row.copy}</b> · {row.detail} · full table below
    </div>
  );
}

function ResultsPanel({ results, error }: { results: Results | null; error: string | null }) {
  if (error) return <div className="banner error">Could not load held-out results: {error}</div>;
  if (!results) return null;
  const r = results.reported;
  const cell = (value: string, label?: string) => (
    <><span className="num-cell">{value || "—"}</span>{label && <div className="cell-note">{label}</div>}</>);
  return (
    <section className="results">
      <h2>Held-out results <span className="muted">· {r.model}</span></h2>
      {!r.verified_against_report && (
        <div className="banner warn">These numbers could not be matched to {r.source}. Do not present them.</div>
      )}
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
    </section>
  );
}

function CaseMetrics({ metrics, synthetic }: { metrics: MeasuredMetrics; synthetic: boolean }) {
  if (!metrics) {
    return (
      <section className="metrics">
        <h2>This case</h2>
        <p className="muted">No per-case scores for this case. They appear only when Kai's evaluation results are
          imported. This app does not compute them.</p>
      </section>
    );
  }
  const rows: [string, keyof MetricBlock, keyof MetricBlock][] = [
    ["Lung MAE (HU)", "baseline_lung_mae_hu", "model_lung_mae_hu"],
    ["Full-overlap MAE (HU)", "baseline_overlap_mae_hu", "model_overlap_mae_hu"],
  ];
  const shown = rows.filter(([, b, m]) => metrics.case[b] != null || metrics.case[m] != null);
  const fmt = (v?: number) => (v == null ? "—" : v.toFixed(2));
  return (
    <section className="metrics">
      <h2>This case <span className="muted">· lower is better</span></h2>
      {synthetic && <div className="banner warn">SYNTHETIC test case — these numbers are test values, not measurements.</div>}
      <table>
        <thead><tr><th /><th>Copy-forward</th><th>Forecast</th></tr></thead>
        <tbody>
          {shown.map(([label, base, mod]) => (
            <tr key={label}><td>{label}</td><td>{fmt(metrics.case[base])}</td><td>{fmt(metrics.case[mod])}</td></tr>
          ))}
        </tbody>
      </table>
      <p className="muted">Source: {metrics.source}{metrics.checkpoint ? ` · ${metrics.checkpoint}` : ""}.</p>
    </section>
  );
}
