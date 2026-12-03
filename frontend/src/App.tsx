import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ApiError, api, type CaseDetail, type CaseSummary, type Health, type LoadedVolume, type MetricBlock,
  type MeasuredMetrics, type Results, type VolumeKind,
} from "./api";
import type { Cursor, Shape } from "./geometry";
import { type Column, Viewer, provenanceBadge } from "./Viewer";

type Loaded = Partial<Record<VolumeKind, LoadedVolume>>;
type Errors = Partial<Record<VolumeKind, string>>;

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [caseId, setCaseId] = useState<string | null>(null);
  const [detail, setDetail] = useState<CaseDetail | null>(null);
  const [volumes, setVolumes] = useState<Loaded>({});
  const [errors, setErrors] = useState<Errors>({});
  const [fatal, setFatal] = useState<string | null>(null);
  const [middle, setMiddle] = useState<"predicted" | "baseline">("predicted");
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

  useEffect(() => {
    if (!caseId) return;
    setDetail(null); setVolumes({}); setErrors({}); setPredictError(null); setMiddle("predicted");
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
    if (caseId && middle === "baseline" && !volumes.baseline) load(caseId, "baseline");
  }, [caseId, middle, volumes.baseline, load]);

  const runModel = async () => {
    if (!caseId) return;
    setPredicting(true); setPredictError(null);
    try {
      await api.predict(caseId);
      const d = await api.detail(caseId);
      setDetail(d);
      await load(caseId, "predicted");
      setMiddle("predicted");
    } catch (error) {
      setPredictError(error instanceof ApiError && error.code === "model_unavailable"
        ? error.message : `Prediction failed: ${message(error)}`);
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

  const model = health?.model;
  const predictedMeta = detail?.volumes.predicted;
  const middleColumn: Column = middle === "baseline"
    ? {
      key: "baseline", title: "Copy-earlier baseline", volume: volumes.baseline ?? null, diffable: true,
      badge: provenanceBadge({ source: "copy_baseline" }), status: statusFor("baseline", "Loading…"),
    }
    : {
      key: "predicted", title: "Predicted follow-up", volume: volumes.predicted ?? null, diffable: true,
      badge: predictedMeta ? provenanceBadge(predictedMeta.provenance, detail?.synthetic) : { text: "No prediction yet", tone: "muted" },
      status: predicting ? <><span className="spinner" />Running model…</> : statusFor("predicted",
        model?.available ? "No prediction yet. Press “Run model”." : "Model unavailable — no prediction to show."),
    };

  return (
    <div className="app">
      <header>
        <div>
          <h1>LungTwin</h1>
          <p className="sub">Forecasting next-year chest CT from an earlier screening scan</p>
        </div>
        <div className="disclaimer">Research prototype · not for clinical use</div>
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
        <div className="group">
          <span>Middle column</span>
          <button className={middle === "predicted" ? "on" : ""} onClick={() => setMiddle("predicted")}>
            Prediction
          </button>
          <button className={middle === "baseline" ? "on" : ""} onClick={() => setMiddle("baseline")}>
            Copy-earlier baseline
          </button>
        </div>
        <button className="primary" onClick={runModel} disabled={!caseId || predicting}>
          {predicting ? "Running model…" : "Run model"}
        </button>
        <span className={`model-status ${model?.available ? "ok" : "off"}`}>
          {model == null ? (fatal ? "Model status unknown (backend unreachable)" : "Checking model…")
            : model.available ? `Model connected · ${model.checkpoint} on ${model.device}`
            : `Model unavailable: ${model.reason}`}
        </span>
      </section>

      <ResultsPanel results={results} error={resultsError} />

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
          mask={volumes.lung ?? null}
          diffReference={volumes.earlier ?? null}
          initialCursor={initialCursor}
          columns={[
            {
              key: "earlier", title: "Earlier CT (input)", volume: volumes.earlier ?? null,
              badge: { text: "Model input", tone: "muted" }, status: statusFor("earlier", "Missing"),
            },
            middleColumn,
            {
              key: "actual", title: "Actual follow-up", volume: volumes.actual ?? null, diffable: true,
              fov: volumes.covered ?? null,
              badge: { text: volumes.covered ? "Rigidly aligned to earlier grid · hatched = outside its field of view"
                : "Rigidly aligned to earlier grid", tone: "muted" },
              status: statusFor("actual", "No follow-up scan for this case"),
            },
          ]}
        />
      ) : (
        caseId && !fatal && <div className="banner">{detail ? "This case has no valid earlier scan." : "Loading case…"}</div>
      )}

      {detail?.description && <p className="muted">{detail.description}</p>}
      {detail && <MetricsPanel metrics={detail.measured_metrics} synthetic={detail.synthetic} />}
    </div>
  );
}

function ResultsPanel({ results, error }: { results: Results | null; error: string | null }) {
  if (error) return <div className="banner error">Could not load held-out results: {error}</div>;
  if (!results) return null;
  const r = results.reported;
  const lung = (row: { values: string[] }) => Number(row.values[0]);
  const best = Math.min(...r.rows.filter((row) => row.kind === "model").map(lung));
  return (
    <section className="results">
      <h2>Held-out results · {r.cohort} <span className="muted">· lower is better</span></h2>
      {!r.verified_against_report && (
        <div className="banner warn">These numbers could not be matched to {r.source}. Do not present them.</div>
      )}
      <table>
        <thead><tr><th>Method (same {r.patients} patients)</th>{r.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>
          {r.rows.map((row) => (
            <tr key={row.method} className={row.kind === "baseline" ? "baseline" : lung(row) === best ? "best" : ""}>
              <td>{row.method}</td>{row.values.map((v, i) => <td key={i}>{v}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <ul>
        {r.notes.map((n) => <li key={n}>{n.endsWith(".") ? n : `${n}.`}</li>)}
        <li>Measured by {r.measured_by}; quoted from <code>{r.source}</code> ({r.section}). This app computes no
          metrics.</li>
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

function MetricsPanel({ metrics, synthetic }: { metrics: MeasuredMetrics; synthetic: boolean }) {
  if (!metrics) {
    return (
      <section className="metrics">
        <h2>This case</h2>
        <p className="muted">No per-case metrics for this case. Metrics appear only when Kai's evaluation results
          have been imported. This app does not compute them.</p>
      </section>
    );
  }
  const rows: [string, keyof MetricBlock, keyof MetricBlock][] = [
    ["Lung MAE (HU)", "baseline_lung_mae_hu", "model_lung_mae_hu"],
    ["Full-overlap MAE (HU)", "baseline_overlap_mae_hu", "model_overlap_mae_hu"],
  ];
  const fmt = (v?: number) => (v == null ? "—" : v.toFixed(2));
  return (
    <section className="metrics">
      <h2>Measured results <span className="muted">· lower is better</span></h2>
      {synthetic && <div className="banner warn">SYNTHETIC test case — these numbers are test values, not measurements.</div>}
      <table>
        <thead>
          <tr><th />
            <th>This case · copy earlier</th><th>This case · model</th>
            <th>Held-out cohort ({metrics.cohort.patients ?? "?"} patients) · copy earlier</th>
            <th>Held-out cohort · model</th></tr>
        </thead>
        <tbody>
          {rows.map(([label, base, mod]) => (
            <tr key={label}>
              <td>{label}</td>
              <td>{fmt(metrics.case[base])}</td><td>{fmt(metrics.case[mod])}</td>
              <td>{fmt(metrics.cohort[base])}</td><td>{fmt(metrics.cohort[mod])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted">Source: {metrics.source}{metrics.checkpoint ? ` · checkpoint ${metrics.checkpoint}` : ""}.
        Measured by Kai's src.evaluate on held-out patients. Rigid alignment and heuristic masks limit what these
        numbers show.</p>
    </section>
  );
}
