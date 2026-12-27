"use client";

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AblationChart } from "@/components/AblationChart";
import { ThemeToggle } from "@/components/ThemeToggle";
import { computeRoiAtThreshold, fmtDollars, fmtMetric, stageLabel } from "@/lib/format";
import type { IndexArtifact, VerticalArtifact, VerticalId } from "@/lib/types";

const VERTICALS: { id: VerticalId; label: string }[] = [
  { id: "supply_chain", label: "Supply Chain" },
  { id: "churn", label: "Churn" },
  { id: "healthcare", label: "Healthcare" },
];

export function Workbench({
  index,
  artifacts,
}: {
  index: IndexArtifact;
  artifacts: Record<VerticalId, VerticalArtifact>;
}) {
  const [vertical, setVertical] = useState<VerticalId>("churn");
  const [mode, setMode] = useState<"leak_free" | "leaky">("leak_free");
  const [threshold, setThreshold] = useState(0.5);
  const [fpCost, setFpCost] = useState(25);
  const [fnCost, setFnCost] = useState(120);
  const [tpSave, setTpSave] = useState(100);
  const [success, setSuccess] = useState(0.35);
  const [localIdx, setLocalIdx] = useState(0);

  const art = artifacts[vertical];

  const metrics = mode === "leak_free"
    ? art.leakage_comparison.leak_free_metrics
    : art.leakage_comparison.leaky_metrics;

  const inflationKeys = Object.keys(art.leakage_comparison.inflation).sort();

  const roiLive = useMemo(() => {
    if (!art.roi) return null;
    return computeRoiAtThreshold(art.roi.y_true_sample, art.roi.y_prob_sample, threshold, {
      false_positive_cost: fpCost,
      false_negative_cost: fnCost,
      true_positive_savings: tpSave,
      intervention_success_rate: success,
      population_size: art.roi.curve[0]?.config.population_size ?? 10000,
    });
  }, [art.roi, threshold, fpCost, fnCost, tpSave, success]);

  const maxImp = Math.max(...art.shap.global_importance.map((g) => g.importance), 1e-9);
  const local = art.shap.local_waterfalls[localIdx];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <strong>Temporal Feature Engineering Workbench</strong>
          <span>Real benchmark JSON from `python -m benchmarks.run_all`</span>
        </div>
        <ThemeToggle />
      </header>

      <section className="hero">
        <div className="integrity-chip" role="status">
          No fabricated metrics · point-in-time temporal splits
        </div>
        <h1>Predictive Analytics &amp; Temporal Feature Engineering Workbench</h1>
        <p className="lede">
          This demo shows how leak-free, as-of feature pipelines change offline scores versus naive
          random splits, which feature families actually lift the model, and how a decision
          threshold maps to dollars. Every number below was produced by the Python benchmark on
          reproducible data.
        </p>
      </section>

      <div className="tabs" role="tablist" aria-label="Industry vertical">
        {VERTICALS.map((v) => (
          <button
            key={v.id}
            type="button"
            className="tab"
            role="tab"
            aria-selected={vertical === v.id}
            onClick={() => {
              setVertical(v.id);
              setLocalIdx(0);
              setThreshold(artifacts[v.id].roi?.default_threshold ?? 0.5);
            }}
          >
            {v.label}
          </button>
        ))}
      </div>

      <section className="panel">
        <h2>{art.problem.title}</h2>
        <p className="sub">{art.problem.client_problem}</p>
        <p className="sub">{art.problem.what_results_mean}</p>
        <div className="grid-3">
          <div className="metric">
            <div className="label">Data source</div>
            <div className="value" style={{ fontSize: "1rem" }}>
              {art.provenance.data_source}
            </div>
          </div>
          <div className="metric">
            <div className="label">Rows</div>
            <div className="value">{art.provenance.n_rows.toLocaleString()}</div>
          </div>
          <div className="metric">
            <div className="label">Task</div>
            <div className="value" style={{ fontSize: "1rem" }}>
              {art.task}
            </div>
          </div>
        </div>
        {art.provenance.clearly_labeled || art.provenance.data_source === "synthetic_fallback" ? (
          <p className="sub" style={{ marginTop: "0.85rem", marginBottom: 0 }}>
            Provenance: seeded generator
            {art.provenance.generator ? ` (${art.provenance.generator})` : ""}
            {art.provenance.seed !== undefined ? `, seed=${art.provenance.seed}` : ""}. Clearly
            labeled synthetic fallback when a compact public download is unavailable.
          </p>
        ) : null}
      </section>

      <section className="panel">
        <h2>Leaky vs leak-free validation</h2>
        <p className="sub">
          Leak-free uses chronological holdouts and out-of-fold Bayesian target encoding.
          Leaky uses a shuffled random split plus full-history target encoding that sees future
          labels.
        </p>
        <div className="toggle-row">
          <div className="seg" role="group" aria-label="Validation protocol">
            <button
              type="button"
              aria-pressed={mode === "leak_free"}
              onClick={() => setMode("leak_free")}
            >
              Leak-free
            </button>
            <button
              type="button"
              aria-pressed={mode === "leaky"}
              onClick={() => setMode("leaky")}
            >
              Leaky
            </button>
          </div>
          <span className="mono" style={{ color: "var(--muted)", fontSize: "0.85rem" }}>
            train {art.leakage_comparison.n_train} · valid {art.leakage_comparison.n_valid} · test{" "}
            {art.leakage_comparison.n_test}
          </span>
        </div>
        <div className="grid-3">
          {Object.entries(metrics)
            .filter(([k]) => k !== "n")
            .map(([key, value]) => (
              <div className="metric" key={key}>
                <div className="label">{key}</div>
                <div className="value">{fmtMetric(value as number | null)}</div>
                {art.leakage_comparison.inflation[key] ? (
                  <div className="delta">
                    leaky − leak-free:{" "}
                    {fmtMetric(art.leakage_comparison.inflation[key].abs_delta_leaky_minus_leakfree)}
                  </div>
                ) : null}
              </div>
            ))}
        </div>
        {inflationKeys.length > 0 ? (
          <div style={{ marginTop: "1rem", overflowX: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Leak-free</th>
                  <th>Leaky</th>
                  <th>Delta</th>
                </tr>
              </thead>
              <tbody>
                {inflationKeys.map((key) => {
                  const row = art.leakage_comparison.inflation[key];
                  return (
                    <tr key={key}>
                      <td>{key}</td>
                      <td className="mono">{fmtMetric(row.leak_free)}</td>
                      <td className="mono">{fmtMetric(row.leaky)}</td>
                      <td className="mono">{fmtMetric(row.abs_delta_leaky_minus_leakfree)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : null}
      </section>

      <section className="panel">
        <h2>Feature family ablation</h2>
        <p className="sub">
          Exact holdout lift from raw covariates through temporal features, interaction / OOF
          encodings, and calibration. Primary metric: {art.ablation.primary_metric}.
        </p>
        <AblationChart
          stages={art.ablation.stages}
          primaryMetric={art.ablation.primary_metric}
          task={art.task}
        />
        <div style={{ overflowX: "auto", marginTop: "0.75rem" }}>
          <table>
            <thead>
              <tr>
                <th>Stage</th>
                <th># feats</th>
                <th>{art.ablation.primary_metric}</th>
                <th>Lift vs previous</th>
              </tr>
            </thead>
            <tbody>
              {art.ablation.stages.map((s) => (
                <tr key={s.stage}>
                  <td>
                    <strong>{stageLabel(s.stage)}</strong>
                    <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>{s.description}</div>
                  </td>
                  <td className="mono">{s.n_features}</td>
                  <td className="mono">
                    {fmtMetric(s.metrics[art.ablation.primary_metric] as number | null)}
                  </td>
                  <td className="mono">{fmtMetric(s.lift_vs_previous_primary)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="grid-2">
        <section className="panel">
          <h2>SHAP drivers</h2>
          <p className="sub">
            Global mean absolute SHAP on the temporal test set ({art.shap.backend}).
          </p>
          <div className="waterfall">
            {art.shap.global_importance.slice(0, 10).map((g) => (
              <div className="bar-row" key={g.feature}>
                <span>{g.feature}</span>
                <div className="bar-track" aria-hidden>
                  <div
                    className="bar-fill"
                    style={{ width: `${(100 * g.importance) / maxImp}%` }}
                  />
                </div>
                <span className="mono">{fmtMetric(g.importance, 4)}</span>
              </div>
            ))}
          </div>
          {local ? (
            <div style={{ marginTop: "1.1rem" }}>
              <div className="toggle-row">
                <strong>Local waterfall</strong>
                <div className="seg" role="group" aria-label="Local explanation case">
                  {art.shap.local_waterfalls.map((_, i) => (
                    <button
                      key={i}
                      type="button"
                      aria-pressed={localIdx === i}
                      onClick={() => setLocalIdx(i)}
                    >
                      Case {i + 1}
                    </button>
                  ))}
                </div>
              </div>
              <p className="sub" style={{ marginBottom: "0.6rem" }}>
                Entity {local.entity_id ?? "n/a"} · label {fmtMetric(local.label, 2)} · base{" "}
                {fmtMetric(local.base_value, 4)}
              </p>
              <div className="waterfall">
                {local.drivers.map((d) => (
                  <div className="bar-row" key={`${local.entity_id}-${d.feature}`}>
                    <span>
                      {d.feature}{" "}
                      <span className="mono" style={{ color: "var(--muted)" }}>
                        = {fmtMetric(d.feature_value, 3)}
                      </span>
                    </span>
                    <div className="bar-track" aria-hidden>
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.min(100, Math.abs(d.shap_value) * 120)}%`,
                          background:
                            d.shap_value >= 0
                              ? "var(--ok)"
                              : "var(--danger)",
                        }}
                      />
                    </div>
                    <span className="mono">{fmtMetric(d.shap_value, 4)}</span>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </section>

        <section className="panel">
          <h2>Decision threshold → dollar ROI</h2>
          <p className="sub">
            Adjust costs and the score threshold. Net dollars are scaled to the configured
            population using confusion counts from the real holdout scores in the artifact.
            {art.roi?.note ? ` ${art.roi.note}` : ""}
          </p>
          {roiLive && art.roi ? (
            <div className="slider-block">
              <label htmlFor="threshold">
                Threshold: <span className="mono">{threshold.toFixed(2)}</span>
              </label>
              <input
                id="threshold"
                type="range"
                min={0.05}
                max={0.95}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
              <div className="controls">
                <label>
                  FP cost
                  <input
                    type="number"
                    value={fpCost}
                    onChange={(e) => setFpCost(Number(e.target.value))}
                  />
                </label>
                <label>
                  FN cost
                  <input
                    type="number"
                    value={fnCost}
                    onChange={(e) => setFnCost(Number(e.target.value))}
                  />
                </label>
                <label>
                  TP savings
                  <input
                    type="number"
                    value={tpSave}
                    onChange={(e) => setTpSave(Number(e.target.value))}
                  />
                </label>
                <label>
                  Intervention success rate
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.05}
                    value={success}
                    onChange={(e) => setSuccess(Number(e.target.value))}
                  />
                </label>
              </div>
              <div className="grid-3">
                <div className="metric">
                  <div className="label">Net dollars</div>
                  <div className="value">{fmtDollars(roiLive.net)}</div>
                </div>
                <div className="metric">
                  <div className="label">Precision / Recall</div>
                  <div className="value" style={{ fontSize: "1rem" }}>
                    {fmtMetric(roiLive.precision, 3)} / {fmtMetric(roiLive.recall, 3)}
                  </div>
                </div>
                <div className="metric">
                  <div className="label">TP / FP / FN</div>
                  <div className="value" style={{ fontSize: "1rem" }}>
                    {roiLive.tp} / {roiLive.fp} / {roiLive.fn}
                  </div>
                </div>
              </div>
              <div style={{ width: "100%", height: 220, marginTop: "0.5rem" }}>
                <ResponsiveContainer>
                  <LineChart data={art.roi.curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
                    <XAxis dataKey="threshold" tick={{ fill: "var(--muted)", fontSize: 12 }} />
                    <YAxis tick={{ fill: "var(--muted)", fontSize: 12 }} />
                    <Tooltip
                      contentStyle={{
                        background: "var(--bg-elevated)",
                        border: "1px solid var(--line)",
                        borderRadius: 12,
                      }}
                      formatter={(v: number) => fmtDollars(v)}
                    />
                    <Line
                      type="monotone"
                      dataKey="net_dollars"
                      stroke="var(--accent-2)"
                      strokeWidth={2.5}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : (
            <p className="sub">ROI payload unavailable for this artifact.</p>
          )}
        </section>
      </div>

      <p className="footer-note">
        Artifacts generated at {index.generated_at_utc} via {index.command}.{" "}
        {index.integrity.rule}
      </p>
    </div>
  );
}
