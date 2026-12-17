import React, { useEffect, useState } from "react";

interface Props {
  sessionRaisedRm: number;
  sessionActions: number;
}

interface BenchmarkBundle {
  audio?: {
    params?: number;
    size_mb?: { fp32?: number | null };
    external_ood_esc50_pet_acc?: number;
    cv_metrics?: {
      lgb_baseline?: { gate?: { macro_f1: number }; cat?: { macro_f1: number } };
      edge_cnn?: { gate_cal?: { macro_f1: number; ece: number }; cat_cal?: { macro_f1: number; ece: number } };
    };
  };
  vision?: {
    backbone?: string;
    size_mb?: { fp32?: number | null };
    dedup_stats?: { raw_images: number; unique_clusters: number; near_dups_caught: number };
    baseline_lgb?: { macro_f1: number };
    oof_metrics?: { accuracy: number; macro_f1: number; ece: number };
  };
  fundraising?: {
    shelter_urgency?: { n_profiles: number; unique_rescuers: number; roc_auc: number; pr_auc: number };
    anti_bot?: { lgb_auc: number; precision: number; recall: number; human_fpr: number };
  };
  visionUnified?: {
    backbone?: string;
    size_mb?: { fp32?: number | null; fp16?: number | null };
    cv_gate?: { accuracy: number; macro_f1: number; nonpet_rejection_recall: number; unseen_nonpet_categories: number };
    cv_emotion?: { mlp_accuracy: number; mlp_macro_f1: number; linear_macro_f1: number; ece: number; near_dups_caught: number };
    cv_pawpularity?: { n_photos: number; baseline_rmse: number; ridge_rmse: number; gain_rmse: number };
  };
  shelterCv?: {
    backbone?: string;
    baseline_mean_rmse?: number;
    cv_pawpularity_rmse?: number;
    cv_pawpularity_gain?: number;
    cv_species_acc?: number;
    cv_species_auc?: number;
    size_mb?: { fp32?: number | null };
  };
}

export const ImpactEconomics: React.FC<Props> = ({ sessionRaisedRm, sessionActions }) => {
  const [mau, setMau] = useState(1000);
  const [microConvPct, setMicroConvPct] = useState(5.0);
  const [avgDonationRm, setAvgDonationRm] = useState(11.0);
  const [missionPct, setMissionPct] = useState(35);
  const [benchmarks, setBenchmarks] = useState<BenchmarkBundle>({});

  useEffect(() => {
    const loadJson = async (url: string) => {
      try {
        const r = await fetch(url);
        return r.ok ? await r.json() : undefined;
      } catch {
        return undefined;
      }
    };
    void Promise.all([
      loadJson(`${import.meta.env.BASE_URL}models/audio_meta.json`),
      loadJson(`${import.meta.env.BASE_URL}models/vision_meta.json`),
      loadJson(`${import.meta.env.BASE_URL}data/fundraising_metrics.json`),
      loadJson(`${import.meta.env.BASE_URL}models/shelter_cv_meta.json`),
      loadJson(`${import.meta.env.BASE_URL}models/vision_unified_meta.json`),
    ]).then(([audio, vision, fundraising, shelterCv, visionUnified]) =>
      setBenchmarks({ audio, vision, fundraising, shelterCv, visionUnified })
    );
  }, []);

  const usdPerRm = 0.225;
  const scansPerMonth = mau * 3.6;

  // Architecture comparisons
  const staticOnnxCostUsd = Number(((mau / 1000) * 0.22).toFixed(2));
  const cloudVlmCostUsd = Number((scansPerMonth * 0.015 + 25).toFixed(2));

  const bannerAdRevUsd = Number(((scansPerMonth * 1.5) / 1000 * 2.8).toFixed(2));
  const microNetUsd = mau * (microConvPct / 100) * avgDonationRm * usdPerRm * 0.965;
  const sponsorUsd = mau * (missionPct / 100) * 1.5 * usdPerRm;
  const pawSignalGrossUsd = Number((microNetUsd + sponsorUsd).toFixed(2));
  const pawSignalNetUsd = Number((pawSignalGrossUsd - staticOnnxCostUsd).toFixed(2));
  const marginPct = pawSignalGrossUsd > 0 ? ((pawSignalNetUsd / pawSignalGrossUsd) * 100).toFixed(1) : "0.0";

  const fmtUsd = (v: number) => (v < 0 ? `-$${Math.abs(v).toFixed(2)}` : `$${v.toFixed(2)}`);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div className="grid-3">
        <div className="panel-tight">
          <div className="metric-label">Monthly operating cost ({mau.toLocaleString()} MAU)</div>
          <div className="metric-val" style={{ color: "var(--emerald)" }}>
            ${staticOnnxCostUsd.toFixed(2)}
          </div>
          <div style={{ fontSize: "0.8rem", color: "var(--ink-muted)" }}>Static hosting + 100% browser ONNX inference</div>
        </div>
        <div className="panel-tight">
          <div className="metric-label">Projected net funds to shelters / mo</div>
          <div className="metric-val">${pawSignalNetUsd.toFixed(2)}</div>
          <div style={{ fontSize: "0.8rem", color: "var(--ink-muted)" }}>
            ~RM {Math.round(pawSignalNetUsd / usdPerRm).toLocaleString()} · {marginPct}% net margin
          </div>
        </div>
        <div className="panel-tight">
          <div className="metric-label">This demo session (simulated ledger)</div>
          <div className="metric-val">RM {sessionRaisedRm.toFixed(2)}</div>
          <div style={{ fontSize: "0.8rem", color: "var(--ink-muted)" }}>
            {sessionActions} verified fundraising {sessionActions === 1 ? "action" : "actions"}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <section className="panel">
          <h2 className="stage-title" style={{ marginBottom: 14 }}>
            Interactive unit economics sensitivity
          </h2>
          <label className="slider-group">
            <span>Monthly active pet owners: <strong>{mau.toLocaleString()}</strong></span>
            <input type="range" min={500} max={10000} step={500} value={mau} onChange={(e) => setMau(Number(e.target.value))} />
          </label>
          <label className="slider-group">
            <span>Empathy micro-donation conversion: <strong>{microConvPct.toFixed(1)}%</strong></span>
            <input type="range" min={1} max={12} step={0.5} value={microConvPct} onChange={(e) => setMicroConvPct(Number(e.target.value))} />
          </label>
          <label className="slider-group">
            <span>Average micro-donation: <strong>RM {avgDonationRm.toFixed(0)}</strong></span>
            <input type="range" min={5} max={25} step={1} value={avgDonationRm} onChange={(e) => setAvgDonationRm(Number(e.target.value))} />
          </label>
          <label className="slider-group">
            <span>Verified sponsor mission completion: <strong>{missionPct}%</strong></span>
            <input type="range" min={10} max={60} step={5} value={missionPct} onChange={(e) => setMissionPct(Number(e.target.value))} />
          </label>
        </section>

        <section className="panel">
          <h2 className="stage-title" style={{ marginBottom: 14 }}>
            Architecture margin comparison ({mau.toLocaleString()} MAU)
          </h2>
          <table className="data-table">
            <thead>
              <tr>
                <th>Architecture</th>
                <th>Monthly cost</th>
                <th>Gross raised</th>
                <th>Net to shelters</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Banner ads + Cloud VLM API</td>
                <td>${cloudVlmCostUsd.toFixed(2)}</td>
                <td>${bannerAdRevUsd.toFixed(2)}</td>
                <td style={{ color: "var(--crimson)", fontWeight: 700 }}>
                  {fmtUsd(bannerAdRevUsd - cloudVlmCostUsd)}
                </td>
              </tr>
              <tr>
                <td>Banner ads + Browser ONNX</td>
                <td>${staticOnnxCostUsd.toFixed(2)}</td>
                <td>${bannerAdRevUsd.toFixed(2)}</td>
                <td>{fmtUsd(bannerAdRevUsd - staticOnnxCostUsd)}</td>
              </tr>
              <tr>
                <td>PawSignal + Cloud VLM API</td>
                <td>${cloudVlmCostUsd.toFixed(2)}</td>
                <td>${pawSignalGrossUsd.toFixed(2)}</td>
                <td>{fmtUsd(pawSignalGrossUsd - cloudVlmCostUsd)}</td>
              </tr>
              <tr className="highlight-row">
                <td>PawSignal + Browser ONNX (Ours)</td>
                <td>${staticOnnxCostUsd.toFixed(2)}</td>
                <td>${pawSignalGrossUsd.toFixed(2)}</td>
                <td style={{ color: "var(--emerald-dark)" }}>{fmtUsd(pawSignalNetUsd)}</td>
              </tr>
            </tbody>
          </table>
        </section>
      </div>

      {/* Live Reproducible Kaggle Notebook Validation Summary */}
      <section className="panel">
        <h2 className="stage-title" style={{ marginBottom: 12 }}>
          Verified Kaggle Notebook model validation (strict anti-leakage CV)
        </h2>
        <div className="grid-3">
          <div className="panel-tight">
            <div style={{ fontWeight: 700, fontSize: "0.92rem", marginBottom: 6 }}>Audio vocalization branch</div>
            {benchmarks.audio ? (
              <div style={{ fontSize: "0.84rem", color: "var(--ink-muted)" }}>
                <div>Species gate Macro-F1: <strong>{benchmarks.audio.cv_metrics?.edge_cnn?.gate_cal?.macro_f1 ?? "—"}</strong></div>
                <div>CatMeows GroupKFold F1: <strong>{benchmarks.audio.cv_metrics?.edge_cnn?.cat_cal?.macro_f1 ?? "—"}</strong> (vs LGB {benchmarks.audio.cv_metrics?.lgb_baseline?.cat?.macro_f1 ?? "—"})</div>
                <div>Unseen ESC-50 OOD acc: <strong>{benchmarks.audio.external_ood_esc50_pet_acc ?? "—"}</strong></div>
                <div>ONNX size: <strong>{benchmarks.audio.size_mb?.fp32 ?? "—"} MB</strong></div>
              </div>
            ) : (
              <div style={{ fontSize: "0.83rem", color: "var(--ink-muted)" }}>Waiting for Notebook 01 artifacts...</div>
            )}
          </div>

          <div className="panel-tight">
            <div style={{ fontWeight: 700, fontSize: "0.92rem", marginBottom: 6 }}>Unified 3-head vision ONNX</div>
            {benchmarks.visionUnified ? (
              <div style={{ fontSize: "0.84rem", color: "var(--ink-muted)" }}>
                <div>3-Class Gate (unseen objects): <strong>{((benchmarks.visionUnified.cv_gate?.accuracy ?? 0) * 100).toFixed(1)}%</strong> (non-pet recall {((benchmarks.visionUnified.cv_gate?.nonpet_rejection_recall ?? 0) * 100).toFixed(1)}%)</div>
                <div>Deduped Emotion MLP F1: <strong>{benchmarks.visionUnified.cv_emotion?.mlp_macro_f1}</strong> (vs Linear {benchmarks.visionUnified.cv_emotion?.linear_macro_f1} · {benchmarks.visionUnified.cv_emotion?.near_dups_caught} dups caught)</div>
                <div>ALL 9,912 Pawpularity RMSE: <strong>{benchmarks.visionUnified.cv_pawpularity?.ridge_rmse}</strong> (gain -{benchmarks.visionUnified.cv_pawpularity?.gain_rmse})</div>
                <div>Single-pass ONNX size: <strong>{benchmarks.visionUnified.size_mb?.fp16 ?? benchmarks.visionUnified.size_mb?.fp32} MB</strong> (lossless FP16 weight-cast)</div>
              </div>
            ) : benchmarks.vision ? (
              <div style={{ fontSize: "0.84rem", color: "var(--ink-muted)" }}>
                <div>Backbone: <strong>{benchmarks.vision.backbone}</strong></div>
                <div>Deduped 5-fold Macro-F1: <strong>{benchmarks.vision.oof_metrics?.macro_f1 ?? "—"}</strong> (vs LGB {benchmarks.vision.baseline_lgb?.macro_f1 ?? "—"})</div>
                <div>Near-dups caught (dHash): <strong>{benchmarks.vision.dedup_stats?.near_dups_caught ?? "—"}</strong></div>
                <div>ONNX size: <strong>{benchmarks.vision.size_mb?.fp32 ?? "—"} MB</strong></div>
              </div>
            ) : (
              <div style={{ fontSize: "0.83rem", color: "var(--ink-muted)" }}>Waiting for Vision artifacts...</div>
            )}
          </div>

          <div className="panel-tight">
            <div style={{ fontWeight: 700, fontSize: "0.92rem", marginBottom: 6 }}>PetFinder urgency & anti-bot</div>
            {benchmarks.fundraising ? (
              <div style={{ fontSize: "0.84rem", color: "var(--ink-muted)" }}>
                <div>Shelter urgency ROC-AUC: <strong>{benchmarks.fundraising.shelter_urgency?.roc_auc ?? "—"}</strong> (PR-AUC {benchmarks.fundraising.shelter_urgency?.pr_auc ?? "—"})</div>
                <div>Profiles / Rescuers: <strong>{benchmarks.fundraising.shelter_urgency?.n_profiles?.toLocaleString()} / {benchmarks.fundraising.shelter_urgency?.unique_rescuers?.toLocaleString()}</strong></div>
                <div>Anti-bot ROC-AUC: <strong>{benchmarks.fundraising.anti_bot?.lgb_auc ?? "—"}</strong> (Recall {benchmarks.fundraising.anti_bot?.recall ?? "—"} @ FPR {benchmarks.fundraising.anti_bot?.human_fpr ?? "—"})</div>
                {benchmarks.shelterCv && (
                  <div style={{ marginTop: 4 }}>
                    Pixel Pawpularity RMSE: <strong>{benchmarks.shelterCv.cv_pawpularity_rmse}</strong> (vs {benchmarks.shelterCv.baseline_mean_rmse} base) · Cat/Dog Acc: <strong>{((benchmarks.shelterCv.cv_species_acc ?? 0) * 100).toFixed(1)}%</strong>
                  </div>
                )}
              </div>
            ) : (
              <div style={{ fontSize: "0.83rem", color: "var(--ink-muted)" }}>Waiting for Notebook 03 artifacts...</div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
