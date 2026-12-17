import React, { useRef, useState } from "react";
import { CheckCircle2, AlertTriangle, Upload } from "lucide-react";
import { onnxEngine, type VisionDecodeResult } from "../engine/onnxEngine";
import { auditShelterPhoto, type ShelterPhotoAudit } from "../engine/fusion";

export const ShelterMode: React.FC = () => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [vision, setVision] = useState<VisionDecodeResult | null>(null);
  const [audit, setAudit] = useState<ShelterPhotoAudit | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setError(null);
    setAudit(null);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    const img = new Image();
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Invalid image"));
      img.src = url;
    });
    const res = await onnxEngine.decodeImage(img, "dog");
    setVision(res);
    setAudit(auditShelterPhoto(res));
  };

  return (
    <div className="studio-grid">
      <section className="panel">
        <div className="stage-header">
          <div>
            <h2 className="stage-title">Shelter companion mode (PetFinder.my rescuer plugin)</h2>
            <div style={{ fontSize: "0.86rem", color: "var(--ink-muted)" }}>
              Reuses the exact same browser models to score rescue photos against PetFinder Pawpularity signals and flag high-stress animals for priority medical fundraising.
            </div>
          </div>
          <button className="btn btn-primary" type="button" onClick={() => inputRef.current?.click()}>
            <Upload size={16} /> Audit shelter photo
          </button>
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleFile(f).catch((err) => setError(err.message));
            }}
          />
        </div>

        {error && <p role="alert" className="notice-banner notice-warn">{error}</p>}
        <div className={`dropzone ${previewUrl ? "has-media" : ""}`}>
          {previewUrl ? (
            <img src={previewUrl} alt="Shelter pet preview" className="specimen-canvas" />
          ) : (
            <div style={{ maxWidth: 420 }}>
              <div style={{ fontWeight: 600, marginBottom: 6 }}>Upload a stray or shelter intake photo</div>
              <div style={{ fontSize: "0.85rem", color: "var(--ink-muted)" }}>
                Evaluates sharpness, dark-coat lighting risk, subject framing coverage, and emotional stress indicators locally with zero hosting cost for shelters.
              </div>
            </div>
          )}
        </div>
      </section>

      <aside className="panel">
        <h2 className="stage-title">Pawpularity & welfare checklist</h2>
        {!audit || !vision ? (
          <p style={{ fontSize: "0.9rem", color: "var(--ink-muted)", marginTop: 8 }}>
            Upload a rescue photo to inspect estimated Pawpularity score, actionable photo fixes, and auto-generated fundraising tags.
          </p>
        ) : (
          <div style={{ marginTop: 12 }}>
            <div className="grid-2">
              <div className="panel-tight">
                <div className="metric-label">Estimated Pawpularity</div>
                <div className="metric-val">{audit.estimatedPawpularity} / 100</div>
              </div>
              <div className="panel-tight">
                <div className="metric-label">Recoverable lift</div>
                <div className="metric-val" style={{ color: "var(--emerald)" }}>
                  +{audit.potentialUplift} pts
                </div>
              </div>
            </div>

            <div className="notice-banner notice-ok" style={{ fontWeight: 600 }}>
              {audit.suggestedTag}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 10, marginTop: 14 }}>
              {audit.flags.map((f) => (
                <div key={f.name} className="panel-tight" style={{ display: "flex", justifyContent: "space-between", gap: 12 }}>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: "0.9rem" }}>
                      {f.status === "good" ? (
                        <CheckCircle2 size={15} color="#1e6b52" style={{ verticalAlign: "-2px", marginRight: 6 }} />
                      ) : (
                        <AlertTriangle size={15} color="#c76b08" style={{ verticalAlign: "-2px", marginRight: 6 }} />
                      )}
                      {f.name}
                    </div>
                    <div style={{ fontSize: "0.82rem", color: "var(--ink-muted)" }}>{f.detail}</div>
                  </div>
                  <div style={{ fontWeight: 700, fontSize: "0.82rem", whiteSpace: "nowrap" }}>{f.delta}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </aside>
    </div>
  );
};
