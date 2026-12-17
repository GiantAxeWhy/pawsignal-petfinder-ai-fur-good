import React, { useEffect, useMemo, useState } from "react";
import { Cpu } from "lucide-react";
import { DecodeStudio } from "./components/DecodeStudio";
import { ShelterMode } from "./components/ShelterMode";
import { ImpactEconomics } from "./components/ImpactEconomics";
import { onnxEngine, type ModelInventory } from "./engine/onnxEngine";
import { loadShelterCatalog, type ShelterPet } from "./engine/fundraising";
import { SessionAntiBotGuard } from "./engine/antibot";

type TabKey = "decode" | "shelter" | "economics";

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabKey>("decode");
  const [inventory, setInventory] = useState<ModelInventory | null>(null);
  const [catalog, setCatalog] = useState<ShelterPet[]>([]);
  const [sessionRaisedRm, setSessionRaisedRm] = useState(0);
  const [sessionActions, setSessionActions] = useState(0);

  const guard = useMemo(() => new SessionAntiBotGuard(), []);

  useEffect(() => {
    void onnxEngine.init().then(setInventory);
    void loadShelterCatalog().then(setCatalog);

    const onMove = (e: PointerEvent) => guard.recordPointerMove(e.clientX, e.clientY);
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => window.removeEventListener("pointermove", onMove);
  }, [guard]);

  const loadedCount = inventory
    ? (inventory.visionUnified ? 1 : [inventory.shelterCv, inventory.faceEmotion].filter(Boolean).length) +
      (inventory.audioMood ? 1 : 0)
    : 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1 className="brand-name">PawSignal</h1>
          <span className="brand-sub">Cat & dog mood decoder for PetFinder.my fundraising</span>
        </div>

        <nav className="nav-tabs" aria-label="Workspace modes">
          <button type="button" className={`nav-tab ${tab === "decode" ? "active" : ""}`} onClick={() => setTab("decode")}>
            Decode pet
          </button>
          <button type="button" className={`nav-tab ${tab === "shelter" ? "active" : ""}`} onClick={() => setTab("shelter")}>
            Shelter mode
          </button>
          <button
            type="button"
            className={`nav-tab ${tab === "economics" ? "active" : ""}`}
            onClick={() => setTab("economics")}
          >
            Impact & economics
          </button>
        </nav>

        <div className="runtime-pill">
          <Cpu size={14} />
          {loadedCount > 0
            ? `${loadedCount} ONNX (${inventory?.totalLoadedMb ? `${inventory.totalLoadedMb} MB · ` : ""}$0 server)`
            : "Local WASM runtime ready"}
        </div>
      </header>

      <main>
        <div style={{ display: tab === "decode" ? "block" : "none" }}>
          <DecodeStudio
            catalog={catalog}
            guard={guard}
            onFundRaised={(rm) => {
              setSessionRaisedRm((v) => v + rm);
              setSessionActions((c) => c + 1);
            }}
          />
        </div>
        <div style={{ display: tab === "shelter" ? "block" : "none" }}>
          <ShelterMode />
        </div>
        <div style={{ display: tab === "economics" ? "block" : "none" }}>
          <ImpactEconomics sessionRaisedRm={sessionRaisedRm} sessionActions={sessionActions} />
        </div>
      </main>
    </div>
  );
};
