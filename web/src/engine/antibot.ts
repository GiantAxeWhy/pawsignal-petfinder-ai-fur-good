// Live browser-side Anti-Bot & Perceptual Hash (dHash) Guard.
// Protects Brand Sponsor-Matched donation pools from duplicate photo replay farms & scripted clicks.

export interface AntiBotSnapshot {
  dwellSec: number;
  interClickCv: number;
  dhashDupRatio: number;
  actionsPerMin: number;
  pointerEntropy: number;
  petGateConf: number;
  botRiskScore: number; // 0..1
  blocked: boolean;
  reason: string;
}

export class SessionAntiBotGuard {
  private startMs = performance.now();
  private actionTimes: number[] = [];
  private pointerAngles: number[] = [];
  private lastPointer: { x: number; y: number } | null = null;
  private seenHashes: string[] = [];
  private duplicateCount = 0;
  private totalUploads = 0;

  recordPointerMove(x: number, y: number): void {
    if (this.lastPointer) {
      const dx = x - this.lastPointer.x;
      const dy = y - this.lastPointer.y;
      if (dx * dx + dy * dy > 16) {
        const angle = Math.atan2(dy, dx);
        this.pointerAngles.push(angle);
        if (this.pointerAngles.length > 160) this.pointerAngles.shift();
      }
    }
    this.lastPointer = { x, y };
  }

  recordAction(): void {
    this.actionTimes.push(performance.now());
    if (this.actionTimes.length > 50) this.actionTimes.shift();
  }

  computeImageDHash(source: HTMLImageElement | HTMLCanvasElement): { hex: string; isNearDuplicate: boolean; minHamming: number } {
    const c = document.createElement("canvas");
    c.width = 9;
    c.height = 8;
    const ctx = c.getContext("2d")!;
    ctx.drawImage(source, 0, 0, 9, 8);
    const data = ctx.getImageData(0, 0, 9, 8).data;
    const gray = new Float32Array(72);
    for (let i = 0; i < 72; i++) {
      gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
    }
    let bits = "";
    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        bits += gray[row * 9 + col] < gray[row * 9 + col + 1] ? "1" : "0";
      }
    }
    let hex = "";
    for (let i = 0; i < 64; i += 4) {
      hex += parseInt(bits.slice(i, i + 4), 2).toString(16);
    }

    let minHamming = 64;
    for (const prev of this.seenHashes) {
      let dist = 0;
      for (let i = 0; i < 16; i++) {
        let xor = parseInt(hex[i], 16) ^ parseInt(prev[i], 16);
        while (xor) {
          dist += xor & 1;
          xor >>= 1;
        }
      }
      if (dist < minHamming) minHamming = dist;
    }

    const isNearDuplicate = this.seenHashes.length > 0 && minHamming <= 4;
    this.totalUploads += 1;
    if (isNearDuplicate) this.duplicateCount += 1;
    this.seenHashes.push(hex);
    if (this.seenHashes.length > 40) this.seenHashes.shift();
    return { hex, isNearDuplicate, minHamming };
  }

  evaluate(petGateConf: number, simulateBot = false): AntiBotSnapshot {
    if (simulateBot) {
      return {
        dwellSec: 1.4,
        interClickCv: 0.03,
        dhashDupRatio: 0.86,
        actionsPerMin: 28.5,
        pointerEntropy: 0.22,
        petGateConf: 0.91,
        botRiskScore: 0.96,
        blocked: true,
        reason: "Blocked: Scripted uniform click cadence (CV=0.03) + 86% perceptual dHash photo replay.",
      };
    }

    const dwellSec = Math.max(0.5, (performance.now() - this.startMs) / 1000);
    const actionsPerMin = (this.actionTimes.length / Math.max(dwellSec, 5)) * 60;

    // Inter-action interval CV
    let interClickCv = 0.65;
    if (this.actionTimes.length >= 3) {
      const diffs: number[] = [];
      for (let i = 1; i < this.actionTimes.length; i++) {
        diffs.push(this.actionTimes[i] - this.actionTimes[i - 1]);
      }
      const mean = diffs.reduce((a, b) => a + b, 0) / diffs.length;
      const sd = Math.sqrt(diffs.reduce((a, b) => a + (b - mean) ** 2, 0) / diffs.length);
      interClickCv = mean > 1e-3 ? sd / mean : 0.05;
    }

    // Shannon entropy of pointer movement angle bins (16 bins)
    let pointerEntropy = 2.8;
    if (this.pointerAngles.length >= 8) {
      const bins = new Array(16).fill(0);
      for (const a of this.pointerAngles) {
        const idx = Math.min(15, Math.max(0, Math.floor(((a + Math.PI) / (2 * Math.PI)) * 16)));
        bins[idx] += 1;
      }
      pointerEntropy = 0;
      for (const c of bins) {
        if (c > 0) {
          const p = c / this.pointerAngles.length;
          pointerEntropy -= p * Math.log2(p);
        }
      }
    }

    const dhashDupRatio = this.totalUploads > 1 ? this.duplicateCount / this.totalUploads : 0;

    // Interpretable risk score calibrated to Notebook 03 anti-bot operating point (human FPR < 0.5%)
    let logit = -3.2;
    if (dwellSec < 3.0) logit += 1.6;
    if (interClickCv < 0.12 && this.actionTimes.length >= 4) logit += 2.4;
    if (dhashDupRatio > 0.5) logit += 2.8 * dhashDupRatio;
    if (actionsPerMin > 16) logit += 2.1;
    if (pointerEntropy < 0.8 && this.pointerAngles.length >= 8) logit += 1.9;
    if (petGateConf < 0.25) logit += 1.8;

    const botRiskScore = 1 / (1 + Math.exp(-logit));
    const blocked = botRiskScore >= 0.72;
    let reason = "Verified organic session (natural dwell, pointer entropy, and unique pet media).";
    if (blocked) {
      if (dhashDupRatio > 0.5) reason = "Flagged: Repeated near-duplicate image uploads detected via 64-bit dHash.";
      else if (petGateConf < 0.25) reason = "Flagged: Uploaded media failed cat/dog verification gate.";
      else reason = "Flagged: Automated click velocity or headless interaction pattern.";
    }

    return {
      dwellSec: Number(dwellSec.toFixed(1)),
      interClickCv: Number(interClickCv.toFixed(2)),
      dhashDupRatio: Number(dhashDupRatio.toFixed(2)),
      actionsPerMin: Number(actionsPerMin.toFixed(1)),
      pointerEntropy: Number(pointerEntropy.toFixed(2)),
      petGateConf: Number(petGateConf.toFixed(2)),
      botRiskScore: Number(botRiskScore.toFixed(3)),
      blocked,
      reason,
    };
  }
}
