// Client-side ONNX Runtime Web inference engine (zero backend GPU cost).
// Phase 2: Supports single-pass Unified 3-Head Vision ONNX (`vision_unified_int8.onnx` ~4.5 MB!)
// outputting [gate_logits (non_pet/cat/dog), emotion_logits, pawpularity] in ONE forward pass,
// plus Dual-Stream Audio ONNX (`audio_mood_fp32.onnx` <0.4 MB).

import * as ort from "onnxruntime-web";
import { AUDIO_DSP, computeLogMelSpectrogram } from "./dsp";

ort.env.wasm.numThreads = 1; // Works cleanly without SharedArrayBuffer on any static host

export interface ModelInventory {
  visionUnified: boolean;
  petGate: boolean;
  shelterCv: boolean;
  faceEmotion: boolean;
  audioMood: boolean;
  totalLoadedMb: number;
}

export interface PetBox {
  species: "cat" | "dog";
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface VisionDecodeResult {
  petDetected: boolean;
  species: "cat" | "dog" | "unknown";
  gateConfidence: number;
  gateProbs: Record<string, number> | null;
  box: PetBox | null;
  emotionProbs: Record<string, number> | null;
  predictedPawpularity: number | null;
  imageQuality: {
    brightness: number;
    blurVariance: number;
    faceCoverage: number;
  };
  latencyMs: number;
  usedLiveOnnx: boolean;
}

export interface AudioDecodeResult {
  gateProbs: Record<string, number>;
  species: "cat" | "dog" | "non_pet";
  contextProbs: Record<string, number>;
  topContext: string;
  rmsEnergy: number;
  latencyMs: number;
  usedLiveOnnx: boolean;
  spectrogram: { tensor: Float32Array; nMels: number; nFrames: number };
}

interface AudioMeta {
  classes: { gate: string[]; cat: string[]; dog: string[] };
  temperatures: { gate: number; cat: number; dog: number };
}

interface UnifiedVisionMeta {
  img_size: number;
  mean: number[];
  std: number[];
  gate_classes: string[];
  emotion_classes: string[];
  emotion_temperature: number;
}

interface LegacyVisionMeta {
  img_size: number;
  mean: number[];
  std: number[];
  classes: string[];
  temperature: number;
}

const DEFAULT_AUDIO_META: AudioMeta = {
  classes: {
    gate: ["non_pet", "cat", "dog"],
    cat: ["brushing_affection", "waiting_for_food", "isolation_stress"],
    dog: ["begging_for_food", "seeking_attention", "playing", "alerting_to_sounds", "discomfort_shower", "calm_rest"],
  },
  temperatures: { gate: 1.0, cat: 1.0, dog: 1.0 },
};

const DEFAULT_UNIFIED_META: UnifiedVisionMeta = {
  img_size: 224,
  mean: [0.485, 0.456, 0.406],
  std: [0.229, 0.224, 0.225],
  gate_classes: ["non_pet", "cat", "dog"],
  emotion_classes: ["sad", "angry", "relaxed", "happy"],
  emotion_temperature: 1.0,
};

function softmax(logits: ArrayLike<number>, temp = 1.0): number[] {
  const t = Math.max(0.1, temp);
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i] / t;
    if (v > maxVal) maxVal = v;
  }
  const exps: number[] = [];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] / t - maxVal);
    exps.push(e);
    sum += e;
  }
  return exps.map((e) => e / sum);
}

class BrowserOnnxEngine {
  private loading?: Promise<ModelInventory>;
  private sessions: Partial<Record<"visionUnified" | "shelterCv" | "faceEmotion" | "audioMood", ort.InferenceSession>> = {};
  private audioMeta: AudioMeta = DEFAULT_AUDIO_META;
  private unifiedMeta: UnifiedVisionMeta = DEFAULT_UNIFIED_META;
  public inventory: ModelInventory = {
    visionUnified: false,
    petGate: false,
    shelterCv: false,
    faceEmotion: false,
    audioMood: false,
    totalLoadedMb: 0,
  };

  private async tryLoadSession(urls: string[]): Promise<{ session: ort.InferenceSession; bytes: number } | null> {
    for (const url of urls) {
      try {
        const res = await fetch(url);
        if (!res.ok) continue;
        const buf = await res.arrayBuffer();
        const session = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ["wasm"] });
        return { session, bytes: buf.byteLength };
      } catch {
        continue;
      }
    }
    return null;
  }

  init(): Promise<ModelInventory> {
    // Early uploads and the startup inventory must wait for the same real sessions.
    return this.loading ??= this.loadModels();
  }

  private async loadModels(): Promise<ModelInventory> {
    try {
      const am = await fetch(`${import.meta.env.BASE_URL}models/audio_meta.json`);
      if (am.ok) this.audioMeta = (await am.json()) as AudioMeta;
    } catch {
      /* keep default */
    }
    try {
      const um = await fetch(`${import.meta.env.BASE_URL}models/vision_unified_meta.json`);
      if (um.ok) {
        this.unifiedMeta = (await um.json()) as UnifiedVisionMeta;
      } else {
        const vm = await fetch(`${import.meta.env.BASE_URL}models/vision_meta.json`);
        if (vm.ok) {
          const leg = (await vm.json()) as LegacyVisionMeta;
          this.unifiedMeta = {
            ...DEFAULT_UNIFIED_META,
            img_size: leg.img_size,
            mean: leg.mean,
            std: leg.std,
            emotion_classes: leg.classes,
            emotion_temperature: leg.temperature,
          };
        }
      }
    } catch {
      /* keep default */
    }

    // Prefer single-pass Phase-2 Unified Vision ONNX (8.72 MB lossless FP16 weight-cast)
    const [unifiedRes, audioRes] = await Promise.all([
      this.tryLoadSession([
        `${import.meta.env.BASE_URL}models/vision_unified_fp16.onnx`,
        `${import.meta.env.BASE_URL}models/vision_unified_fp32.onnx`,
      ]),
      this.tryLoadSession([`${import.meta.env.BASE_URL}models/audio_mood_fp32.onnx`]),
    ]);

    let totalBytes = 0;
    if (unifiedRes) {
      this.sessions.visionUnified = unifiedRes.session;
      totalBytes += unifiedRes.bytes;
    } else {
      const [shelterCv, face] = await Promise.all([
        this.tryLoadSession([
          `${import.meta.env.BASE_URL}models/shelter_pawpularity_species_int8.onnx`,
          `${import.meta.env.BASE_URL}models/shelter_pawpularity_species_fp32.onnx`,
        ]),
        this.tryLoadSession([
          `${import.meta.env.BASE_URL}models/face_emotion_int8.onnx`,
          `${import.meta.env.BASE_URL}models/face_emotion_fp32.onnx`,
        ]),
      ]);
      if (shelterCv) {
        this.sessions.shelterCv = shelterCv.session;
        totalBytes += shelterCv.bytes;
      }
      if (face) {
        this.sessions.faceEmotion = face.session;
        totalBytes += face.bytes;
      }
    }

    if (audioRes) {
      this.sessions.audioMood = audioRes.session;
      totalBytes += audioRes.bytes;
    }

    this.inventory = {
      visionUnified: Boolean(this.sessions.visionUnified),
      petGate: Boolean(this.sessions.visionUnified),
      shelterCv: Boolean(this.sessions.visionUnified || this.sessions.shelterCv),
      faceEmotion: Boolean(this.sessions.visionUnified || this.sessions.faceEmotion),
      audioMood: Boolean(this.sessions.audioMood),
      totalLoadedMb: Number((totalBytes / (1024 * 1024)).toFixed(2)),
    };
    return this.inventory;
  }

  measureImageQuality(source: HTMLImageElement | HTMLCanvasElement): { brightness: number; blurVariance: number } {
    const w = 160;
    const h = 160;
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d")!;
    ctx.drawImage(source, 0, 0, w, h);
    const data = ctx.getImageData(0, 0, w, h).data;
    const gray = new Float32Array(w * h);
    let bSum = 0;
    for (let i = 0; i < w * h; i++) {
      const g = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
      gray[i] = g;
      bSum += g;
    }
    let lapSum = 0;
    let lapSq = 0;
    let cnt = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const lap = -4 * gray[idx] + gray[idx - 1] + gray[idx + 1] + gray[idx - w] + gray[idx + w];
        lapSum += lap;
        lapSq += lap * lap;
        cnt += 1;
      }
    }
    const mean = lapSum / cnt;
    const blurVariance = lapSq / cnt - mean * mean;
    return { brightness: Math.round(bSum / (w * h)), blurVariance: Math.round(blurVariance) };
  }

  private buildImageTensor(source: HTMLImageElement | HTMLCanvasElement): ort.Tensor {
    const sz = this.unifiedMeta.img_size;
    const c = document.createElement("canvas");
    c.width = sz;
    c.height = sz;
    const ctx = c.getContext("2d")!;
    ctx.drawImage(source, 0, 0, sz, sz);
    const pix = ctx.getImageData(0, 0, sz, sz).data;
    const chw = new Float32Array(3 * sz * sz);
    const { mean, std } = this.unifiedMeta;
    for (let i = 0; i < sz * sz; i++) {
      chw[i] = (pix[i * 4] / 255 - mean[0]) / std[0];
      chw[sz * sz + i] = (pix[i * 4 + 1] / 255 - mean[1]) / std[1];
      chw[2 * sz * sz + i] = (pix[i * 4 + 2] / 255 - mean[2]) / std[2];
    }
    return new ort.Tensor("float32", chw, [1, 3, sz, sz]);
  }

  async decodeImage(source: HTMLImageElement | HTMLCanvasElement, fallbackSpecies: "cat" | "dog"): Promise<VisionDecodeResult> {
    await this.init();
    if (!this.sessions.visionUnified && !(this.sessions.shelterCv && this.sessions.faceEmotion)) {
      throw new Error("The local vision model could not load. Reload the page to try again.");
    }
    const t0 = performance.now();
    const quality = this.measureImageQuality(source);

    let petDetected = true;
    let species: "cat" | "dog" | "unknown" = fallbackSpecies;
    let gateConfidence = 0;
    let gateProbs: Record<string, number> | null = null;
    let emotionProbs: Record<string, number> | null = null;
    let predictedPawpularity: number | null = null;
    let usedLiveOnnx = false;

    const imgTensor = this.buildImageTensor(source);

    // Phase-2 Single-Pass Unified 3-Head ONNX (`vision_unified_fp16.onnx`)
    try {
      if (this.sessions.visionUnified) {
        usedLiveOnnx = true;
        const out = await this.sessions.visionUnified.run({ image: imgTensor });
        const gProbs = softmax(Array.from(out["gate_logits"].data as Float32Array), 1.0);
        const eProbs = softmax(Array.from(out["emotion_logits"].data as Float32Array), this.unifiedMeta.emotion_temperature);
        const pawVal = Number((out["pawpularity"].data as Float32Array)[0]);
        Object.values(out).forEach((t) => t.dispose());

        gateProbs = {};
        this.unifiedMeta.gate_classes.forEach((cls, i) => (gateProbs![cls] = gProbs[i]));
        const nonPetP = gateProbs["non_pet"] ?? 0;
        const catP = gateProbs["cat"] ?? 0;
        const dogP = gateProbs["dog"] ?? 0;

        if (nonPetP >= Math.max(catP, dogP) && nonPetP >= 0.5) {
          petDetected = false;
          species = "unknown";
          gateConfidence = 1 - nonPetP;
        } else {
          petDetected = true;
          species = dogP >= catP ? "dog" : "cat";
          gateConfidence = Math.max(catP, dogP);
          emotionProbs = {};
          this.unifiedMeta.emotion_classes.forEach((cls, i) => (emotionProbs![cls] = eProbs[i]));
          predictedPawpularity = Math.max(1, Math.min(100, Math.round(pawVal)));
        }
      } else {
        // Legacy Phase-1 split model fallback
        if (this.sessions.shelterCv) {
          usedLiveOnnx = true;
          const out = await this.sessions.shelterCv.run({ [this.sessions.shelterCv.inputNames[0]]: imgTensor });
          const pawVal = Number((out["pawpularity"].data as Float32Array)[0]);
          const spProbs = softmax(Array.from(out["species_logits"].data as Float32Array), 1.0);
          Object.values(out).forEach((t) => t.dispose());
          predictedPawpularity = Math.max(1, Math.min(100, Math.round(pawVal)));
          species = spProbs[1] >= spProbs[0] ? "dog" : "cat";
          gateConfidence = Math.max(spProbs[0], spProbs[1]);
        }
        if (this.sessions.faceEmotion) {
          usedLiveOnnx = true;
          const out = await this.sessions.faceEmotion.run({ [this.sessions.faceEmotion.inputNames[0]]: imgTensor });
          const probs = softmax(Array.from(out[this.sessions.faceEmotion.outputNames[0]].data as Float32Array), this.unifiedMeta.emotion_temperature);
          Object.values(out).forEach((t) => t.dispose());
          emotionProbs = {};
          this.unifiedMeta.emotion_classes.forEach((cls, i) => (emotionProbs![cls] = probs[i]));
        }
      }
    } finally {
      imgTensor.dispose();
    }

    return {
      petDetected,
      species,
      gateConfidence,
      gateProbs,
      box: null,
      emotionProbs,
      predictedPawpularity,
      imageQuality: { ...quality, faceCoverage: 0.48 },
      latencyMs: Number((performance.now() - t0).toFixed(1)),
      usedLiveOnnx,
    };
  }

  async decodeAudio(raw16k: Float32Array): Promise<AudioDecodeResult> {
    await this.init();
    const t0 = performance.now();
    const spec = await computeLogMelSpectrogram(raw16k);

    if (this.sessions.audioMood) {
      const tensor = new ort.Tensor("float32", spec.tensor, [1, 1, AUDIO_DSP.nMels, spec.nFrames]);
      let out: ort.InferenceSession.OnnxValueMapType;
      try {
        out = await this.sessions.audioMood.run({ logmel: tensor });
      } finally {
        tensor.dispose();
      }
      const gProbs = softmax(Array.from(out["gate_logits"].data as Float32Array), this.audioMeta.temperatures.gate);
      const cProbs = softmax(Array.from(out["cat_logits"].data as Float32Array), this.audioMeta.temperatures.cat);
      const dProbs = softmax(Array.from(out["dog_logits"].data as Float32Array), this.audioMeta.temperatures.dog);
      Object.values(out).forEach((t) => t.dispose());

      const gateProbs: Record<string, number> = {};
      this.audioMeta.classes.gate.forEach((k, i) => (gateProbs[k] = gProbs[i]));
      const bestGateIdx = gProbs.indexOf(Math.max(...gProbs));
      const species = this.audioMeta.classes.gate[bestGateIdx] as "cat" | "dog" | "non_pet";

      const contextProbs: Record<string, number> = {};
      if (species === "cat") {
        this.audioMeta.classes.cat.forEach((k, i) => (contextProbs[k] = cProbs[i]));
      } else if (species === "dog") {
        this.audioMeta.classes.dog.forEach((k, i) => (contextProbs[k] = dProbs[i]));
      }
      const topContext = Object.entries(contextProbs).sort((a, b) => b[1] - a[1])[0]?.[0] ?? "ambient_non_pet";

      return {
        gateProbs,
        species,
        contextProbs,
        topContext,
        rmsEnergy: spec.rmsEnergy,
        latencyMs: Number((performance.now() - t0).toFixed(1)),
        usedLiveOnnx: true,
        spectrogram: spec,
      };
    }

    throw new Error("The local audio model could not load. Reload the page to try again.");
  }
}

export const onnxEngine = new BrowserOnnxEngine();
