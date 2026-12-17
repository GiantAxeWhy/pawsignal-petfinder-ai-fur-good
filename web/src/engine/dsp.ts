// Browser-identical DSP contract matching Notebook 01 (Python librosa.filters.mel).
// Contract: sr=16000, duration=3.0s (48000 samples), n_fft=512, win_length=400,
// hop_length=320, n_mels=64, fmin=50, fmax=7600, log1p(10 * mel), per-clip z-score.

export const AUDIO_DSP = {
  sr: 16000,
  numSamples: 48000,
  nFft: 512,
  winLength: 400,
  hopLength: 320,
  nMels: 64,
  nFrames: 151,
  fmin: 50,
  fmax: 7600,
  logScale: 10.0,
} as const;

let cachedFilterbank: Float32Array[] | null = null;

function hzToMelHtk(hz: number): number {
  return 2595.0 * Math.log10(1.0 + hz / 700.0);
}

function melToHzHtk(mel: number): number {
  return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
}

function buildAnalyticMelFilterbank(): Float32Array[] {
  const { sr, nFft, nMels, fmin, fmax } = AUDIO_DSP;
  const nFreqs = nFft / 2 + 1;
  const melMin = hzToMelHtk(fmin);
  const melMax = hzToMelHtk(fmax);
  const melPoints: number[] = [];
  for (let i = 0; i < nMels + 2; i++) {
    melPoints.push(melToHzHtk(melMin + ((melMax - melMin) * i) / (nMels + 1)));
  }
  const fftFreqs = new Float32Array(nFreqs);
  for (let k = 0; k < nFreqs; k++) {
    fftFreqs[k] = (k * sr) / nFft;
  }

  const fb: Float32Array[] = [];
  for (let m = 0; m < nMels; m++) {
    const row = new Float32Array(nFreqs);
    const fLeft = melPoints[m];
    const fCenter = melPoints[m + 1];
    const fRight = melPoints[m + 2];
    const enorm = 2.0 / Math.max(1e-6, fRight - fLeft); // Slaney area normalization
    for (let k = 0; k < nFreqs; k++) {
      const f = fftFreqs[k];
      const lower = (f - fLeft) / Math.max(1e-6, fCenter - fLeft);
      const upper = (fRight - f) / Math.max(1e-6, fRight - fCenter);
      row[k] = Math.max(0, Math.min(lower, upper)) * enorm;
    }
    fb.push(row);
  }
  return fb;
}

export async function getMelFilterbank(): Promise<Float32Array[]> {
  if (cachedFilterbank) return cachedFilterbank;
  try {
    const res = await fetch(`${import.meta.env.BASE_URL}models/mel_filterbank.json`);
    if (res.ok) {
      const json = (await res.json()) as { matrix: number[][] };
      if (Array.isArray(json.matrix) && json.matrix.length === AUDIO_DSP.nMels) {
        cachedFilterbank = json.matrix.map((r) => Float32Array.from(r));
        return cachedFilterbank;
      }
    }
  } catch {
    // Fallback to analytic HTK-Slaney filterbank matching librosa
  }
  cachedFilterbank = buildAnalyticMelFilterbank();
  return cachedFilterbank;
}

// Iterative Radix-2 Cooley-Tukey FFT (length 512)
function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < len / 2; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + len / 2] * wRe - im[i + j + len / 2] * wIm;
        const vIm = re[i + j + len / 2] * wIm + im[i + j + len / 2] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + len / 2] = uRe - vRe;
        im[i + j + len / 2] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
}

export async function decodeAudioTo16kMono(fileOrBlob: Blob): Promise<Float32Array> {
  const arrBuf = await fileOrBlob.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  const decoded = await ctx.decodeAudioData(arrBuf).finally(() => ctx.close());
  const targetLen = Math.max(1, Math.round(decoded.duration * AUDIO_DSP.sr));
  const offline = new OfflineAudioContext(1, targetLen, AUDIO_DSP.sr);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  return rendered.getChannelData(0);
}

// Keep just the peak envelope of the full VAD timeline, not the cropped model input.
export function waveformPeaks(samples: Float32Array, count = 96): number[] {
  const peaks = Array<number>(count).fill(0);
  for (let i = 0; i < samples.length; i++) {
    const bin = Math.floor((i * count) / samples.length);
    peaks[bin] = Math.max(peaks[bin], Math.abs(samples[i]));
  }
  return peaks;
}

export function drawWaveform(
  ctx: CanvasRenderingContext2D,
  peaks: number[],
  x: number,
  y: number,
  width: number,
  height: number,
  selection?: { start: number; end: number },
) {
  const step = width / peaks.length;
  const scale = height / Math.max(0.001, ...peaks);
  const mid = y + height / 2;
  ctx.fillStyle = "#518377";
  ctx.fillRect(x, mid - 1, width, 2);
  peaks.forEach((peak, i) => {
    const active = !selection || (i + 1 > selection.start * peaks.length && i < selection.end * peaks.length);
    ctx.fillStyle = active ? "#82f5d4" : "#417366";
    const h = peak * scale;
    ctx.fillRect(x + (i + 0.18) * step, mid - h / 2, step * 0.64, h);
  });
}

export function normalizeAndCropAudio(samples: Float32Array): Float32Array {
  const { numSamples } = AUDIO_DSP;
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = Math.abs(samples[i]);
    if (v > peak) peak = v;
  }
  const norm = new Float32Array(samples.length);
  if (peak > 1e-6) {
    for (let i = 0; i < samples.length; i++) norm[i] = samples[i] / peak;
  }

  const out = new Float32Array(numSamples);
  if (norm.length > numSamples) {
    const step = 1600;
    let bestStart = 0;
    let bestEnergy = -1;
    for (let start = 0; start <= norm.length - numSamples; start += step) {
      let e = 0;
      for (let j = 0; j < numSamples; j += 8) {
        const s = norm[start + j];
        e += s * s;
      }
      if (e > bestEnergy) {
        bestEnergy = e;
        bestStart = start;
      }
    }
    out.set(norm.subarray(bestStart, bestStart + numSamples));
  } else {
    const padLeft = Math.floor((numSamples - norm.length) / 2);
    out.set(norm, padLeft);
  }
  return out;
}

export async function computeLogMelSpectrogram(
  rawSamples: Float32Array
): Promise<{ tensor: Float32Array; nMels: number; nFrames: number; rmsEnergy: number }> {
  const y = normalizeAndCropAudio(rawSamples);
  const fb = await getMelFilterbank();
  const { nFft, winLength, hopLength, nMels, logScale } = AUDIO_DSP;
  const nFreqs = nFft / 2 + 1;

  // Match librosa center=True padding (n_fft // 2 on each side)
  const pad = nFft / 2;
  const padded = new Float32Array(y.length + 2 * pad);
  padded.set(y, pad);

  // Periodic Hann window centered in n_fft frame
  const win = new Float32Array(nFft);
  const winOffset = Math.floor((nFft - winLength) / 2);
  for (let i = 0; i < winLength; i++) {
    win[winOffset + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / winLength);
  }

  const nFrames = Math.floor((padded.length - nFft) / hopLength) + 1;
  const logMel = new Float32Array(nMels * nFrames);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const power = new Float32Array(nFreqs);

  for (let t = 0; t < nFrames; t++) {
    const start = t * hopLength;
    for (let i = 0; i < nFft; i++) {
      re[i] = padded[start + i] * win[i];
      im[i] = 0;
    }
    fftRadix2(re, im);
    for (let k = 0; k < nFreqs; k++) {
      power[k] = re[k] * re[k] + im[k] * im[k];
    }
    for (let m = 0; m < nMels; m++) {
      const row = fb[m];
      let sum = 0;
      for (let k = 0; k < nFreqs; k++) sum += row[k] * power[k];
      logMel[m * nFrames + t] = Math.log1p(logScale * sum);
    }
  }

  let mean = 0;
  for (let i = 0; i < logMel.length; i++) mean += logMel[i];
  mean /= logMel.length;
  let variance = 0;
  for (let i = 0; i < logMel.length; i++) {
    const d = logMel[i] - mean;
    variance += d * d;
  }
  const std = Math.sqrt(variance / logMel.length) + 1e-6;
  for (let i = 0; i < logMel.length; i++) {
    logMel[i] = (logMel[i] - mean) / std;
  }

  let rms = 0;
  for (let i = 0; i < y.length; i++) rms += y[i] * y[i];
  rms = Math.sqrt(rms / y.length);

  return { tensor: logMel, nMels, nFrames, rmsEnergy: rms };
}

export interface VocalBurst {
  index: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  peakAmp: number;
  gapFromPrevSec: number | null;
}

export interface VocalBurstAnalysis {
  bursts: VocalBurst[];
  totalDurationSec: number;
  pacingTrend: "accelerating" | "calming" | "steady" | "single" | "none";
  pacingSummary: string;
}

export function detectVocalBursts(samples: Float32Array, sr: number = AUDIO_DSP.sr): VocalBurstAnalysis {
  const totalDurationSec = Number((samples.length / sr).toFixed(2));
  const frameSize = Math.round(sr * 0.025); // 25ms frames
  const hop = Math.round(sr * 0.01); // 10ms hop
  if (samples.length < frameSize) {
    return { bursts: [], totalDurationSec, pacingTrend: "none", pacingSummary: "Clip too short for multi-burst pacing analysis." };
  }

  let peakGlobal = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peakGlobal) peakGlobal = a;
  }
  if (peakGlobal < 1e-4) {
    return { bursts: [], totalDurationSec, pacingTrend: "none", pacingSummary: "Near-silent audio detected." };
  }

  const nFrames = Math.floor((samples.length - frameSize) / hop) + 1;
  const rmsArr = new Float32Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    let sumSq = 0;
    for (let j = 0; j < frameSize; j++) {
      const v = samples[start + j] / peakGlobal;
      sumSq += v * v;
    }
    rmsArr[f] = Math.sqrt(sumSq / frameSize);
  }

  // Adaptive energy threshold (noise floor median + margin)
  const sorted = Array.from(rmsArr).sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length * 0.45)] ?? 0.02;
  const p95 = sorted[Math.floor(sorted.length * 0.95)] ?? 0.25;
  const threshold = Math.max(0.08, median + 0.22 * (p95 - median));

  const rawSegments: { startF: number; endF: number; peak: number }[] = [];
  let inSeg = false;
  let segStart = 0;
  let segPeak = 0;
  for (let f = 0; f < nFrames; f++) {
    if (rmsArr[f] >= threshold) {
      if (!inSeg) {
        inSeg = true;
        segStart = f;
        segPeak = rmsArr[f];
      } else if (rmsArr[f] > segPeak) {
        segPeak = rmsArr[f];
      }
    } else if (inSeg) {
      rawSegments.push({ startF: segStart, endF: f, peak: segPeak });
      inSeg = false;
    }
  }
  if (inSeg) rawSegments.push({ startF: segStart, endF: nFrames - 1, peak: segPeak });

  // Merge tiny gaps (< 140ms) and discard micro-clicks (< 110ms)
  const merged: { startF: number; endF: number; peak: number }[] = [];
  const maxGapFrames = 14;
  const minDurFrames = 11;
  for (const seg of rawSegments) {
    const prev = merged[merged.length - 1];
    if (prev && seg.startF - prev.endF <= maxGapFrames) {
      prev.endF = seg.endF;
      prev.peak = Math.max(prev.peak, seg.peak);
    } else {
      merged.push({ ...seg });
    }
  }

  const clean = merged.filter((s) => s.endF - s.startF >= minDurFrames).slice(0, 6);
  const bursts: VocalBurst[] = clean.map((s, idx) => {
    const startSec = Number(((s.startF * hop) / sr).toFixed(2));
    const endSec = Number(((s.endF * hop + frameSize) / sr).toFixed(2));
    const prevEnd = idx > 0 ? Number(((clean[idx - 1].endF * hop + frameSize) / sr).toFixed(2)) : null;
    return {
      index: idx + 1,
      startSec,
      endSec,
      durationSec: Number(Math.max(0.1, endSec - startSec).toFixed(2)),
      peakAmp: Number(s.peak.toFixed(2)),
      gapFromPrevSec: prevEnd !== null ? Number(Math.max(0, startSec - prevEnd).toFixed(2)) : null,
    };
  });

  if (bursts.length === 0) {
    return { bursts: [], totalDurationSec, pacingTrend: "none", pacingSummary: "No distinct vocal bursts stood out above background noise." };
  }
  if (bursts.length === 1) {
    return {
      bursts,
      totalDurationSec,
      pacingTrend: "single",
      pacingSummary: `Single vocalization detected (${bursts[0].durationSec.toFixed(2)}s).`,
    };
  }

  const firstDur = bursts[0].durationSec;
  const lastDur = bursts[bursts.length - 1].durationSec;
  if (lastDur <= firstDur * 0.78) {
    return {
      bursts,
      totalDurationSec,
      pacingTrend: "accelerating",
      pacingSummary: `Calls getting shorter (${firstDur.toFixed(2)}s → ${lastDur.toFixed(2)}s across ${bursts.length} bursts) — rising impatience or urgency.`,
    };
  }
  if (lastDur >= firstDur * 1.25) {
    return {
      bursts,
      totalDurationSec,
      pacingTrend: "calming",
      pacingSummary: `Calls lengthening (${firstDur.toFixed(2)}s → ${lastDur.toFixed(2)}s across ${bursts.length} bursts) — softer, drawn-out appeal.`,
    };
  }
  return {
    bursts,
    totalDurationSec,
    pacingTrend: "steady",
    pacingSummary: `${bursts.length} steady vocal bursts (${firstDur.toFixed(2)}s to ${lastDur.toFixed(2)}s) detected.`,
  };
}

export function drawSpectrogramToCanvas(
  canvas: HTMLCanvasElement,
  logMel: Float32Array,
  nMels: number,
  nFrames: number
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  canvas.width = nFrames * 3;
  canvas.height = nMels * 2;
  const img = ctx.createImageData(canvas.width, canvas.height);

  for (let m = 0; m < nMels; m++) {
    for (let t = 0; t < nFrames; t++) {
      const val = logMel[(nMels - 1 - m) * nFrames + t];
      const norm = Math.max(0, Math.min(1, (val + 2.0) / 4.5));
      // Deep forest -> emerald -> marigold palette matching PawSignal visual language
      const r = Math.round(18 + norm * 215);
      const g = Math.round(28 + Math.pow(norm, 0.85) * 168);
      const b = Math.round(24 + (1 - Math.abs(norm - 0.45) * 2) * 85);
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 3; dx++) {
          const px = (m * 2 + dy) * canvas.width + (t * 3 + dx);
          img.data[px * 4] = Math.min(255, Math.max(0, r));
          img.data[px * 4 + 1] = Math.min(255, Math.max(0, g));
          img.data[px * 4 + 2] = Math.min(255, Math.max(0, b));
          img.data[px * 4 + 3] = 255;
        }
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}
