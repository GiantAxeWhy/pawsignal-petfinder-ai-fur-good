// A 4:5 PNG rendered locally from the same reading and selected frame as the studio.
import type { FusedInterpretation, VoicePersona } from "./fusion";
import { drawWaveform, type VocalBurstAnalysis } from "./dsp";
import type { ShelterPet } from "./fundraising";

export interface ShareCardInput {
  imageCanvas: HTMLCanvasElement | null;
  fused: FusedInterpretation;
  persona: VoicePersona;
  personaQuote: string;
  bursts: VocalBurstAnalysis | null;
  peaks: number[] | null;
  matchedPet: ShelterPet | null;
  donatedRm: number | null;
}

const sans = '"Plus Jakarta Sans", -apple-system, Arial, sans-serif';
const mono = 'ui-monospace, "SFMono-Regular", Consolas, monospace';
const ink = "#0c3029";
const mint = "#82f5d4";
const white = "#f7fffb";

// Fit the complete text inside an independent box. Split unusually long names
// at character boundaries and measure again whenever the font size changes.
function fitText(
  ctx: CanvasRenderingContext2D, text: string, x: number, y: number, w: number, h: number,
  maxSize: number, family = sans, weight = 700,
) {
  for (let size = maxSize; size >= 1; size--) {
    ctx.font = `${weight} ${size}px ${family}`;
    const lines: string[] = [];
    let line = "";
    for (const word of text.trim().split(/\s+/)) {
      const candidate = line ? `${line} ${word}` : word;
      if (ctx.measureText(candidate).width <= w) {
        line = candidate;
        continue;
      }
      if (line) lines.push(line);
      line = "";
      for (const char of word) {
        if (ctx.measureText(line + char).width > w) {
          lines.push(line);
          line = "";
        }
        line += char;
      }
    }
    if (line) lines.push(line);
    const step = Math.ceil(size * 1.26);
    if (lines.length * step > h) continue;
    const top = y + (h - lines.length * step) / 2;
    lines.forEach((value, i) => ctx.fillText(value, x, top + (i + 0.5) * step, w));
    return;
  }
}

function drawAudio(ctx: CanvasRenderingContext2D, input: ShareCardInput, y: number, height: number) {
  const { peaks, bursts: analysis, imageCanvas } = input;
  if (!peaks || !analysis) return;
  const { bursts, pacingTrend, totalDurationSec } = analysis;
  const large = !imageCanvas;
  const waveW = large || !bursts.length ? 856 : 420;
  const waveH = large ? 142 : 50;
  const waveY = large ? y + 108 : y + height / 2 - 12;
  ctx.fillStyle = mint;
  ctx.font = `600 ${large ? 29 : 21}px ${mono}`;
  ctx.fillText(`AUDIO · 16 kHz · ${totalDurationSec.toFixed(2)}s`, 112, waveY - 28, waveW);
  drawWaveform(ctx, peaks, 112, waveY, waveW, waveH);

  if (!bursts.length) {
    if (large) {
      ctx.fillStyle = white;
      fitText(ctx, analysis.pacingSummary, 112, waveY + waveH + 32, 856, 146, 34);
    }
    return;
  }
  const maxDuration = Math.max(...bursts.map((burst) => burst.durationSec));
  const x = large ? 112 : 584;
  const step = large ? 40 : 25;
  const barWidth = large ? 660 : 246;
  const groupCenter = large ? y + 412 : y + height / 2;
  ctx.font = `600 ${large ? 26 : 20}px ${mono}`;
  bursts.forEach((burst, i) => {
    const cy = groupCenter + (i - (bursts.length - 1) / 2) * step;
    const hot = pacingTrend === "accelerating" && i > 0 && burst.durationSec < bursts[i - 1].durationSec;
    ctx.fillStyle = white;
    ctx.fillText(`#${burst.index}`, x, cy);
    ctx.fillStyle = "#31574d";
    ctx.fillRect(x + 50, cy - 5, barWidth, 10);
    ctx.fillStyle = hot ? "#ffb45a" : mint;
    ctx.fillRect(x + 50, cy - 5, barWidth * burst.durationSec / maxDuration, 10);
    ctx.fillText(`${burst.durationSec.toFixed(2)}s`, x + barWidth + 68, cy, large ? 135 : 98);
  });
}

export function renderShareCardDataUrl(input: ShareCardInput): string {
  const { imageCanvas, fused, persona, personaQuote, donatedRm, matchedPet, bursts } = input;
  const canvas = document.createElement("canvas");
  canvas.width = 1080;
  canvas.height = 1350;
  const ctx = canvas.getContext("2d")!;
  ctx.textBaseline = "middle";

  function box(x: number, y: number, w: number, h: number, r: number, color: string) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    ctx.fill();
  }

  ctx.fillStyle = "#f3f7f1";
  ctx.fillRect(0, 0, 1080, 1350);
  // Paw mark and partnership lockup
  ctx.fillStyle = ink;
  for (const [x, y, r] of [[60, 49, 8], [75, 36, 8], [94, 36, 8], [109, 49, 8], [84, 65, 19]]) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.font = `700 42px ${sans}`;
  ctx.fillText("PawSignal × PetFinder.my", 140, 56, 632);
  box(808, 30, 224, 52, 26, ink);
  ctx.fillStyle = mint;
  ctx.font = `700 23px ${mono}`;
  ctx.fillText("● LOCAL ONNX", 832, 56, 176);

  // Keep the entire photo in view, with all type outside the image bounds.
  const audioH = !imageCanvas ? 562 : bursts ? Math.max(126, 34 + 25 * bursts.bursts.length) : 0;
  const photoH = 562 - audioH;
  box(48, 108, 984, 624, 28, "#0a211d");
  ctx.save();
  ctx.clip();
  ctx.fillStyle = "rgba(135, 247, 215, 0.075)";
  for (let x = 60; x < 1032; x += 40) ctx.fillRect(x, 108, 1, 562);
  for (let y = 109; y < 670; y += 40) ctx.fillRect(48, y, 984, 1);
  if (imageCanvas) {
    const scale = Math.min(984 / imageCanvas.width, photoH / imageCanvas.height);
    const w = imageCanvas.width * scale;
    const h = imageCanvas.height * scale;
    ctx.drawImage(imageCanvas, 540 - w / 2, 108 + (photoH - h) / 2, w, h);
  }
  const bottom = 108 + (photoH || 562);
  ctx.strokeStyle = mint;
  ctx.lineWidth = 4;
  for (const [x, y, dx, dy] of [[74, 134, 1, 1], [1006, 134, -1, 1], [74, bottom - 26, 1, -1], [1006, bottom - 26, -1, -1]]) {
    ctx.beginPath();
    ctx.moveTo(x + dx * 38, y);
    ctx.lineTo(x, y);
    ctx.lineTo(x, y + dy * 38);
    ctx.stroke();
  }
  if (imageCanvas && bursts) {
    ctx.fillStyle = "#102f29";
    ctx.fillRect(48, bottom, 984, audioH);
  }
  if (bursts) drawAudio(ctx, input, 670 - audioH, audioH);
  ctx.fillStyle = ink;
  ctx.fillRect(48, 670, 984, 62);
  ctx.fillStyle = white;
  ctx.font = `600 23px ${mono}`;
  const confidence = Math.round(fused.confidence * 100);
  ctx.fillText(`${fused.species.toUpperCase()}  /  ${confidence}% MOOD CONFIDENCE`, 84, 701, 530);
  ctx.textAlign = "right";
  ctx.fillStyle = mint;
  ctx.fillText(`${fused.totalLatencyMs} ms · ON DEVICE`, 996, 701, 355);
  ctx.restore();

  const moodColor = { "state-calm": "#19644d", "state-need": "#964700", "state-alert": "#a0382d" }[fused.toneClass];
  ctx.font = `700 28px ${sans}`;
  const moodW = Math.min(610, ctx.measureText(fused.topLabel).width + 50);
  box(48, 758, moodW, 60, 30, moodColor);
  ctx.fillStyle = white;
  ctx.fillText(fused.topLabel, 73, 788, moodW - 50);
  box(688, 758, 344, 60, 30, persona === "Malaysian Manglish" ? "#ffda83" : "#cceee1");
  ctx.fillStyle = ink;
  ctx.textAlign = "center";
  ctx.fillText(persona, 860, 788, 304);
  ctx.textAlign = "left";

  // Speech bubble with a dedicated caption area independent of the audio and footer.
  box(48, 850, 984, 258, 26, ink);
  ctx.beginPath();
  ctx.moveTo(116, 852);
  ctx.lineTo(116, 830);
  ctx.lineTo(153, 852);
  ctx.fill();
  ctx.fillStyle = white;
  fitText(ctx, `“${personaQuote}”`, 84, 866, 912, 226, 58, persona === "Scientific" ? "Georgia, serif" : sans);

  const supporter = donatedRm !== null && matchedPet !== null;
  box(48, 1132, 984, 158, 24, supporter ? "#17624e" : "#dcefe5");
  if (supporter) {
    // A separate gold seal leaves the entire lower row free for long rescue names.
    ctx.fillStyle = "#ffe4a8";
    ctx.beginPath();
    for (let i = 0; i < 24; i++) {
      const angle = (i * Math.PI) / 12;
      const radius = i % 2 ? 21 : 26;
      ctx.lineTo(106 + Math.cos(angle) * radius, 1172 + Math.sin(angle) * radius);
    }
    ctx.fill();
    ctx.strokeStyle = ink;
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(95, 1171);
    ctx.lineTo(103, 1179);
    ctx.lineTo(117, 1164);
    ctx.stroke();
  }
  ctx.fillStyle = supporter ? "#ffe4a8" : ink;
  const heading = supporter
    ? `Rescue Supporter Badge  ·  RM ${donatedRm} care pack`
    : matchedPet ? `PetFinder.my rescue match  ·  RM ${matchedPet.recommended_rm} care pack` : "Support a PetFinder.my rescue";
  const headingX = supporter ? 148 : 82;
  fitText(ctx, heading, headingX, 1146, 998 - headingX, 52, 34);
  ctx.fillStyle = supporter ? white : ink;
  const detail = matchedPet
    ? `${matchedPet.name}  ·  ${matchedPet.need_label}`
    : "Share your pet’s mood card to help a shelter animal find a home.";
  fitText(ctx, detail, 82, 1198, 916, 76, 28, sans, 600);
  ctx.fillStyle = "#456259";
  ctx.textAlign = "center";
  ctx.font = `600 20px ${sans}`;
  ctx.fillText("AI Fur Good   /   Behaviour estimate only   /   Simulated donations", 540, 1320, 970);
  return canvas.toDataURL("image/png");
}
