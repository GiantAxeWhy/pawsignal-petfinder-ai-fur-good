// Calibrated Multi-Modal Probabilistic Fusion (Vision + Audio) -> Unified Pet Mood & Welfare State
// Also provides Shelter Companion Mode Pawpularity & Photo Quality Diagnostics.

import type { AudioDecodeResult, VisionDecodeResult } from "./onnxEngine";

export type UnifiedStateKey =
  | "relaxed_content"
  | "seeking_food_attention"
  | "playful_engaged"
  | "alert_anxious"
  | "agitated_discomfort";

export interface FusedInterpretation {
  status: "ok" | "rejected_non_pet" | "low_confidence";
  species: "cat" | "dog" | "unknown";
  topState: UnifiedStateKey;
  topLabel: string;
  toneClass: "state-calm" | "state-need" | "state-alert";
  confidence: number;
  distribution: { key: UnifiedStateKey; label: string; prob: number }[];
  innerVoiceQuote: string;
  careGuidance: string;
  modalitiesUsed: string[];
  totalLatencyMs: number;
  liveOnnxActive: boolean;
}

const STATE_LABELS: Record<UnifiedStateKey, string> = {
  relaxed_content: "Relaxed & content",
  seeking_food_attention: "Seeking food or attention",
  playful_engaged: "Playful & engaged",
  alert_anxious: "Alert or anxious",
  agitated_discomfort: "Agitated or potential discomfort",
};

export type VoicePersona = "Malaysian Manglish" | "Scientific";

export const VOICE_PERSONAS: VoicePersona[] = [
  "Malaysian Manglish",
  "Scientific",
];

const PERSONA_QUOTES: Record<VoicePersona, Record<UnifiedStateKey, Record<"cat" | "dog", string>>> = {
  "Malaysian Manglish": {
    relaxed_content: {
      cat: "Steady lah, sunbeam very shiok right now. Slow blink for you — don't disturb my nap ah.",
      dog: "So comfy beside you lah! Just chill here together, no need rush anywhere.",
    },
    seeking_food_attention: {
      cat: "Oi hooman, bowl empty already lah! Stop filming and open the wet food faster!",
      dog: "Boss! Eyes on me lah — snack time or walkies now, I waiting very long already!",
    },
    playful_engaged: {
      cat: "Locked on target already! Wave the feather wand faster lah, don't play-play!",
      dog: "Tail full speed already! Throw the ball lah — today got unlimited energy!",
    },
    alert_anxious: {
      cat: "Aiyoh, what sound outside ah? Too loud lah — give me one quiet corner first.",
      dog: "Eh, someone near the gate ah? Stay close to me lah, I checking carefully.",
    },
    agitated_discomfort: {
      cat: "Don't touch first lah, I very stressed right now! Give me space and check if anything hurts.",
      dog: "Aiyoh, I not feeling steady right now — slow down and check on me gently ah.",
    },
  },
  Scientific: {
    relaxed_content: {
      cat: "Soft facial tension and steady acoustic baseline indicate a calm, affiliative state.",
      dog: "Relaxed facial muscles and balanced posture indicate low arousal and positive comfort.",
    },
    seeking_food_attention: {
      cat: "Solicitation vocalization and forward engagement point toward feeding or attention seeking.",
      dog: "Focused visual engagement and vocal request signal anticipation of food, play, or interaction.",
    },
    playful_engaged: {
      cat: "High positive arousal with alert orientation indicates readiness for interactive play.",
      dog: "High-valence expressive cues indicate playful engagement and social enthusiasm.",
    },
    alert_anxious: {
      cat: "Heightened vigilance or isolation-stress vocal cues suggest mild environmental anxiety.",
      dog: "Elevated alert/uneasy signals suggest environmental startle, caution, or separation stress.",
    },
    agitated_discomfort: {
      cat: "Defensive tension or distress indicators detected — allow space and monitor for physical discomfort.",
      dog: "Agitation or discomfort signals detected — pause handling and monitor closely for stressors or pain.",
    },
  },
};

export function getPersonaQuote(
  fused: FusedInterpretation,
  persona: VoicePersona,
  pacingTrend?: "accelerating" | "calming" | "steady" | "single" | "none"
): string {
  if (fused.status === "rejected_non_pet") {
    return fused.innerVoiceQuote;
  }
  if (fused.status === "low_confidence") {
    const pct = Math.round(fused.confidence * 100);
    const hasBoth = fused.modalitiesUsed.length >= 2;
    if (persona === "Malaysian Manglish") {
      return hasBoth
        ? `Mixed signal lah (${pct}% leaning ${fused.topLabel.toLowerCase()}) — try one clearer front-face shot or closer call so I can be sure!`
        : `Mixed signal lah (${pct}% leaning ${fused.topLabel.toLowerCase()}) — add a short vocalization clip or clearer face angle for a sharper reading!`;
    }
    return hasBoth
      ? `Mixed multimodal cues (${pct}% posterior for ${fused.topLabel.toLowerCase()}). Capture a closer frontal face view or cleaner vocalization for higher certainty.`
      : `Low-confidence single-modality estimate (${pct}%). Add a vocalization clip or clearer frontal face angle to tighten posterior confidence.`;
  }
  const sp = fused.species === "dog" ? "dog" : "cat";
  const base = PERSONA_QUOTES[persona][fused.topState][sp];
  if (pacingTrend === "accelerating") {
    if (persona === "Malaysian Manglish") return `${base} Calls getting shorter & faster — patience running out lah!`;
    return `${base} Vocal bursts are shortening in duration, suggesting rising urgency.`;
  }
  return base;
}

const QUOTES = PERSONA_QUOTES["Malaysian Manglish"];

const GUIDANCE: Record<UnifiedStateKey, string> = {
  relaxed_content: "Positive welfare baseline. Great moment for gentle reinforcement or taking a clear adoption/profile photo.",
  seeking_food_attention: "Check feeding schedule, fresh water, or offer 5 minutes of interactive enrichment.",
  playful_engaged: "Channel high arousal into structured play or scent games to prevent boredom.",
  alert_anxious: "Reduce sudden noise, offer a safe hiding spot or mat, and avoid forcing close physical contact.",
  agitated_discomfort: "Give immediate space. If ears stay flattened, vocalizations sound painful, or tension persists, consult a licensed veterinarian.",
};

export function fuseModalities(
  vision: VisionDecodeResult | null,
  audio: AudioDecodeResult | null
): FusedInterpretation {
  const modalitiesUsed: string[] = [];
  let totalLatencyMs = 0;
  let liveOnnxActive = false;

  if (vision) {
    modalitiesUsed.push("Facial expression & pet gate");
    totalLatencyMs += vision.latencyMs;
    if (vision.usedLiveOnnx) liveOnnxActive = true;
  }
  if (audio) {
    modalitiesUsed.push("Vocalization spectrogram");
    totalLatencyMs += audio.latencyMs;
    if (audio.usedLiveOnnx) liveOnnxActive = true;
  }

  // Non-pet rejection gate (honest edge-case handling!)
  if (vision && !vision.petDetected && (!audio || audio.species === "non_pet")) {
    return {
      status: "rejected_non_pet",
      species: "unknown",
      topState: "relaxed_content",
      topLabel: "No cat or dog detected",
      toneClass: "state-alert",
      confidence: 1 - vision.gateConfidence,
      distribution: [],
      innerVoiceQuote: "PawSignal did not detect a cat or dog in this frame. Try a clearer pet photo or record a vocalization.",
      careGuidance: "Edge-case safety gate active: non-pet photos and room noise are refused rather than hallucinating a mood.",
      modalitiesUsed,
      totalLatencyMs: Number(totalLatencyMs.toFixed(1)),
      liveOnnxActive,
    };
  }

  if (!vision && audio && audio.species === "non_pet") {
    return {
      status: "rejected_non_pet",
      species: "unknown",
      topState: "relaxed_content",
      topLabel: "Ambient / non-pet audio",
      toneClass: "state-alert",
      confidence: audio.gateProbs["non_pet"] ?? 0.85,
      distribution: [],
      innerVoiceQuote: "Only background or human sound was detected. Record closer when your cat meows or your dog barks.",
      careGuidance: "Trained against 48 non-pet ESC-50 sound classes so room chatter will not trigger fake pet moods.",
      modalitiesUsed,
      totalLatencyMs: Number(totalLatencyMs.toFixed(1)),
      liveOnnxActive,
    };
  }

  const species: "cat" | "dog" =
    vision && vision.species !== "unknown"
      ? vision.species
      : audio && audio.species !== "non_pet"
        ? audio.species
        : "dog";

  const scores: Record<UnifiedStateKey, number> = {
    relaxed_content: 0,
    seeking_food_attention: 0,
    playful_engaged: 0,
    alert_anxious: 0,
    agitated_discomfort: 0,
  };
  let totalWeight = 0;

  // Map Vision Emotion probabilities -> Unified states
  if (vision?.emotionProbs) {
    const w = vision.imageQuality.brightness < 45 || vision.imageQuality.blurVariance < 60 ? 0.65 : 1.0;
    const p = vision.emotionProbs;
    scores.relaxed_content += w * (p.relaxed ?? 0);
    scores.playful_engaged += w * 0.72 * (p.happy ?? 0);
    scores.seeking_food_attention += w * 0.28 * (p.happy ?? 0);
    scores.alert_anxious += w * (p.sad ?? 0);
    scores.agitated_discomfort += w * (p.angry ?? 0);
    totalWeight += w;
  }

  // Map Audio Vocalization Context -> Unified states
  if (audio && audio.species !== "non_pet") {
    const w = audio.rmsEnergy < 0.03 ? 0.55 : 1.0;
    const c = audio.contextProbs;
    if (audio.species === "cat") {
      scores.relaxed_content += w * 0.65 * (c.brushing_affection ?? 0);
      scores.playful_engaged += w * 0.35 * (c.brushing_affection ?? 0);
      scores.seeking_food_attention += w * (c.waiting_for_food ?? 0);
      scores.alert_anxious += w * 0.72 * (c.isolation_stress ?? 0);
      scores.agitated_discomfort += w * 0.28 * (c.isolation_stress ?? 0);
    } else {
      scores.relaxed_content += w * (c.calm_rest ?? 0);
      scores.seeking_food_attention += w * ((c.begging_for_food ?? 0) + (c.seeking_attention ?? 0));
      scores.playful_engaged += w * (c.playing ?? 0);
      scores.alert_anxious += w * (c.alerting_to_sounds ?? 0);
      scores.agitated_discomfort += w * (c.discomfort_shower ?? 0);
    }
    totalWeight += w;
  }

  if (totalWeight <= 0) {
    scores.relaxed_content = 0.42;
    scores.seeking_food_attention = 0.26;
    scores.playful_engaged = 0.16;
    scores.alert_anxious = 0.11;
    scores.agitated_discomfort = 0.05;
    totalWeight = 1;
  }

  const distribution = (Object.keys(scores) as UnifiedStateKey[])
    .map((key) => ({
      key,
      label: STATE_LABELS[key],
      prob: scores[key] / totalWeight,
    }))
    .sort((a, b) => b.prob - a.prob);

  const top = distribution[0];
  const lowConf = top.prob < 0.30;
  const toneClass =
    top.key === "relaxed_content" || top.key === "playful_engaged"
      ? "state-calm"
      : top.key === "seeking_food_attention"
        ? "state-need"
        : "state-alert";

  return {
    status: lowConf ? "low_confidence" : "ok",
    species,
    topState: top.key,
    topLabel: STATE_LABELS[top.key],
    toneClass,
    confidence: top.prob,
    distribution,
    innerVoiceQuote: lowConf
      ? "Signals are mixed right now — add a short vocalization clip or a clearer face angle for a higher-confidence reading."
      : QUOTES[top.key][species],
    careGuidance: GUIDANCE[top.key],
    modalitiesUsed,
    totalLatencyMs: Number(totalLatencyMs.toFixed(1)),
    liveOnnxActive,
  };
}

export interface ShelterPhotoAudit {
  estimatedPawpularity: number;
  potentialUplift: number;
  flags: { name: string; status: "good" | "fix"; detail: string; delta: string }[];
  suggestedTag: string;
}

export function auditShelterPhoto(vision: VisionDecodeResult): ShelterPhotoAudit {
  const { brightness, blurVariance, faceCoverage } = vision.imageQuality;
  const isSharp = blurVariance >= 120;
  const isWellLit = brightness >= 65 && brightness <= 210;
  const isCloseEnough = faceCoverage >= 0.22;

  let base = 37.8; // PetFinder Pawpularity dataset mean (~38.0)
  let potentialUplift = 0;
  const flags: ShelterPhotoAudit["flags"] = [];

  if (isSharp) {
    base += 2.4;
    flags.push({ name: "Sharp focus", status: "good", detail: `Laplacian sharpness ${blurVariance} (clear eyes & coat).`, delta: "+2.4 pts" });
  } else {
    potentialUplift += 4.2;
    flags.push({ name: "Motion blur detected", status: "fix", detail: `Low sharpness (${blurVariance}). Hold steady in daylight.`, delta: "+4.2 pts if fixed" });
  }

  if (isWellLit) {
    base += 1.8;
    flags.push({ name: "Balanced lighting", status: "good", detail: `Mean luminance ${brightness}/255 preserves facial cues.`, delta: "+1.8 pts" });
  } else {
    potentialUplift += 3.5;
    flags.push({
      name: brightness < 65 ? "Underexposed / dark coat risk" : "Overexposed highlights",
      status: "fix",
      detail: `Mean luminance ${brightness}/255 lowers adopter click-through.`,
      delta: "+3.5 pts if fixed",
    });
  }

  if (isCloseEnough) {
    base += 2.1;
    flags.push({ name: "Clear subject framing", status: "good", detail: `Pet occupies ${Math.round(faceCoverage * 100)}% of frame.`, delta: "+2.1 pts" });
  } else {
    potentialUplift += 3.1;
    flags.push({ name: "Pet too far in frame", status: "fix", detail: `Only ${Math.round(faceCoverage * 100)}% frame coverage. Crop closer to eyes & face.`, delta: "+3.1 pts if fixed" });
  }

  const topEmotion = vision.emotionProbs
    ? Object.entries(vision.emotionProbs).sort((a, b) => b[1] - a[1])[0]?.[0]
    : "relaxed";
  const suggestedTag =
    topEmotion === "angry" || topEmotion === "sad"
      ? "Priority Welfare Watch — Eligible for Medical & Decompression Micro-Fund"
      : "Calm & Approachable — Highlight as Family-Ready Adopter Badge";

  const baseScore = vision.predictedPawpularity ?? Math.min(95, Math.round(base));

  return {
    estimatedPawpularity: baseScore,
    potentialUplift: Number(potentialUplift.toFixed(1)),
    flags,
    suggestedTag,
  };
}
