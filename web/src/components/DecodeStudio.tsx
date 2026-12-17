import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  AudioLines,
  Camera,
  Check,
  Download,
  Film,
  HeartHandshake,
  Mic,
  MicOff,
  ScanLine,
  Share2,
  ShieldAlert,
  ShieldCheck,
  Upload,
  Volume2,
} from "lucide-react";
import {
  decodeAudioTo16kMono,
  detectVocalBursts,
  drawSpectrogramToCanvas,
  drawWaveform,
  waveformPeaks,
  type VocalBurstAnalysis,
} from "../engine/dsp";
import { onnxEngine, type AudioDecodeResult, type VisionDecodeResult } from "../engine/onnxEngine";
import {
  fuseModalities,
  getPersonaQuote,
  VOICE_PERSONAS,
  type FusedInterpretation,
  type VoicePersona,
} from "../engine/fusion";
import { getSponsorMission, pickEmpathyMatch, type ShelterPet } from "../engine/fundraising";
import { renderShareCardDataUrl } from "../engine/shareCard";
import type { AntiBotSnapshot, SessionAntiBotGuard } from "../engine/antibot";

interface Props {
  catalog: ShelterPet[];
  guard: SessionAntiBotGuard;
  onFundRaised: (amountRm: number, source: string) => void;
}

interface FilmFrame {
  timeSec: number;
  image: HTMLImageElement;
  topEmotion: string;
  confidence: number;
}

interface AudioReading {
  result: AudioDecodeResult;
  analysis: VocalBurstAnalysis;
  peaks: number[];
}

async function readAudio(blob: Blob): Promise<AudioReading> {
  const samples = await decodeAudioTo16kMono(blob);
  return {
    analysis: detectVocalBursts(samples),
    peaks: waveformPeaks(samples),
    result: await onnxEngine.decodeAudio(samples),
  };
}

function AudioTelemetry({ reading, recorder, selected }: {
  reading: AudioReading | null;
  recorder: MediaRecorder | null;
  selected: number | null;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    if (!recorder) {
      if (!reading) return;
      const { bursts, totalDurationSec } = reading.analysis;
      const burst = bursts.find((b) => b.index === selected);
      drawWaveform(ctx, reading.peaks, 0, 0, width, height, burst && {
        start: burst.startSec / totalDurationSec,
        end: burst.endSec / totalDurationSec,
      });
      return;
    }

    // Monitor the existing mic stream without routing any sound to the speakers.
    const context = new AudioContext();
    const source = context.createMediaStreamSource(recorder.stream);
    const analyser = context.createAnalyser();
    analyser.fftSize = 2048;
    source.connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0;
    let lastDraw = -Infinity;
    const monitor = (time: number) => {
      if (time - lastDraw >= (reduced.matches ? 250 : 40)) {
        analyser.getFloatTimeDomainData(samples);
        ctx.clearRect(0, 0, width, height);
        drawWaveform(ctx, waveformPeaks(samples), 0, 0, width, height);
        lastDraw = time;
      }
      frame = requestAnimationFrame(monitor);
    };
    void context.resume();
    frame = requestAnimationFrame(monitor);
    return () => {
      cancelAnimationFrame(frame);
      source.disconnect();
      void context.close();
    };
  }, [reading, recorder, selected]);

  return (
    <div className="audio-telemetry">
      <span><AudioLines size={15} /> AUDIO · 16 kHz · LOCAL ONNX</span>
      <canvas width={672} height={76} ref={ref} aria-label={recorder ? "Live microphone waveform" : "Clip waveform"} />
      {recorder ? <strong className="rec-label">● REC</strong> : <span>{reading?.analysis.totalDurationSec.toFixed(2)}s</span>}
    </div>
  );
}

export const DecodeStudio: React.FC<Props> = ({ catalog, guard, onFundRaised }) => {
  const imageCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const specCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const photoInputRef = useRef<HTMLInputElement | null>(null);
  const audioInputRef = useRef<HTMLInputElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);

  const [speciesHint, setSpeciesHint] = useState<"cat" | "dog">("cat");
  const [persona, setPersona] = useState<VoicePersona>("Malaysian Manglish");
  const [photo, setPhoto] = useState<HTMLImageElement | null>(null);
  const [preview, setPreview] = useState<HTMLImageElement | HTMLCanvasElement | null>(null);
  const [frameIndex, setFrameIndex] = useState(1);
  const [recorder, setRecorder] = useState<MediaRecorder | null>(null);
  const [micPending, setMicPending] = useState(false);
  const [revealing, setRevealing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [visionRes, setVisionRes] = useState<VisionDecodeResult | null>(null);
  const [reading, setReading] = useState<AudioReading | null>(null);
  const [selectedBurst, setSelectedBurst] = useState<number | null>(null);
  const audioRes = reading?.result ?? null;
  const burstAnalysis = reading?.analysis ?? null;
  const bursts = burstAnalysis?.bursts ?? [];
  const longest = Math.max(...bursts.map((b) => b.durationSec), 0);
  const accelerating = burstAnalysis?.pacingTrend === "accelerating";
  const [filmstrip, setFilmstrip] = useState<FilmFrame[]>([]);
  const specimenSource = preview ?? filmstrip[frameIndex]?.image ?? photo;
  const recording = !!recorder;
  const locked = busy || recording || micPending;
  const [fused, setFused] = useState<FusedInterpretation | null>(null);
  const [dhashNote, setDhashNote] = useState<string | null>(null);

  const [matchedPet, setMatchedPet] = useState<ShelterPet | null>(null);
  const [selectedRm, setSelectedRm] = useState<number>(10);
  const [donatedRm, setDonatedRm] = useState<number | null>(null);
  const [donatedReceipt, setDonatedReceipt] = useState<string | null>(null);
  const [shareCardUrl, setShareCardUrl] = useState<string | null>(null);

  const [missionAnswer, setMissionAnswer] = useState<number | null>(null);
  const [missionStatus, setMissionStatus] = useState<{ ok: boolean; text: string } | null>(null);
  const [botCheck, setBotCheck] = useState<AntiBotSnapshot | null>(null);

  useLayoutEffect(() => {
    if (!visionRes && !audioRes) return;
    const next = fuseModalities(visionRes, audioRes);
    setFused(next);
    setShareCardUrl(null);
    setMatchedPet(null);
    setBotCheck(null);
    if (catalog.length > 0 && next.status !== "rejected_non_pet") {
      const pet = pickEmpathyMatch(catalog, next.species, next.topState);
      setMatchedPet(pet);
      setSelectedRm(pet.recommended_rm);
      setDonatedRm(null);
      setDonatedReceipt(null);
      setMissionAnswer(null);
      setMissionStatus(null);
    }
  }, [visionRes, audioRes, catalog]);

  // The photo stays clean for export. The responsive HUD lives above the canvas.
  useLayoutEffect(() => {
    const canvas = imageCanvasRef.current;
    if (!canvas || !specimenSource) return;
    const width = specimenSource.width;
    const height = specimenSource.height;
    const scale = Math.min(1, 1280 / Math.max(width, height));
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    canvas.getContext("2d")?.drawImage(specimenSource, 0, 0, canvas.width, canvas.height);
  }, [specimenSource]);

  useLayoutEffect(() => {
    if (audioRes && specCanvasRef.current) {
      const { tensor, nMels, nFrames } = audioRes.spectrogram;
      drawSpectrogramToCanvas(specCanvasRef.current, tensor, nMels, nFrames);
    }
  }, [audioRes, specimenSource, recording]);

  useEffect(() => {
    if (!revealing) return;
    const timer = window.setTimeout(() => setRevealing(false), 700);
    return () => window.clearTimeout(timer);
  }, [revealing]);

  const startDecode = () => {
    setErrorMsg(null);
    setBusy(true);
    setRevealing(false);
    setSelectedBurst(null);
    guard.recordAction();
  };

  const handlePhotoFile = async (file: File) => {
    startDecode();
    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error("Could not read image file."));
        reader.readAsDataURL(file);
      });
      const img = new Image();
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error("Could not decode image file. Upload a JPG, PNG, or WebP photo."));
        img.src = dataUrl;
      });

      setPreview(img);
      const res = await onnxEngine.decodeImage(img, speciesHint);
      const hashInfo = guard.computeImageDHash(img);
      setDhashNote(
        hashInfo.isNearDuplicate
          ? `Perceptual dHash ${hashInfo.hex} matched a prior upload (Hamming ${hashInfo.minHamming}) — replay protection active.`
          : `Unique media hash ${hashInfo.hex} verified locally.`
      );

      if (filmstrip.length) setReading(null);
      setFilmstrip([]);
      setPhoto(img);
      setVisionRes(res);
      setRevealing(true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Image decode failed.");
    } finally {
      setPreview(null);
      setBusy(false);
    }
  };

  const handleVideoFile = async (file: File) => {
    startDecode();
    const url = URL.createObjectURL(file);
    try {
      const video = document.createElement("video");
      video.src = url;
      video.muted = true;
      video.playsInline = true;
      await new Promise<void>((resolve, reject) => {
        video.onloadedmetadata = () => resolve();
        video.onerror = () => reject(new Error("Could not decode video file. Try MP4 or WebM."));
      });

      const dur = video.duration;
      if (!Number.isFinite(dur) || dur <= 0) {
        throw new Error("Could not read the video duration. Try a saved MP4 or WebM clip.");
      }
      const sampleRatios = [0.15, 0.4, 0.65, 0.88];
      const frames: FilmFrame[] = [];
      const frameResults: VisionDecodeResult[] = [];
      let hashNote = "";

      for (let i = 0; i < sampleRatios.length; i++) {
        await new Promise<void>((resolve, reject) => {
          video.onseeked = () => resolve();
          video.onerror = () => reject(new Error("Could not read this video frame."));
          video.currentTime = dur * sampleRatios[i];
        });
        const fc = document.createElement("canvas");
        fc.width = video.videoWidth || 480;
        fc.height = video.videoHeight || 360;
        fc.getContext("2d")!.drawImage(video, 0, 0, fc.width, fc.height);

        if (i < 2) setPreview(fc);
        if (i === 1) {
          const hashInfo = guard.computeImageDHash(fc);
          hashNote = hashInfo.isNearDuplicate
            ? `Video keyframe dHash ${hashInfo.hex} matched prior upload — replay guard active.`
            : `Unique 4-frame video sequence (${hashInfo.hex}) analyzed locally.`;
        }

        const res = await onnxEngine.decodeImage(fc, speciesHint);
        frameResults.push(res);
        // Retain only display-sized frames after inference at the source resolution.
        const scale = Math.min(1, 1280 / Math.max(fc.width, fc.height));
        const thumb = document.createElement("canvas");
        thumb.width = Math.max(1, Math.round(fc.width * scale));
        thumb.height = Math.max(1, Math.round(fc.height * scale));
        thumb.getContext("2d")!.drawImage(fc, 0, 0, thumb.width, thumb.height);
        const image = new Image();
        image.src = thumb.toDataURL("image/jpeg", 0.92);
        await image.decode();

        const topEmo = res.emotionProbs
          ? Object.entries(res.emotionProbs).sort((a, b) => b[1] - a[1])[0]
          : null;
        frames.push({
          timeSec: video.currentTime,
          image,
          topEmotion: res.petDetected ? (topEmo ? topEmo[0] : "detected") : "non-pet",
          confidence: topEmo ? topEmo[1] : res.petDetected ? res.gateConfidence : 1 - res.gateConfidence,
        });
      }

      // Multi-frame temporal averaging for higher stability on video clips
      const validFrames = frameResults.filter((r) => r.petDetected && r.emotionProbs);
      const totalMs = frameResults.reduce((acc, r) => acc + r.latencyMs, 0);
      let mergedVision = { ...frameResults[1], latencyMs: Number(totalMs.toFixed(1)) };
      if (validFrames.length > 0) {
        const avgProbs: Record<string, number> = {};
        for (const k of Object.keys(validFrames[0].emotionProbs!)) {
          avgProbs[k] = validFrames.reduce((acc, r) => acc + (r.emotionProbs?.[k] ?? 0), 0) / validFrames.length;
        }
        mergedVision = {
          ...validFrames[0],
          emotionProbs: avgProbs,
          latencyMs: mergedVision.latencyMs,
        };
      }

      // Commit both tracks together. A silent video must not inherit an earlier clip.
      const track = await readAudio(file).catch((err) => {
        if (err instanceof Error && err.name !== "EncodingError") {
          setErrorMsg(`Video frames decoded. Audio unavailable. ${err.message}`);
        }
        return null;
      });
      setReading(track);
      setDhashNote(hashNote);
      setPhoto(null);
      setFrameIndex(1);
      setFilmstrip(frames);
      setVisionRes(mergedVision);
      setRevealing(true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Video processing failed.");
    } finally {
      URL.revokeObjectURL(url);
      setPreview(null);
      setBusy(false);
    }
  };

  const processAudioBlob = async (blob: Blob) => {
    startDecode();
    try {
      setReading(await readAudio(blob));
      setRevealing(true);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Could not decode audio. Try WAV, MP3, or record 4 seconds via microphone."
      );
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!recorder) return;
    const timer = window.setTimeout(() => {
      if (recorder.state === "recording") recorder.stop();
    }, 4000);
    return () => {
      window.clearTimeout(timer);
      recorder.onstop = null;
      recorder.stream.getTracks().forEach((track) => track.stop());
    };
  }, [recorder]);

  const toggleMicRecord = async () => {
    if (recorder) {
      if (recorder.state === "recording") recorder.stop();
      return;
    }
    setErrorMsg(null);
    setMicPending(true);
    let stream: MediaStream | undefined;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks: BlobPart[] = [];
      const rec = new MediaRecorder(stream);
      rec.ondataavailable = (e) => {
        if (e.data.size > 0) chunks.push(e.data);
      };
      rec.onstop = () => {
        setRecorder(null);
        void processAudioBlob(new Blob(chunks, { type: rec.mimeType || "audio/webm" }));
      };
      rec.start();
      setRecorder(rec);
      setRevealing(false);
    } catch {
      stream?.getTracks().forEach((track) => track.stop());
      setErrorMsg("Microphone permission unavailable. Upload a WAV or MP3 clip instead.");
    } finally {
      setMicPending(false);
    }
  };

  const activeQuote = fused ? getPersonaQuote(fused, persona, burstAnalysis?.pacingTrend) : "";

  const handleGenerateShareCard = (amount = donatedRm) => {
    if (!fused) return;
    const url = renderShareCardDataUrl({
      imageCanvas: imageCanvasRef.current,
      fused,
      persona,
      personaQuote: activeQuote,
      bursts: burstAnalysis,
      matchedPet,
      peaks: reading?.peaks ?? null,
      donatedRm: amount,
    });
    setShareCardUrl(url);
    return url;
  };

  const handleDownloadShareCard = () => {
    if (!fused) return;
    const url = shareCardUrl ?? handleGenerateShareCard();
    if (!url) return;
    const a = document.createElement("a");
    a.href = url;
    a.download = `pawsignal-${fused.species}-${Date.now()}.png`;
    a.click();
  };

  const handleSimulatedDonate = () => {
    if (!matchedPet) return;
    guard.recordAction();
    setDonatedRm(selectedRm);
    onFundRaised(selectedRm, `Micro-donation to ${matchedPet.name}`);
    setDonatedReceipt(
      `Simulated FPX / Touch 'n Go receipt: RM ${selectedRm.toFixed(2)} routed to ${matchedPet.name} (${matchedPet.need_label}). HD Rescue Supporter Share Card unlocked below.`
    );
    handleGenerateShareCard(selectedRm);
  };

  const mission = fused && fused.status !== "rejected_non_pet" ? getSponsorMission(fused.topState, fused.species) : null;

  const handleSponsorMission = (optIdx: number, simulateBot = false) => {
    if (!mission) return;
    guard.recordAction();
    setMissionAnswer(optIdx);
    const snap = guard.evaluate(visionRes?.gateConfidence ?? (1 - (audioRes?.gateProbs.non_pet ?? 1)), simulateBot);
    setBotCheck(snap);
    if (snap.blocked) {
      setMissionStatus({ ok: false, text: snap.reason });
      return;
    }
    if (optIdx === mission.correctIdx) {
      onFundRaised(mission.matchRm, `${mission.sponsor} verified match`);
      setMissionStatus({
        ok: true,
        text: `Verified organic action (bot risk ${(snap.botRiskScore * 100).toFixed(1)}%). ${mission.sponsor} released RM ${mission.matchRm.toFixed(2)} to PetFinder.my shelters.`,
      });
    } else {
      setMissionStatus({
        ok: false,
        text: "Good try — pick the safest animal welfare option above to release the RM 1.50 sponsor match.",
      });
    }
  };

  return (
    <div className={`studio-grid ${revealing ? "just-decoded" : ""}`}>
      {/* Left column: Telemetry Specimen Stage + Multi-Frame Filmstrip + Multi-Burst Audio Timeline */}
      <section className="panel">
        <div className="stage-header">
          <div>
            <h2 className="stage-title">Decode your cat or dog locally</h2>
            <div style={{ fontSize: "0.85rem", color: "var(--ink-muted)" }}>
              Runs 100% inside your browser (9.02 MB ONNX · $0 server cost).
            </div>
          </div>

          <div className="input-actions">
            <button
              className="btn"
              type="button"
              onClick={() => setSpeciesHint((s) => (s === "cat" ? "dog" : "cat"))}
              title="Fallback hint if audio-only"
            >
              Hint: {speciesHint === "cat" ? "Cat" : "Dog"}
            </button>
            <button className="btn btn-primary" type="button" onClick={() => photoInputRef.current?.click()} disabled={locked}>
              <Camera size={16} /> Photo
            </button>
            <button className="btn" type="button" onClick={() => videoInputRef.current?.click()} disabled={locked}>
              <Film size={16} /> Video (4-frame)
            </button>
            <button className="btn" type="button" onClick={() => audioInputRef.current?.click()} disabled={locked}>
              <Volume2 size={16} /> Audio
            </button>
            <button
              className={recording ? "btn btn-danger" : "btn"}
              type="button"
              onClick={toggleMicRecord}
              disabled={busy || micPending}
            >
              {recording ? <MicOff size={16} /> : <Mic size={16} />}
              {recording ? "Stop (4s)" : "Record 4s"}
            </button>
          </div>
          <input
            ref={photoInputRef}
            type="file"
            accept="image/*"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) void handlePhotoFile(f);
            }}
          />
          <input
            ref={videoInputRef}
            type="file"
            accept="video/*"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) void handleVideoFile(f);
            }}
          />
          <input
            ref={audioInputRef}
            type="file"
            accept="audio/*"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) void processAudioBlob(f);
            }}
          />
        </div>

        <div
          className="dropzone studio-stage"
          aria-busy={busy}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files?.[0];
            if (!f || locked) return;
            if (f.type.startsWith("audio/")) void processAudioBlob(f);
            else if (f.type.startsWith("video/")) void handleVideoFile(f);
            else if (f.type.startsWith("image/")) void handlePhotoFile(f);
          }}
        >
          {(reading || recording) && (
            <AudioTelemetry reading={reading} recorder={recorder} selected={selectedBurst} />
          )}
          <div className={`specimen-window ${!specimenSource && audioRes ? "audio-only" : ""}`}>
            {specimenSource ? (
              <canvas ref={imageCanvasRef} className="specimen-canvas" aria-label="Selected photo or video frame" />
            ) : audioRes && !recording ? (
              <canvas ref={specCanvasRef} className="spectrogram-canvas" aria-label="Log-Mel spectrogram" />
            ) : (
              <div className="stage-prompt">
                {recording ? <Mic size={30} /> : <Upload size={30} />}
                <strong>{recording ? "Listening…" : busy ? "Reading your media…" : "Drop a photo, video or sound clip"}</strong>
                {!busy && <span>{recording
                  ? "Recording stops after four seconds."
                  : "Try a close-up or a short video with a meow or bark."}</span>}
              </div>
            )}
            <div aria-hidden="true" className={`reticle ${fused?.status === "rejected_non_pet" && !busy ? "rejected" : ""}`}>
              <i /><i /><i /><i />
            </div>
            {(busy || revealing) && (
              <div key={busy ? "scan" : "reveal"} className={`scan-hud ${busy ? "scanning" : "revealing"}`}>
                <div className="scan-beam" />
                <div className="scan-pulse" />
                <span className="scan-status" role="status">
                  {busy ? <><i /> Decoding locally</> : <><Check size={14} /> Scan complete</>}
                </span>
              </div>
            )}
          </div>
          {visionRes && !busy && (
            <div className="scan-readout">
              <span className="scan-badge"><ScanLine size={15} />
                {filmstrip.length ? `Frame ${frameIndex + 1} / 4 · ${filmstrip[frameIndex].timeSec.toFixed(2)}s` :
                  visionRes.petDetected ? `${visionRes.species} · ${Math.round(visionRes.gateConfidence * 100)}% gate` :
                    `Non-pet · ${Math.round((1 - visionRes.gateConfidence) * 100)}% gate`}
              </span>
              <span>VISION · {visionRes.latencyMs} ms</span>
            </div>
          )}
          {audioRes && !recording && (
            <>
              {specimenSource && <canvas ref={specCanvasRef} className="spectrogram-canvas" aria-label="Log-Mel spectrogram" />}
              <div className="scan-readout">
                <span>Log-Mel · {audioRes.spectrogram.nMels} × {audioRes.spectrogram.nFrames}</span>
                <span>AUDIO · {audioRes.latencyMs} ms</span>
              </div>
            </>
          )}
        </div>

        {filmstrip.length > 0 && (
          <div className="frame-picker">
            <div className="telemetry-title">
              <strong>Four-frame mood average</strong>
              <span>Choose a frame for your card</span>
            </div>
            <div className="filmstrip" role="group" aria-label="Share card frame">
              {filmstrip.map((fr, index) => (
                <button type="button" key={index} className="film-frame" disabled={locked}
                  aria-pressed={frameIndex === index}
                  onClick={() => {
                    setFrameIndex(index);
                    setShareCardUrl(null);
                  }}
                >
                  <img src={fr.image.src} alt={`Frame ${index + 1}`} />
                  <span className="film-time">{fr.timeSec.toFixed(2)}s</span>
                  <span className="film-meta">{fr.topEmotion} <strong>{Math.round(fr.confidence * 100)}%</strong></span>
                </button>
              ))}
            </div>
          </div>
        )}

        {burstAnalysis && !recording && (
          <div className={`burst-strip ${accelerating ? "accelerating" : ""}`}>
            <div className="telemetry-title">
              <strong>Vocal bursts</strong>
              {bursts.length > 0 && <span>{selectedBurst === null ? "Select a call to highlight it above" :
                `#${selectedBurst} · ${bursts[selectedBurst - 1].startSec.toFixed(2)}–${bursts[selectedBurst - 1].endSec.toFixed(2)}s`}</span>}
            </div>
            <p>{burstAnalysis.pacingSummary}</p>
            {bursts.map((b, i) => (
              <button
                key={b.index}
                type="button"
                disabled={busy}
                aria-pressed={selectedBurst === b.index}
                title={`${b.startSec.toFixed(2)}s – ${b.endSec.toFixed(2)}s`}
                className={`burst-row ${accelerating && i > 0 && b.durationSec < bursts[i - 1].durationSec ? "shorter" : ""}`}
                onClick={() => setSelectedBurst(selectedBurst === b.index ? null : b.index)}
              >
                <span>#{b.index}</span>
                <span className="burst-track"><i style={{ width: `${(100 * b.durationSec) / longest}%` }} /></span>
                <strong>{b.durationSec.toFixed(2)}s</strong>
                <span className="burst-gap">{b.gapFromPrevSec === null ? "Start" : `+ ${b.gapFromPrevSec.toFixed(2)}s gap`}</span>
              </button>
            ))}
          </div>
        )}

        {dhashNote && <div className="meta-strip">{dhashNote}</div>}
        {errorMsg && <div className="notice-banner notice-warn" role="alert">{errorMsg}</div>}
      </section>

      {/* Right column: Calibrated Readout + Dialect Persona + Viral PNG Card + Fundraising */}
      <aside className="panel readout" aria-busy={busy}>
        {!fused ? (
          <div>
            <h2 className="stage-title">What’s your pet saying?</h2>
            <p style={{ fontSize: "0.9rem", color: "var(--ink-muted)", marginTop: 8 }}>
              Add a photo or clip to see the mood estimate and the signals behind it. Pick Malaysian Manglish or Scientific for your caption.
            </p>
            <div className="panel-tight" style={{ marginTop: 14, background: "var(--canvas)" }}>
              <div style={{ fontWeight: 600, fontSize: "0.88rem", marginBottom: 6 }}>Share a card and support a rescue</div>
              <div style={{ fontSize: "0.84rem", color: "var(--ink-muted)" }}>
                Your 4:5 card pairs your pet with a PetFinder.my rescue. Try a simulated RM 5–15 donation to add a supporter badge.
              </div>
            </div>
          </div>
        ) : (
          <div>
            <div className="readout-heading">
              <span className={`state-badge ${fused.toneClass}`}>{fused.topLabel}</span>
              <span style={{ fontSize: "0.8rem", color: "var(--ink-muted)" }}>
                {fused.species !== "unknown" ? `${fused.species} · ` : ""}
                {(fused.confidence * 100).toFixed(0)}% conf · {fused.totalLatencyMs} ms
              </span>
            </div>

            {fused.status !== "rejected_non_pet" && (
              <div className="persona-bar" role="group" aria-label="Voice caption style">
                {VOICE_PERSONAS.map((p) => (
                  <button
                    key={p}
                    type="button"
                    aria-pressed={persona === p}
                    className={`persona-chip ${persona === p ? "active" : ""}`}
                    onClick={() => {
                      setPersona(p);
                      setShareCardUrl(null);
                    }}
                  >
                    {p}
                  </button>
                ))}
              </div>
            )}

            <blockquote
              className={`diary-quote ${persona === "Scientific" ? "scientific" : ""}`}
              key={persona}
              aria-live="polite"
            >
              “{activeQuote}”
            </blockquote>

            <div style={{ fontSize: "0.88rem", color: "var(--ink-muted)" }}>{fused.careGuidance}</div>

            {fused.distribution.length > 0 && (
              <div className="prob-list">
                {fused.distribution.map((row) => (
                  <div className="prob-row" key={row.key}>
                    <span>{row.label}</span>
                    <div className="prob-bar-track">
                      <div className="prob-bar-fill" style={{ width: `${Math.round(row.prob * 100)}%` }} />
                    </div>
                    <span style={{ textAlign: "right", fontWeight: 600 }}>{Math.round(row.prob * 100)}%</span>
                  </div>
                ))}
              </div>
            )}

            {/* One-Click Viral Shareable Card Generator */}
            {fused.status !== "rejected_non_pet" && (
              <div className="share-row">
                <button className="btn" type="button" disabled={busy} onClick={() => handleGenerateShareCard()}>
                  <Share2 size={15} /> Preview share card
                </button>
                <button className="btn btn-primary" type="button" disabled={busy} onClick={handleDownloadShareCard}>
                  <Download size={15} /> Download PNG card
                </button>
              </div>
            )}

            {shareCardUrl && (
              <div className="share-preview">
                <img src={shareCardUrl} alt="Shareable PawSignal rescue card preview" />
              </div>
            )}

            <div className="meta-strip">
              <span>Modalities: {fused.modalitiesUsed.join(" + ")}</span>
              <span>Inference: {fused.liveOnnxActive ? "Live browser ONNX" : "Fallback"}</span>
            </div>

            {/* Empathy-Matched Micro-Donation Card */}
            {matchedPet && (
              <div className="rescue-box">
                <h3>
                  <HeartHandshake size={16} style={{ verticalAlign: "-3px", marginRight: 6 }} />
                  Empathy match: help {matchedPet.name}
                </h3>
                <div style={{ fontSize: "0.85rem", color: "var(--ink)" }}>
                  Urgency score <strong>{(matchedPet.urgency_score * 100).toFixed(0)}/100</strong> · {matchedPet.age_months} months old · {matchedPet.need_label}
                </div>
                {matchedPet.snippet && (
                  <p style={{ fontSize: "0.82rem", color: "var(--ink-muted)", margin: "6px 0 0" }}>{matchedPet.snippet}</p>
                )}

                <div className="tier-row">
                  {[5, 10, 15].map((rm) => (
                    <button
                      key={rm}
                      type="button"
                      className={`tier-btn ${selectedRm === rm ? "selected" : ""}`}
                      onClick={() => setSelectedRm(rm)}
                    >
                      RM {rm}
                    </button>
                  ))}
                </div>
                <button
                  className="btn btn-primary"
                  style={{ width: "100%", justifyContent: "center" }}
                  type="button"
                  disabled={busy}
                  onClick={handleSimulatedDonate}
                >
                  Donate RM {selectedRm} & stamp HD supporter card (simulated)
                </button>
                {donatedReceipt && <div className="notice-banner notice-ok">{donatedReceipt}</div>}
              </div>
            )}

            {/* Anti-Bot Verified Sponsor Mission */}
            {mission && (
              <div className="mission-box">
                <div style={{ fontSize: "0.82rem", fontWeight: 700, color: "#934d04" }}>{mission.sponsor}</div>
                <div style={{ fontWeight: 600, fontSize: "0.9rem", margin: "4px 0 8px" }}>{mission.title}</div>
                <div style={{ fontSize: "0.85rem", marginBottom: 8 }}>{mission.prompt}</div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {mission.options.map((opt, idx) => (
                    <button
                      key={opt}
                      type="button"
                      className="btn"
                      style={{
                        justifyContent: "flex-start",
                        textAlign: "left",
                        borderColor: missionAnswer === idx ? "var(--emerald)" : undefined,
                      }}
                      onClick={() => handleSponsorMission(idx, false)}
                    >
                      {opt}
                    </button>
                  ))}
                </div>
                <div style={{ marginTop: 10, display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                    {botCheck ? (
                      botCheck.blocked ? (
                        <>
                          <ShieldAlert size={14} style={{ verticalAlign: "-2px", marginRight: 4 }} color="#b9382c" />
                          Risk {(botCheck.botRiskScore * 100).toFixed(0)}%
                        </>
                      ) : (
                        <>
                          <ShieldCheck size={14} style={{ verticalAlign: "-2px", marginRight: 4 }} color="#1e6b52" />
                          Verified organic ({(botCheck.botRiskScore * 100).toFixed(1)}% risk)
                        </>
                      )
                    ) : (
                      "Protected by live dHash + cadence anti-bot guard"
                    )}
                  </span>
                  <button
                    type="button"
                    className="btn btn-danger"
                    style={{ padding: "4px 9px", fontSize: "0.76rem" }}
                    onClick={() => handleSponsorMission(mission.correctIdx, true)}
                  >
                    Simulate bot attack
                  </button>
                </div>
                {missionStatus && (
                  <div className={`notice-banner ${missionStatus.ok ? "notice-ok" : "notice-warn"}`}>{missionStatus.text}</div>
                )}
              </div>
            )}

            <p className="disclaimer">
              Behavioral estimation tool for enrichment and PetFinder.my shelter fundraising only — not a substitute for veterinary diagnosis. Payment and brand sponsor hooks are simulated.
            </p>
          </div>
        )}
      </aside>
    </div>
  );
};
