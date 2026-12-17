# Execution Plan — PawSignal (PetFinder.my - AI Fur Good)

**Timeline**: 2026-12-16 → 2027-02-28 (UTC 23:59) (~10.5 weeks)  
**Target Score**: Maximize all 5 rubric axes (100 pts total) + align with all 3 Category Awards.

---

## 1. Rubric-to-Engineering Mapping

| Rubric Criterion | Weight | Concrete Implementation to Score 4/4 |
| :--- | :---: | :--- |
| **Data Science & Modeling** | 30% | 3 real specialist branches (Audio + Face/FGS + Pose) + Calibrated Multi-Modal Fusion + PetFinder Shelter Urgency LightGBM + Anti-Bot Anomaly Detector. Strict **GroupKFold (by animal ID)** & **pHash deduplication**, baseline comparisons, ablation studies, ECE calibration, honest failure analysis (black cats, flat-faced breeds, noisy backgrounds). |
| **Impact & Viability** | 30% | Replaces low-RPM banner ads with **Empathy-Matched Micro-Donations** ($1–$3) + **Brand Sponsor-Matched Missions** (RM 0.50–2.00 per verified completion). Explicit money-flow diagram, simulated payment/sponsor hooks clearly labeled, real ML anti-bot/dHash deduplication, Monte Carlo unit economics simulation across Conservative/Base/Optimistic scenarios. |
| **Functionality & UX** | 20% | Live static web app accepting fresh photo, audio (upload or live mic), or short video (MP4/WebM). Real-time browser overlays (pose skeleton, facial landmarks, spectrogram, confidence gauge), graceful edge-case handling (non-pet images rejected cleanly, low-confidence honest abstain), plus **Shelter Mode** tab. |
| **Operating Cost & Margin** | 10% | **100% client-side ONNX Runtime Web / WebGPU** inference (total quantized bundle target < 25 MB, lazy-loaded per modality). Static hosting on Cloudflare Pages / Vercel free tier. Hosting + inference cost per 1,000 MAU ≈ **$0.00–$0.50** vs projected fundraising **$180–$650 / 1,000 MAU**. |
| **Writeup & Demo Video** | 10% | Crisp ≤1,500-word Kaggle Writeup + ≤3-min YouTube demo testing fresh unseen cat/dog inputs, showing zero-backend inference in DevTools Network tab, demonstrating anti-bot blocking, and presenting transparent cost & limitation tables. |

---

## 2. Dataset Manifest (100% Open-Source, Zero Live Scraping)

> **Hard Rule Check**: NEVER scrape or query `petfinder.my` live website/app.

### Modality A: Voice / Vocalization (Cat & Dog)
1. **CatMeows** (Zenodo / Kaggle `Cat Meow Classification` / HF `zeddez/CatMeows`)
   - 21 cats, 440 recordings, 3 ground-truth contexts: `waiting_for_food`, `isolation`, `brushing`.
   - Split rule: **StratifiedGroupKFold by `cat_id`** (never leak same cat across train/val).
2. **Barkopedia** (`ArlingtonCL2/Barkopedia_Dog_Act_Env`)
   - Real-world canine vocalizations with behavior/environment context labels.
3. **DogSpeak** (`ArlingtonCL2/DogSpeak_Dataset`)
   - 77k bark segments across 156 dogs / 5 breeds (subset used for acoustic pretraining / robustness & OOD testing).
4. **AudioSet / ESC-50 animal subset**
   - Negative class (`not_pet_sound` / ambient noise) + auxiliary vocal classes (`purr`, `hiss`, `growl`, `whimper`).

### Modality B: Facial Expression & Welfare (Cat & Dog)
1. **Dog Emotion Dataset** (HF `Dewa/Dog_Emotion_Dataset_v2` / Kaggle `Dog Emotion`)
   - 4 classes: `happy`, `relaxed`, `sad`, `angry`.
   - Preprocessing: **pHash near-duplicate removal** BEFORE train/val split!
2. **CatFLW** (`martvelge/CatFLW`) & **DogFLW**
   - 48 anatomical cat facial landmarks (CatFACS) → compute Feline Grimace Scale (FGS) geometric proxies (ear flattening angle, orbital eye aspect ratio, muzzle width/height tension).
3. **Pet's Facial Expression Dataset** (Kaggle)
   - Cat + dog emotion labels for unified vision head validation.

### Modality C: Body Posture & Kinematics (Cat & Dog)
1. **AP-10K** (`AlexTheBad/AP-10K`) — filtered to `cat` & `dog` species (17 keypoints).
   - Pretrained edge model: `RTMPose-Animal-AP10K` (or `YOLO11n-pose` fine-tuned on AP-10K cat+dog).
   - Derived biomechanical features: spine arch angle, head-shoulder pitch, crouch height ratio, tail-base elevation, frame-to-frame motion variance (video clips).

### Fundraising, Urgency & Anti-Abuse Data
1. **PetFinder.my Competition Starter Dataset** (+ official historical Kaggle datasets `PetFinder.my Adoption Prediction` & `Pawpularity` if permitted/linked).
   - Train **Shelter Urgency & Neglect-Risk Model (LightGBM)** to prioritize hard-to-adopt / medical-need pets for empathy-matched donations.
2. **Transparent Synthetic Event Log (documented in Notebook)**
   - Simulate realistic user sessions + coordinated bot/replay attacks to train and benchmark the **Anti-Abuse Scorer** (ROC-AUC, precision@recall, false positive rate on normal users) and **Monte Carlo Unit Economics**.

---

## 3. Target Browser ONNX Model Budget (< 25 MB Total, Lazy Loaded)

| Model | Role | Architecture | Target Size (INT8/FP16 ONNX) | Browser Latency (CPU/WebGPU) |
| :--- | :--- | :--- | :---: | :---: |
| `pet_gate.onnx` | Cat/Dog detection + face/body crop + non-pet rejection | `YOLO11n` (filtered cat/dog) | ~3.0–5.5 MB | ~25–60 ms |
| `audio_mood.onnx` | Cat/Dog vocal context & arousal/valence | MobileNetV3-Small / Mel-CNN (distilled from AST) | ~2.5–4.5 MB | ~15–30 ms |
| `face_emotion.onnx` | Dog 4-class emotion + Cat mood/welfare classifier | MobileNetV3-Large / ConvNeXt-Atto | ~4.0–6.0 MB | ~20–40 ms |
| `pose_ap10k.onnx` | 17-keypoint body posture + biomechanical ratios | RTMPose-t / YOLO11n-pose (AP-10K cat+dog) | ~3.5–6.0 MB | ~25–50 ms |
| `cat_landmarks.onnx` | 48-point CatFLW facial geometry (FGS indicators) | Lightweight MobileNet/PFLD | ~2.0–3.5 MB | ~15–25 ms |
| `fusion_meta.json` | Calibrated Bayesian Fusion + Urgency + Anti-Bot rules/trees | Calibrated weights + LightGBM JSON/JS | < 0.3 MB | < 2 ms |

*Total active payload stays tiny, cached permanently in browser Cache API / IndexedDB on repeat visits.*

---

## 4. Phased Build Schedule

### Phase 1 (Weeks 1–2): Data Audit, Baselines & Audio + Face Models on Colab
- Verify PetFinder.my starter dataset schema on Kaggle.
- Build **Notebook 01 (Audio)**: CatMeows + Barkopedia + ESC-50 noise gate → GroupKFold CV → train & export `audio_mood.onnx`.
- Build **Notebook 02 (Vision - Face & Pose)**: Dog Emotion (pHash deduped!) + Pet Expression + CatFLW FGS geometry + AP-10K pose → export `pet_gate.onnx`, `face_emotion.onnx`, `pose_ap10k.onnx`.

### Phase 2 (Weeks 3–4): Multi-Modal Fusion, PetFinder Urgency & Anti-Bot Models
- Build **Notebook 03 (Fusion & Fundraising DS)**:
  - Calibrated multi-modal probability fusion (supports any subset: photo-only, audio-only, video).
  - PetFinder Shelter Urgency LightGBM model (predicting slow-adoption / medical-need risk).
  - Anti-Bot & Fraud Detection benchmark (dHash + session cadence Isolation Forest / LightGBM).
  - Monte Carlo Unit Economics (cost vs fundraising per 1,000 MAU).
- Consolidate all experiments into a single clean, reproducible **Master Kaggle Notebook**.

### Phase 3 (Weeks 5–7): Static Web App (Browser ONNX Inference + UX Polish)
- Build responsive web app (Vite + React/TypeScript + Tailwind + `onnxruntime-web`).
- Implement live canvas keypoint/bbox visualization, Web Audio spectrogram, video frame sampler, "Pet Voice Card" generator, Empathy-Matched Donation simulator (clearly labeled), Sponsor Mission with live Anti-Bot guard, and **Shelter Mode** plugin preview.
- Cross-test on fresh unseen cat/dog photos, videos, and non-pet edge cases (human faces, blurry shots, silence, noisy room).

### Phase 4 (Weeks 8–10): Deployment, Stress Testing, Video & Writeup
- Deploy to Cloudflare Pages / Vercel (verify zero server cost & fast cold load).
- Benchmark browser memory/latency on desktop & mobile.
- Record ≤3 min YouTube walkthrough demo.
- Polish ≤1,500-word Kaggle Writeup, double-check public notebook reproducibility & zero leaked secrets, submit before **2027-02-28 23:59 UTC**.
