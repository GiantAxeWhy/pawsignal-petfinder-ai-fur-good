# PawSignal: Browser-Native Cat & Dog Mood Decoding for Sustainable Digital Fundraising on PetFinder.my

> **Live Web App (Zero-Cost Static Host):** https://giantaxewhy.github.io/pawsignal-petfinder-ai-fur-good/  
> **Public Source Code:** https://github.com/GiantAxeWhy/pawsignal-petfinder-ai-fur-good  
> **Master Offline-Reproducible Kaggle Notebook:** https://www.kaggle.com/code/giantaxebao/pawsignal-master-petfinder-ai-fur-good  
> **Component Verified Notebooks:** Audio Dual-Stream (`01 v4`), PetFinder Urgency & Anti-Bot (`03 v2`), Unified 3-Head Vision (`05 v1`). Total shipped browser ONNX payload: **`9.02 MB`** (`8.72 MB` unified vision + `0.30 MB` audio).

---

## 1. Problem: Why Passive "Donate Now" Buttons Stall Animal Rescue
PetFinder.my has rehomed tens of thousands of animals across Malaysia, yet shelters and independent rescuers remain chronically short of recurring funds for food, sterilization, and emergency vet bills. Passive donation pages suffer from low repeat engagement, while naive monetization fails on unit economics:
1. **Display banner ads** yield only ~\$1.50–\$4.50 RPM (\$13.79/month per 1,000 MAU) — barely one bag of kibble.
2. **Cloud multimodal LLM/VLM APIs** cost \$55–\$100+/month per 1,000 active pet owners uploading photos or videos — creating a deeply negative margin (`-474.3%` when paired with ads) that cash-strapped shelters cannot sustain.

**PawSignal** flips this equation: we turn everyday pet owners' curiosity about their cats and dogs into a **100% browser-native, zero-GPU-server digital fundraising system** that also serves PetFinder.my rescuers as a free intake & photo-optimization companion.

---

## 2. Product Loop & How Money Flows to PetFinder.my Shelters
PawSignal runs as a lightweight static web app (standalone or embedded inside PetFinder.my) with zero backend inference calls:

1. **C-Side Pet Owner Studio (Viral Acquisition & Fundraising Loop):**
   - Owners drop a cat/dog photo, 4-frame video, audio clip, or record 4 seconds via microphone.
   - All vision and audio inference runs **100% locally in the browser via ONNX Runtime Web (WASM)** — pet media never leaves the device, and inference cost is **\$0.00**.
   - A telemetry HUD displays corner reticles, real-time 16 kHz amplitude waveforms, a 64×151 Log-Mel spectrogram, and **proportional vocal-burst pacing bars** (highlighting accelerating urgent meows/barks). Users receive a calibrated 5-state behavioral readout (*Relaxed & content*, *Seeking food or attention*, *Playful & engaged*, *Alert or anxious*, *Agitated or potential discomfort*) and toggle between **Malaysian Manglish** and **Scientific** captions, plus a one-click locally rendered **1080×1350 PNG Share Card** built for Instagram/TikTok/WhatsApp sharing.
   - **Channel A — Empathy-Matched Micro-Donations (Premium Feature):** Our PetFinder Urgency Model matches the user's pet species and emotional state to a real, high-need rescue animal (e.g., an injured or >100-day unadopted shelter cat/dog). A micro-donation of **RM 5–RM 15 (\$1.10–\$3.40)** stamps an HD gold **Rescue Supporter Badge** onto the shareable card and routes funds to that animal's care pack. *(FPX / Touch 'n Go eWallet / Stripe checkout hooks are explicitly labeled as simulated.)*
   - **Channel B — Anti-Bot Sponsor-Matched Missions (Community Engagement):** Replacing low-RPM banner ads, pet brands sponsor contextual 10-second welfare quizzes triggered by the detected state. Every **anti-bot-verified** organic completion releases **RM 1.50** from the sponsor pool to PetFinder.my shelters. *(Sponsor webhooks are explicitly labeled as simulated.)*

2. **B-Side Shelter Companion Mode (Rescuer Utility):**
   - Rescuers upload stray intake photos for an instant **pixel-level Pawpularity prediction**, actionable fixes (motion blur, dark-coat underexposure, framing), and automatic welfare/temperament tags to prioritize medical crowdfunding.

---

## 3. Data Science & Modeling (100% Offline-Reproducible Kaggle Notebooks)
Every model is trained end-to-end offline on Kaggle using only official PetFinder starter datasets and open public datasets (**zero live scraping of `petfinder.my`**), with strict anti-leakage GroupKFold splits, classical baselines, probability calibration, and honest failure-mode audits:

### A. Dual-Stream Cat & Dog Vocalization Branch (`audio_mood_fp32.onnx`, `0.30 MB`)
- **Data & DSP Parity:** `CatMeows` (440 clips, 21 cats: *Brushing*, *Waiting for food*, *Isolation stress*), `Cats-vs-Dogs Audio`, and `ESC-50` (48 non-pet ambient classes + held-out cat/dog OOD set). An exact 16 kHz, 3.0 s, 64×151 HTK-Slaney Log-Mel filterbank (`mel_filterbank.json`) ensures bit-for-bit browser Web Audio parity.
- **Anti-Leakage Validation & Distillation:** Strict 5-fold `StratifiedGroupKFold` by `cat_id` (zero voiceprint leakage) and official ESC-50 folds. After noticing our single-stream v3 CNN trailed a 90-feature LightGBM gate (`85.5%` vs `98.4%`), we built a **73,606-parameter Dual-Stream Pure-ONNX Network** combining a 2D SE-Mel-CNN with a pure-ONNX global per-Mel-band (`mean/std/max`) statistics branch distilled from our OOF LightGBM gate teacher:
  - **Species/Ambient Noise Gate:** Jumped from `85.53%` (`F1 0.8353`) → **`92.99%` accuracy / `0.9180` Macro-F1** (LogLoss halved `0.389 → 0.206`, `ECE 0.0151`, unseen ESC-50 OOD `58.75%`).
  - **CatMeows Unseen-Cat GroupKFold:** **`0.5214` Macro-F1** (beats LightGBM `0.4947` & LogReg `0.4712`); Temperature Scaling (`T=1.79`) slashes ECE from `0.097` → **`0.0426`** (vs LightGBM `0.317`). Subgroup audit honestly reports higher accuracy on Maine Coons (`63.3%`) than European Shorthairs (`50.4%`).

### B. Unified Single-Pass 3-Head Vision Model (`vision_unified_fp16.onnx`, `8.72 MB`)
Rather than shipping separate vision networks (`33.6 MB` in Phase 1), we merged all three visual tasks onto **one shared offline ImageNet-pretrained `MobileNetV3-Large` backbone** outputting `(gate_logits, emotion_logits, pawpularity)` in a single ~168 ms WASM pass:
1. **3-Class Pet Safety Gate (`non_pet / cat / dog`, 6,200 images):** Combines PetFinder cats & dogs with 79 non-pet `Caltech-101` object/face categories, validated by **holding out entire unseen object categories & unseen `RescuerID`s per fold** → **`98.08%` accuracy (`Macro-F1 0.9803`)** and **`99.95%` unseen non-pet rejection recall**.
2. **Facial Emotion (6,074 images, strict dHash Deduplication):** 64-bit perceptual `dHash` caught **1,175 near-duplicates (`19.3%`)**, grouped into **4,899 unique clusters** before 5-fold `StratifiedGroupKFold`. Upgrading from a linear probe (`74.2%`) to **2-view flip-averaged embeddings + Residual Bottleneck MLP (`1280→256→4`) with embedding-space Mixup** boosted strict single-view OOF accuracy to **`83.12%` / `0.8311` Macro-F1** (`dog_emotion: 77.5%`, `pets_facial_expression: 94.0%`, calibrated **ECE = `0.0154`** vs classical LightGBM `0.4597`).
3. **ALL 9,912 Official PetFinder Pawpularity Photos:** Because PetFinder's 12 binary flags alone could not beat the mean baseline (`RMSE 20.594` vs `20.591`, though confirming `Blur: -3.61 pts`, `Face: +2.33 pts`), our pixel-level `RidgeCV` (`alpha=10.0`) head cuts 5-fold RMSE across all 9,912 photos to **`18.593` (`-1.998` RMSE gain)**.
4. **Compression Parity Audit (Why FP16 Weight-Cast Beat Dynamic INT8):** Naive dynamic INT8 quantization (`4.56 MB`) degraded MobileNetV3's depthwise-separable `Conv + HardSwish` emotion cosine similarity to `0.548` and shifted Pawpularity by `6.0 pts`. Switching to **FP16 Weight-Cast** cut unified size to **`8.72 MB`** (`-74%` vs Phase 1 split models) with **`cosine >= 0.99999`** and **`max_abs_diff <= 0.008`** across all three heads.

### C. Shelter Urgency Matching & Hardened Anti-Bot Guard (Official PetFinder Data)
- **Shelter Urgency LightGBM (14,993 Adoption profiles, 5,595 unique rescuers):** Strict 5-fold `StratifiedGroupKFold` by `RescuerID` predicting `AdoptionSpeed == 4` or `Health >= 2` achieves **ROC-AUC = `0.7721`**, **PR-AUC = `0.6417`**. Top drivers (`desc_len`, `Age`, `Breed1`, `PhotoAmt`) power empathy matching and rescuer checklists.
- **Anti-Bot Guard:** Defends sponsor pools against 4 adversarial profiles (*rapid scripts*, *jittered headless browsers*, *non-pet spam*, and *stealthy photo replay farms* caught via browser 64-bit `dHash`). On 12,000 overlapping synthetic sessions, LightGBM reaches **ROC-AUC = `0.9992`** (vs unsupervised `IsolationForest` `0.9943`), delivering **97.75% bot recall** and **97.99% precision** at strict **0.5% human FPR** (`96.0%` recall on stealthy replay farms).

---

## 4. Operating Cost & Unit Economics (Per 1,000 MAU)
A 10,000-trial Monte Carlo simulation per **1,000 Monthly Active Users** (3.6 scans/user/month; conservative 5% micro-donation conversion at RM 8–15; 35% sponsor mission completion at RM 1–2):

| Architecture | Monthly Cost (P50) | Gross Raised (P50) | Net to Shelters (P10 / P50 / P90) | Net Margin |
| :--- | :---: | :---: | :---: | :---: |
| Banner Ads + Cloud VLM API | \$75.16 | \$13.79 | -\$113.16 / **-\$59.84** / -\$36.05 | -474.3% |
| Banner Ads + Browser ONNX | \$0.23 | \$13.79 | \$4.98 / **\$13.57** / \$30.36 | 98.5% |
| PawSignal + Cloud VLM API | \$75.16 | \$234.40 | \$62.78 / **\$153.68** / \$262.79 | 67.6% |
| **PawSignal + Browser ONNX (Ours)** | **\$0.23** | **\$234.40** | **\$161.03 / \$234.19 / \$338.13** | **99.9%** |

Static hosting (GitHub Pages / Cloudflare Pages free tier) + client-side ONNX keeps operating costs under **\$0.50 / 1,000 MAU**, making PawSignal immediately deployable by shelters with zero cloud bill.

---

## 5. Honest Limitations & Safeguards
1. **Behavioral Enrichment Only:** Vocalizations and facial expressions vary by breed, age, and context; PawSignal shows calibrated probabilities, abstains on non-pet or ambiguous inputs, and advises consulting a veterinarian for persistent distress.
2. **Dark Fur & Motion Blur:** Our subgroup audit documents lower accuracy on very dark and motion-blurred frames; the UI automatically down-weights low-quality photos and nudges users toward daylight shots.
3. **Simulated Financial Hooks & Synthetic Bot Benchmark:** Payment gateways (FPX/TNG/Stripe) and brand sponsor pools are simulated transparently; real-world bot distributions will require periodic retraining once deployed on live PetFinder.my traffic.
