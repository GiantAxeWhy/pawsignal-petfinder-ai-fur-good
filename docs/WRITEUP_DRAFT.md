# PawSignal: Browser-Native Cat & Dog Mood Decoding for Sustainable Digital Fundraising on PetFinder.my

> **Status:** All metrics below are directly verified from our offline-reproducible Kaggle Notebooks (`01_audio_mood_onnx` v4, `03_petfinder_urgency_antibot_econ` v2, `05_unified_vision_gate_emotion_pawpularity_onnx` v1). Total shipped browser ONNX payload: **`9.02 MB`** (`8.72 MB` unified 3-head vision + `0.30 MB` dual-stream audio). Word count verified ≤ 1,500 words.

---

## 1. Problem: Why Passive "Donate Now" Buttons Stall Animal Rescue
PetFinder.my has helped rehome tens of thousands of animals across Malaysia, yet shelters and independent rescuers remain chronically short of recurring funds for food, sterilization, and emergency vet bills. Passive "Donate Now" pages suffer from low repeat engagement, while naive monetization workarounds fail on unit economics:
1. **Display banner ads** yield only ~\$1.50–\$4.50 RPM (\$13.80/month per 1,000 MAU), barely covering a single bag of kibble.
2. **Cloud multimodal LLM/VLM APIs** cost \$55–\$100+/month per 1,000 active pet owners uploading photos or videos — creating a deeply negative margin (`-474%` when paired with ads) that cash-strapped shelters cannot sustain.

**PawSignal** flips this equation: we turn everyday pet owners' curiosity about their own cats and dogs into a **100% browser-native, zero-GPU-server digital fundraising system** that simultaneously serves PetFinder.my shelters as a free intake & photo-optimization companion.

---

## 2. How PawSignal Works & How Money Flows to Shelters
PawSignal operates as a lightweight static web app (deployable standalone or embedded directly inside PetFinder.my) with two tightly coupled sides:

1. **C-Side Pet Owner Studio (Acquisition & Funding Engine):**
   - Pet owners upload a fresh cat/dog photo, short video, or record a 3-second meow/bark clip via microphone.
   - All inference runs **locally in the user's browser via ONNX Runtime Web (WASM)** — pet media never leaves the device, and inference cost is **\$0.00**.
   - Users immediately receive a calibrated 5-state behavioral & welfare readout (*Relaxed & content*, *Seeking food or attention*, *Playful & engaged*, *Alert or anxious*, *Agitated or potential discomfort*) plus a shareable "Inner Voice" diary card (clearly labeled as behavioral enrichment, not veterinary diagnosis).
   - **Funding Channel A — Empathy-Matched Micro-Donations (Premium Feature):** Our PetFinder Urgency Model matches the user's pet species and emotional state to a real, high-need rescue animal (e.g., an injured or >100-day unadopted shelter cat/dog). A micro-donation of **RM 5–RM 15 (\$1.10–\$3.40)** unlocks the full multi-modal diary & welfare card and routes funds directly to that animal's care pack. *(Note: FPX / Touch 'n Go eWallet / Stripe checkout hooks are explicitly marked as simulated in this prototype.)*
   - **Funding Channel B — Anti-Bot Sponsor-Matched Missions (Community Engagement):** Replacing low-RPM banner ads, pet-care brands sponsor contextual 10-second welfare micro-quizzes triggered by the detected state. Every **anti-bot-verified** organic completion releases **RM 1.50** from the sponsor pool to PetFinder.my shelters. *(Brand sponsor webhooks are explicitly marked as simulated.)*

2. **B-Side Shelter Companion Mode (Rescuer Utility):**
   - Rescuers upload stray intake photos and receive an instant **pixel-level Pawpularity prediction**, actionable photo fixes (sharpness, dark-coat underexposure, framing coverage), and automatic welfare/temperament tags to prioritize medical crowdfunding.

---

## 3. Data Science & Modeling (Reproducible Offline Kaggle Notebooks)
Every model is trained end-to-end in offline-reproducible Kaggle Notebooks with strict anti-leakage validation, classical baselines, probability calibration, and honest error audits:

### A. Dual-Stream Cat & Dog Vocalization Branch (`audio_mood_fp32.onnx`, `0.30 MB`)
- **Data & DSP Parity:** `CatMeows` (440 clips, 21 cats, contexts: *Brushing*, *Waiting for food*, *Isolation stress*), `Cats-vs-Dogs Audio`, and `ESC-50` (48 non-pet ambient classes + held-out cat/dog OOD test). Exact 16 kHz, 3.0 s, 64×151 HTK-Slaney Log-Mel filterbank exported (`mel_filterbank.json`) for bit-for-bit browser Web Audio parity.
- **Anti-Leakage Split & Architecture Iteration:** Strict 5-fold `StratifiedGroupKFold` by `cat_id` (zero voiceprint leakage) and official ESC-50 folds. After observing our single-stream v3 CNN trailed our 90-feature LightGBM gate (`85.5%` vs `98.4%`), we designed a **73K-param Dual-Stream Pure-ONNX Network** combining a 2D SE-Mel-CNN with a pure-ONNX global per-Mel-band (`mean/std/max`) spectral-statistics branch distilled from our OOF LightGBM gate teacher:
  - **Species/Ambient Noise Gate:** Jumped from `85.53%` (`F1 0.8353`) → **`92.99%` accuracy / `0.9180` Macro-F1** (LogLoss nearly halved `0.389 → 0.206`, `ECE 0.0151`, unseen ESC-50 OOD `58.75%`).
  - **CatMeows Unseen-Cat GroupKFold:** **`0.5214` Macro-F1** (beats LightGBM `0.4947` & LogReg `0.4712`); Temperature Scaling (`T=1.79`) slashes ECE from `0.097` → **`0.0426`** (vs LightGBM `0.317`). Subgroup audit honestly documents higher accuracy on Maine Coons (`63.3%`) than European Shorthairs (`50.4%`).

### B. Unified Single-Pass 3-Head Vision Model (`vision_unified_fp16.onnx`, `8.72 MB`)
Rather than shipping separate vision networks (`33.6 MB` in Phase 1), we merged all three visual tasks onto **one shared offline ImageNet-pretrained `MobileNetV3-Large` backbone** outputting `(gate_logits, emotion_logits, pawpularity)` in a single browser pass:
1. **3-Class Pet Safety Gate (`non_pet / cat / dog`, 6,200 images):** Combines PetFinder cats & dogs with 79 non-pet `Caltech-101` object/face categories, validated by **holding out entire unseen object categories & unseen `RescuerID`s per fold** → **`98.08%` accuracy (`Macro-F1 0.9803`)** and **`99.95%` unseen non-pet rejection recall**.
2. **Facial Emotion (6,074 images, strict dHash Deduplication):** 64-bit perceptual `dHash` caught **1,175 near-duplicates (`19.3%`)**, grouped into **4,899 unique clusters** before 5-fold `StratifiedGroupKFold`. Upgrading from a linear probe (`74.2%`) to **2-view flip-averaged embeddings + Residual Bottleneck MLP (`1280→256→4`) with embedding-space Mixup** boosted strict single-view OOF accuracy to **`83.12%` / `0.8311` Macro-F1** (`dog_emotion: 77.5%`, `pets_facial_expression: 94.0%`, calibrated **ECE = `0.0154`** vs classical LightGBM `0.4597`).
3. **ALL 9,912 Official PetFinder Pawpularity Photos:** Because PetFinder's 12 binary flags alone could not beat the mean baseline (`RMSE 20.594` vs `20.591`, though confirming `Blur: -3.61 pts`, `Face: +2.33 pts`), our pixel-level `RidgeCV` (`alpha=10.0`) head cuts 5-fold RMSE across all 9,912 photos to **`18.593` (`-1.998` RMSE gain!)**.
4. **Compression Parity Audit (Why FP16 Weight-Cast Beat Dynamic INT8):** Naive dynamic INT8 quantization (`4.56 MB`) degraded MobileNetV3's depthwise-separable `Conv + HardSwish` emotion cosine similarity to `0.548` and shifted Pawpularity by `6.0 pts`. Switching to **FP16 Weight-Cast** cut unified size to **`8.72 MB`** (`-74%` vs Phase 1 split models) with **`cosine >= 0.99999`** and **`max_abs_diff <= 0.008`** across all three heads!

### C. Shelter Urgency Matching & Hardened Anti-Bot Guard (Official PetFinder Starter Data)
- **Shelter Urgency LightGBM (14,993 Adoption profiles, 5,595 unique rescuers):** Using strict 5-fold `StratifiedGroupKFold` by `RescuerID` (zero rescuer leakage), predicting `AdoptionSpeed == 4` or `Health >= 2` achieves **ROC-AUC = `0.7721`**, **PR-AUC = `0.6417`**. Top drivers (`desc_len`, `Age`, `Breed1`, `PhotoAmt`) guide both empathy matching and rescuer feedback.
- **Anti-Bot Guard:** Protects sponsor pools against 4 realistic adversarial profiles (*rapid scripts*, *jittered headless browsers*, *non-pet spam*, and *stealthy photo replay farms* caught via browser-computed 64-bit `dHash`). On 12,000 overlapping synthetic sessions, LightGBM achieves **ROC-AUC = `0.9992`** (vs unsupervised `IsolationForest` `0.9943`), delivering **97.75% bot recall** and **97.99% precision** at a strict **0.5% human false-positive rate** (`96.0%` recall even on stealthy replay farms).

---

## 4. Operating Cost & Unit Economics (Per 1,000 MAU)
We ran a 10,000-trial Monte Carlo simulation comparing four architectures per **1,000 Monthly Active Users** (mean 3.6 scans/user/month; conservative 5% micro-donation conversion at RM 8–15; 35% sponsor mission completion at RM 1–2):

| Architecture | Monthly Cost (P50) | Gross Raised (P50) | Net to Shelters (P10 / P50 / P90) | Net Margin |
| :--- | :---: | :---: | :---: | :---: |
| Banner Ads + Cloud VLM API | \$75.16 | \$13.79 | -\$113.16 / **-\$59.84** / -\$36.05 | -474.3% |
| Banner Ads + Browser ONNX | \$0.23 | \$13.79 | \$4.98 / **\$13.57** / \$30.36 | 98.5% |
| PawSignal + Cloud VLM API | \$75.16 | \$234.40 | \$62.78 / **\$153.68** / \$262.79 | 67.6% |
| **PawSignal + Browser ONNX (Ours)** | **\$0.23** | **\$234.40** | **\$161.03 / \$234.19 / \$338.13** | **99.9%** |

Running static hosting (Cloudflare Pages / Vercel free tier) plus client-side ONNX keeps operating costs under **\$0.50 / 1,000 MAU**, enabling shelters and independent rescuers to adopt PawSignal with virtually zero overhead.

---

## 5. Honest Limitations & Safeguards
1. **Not Veterinary Diagnosis:** Animal vocalizations and facial expressions vary by breed, age, and context; PawSignal displays calibrated probabilities, abstains on low confidence or non-pet inputs, and advises consulting a vet for persistent distress.
2. **Dark Fur & Motion Blur:** Our failure-mode audit documents lower accuracy on very dark (`VeryDark` quintile) and blurry photos (`VeryBlurry` quintile); the UI automatically down-weights low-quality frames and nudges users toward daylight shots.
3. **Simulated Financial Hooks & Synthetic Bot Benchmark:** Payment gateways (FPX/TNG/Stripe) and brand sponsor pools are simulated transparently, and real-world bot distributions will require periodic retraining once deployed on live PetFinder.my traffic.
