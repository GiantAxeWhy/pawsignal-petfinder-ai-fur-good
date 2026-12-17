# PawSignal — PetFinder.my AI Fur Good

![PawSignal Hero Overview](docs/cover_image.png)

> **Browser-Native Multi-Modal Cat & Dog Mood Decoder & Digital Fundraising System**  
> **Live Demo (Zero-Cost Static Host):** https://giantaxewhy.github.io/pawsignal-petfinder-ai-fur-good/  
> **Master Kaggle Notebook (End-to-End Offline Reproducible, `COMPLETE`):** https://www.kaggle.com/code/giantaxebao/pawsignal-master-petfinder-ai-fur-good  
> **Narrated HD Demo Video (2m44s, 1080p):** [`docs/pawsignal_demo_video.mp4`](docs/pawsignal_demo_video.mp4)  
> **Final Kaggle Writeup (1,397 words ≤ 1,500):** [`docs/WRITEUP_DRAFT.md`](docs/WRITEUP_DRAFT.md)  
> **Competition:** [PetFinder.my - AI Fur Good (Kaggle)](https://www.kaggle.com/competitions/petfinder-ai-fur-good)  
> **Target Tracks:** Main Track (\$20k/\$10k/\$5k) + Budget Deployment (\$5k) + Community Engagement (\$5k) + Premium Feature (\$5k)

---

## Why PawSignal?

Passive "Donate Now" pages struggle with repeat engagement, while naive monetization either earns too little (display ads: ~\$13.79/mo per 1,000 MAU) or loses money on cloud inference (cloud VLM APIs: ~\$75.16/mo → **-474.3% net margin**).

**PawSignal** turns everyday cat & dog owners' curiosity into a **100% browser-native, zero-GPU-server digital fundraising loop** running on **`9.02 MB`** of compressed ONNX models right inside the user's browser (**\$0.23/mo per 1,000 MAU → 99.9% net margin to PetFinder.my shelters**):

1. **Telemetry Pet Mood Decoder & Shareable 4:5 PNG Card (Acquisition + Viral Loop)**
   - Upload a photo, 4-frame video, audio clip, or record 4 seconds via microphone — all inference runs locally via `onnxruntime-web` (WASM); pet media never leaves the device.
   - Real-time scanline HUD, 16 kHz amplitude waveform, Log-Mel spectrogram, and **proportional vocal-burst duration bars** (highlighting accelerating urgent meows/barks).
   - Switch between **Malaysian Manglish** and **Scientific** personas, then generate a **1080×1350 PNG Share Card** paired with a real urgent PetFinder.my rescue animal.
2. **Empathy-Matched Micro-Donations (Premium Feature)**
   - Matches your pet's species & emotional state to an urgent real PetFinder.my rescue animal scored by our Rescuer-grouped LightGBM Urgency Model (`ROC-AUC 0.7721`).
   - Simulated RM 5 / RM 10 / RM 15 care-pack micro-donations stamp an HD gold **Rescue Supporter Badge** onto the shareable card. *(Payment hooks are explicitly labeled as simulated.)*
3. **Anti-Bot Sponsor-Matched Missions (Community Engagement)**
   - Replaces low-RPM banner ads with contextual 10-second pet welfare quizzes releasing RM 1.50 sponsor matches per verified organic completion.
   - Protected by a hardened **dHash + behavioral cadence Anti-Bot Guard** (`ROC-AUC 0.9992`, `97.75%` bot recall at `< 0.5%` human FPR, `96.0%` recall on stealth photo-replay farms). *(Sponsor webhooks are explicitly labeled as simulated.)*
4. **Shelter Companion Mode (B2B Rescuer Utility)**
   - Free intake photo audit predicting **pixel-level PetFinder Pawpularity** (`RMSE 18.593`, `-1.998` better than baseline) plus actionable lighting/sharpness fixes.

---

## Shipped Client-Side ONNX Models (`9.02 MB` Total)

| Model Artifact | Size | Task & Verified Offline Kaggle CV | WASM Latency |
| :--- | :---: | :--- | :---: |
| `web/public/models/vision_unified_fp16.onnx` | **8.72 MB** | Single-pass 3-Head MobileNetV3-Large (lossless FP16 weight-cast, `cos >= 0.99999`):<br>• **3-Class Safety Gate** (`non_pet/cat/dog`, unseen Caltech-101 categories): **`98.08%` Acc**, **`99.95%`** unseen non-pet rejection<br>• **Facial Emotion** (6,074 imgs, 64-bit dHash deduped → 4,899 clusters, 5-fold GroupKFold): **`83.12%` Acc / `0.8311` F1**, **`ECE 0.0154`**<br>• **PetFinder Pawpularity** (all 9,912 official photos, 5-fold CV): **`RMSE 18.593`** (`-1.998` vs baseline) | ~168 ms |
| `web/public/models/audio_mood_fp32.onnx` | **0.30 MB** | 73K-param Dual-Stream SE-CNN + Global Mel-Band Stats (distilled from LightGBM teacher):<br>• **Species/Noise Gate** (CatMeows + ESC-50 + Cats-vs-Dogs): **`92.99%` Acc / `0.9180` F1**, **`ECE 0.0151`**<br>• **CatMeows Unseen-Cat GroupKFold**: **`0.5214` Macro-F1**, **`ECE 0.0426`** | ~2.1 ms |

---

## Reproducible Kaggle Notebooks (100% Offline, Zero External Scraping)

- **Master All-in-One Submission Notebook:** [`notebooks/00_pawsignal_master_submission.ipynb`](notebooks/00_pawsignal_master_submission.ipynb) ([Kaggle Kernel](https://www.kaggle.com/code/giantaxebao/pawsignal-master-petfinder-ai-fur-good))
- **Component Notebooks (Individually Verified `COMPLETE` on Kaggle):**
  - Audio Dual-Stream (`01 v4`): [`notebooks/01_audio_mood_onnx.ipynb`](notebooks/01_audio_mood_onnx.ipynb)
  - PetFinder Urgency + Anti-Bot + Monte Carlo Unit Economics (`03 v2`): [`notebooks/03_petfinder_urgency_antibot_econ.ipynb`](notebooks/03_petfinder_urgency_antibot_econ.ipynb)
  - Unified 3-Head Vision (`05 v1`): [`notebooks/05_unified_vision_gate_emotion_pawpularity_onnx.ipynb`](notebooks/05_unified_vision_gate_emotion_pawpularity_onnx.ipynb)

---

## Local Development & Build

```bash
cd web
npm ci
npm run dev      # http://localhost:5173
npm run build    # Static bundle -> web/dist (deploys cleanly to GitHub Pages / Cloudflare Pages)
```

---

## Responsible AI & Compliance
- **Zero Live Scraping:** Uses only official Kaggle PetFinder starter datasets and open public datasets; never queries or scrapes `petfinder.my`.
- **Behavioral Enrichment Only:** Clearly displays calibrated uncertainty and disclaimers; never substitutes for veterinary diagnosis.
- **Transparent Simulation:** FPX / Touch 'n Go / Stripe checkout and brand sponsor webhooks are explicitly labeled as simulated.
