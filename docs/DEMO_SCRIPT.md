# PawSignal — 3-Minute YouTube Demo Walkthrough Script (≤ 180 seconds)

## [0:00 – 0:25] The Problem & Zero-Cost Promise
- **Screen:** Open live deployed PawSignal web app (`Decode pet` studio) with Chrome DevTools **Network** tab visible (filtered to `Fetch/XHR` to prove zero backend inference calls!).
- **Narration:** "PetFinder.my shelters don't just need adoption matches — they need recurring money for vet bills and food. Banner ads pay pennies, and cloud VLM APIs cost more than shelters raise. PawSignal decodes cat and dog moods 100% inside the browser via ONNX at ~\$0.23 per 1,000 users."

## [0:25 – 1:15] Live Multi-Modal Decode + Viral Telemetry & Dialect Card
- **Screen:**
  1. Drag-and-drop a fresh unseen cat/dog photo (or short 4-frame video) → show crisp emerald telemetry corner brackets, live local ONNX latency (`9.02 MB` total suite), calibrated mood probabilities, and 4-frame video emotion timeline.
  2. Upload or record a meow/bark clip → show real **Multi-Burst Vocal Pacing** (`#1: 0.91s → #2: 0.44s → #3: 0.29s` — *"Calls getting shorter, rising urgency"*) + live 16 kHz Log-Mel spectrogram.
  3. Toggle persona between **Scientific** and **Malaysian Manglish** (*"Oi hooman, bowl empty already lah!"*), and show the 99.95% safety gate cleanly rejecting a non-pet image (coffee mug / laptop).

## [1:15 – 1:55] Viral Share Card + Empathy Micro-Donation + Anti-Bot Guard
- **Screen:** Scroll to the right panel:
  1. Show the **Empathy-Matched Shelter Pet** pulled from our PetFinder Urgency Model (`ROC-AUC 0.7721` across 14,993 profiles / 5,595 rescuers). Click **RM 10** → show simulated FPX/Touch 'n Go receipt AND the **instant locally-rendered 1080×1350 PNG Share Card** stamped with *"Rescuer Supporter Badge · RM 10 Care Pack"*.
  2. Complete the **Brand Sponsor Mission** normally → show organic verification releasing RM 1.50.
  3. Click **Simulate bot attack** (or re-upload the exact same photo twice) → show 64-bit perceptual `dHash` + click-cadence guard blocking the bot farm live (`Risk 96%`)!

## [1:55 – 2:30] Shelter Companion Mode (B2B Value for PetFinder.my Rescuers)
- **Screen:** Switch to **Shelter mode** tab → upload a blurry/dim shelter intake photo → show pixel-level Pawpularity prediction, recoverable lift checklist (`Blur -3.61 pts`, lighting warning), and auto-generated medical-fundraising tag.

## [2:30 – 2:55] Unit Economics & Reproducible Kaggle Notebooks
- **Screen:** Switch to **Impact & economics** tab → drag MAU slider (`1,000 → 5,000`), show `\$0.23` cost vs `\$234` net raised (`99.9%` margin) vs `-\$59.84` negative margin for Banner Ads + Cloud VLM, and briefly flash the verified Kaggle Notebook CV benchmark cards.
- **Closing:** "Open-source, offline-reproducible on Kaggle, and built to fund every overlooked rescue animal on PetFinder.my."
