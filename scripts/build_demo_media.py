#!/usr/bin/env python3
"""
Build the competition 16:9 Cover Image (`docs/cover_image.png`) and
<= 3-minute narrated 1080p HD walkthrough video (`docs/pawsignal_demo_video.mp4`)
using real live GitHub Pages screenshots, the user's demo cat Share Card,
and the offline-verified Master Kaggle Notebook benchmark charts.

Split into --tts-only (macOS `say` narration synthesis) and --render-only (pure ffmpeg rendering).
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path("/Users/wanghaoyi/Desktop/公司相关/fde/petfinder-ai-fur-good")
MEDIA = ROOT / "docs" / "media"
COVER_OUT = ROOT / "docs" / "cover_image.png"
VIDEO_OUT = ROOT / "docs" / "pawsignal_demo_video.mp4"
NARRATION_DIR = Path(
    "/Users/wanghaoyi/.gemini/antigravity/brain/795b67d7-b5c4-48ae-abec-1035a9ba79de/scratch/demo_narration"
)

FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"

CHAPTERS = [
    {
        "id": "01_intro",
        "img": COVER_OUT,
        "mode": "cover",
        "badge": "",
        "title": "",
        "subtitle": "",
        "kpi": "",
        "narration": (
            "Meet PawSignal: a one hundred percent browser-native cat and dog mood decoder "
            "built to power sustainable digital fundraising for PetFinder dot my. "
            "Passive donate buttons stall, banner ads pay pennies, and cloud vision APIs cost more than shelters raise. "
            "PawSignal solves both problems at twenty-three cents per thousand users."
        ),
    },
    {
        "id": "02_decode",
        "img": MEDIA / "01_live_decode_studio.png",
        "mode": "standard",
        "badge": "LIVE DEMO · 01 / 07",
        "title": "Zero-Server Browser ONNX Inference (9.02 MB Total)",
        "subtitle": "Live on GitHub Pages: 80.9 ms vision inference on a real tabby cat + 16 kHz waveform & Manglish caption.",
        "kpi": "2 ONNX · 9.02 MB · $0.00 Server",
        "narration": (
            "Everything runs locally inside the user's browser on nine point zero two megabytes of compressed ONNX models, "
            "with zero backend GPU servers and zero network inference calls. "
            "Here is our live GitHub Pages deployment decoding a real tabby cat in eighty milliseconds, "
            "fusing facial expression with a sixteen kilohertz vocalization spectrogram and Malaysian Manglish or Scientific captions."
        ),
    },
    {
        "id": "03_bursts",
        "img": MEDIA / "02_live_share_card_and_bursts.png",
        "mode": "standard",
        "badge": "LIVE DEMO · 02 / 07",
        "title": "Acoustic Burst Pacing & Instant On-Device Share Card",
        "subtitle": "Interactive vocal burst timeline (#1 0.87s -> #2 0.54s -> #3 0.37s) highlights rising urgency live.",
        "kpi": "16 kHz DSP · Bit-for-Bit Parity",
        "narration": (
            "When vocal bursts shorten from zero point eight seven seconds down to zero point three seven seconds, "
            "PawSignal flags rising urgency on an interactive timeline and renders a ready-to-share "
            "ten-eighty by thirteen-fifty PNG rescue card directly on the user's device."
        ),
    },
    {
        "id": "04_card",
        "img": MEDIA / "03_live_share_card_1080x1350.png",
        "mode": "portrait_card",
        "badge": "VIRAL LOOP · 03 / 07",
        "title": "Empathy-Matched Rescue Share Card",
        "subtitle": "Turning everyday pet curiosity into high-margin micro-donations for PetFinder.my shelters.",
        "kpi": "RM 5-15 Care Pack -> Gold Rescue Supporter Badge",
        "narration": (
            "Each card pairs the owner's pet with an urgent rescue animal ranked by our PetFinder Urgency Model "
            "across fourteen thousand nine hundred ninety-three real profiles. "
            "A simulated RM five to fifteen micro-donation stamps a gold Rescue Supporter Badge onto the card, "
            "turning pet pride into organic viral fundraising."
        ),
    },
    {
        "id": "05_gate",
        "img": MEDIA / "04_live_non_pet_gate.png",
        "mode": "standard",
        "badge": "SAFETY GATE · 04 / 07",
        "title": "99.95% Unseen Non-Pet Edge-Case Safety Gate",
        "subtitle": "Validated on 79 held-out unseen Caltech-101 object categories: refuses charts & room noise honestly.",
        "kpi": "98.1% 3-Class Acc · 99.95% Reject",
        "narration": (
            "Honest AI knows when to abstain. Trained with seventy-nine held-out unseen Caltech-101 object categories, "
            "our unified vision gate rejects non-pet images at ninety-nine point nine five percent recall "
            "instead of hallucinating a fake pet mood."
        ),
    },
    {
        "id": "06_antibot",
        "img": MEDIA / "05_live_antibot_fundraising.png",
        "mode": "standard",
        "badge": "ANTI-BOT · 05 / 07",
        "title": "Brand Sponsor Missions + Perceptual dHash Anti-Bot Guard",
        "subtitle": "Blocks scripted click cadence & stealth photo replay farms live (ROC-AUC 0.9992, 97.8% recall @ 0.5% FPR).",
        "kpi": "Anti-Bot ROC-AUC 0.9992",
        "narration": (
            "Replacing low-margin banner ads, contextual ten-second welfare missions release RM one point five zero brand matches "
            "per verified organic completion. Our sixty-four-bit perceptual dHash and cadence guard blocks scripted click farms "
            "and stealth photo replay attacks at ninety-seven point eight percent recall with under zero point five percent human false positives."
        ),
    },
    {
        "id": "07_shelter",
        "img": MEDIA / "06_live_shelter_mode.png",
        "mode": "standard",
        "badge": "B2B UTILITY · 06 / 07",
        "title": "Shelter Companion Mode for PetFinder.my Rescuers",
        "subtitle": "Pixel-level Pawpularity prediction across all 9,912 official photos (RMSE 18.59, -2.00 gain over baseline).",
        "kpi": "9,912 Photos · -2.00 RMSE Gain",
        "narration": (
            "For PetFinder dot my rescuers, Shelter Companion Mode reuses the exact same browser models "
            "to predict pixel-level Pawpularity trained on all nine thousand nine hundred twelve official PetFinder photos, "
            "highlighting blur, lighting fixes, and stressed animals needing priority medical funds."
        ),
    },
    {
        "id": "08_econ",
        "img": MEDIA / "07_live_impact_economics.png",
        "mode": "standard",
        "badge": "UNIT ECONOMICS · 07 / 07",
        "title": "99.9% Net Margin to Shelters ($0.23 Cost vs $234 Net / 1k MAU)",
        "subtitle": "Interactive unit economics & live-loaded verified Kaggle Notebook validation metrics.",
        "kpi": "$234.19 Net / mo · 99.9% Margin",
        "narration": (
            "In a ten-thousand-trial Monte Carlo simulation per thousand monthly active users, "
            "banner ads with cloud vision APIs lose sixty dollars a month, "
            "while PawSignal on browser ONNX nets two hundred thirty-four dollars at ninety-nine point nine percent margin."
        ),
    },
    {
        "id": "09_kaggle",
        "img": MEDIA / "08_kaggle_master_benchmarks.png",
        "mode": "standard",
        "badge": "REPRODUCIBLE · MASTER NOTEBOOK",
        "title": "100% Offline-Reproducible Master Kaggle Notebook",
        "subtitle": "Live: giantaxewhy.github.io/pawsignal-petfinder-ai-fur-good  ·  Zero scraping  ·  Lossless FP16 (cos >= 0.99999)",
        "kpi": "Zero Scraping · Complete on Kaggle",
        "narration": (
            "Every model, dHash deduplication check, lossless FP16 weight-cast audit, and Monte Carlo chart "
            "reproduces end-to-end offline in our single Master Kaggle Notebook. "
            "Try PawSignal live today on GitHub Pages — built to fund every overlooked rescue animal on PetFinder dot my."
        ),
    },
]


def run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout.strip()


def esc(text: str) -> str:
    """Escape text for ffmpeg drawtext with expansion=none."""
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\u2019")
        .replace(",", "\\,")
    )


def dt(font: str, text: str, color: str, size: int, x: int | str, y: int | str) -> str:
    return (
        f"drawtext=fontfile='{font}':expansion=none:text='{esc(text)}':"
        f"fontcolor={color}:fontsize={size}:x={x}:y={y}"
    )


def get_duration(path: Path) -> float:
    out = run([
        FFPROBE, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ])
    return float(out)


def generate_tts() -> None:
    NARRATION_DIR.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for ch in CHAPTERS:
        aiff = NARRATION_DIR / f"{ch['id']}.aiff"
        run(["/usr/bin/say", "-v", "Samantha", "-r", "185", "-o", str(aiff), ch["narration"]])
        dur = get_duration(aiff)
        if dur < 2.0:
            raise RuntimeError(f"TTS failed or produced empty audio for {ch['id']}: {dur:.2f}s")
        total += dur
        print(f"TTS {ch['id']}: {dur:.2f}s")
    print(f"TTS COMPLETE: {len(CHAPTERS)} tracks, total speech = {total:.1f}s ({total/60:.2f} min)")


def build_cover() -> None:
    studio = str(MEDIA / "01_live_decode_studio.png")
    card = str(MEDIA / "03_live_share_card_1080x1350.png")

    fc = (
        "color=c=#0a211d:s=1920x1080:d=1[bg0];"
        "[bg0]drawbox=x=0:y=0:w=1920:h=8:color=#82f5d4:t=fill,"
        "drawbox=x=1150:y=0:w=770:h=1080:color=#0f2e28:t=fill,"
        "drawbox=x=1150:y=0:w=3:h=1080:color=#82f5d4@0.28:t=fill,"
        "drawbox=x=72:y=56:w=595:h=44:color=#16443a:t=fill,"
        f"{dt(FONT_BOLD, 'PETFINDER.MY  -  AI FUR GOOD  ·  BROWSER-NATIVE AI', '#82f5d4', 20, 96, 69)},"
        f"{dt(FONT_BOLD, 'PawSignal', '#f7fffb', 76, 70, 118)},"
        f"{dt(FONT_REG, 'Cat & Dog Mood Decoder + Sustainable Digital Fundraising', '#b9dfd2', 30, 72, 206)},"
        "drawbox=x=70:y=270:w=1024:h=648:color=#1a4d42:t=fill[bg1];"
        "[0:v]scale=1012:636:force_original_aspect_ratio=decrease,pad=1012:636:(ow-iw)/2:(oh-ih)/2:color=#f3f7f1[studio_s];"
        "[bg1][studio_s]overlay=76:276[bg2];"
        "[bg2]"
        "drawbox=x=70:y=942:w=328:h=92:color=#143931:t=fill,"
        f"{dt(FONT_BOLD, '9.02 MB ONNX', '#82f5d4', 28, 92, 958)},"
        f"{dt(FONT_REG, '$0.23/mo per 1k MAU · $0 GPU', '#d8efe7', 18, 92, 998)},"
        "drawbox=x=418:y=942:w=328:h=92:color=#143931:t=fill,"
        f"{dt(FONT_BOLD, '99.9% Net Margin', '#ffd875', 28, 440, 958)},"
        f"{dt(FONT_REG, '$234.19 net / 1k MAU (P50)', '#d8efe7', 18, 440, 998)},"
        "drawbox=x=766:y=942:w=328:h=92:color=#143931:t=fill,"
        f"{dt(FONT_BOLD, '99.95% / 97.8%', '#82f5d4', 28, 788, 958)},"
        f"{dt(FONT_REG, 'Non-Pet Gate · Anti-Bot Guard', '#d8efe7', 18, 788, 998)}[bg3];"
        "[1:v]scale=696:870:force_original_aspect_ratio=decrease[card_s];"
        "[bg3]drawbox=x=1182:y=100:w=708:h=882:color=#82f5d4@0.25:t=fill[bg4];"
        "[bg4][card_s]overlay=1188:106,"
        f"{dt(FONT_BOLD, 'LIVE ON GITHUB PAGES · 100% ON-DEVICE WASM', '#82f5d4', 19, 1280, 1004)}"
    )

    run([
        FFMPEG, "-y",
        "-i", studio,
        "-i", card,
        "-filter_complex", fc,
        "-frames:v", "1",
        "-update", "1",
        str(COVER_OUT),
    ])
    print("Built cover:", COVER_OUT)


def make_scene_frame(
    out_png: Path,
    img_path: Path,
    step_badge: str,
    title: str,
    subtitle: str,
    kpi_right: str,
    mode: str = "standard",
) -> None:
    if mode == "cover":
        run([FFMPEG, "-y", "-i", str(img_path), "-frames:v", "1", "-update", "1", str(out_png)])
        return

    if mode == "portrait_card":
        fc = (
            "color=c=#0a211d:s=1920x1080:d=1[bg0];"
            "[bg0]drawbox=x=0:y=0:w=1920:h=6:color=#82f5d4:t=fill,"
            "drawbox=x=72:y=46:w=420:h=40:color=#16443a:t=fill,"
            f"{dt(FONT_BOLD, step_badge, '#82f5d4', 19, 92, 57)},"
            f"{dt(FONT_BOLD, title, '#f7fffb', 44, 72, 112)},"
            f"{dt(FONT_REG, subtitle, '#b9dfd2', 24, 72, 172)},"
            "drawbox=x=72:y=252:w=860:h=138:color=#12352e:t=fill,"
            f"{dt(FONT_BOLD, '1. Real On-Device Telemetry', '#82f5d4', 25, 102, 276)},"
            f"{dt(FONT_REG, '16 kHz waveform + proportional #1/#2/#3 burst bars + confidence', '#e6f7f1', 21, 102, 320)},"
            "drawbox=x=72:y=414:w=860:h=138:color=#12352e:t=fill,"
            f"{dt(FONT_BOLD, '2. Localized Malaysian Manglish or Scientific', '#ffd875', 25, 102, 438)},"
            f"{dt(FONT_REG, 'Built for Malaysian pet owners on Instagram, TikTok & WhatsApp', '#e6f7f1', 21, 102, 482)},"
            "drawbox=x=72:y=576:w=860:h=138:color=#12352e:t=fill,"
            f"{dt(FONT_BOLD, '3. Empathy-Matched Rescue Supporter Badge', '#82f5d4', 25, 102, 600)},"
            f"{dt(FONT_REG, 'Paired with urgent PetFinder.my animals (ROC-AUC 0.7721)', '#e6f7f1', 21, 102, 644)},"
            "drawbox=x=72:y=738:w=860:h=138:color=#12352e:t=fill,"
            f"{dt(FONT_BOLD, '4. Transparent & Responsible AI', '#b9dfd2', 25, 102, 762)},"
            f"{dt(FONT_REG, 'Behaviour estimate only · FPX / TNG donation hooks clearly simulated', '#e6f7f1', 21, 102, 806)},"
            "drawbox=x=72:y=922:w=860:h=72:color=#174b3e:t=fill,"
            f"{dt(FONT_BOLD, kpi_right, '#ffd875', 24, 102, 946)},"
            "drawbox=x=1050:y=48:w=794:h=984:color=#82f5d4@0.25:t=fill[bg1];"
            "[0:v]scale=778:972:force_original_aspect_ratio=decrease[card_s];"
            "[bg1][card_s]overlay=1058:54"
        )
    else:
        fc = (
            "color=c=#0a211d:s=1920x1080:d=1[bg0];"
            "[bg0]drawbox=x=0:y=0:w=1920:h=6:color=#82f5d4:t=fill,"
            "drawbox=x=60:y=24:w=360:h=34:color=#16443a:t=fill,"
            f"{dt(FONT_BOLD, step_badge, '#82f5d4', 17, 76, 33)},"
            f"{dt(FONT_BOLD, title, '#f7fffb', 33, 60, 68)},"
            "drawbox=x=1340:y=32:w=520:h=58:color=#143b32:t=fill,"
            f"{dt(FONT_BOLD, kpi_right, '#ffd875', 22, 1366, 51)},"
            "drawbox=x=60:y=124:w=1800:h=860:color=#f3f7f1:t=fill,"
            "drawbox=x=58:y=122:w=1804:h=864:color=#82f5d4@0.35:t=2[bg1];"
            "[0:v]scale=1784:844:force_original_aspect_ratio=decrease[img_s];"
            "[bg1][img_s]overlay=(1920-overlay_w)/2:124+(860-overlay_h)/2,"
            "drawbox=x=0:y=1002:w=1920:h=78:color=#071815:t=fill,"
            f"{dt(FONT_REG, subtitle, '#d8efe7', 23, 60, 1028)}"
        )

    run([
        FFMPEG, "-y",
        "-i", str(img_path),
        "-filter_complex", fc,
        "-frames:v", "1",
        "-update", "1",
        str(out_png),
    ])


def render_video() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        seg_files = []

        for ch in CHAPTERS:
            slide_png = tmp / f"{ch['id']}.png"
            make_scene_frame(
                slide_png, ch["img"], ch["badge"], ch["title"], ch["subtitle"], ch["kpi"], ch["mode"]
            )
            aiff = NARRATION_DIR / f"{ch['id']}.aiff"
            if not aiff.exists():
                raise FileNotFoundError(f"Missing narration track {aiff}; run --tts-only first.")
            wav = tmp / f"{ch['id']}.wav"
            run([
                FFMPEG, "-y", "-i", str(aiff),
                "-af", "adelay=300|300,apad=pad_dur=0.55,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", "48000", "-ac", "2",
                str(wav),
            ])
            dur = get_duration(wav)
            seg_mp4 = tmp / f"{ch['id']}.mp4"
            fade_out_t = max(0.5, dur - 0.35)
            run([
                FFMPEG, "-y",
                "-loop", "1", "-framerate", "30", "-t", f"{dur:.3f}", "-i", str(slide_png),
                "-i", str(wav),
                "-vf", f"fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_t:.3f}:d=0.35,format=yuv420p",
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-shortest",
                str(seg_mp4),
            ])
            seg_files.append(seg_mp4)
            print(f"Rendered {ch['id']}: {dur:.2f}s")

        concat_txt = tmp / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_files))
        run([
            FFMPEG, "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy",
            "-movflags", "+faststart",
            str(VIDEO_OUT),
        ])

    final_dur = get_duration(VIDEO_OUT)
    size_mb = VIDEO_OUT.stat().st_size / (1024 * 1024)
    print(f"DONE VIDEO: {VIDEO_OUT} | duration={final_dur:.1f}s ({final_dur/60:.2f} min) | size={size_mb:.2f} MB")
    if final_dur > 180.0:
        raise RuntimeError(f"Video exceeds 3-minute competition limit: {final_dur:.1f}s!")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tts-only", action="store_true")
    p.add_argument("--render-only", action="store_true")
    args = p.parse_args()
    if args.tts_only:
        generate_tts()
    elif args.render_only:
        build_cover()
        render_video()
    else:
        generate_tts()
        build_cover()
        render_video()
