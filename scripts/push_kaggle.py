"""Push PawSignal notebooks to Kaggle GPU (Way A), inspect logs, and pull artifacts.

Supports ~/.kaggle/access_token (KGAT_ token), KAGGLE_API_TOKEN env var, or ~/.kaggle/kaggle.json.

Usage:
  .venv/bin/python scripts/push_kaggle.py --whoami
  .venv/bin/python scripts/push_kaggle.py --nb 01 --push
  .venv/bin/python scripts/push_kaggle.py --nb 01 --status
  .venv/bin/python scripts/push_kaggle.py --nb 01 --logs
  .venv/bin/python scripts/push_kaggle.py --nb 01 --pull
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_BIN = str(ROOT / ".venv" / "bin" / "kaggle") if (ROOT / ".venv" / "bin" / "kaggle").exists() else "kaggle"

NOTEBOOKS = {
    "00": {
        "file": "notebooks/00_pawsignal_master_submission.ipynb",
        "slug": "pawsignal-master-petfinder-ai-fur-good",
        "title": "PawSignal Master PetFinder AI Fur Good",
        "enable_gpu": True,
        "enable_internet": False,
        "is_private": True,
        "dataset_sources": [
            "andrewmvd/cat-meow-classification",
            "prvsiyan/esc-50-environmental-sound-classification",
            "stealthtechnologies/cats-vs-dogs-audio-classification",
            "danielshanbalico/dog-emotion",
            "anshtanwar/pets-facial-expression-dataset",
            "imbikramsaha/caltech-101",
            "ar90ngas/timm-pretrained-mobilenetv3",
        ],
        "competition_sources": ["petfinder-ai-fur-good"],
    },
    "01": {
        "file": "notebooks/01_audio_mood_onnx.ipynb",
        "slug": "pawsignal-01-audio-mood-onnx",
        "title": "PawSignal 01 Audio Mood ONNX",
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [
            "andrewmvd/cat-meow-classification",
            "prvsiyan/esc-50-environmental-sound-classification",
            "stealthtechnologies/cats-vs-dogs-audio-classification",
        ],
        "competition_sources": [],
    },
    "02": {
        "file": "notebooks/02_vision_face_pose_onnx.ipynb",
        "slug": "pawsignal-02-vision-face-pose-onnx",
        "title": "PawSignal 02 Vision Face Pose ONNX",
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [
            "danielshanbalico/dog-emotion",
            "anshtanwar/pets-facial-expression-dataset",
            "ar90ngas/timm-pretrained-mobilenetv3",
        ],
        "competition_sources": [],
    },
    "03": {
        "file": "notebooks/03_petfinder_urgency_antibot_econ.ipynb",
        "slug": "pawsignal-03-petfinder-urgency-antibot-econ",
        "title": "PawSignal 03 PetFinder Urgency AntiBot Econ",
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["petfinder-ai-fur-good"],
    },
    "04": {
        "file": "notebooks/04_petfinder_species_pawpularity_onnx.ipynb",
        "slug": "pawsignal-04-petfinder-species-pawpularity-onnx",
        "title": "PawSignal 04 PetFinder Species Pawpularity ONNX",
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["ar90ngas/timm-pretrained-mobilenetv3"],
        "competition_sources": ["petfinder-ai-fur-good"],
    },
    "05": {
        "file": "notebooks/05_unified_vision_gate_emotion_pawpularity_onnx.ipynb",
        "slug": "pawsignal-05-unified-vision-onnx",
        "title": "PawSignal 05 Unified Vision ONNX",
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [
            "danielshanbalico/dog-emotion",
            "anshtanwar/pets-facial-expression-dataset",
            "imbikramsaha/caltech-101",
            "ar90ngas/timm-pretrained-mobilenetv3",
        ],
        "competition_sources": ["petfinder-ai-fur-good"],
    },
}


def resolve_kaggle_username(cli_username: str | None = None) -> str:
    if cli_username:
        return cli_username.strip()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    user = api.config_values.get(api.CONFIG_NAME_USER)
    if not user:
        raise RuntimeError("Kaggle API authenticated but username was empty.")
    return str(user).strip()


def prepare_staging(nb_key: str, username: str) -> tuple[Path, str]:
    spec = NOTEBOOKS[nb_key]
    stage_dir = ROOT / "kaggle_kernels" / spec["slug"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    src_nb = ROOT / spec["file"]
    dst_nb = stage_dir / src_nb.name
    shutil.copy2(src_nb, dst_nb)

    kernel_id = f"{username}/{spec['slug']}"
    meta = {
        "id": kernel_id,
        "title": spec["title"],
        "code_file": src_nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": spec.get("is_private", True),
        "enable_gpu": spec["enable_gpu"],
        "enable_tpu": False,
        "enable_internet": spec["enable_internet"],
        "dataset_sources": spec["dataset_sources"],
        "competition_sources": spec["competition_sources"],
        "kernel_sources": [],
    }
    (stage_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return stage_dir, kernel_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--whoami", action="store_true")
    parser.add_argument("--nb", choices=sorted(NOTEBOOKS.keys()))
    parser.add_argument("--username", default=None)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--logs", action="store_true")
    parser.add_argument("--pull", action="store_true")
    args = parser.parse_args()

    username = resolve_kaggle_username(args.username)
    if args.whoami:
        print(f"Authenticated Kaggle user: {username}")
        return

    if not args.nb:
        raise SystemExit("Pass --nb 01|02|03 or --whoami")

    stage_dir, kernel_id = prepare_staging(args.nb, username)
    print(f"Prepared kernel staging dir: {stage_dir} (id={kernel_id})")

    if args.push:
        subprocess.run([KAGGLE_BIN, "kernels", "push", "-p", str(stage_dir)], check=True)
    if args.status:
        subprocess.run([KAGGLE_BIN, "kernels", "status", kernel_id], check=True)
    if args.logs:
        subprocess.run([KAGGLE_BIN, "kernels", "logs", kernel_id], check=True)
    if args.pull:
        out_dir = ROOT / "artifacts_pulled" / NOTEBOOKS[args.nb]["slug"]
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([KAGGLE_BIN, "kernels", "output", kernel_id, "-p", str(out_dir)], check=True)
        print(f"Pulled outputs into: {out_dir}")


if __name__ == "__main__":
    main()
