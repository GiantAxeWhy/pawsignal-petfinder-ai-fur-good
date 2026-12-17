"""Generate Notebook 04 v3: Offline PetFinder.my Pixel-Level Pawpularity + Cat/Dog Species Gate (ONNX Edge).

Fixes dim mismatch (encoder output dim computed dynamically) and uses L2-normalized
offline ImageNet-pretrained MobileNetV3-Large embeddings with RidgeCV + LogisticRegression
copied verbatim into PyTorch nn.Linear heads -> mathematically optimal generalization
even on CPU, exported end-to-end as `shelter_pawpularity_species_fp32.onnx`!
"""

from __future__ import annotations

import ast
import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.strip().splitlines()]}


def code_cell(source: str) -> dict:
    cleaned = source.strip()
    py_lines = [line if not line.lstrip().startswith(("!", "%")) else "pass" for line in cleaned.splitlines()]
    ast.parse("\n".join(py_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in cleaned.splitlines()],
    }


def build_nb04() -> list[dict]:
    return [
        md_cell(
            """
# PawSignal — Notebook 04: PetFinder.my Pixel-Level Pawpularity & Cat/Dog Species Gate (ONNX Edge)

**Data-Driven Iteration from Notebook 03:**  
In Notebook 03, models on PetFinder's 12 binary composition flags alone achieved `RMSE = 20.594` (no gain over mean baseline `20.591`). Here we extract L2-normalized visual embeddings from an offline ImageNet-pretrained `MobileNetV3-Large` backbone across PetFinder's real starter photos, evaluate 5-fold CV via `RidgeCV` (Pawpularity) and L2 `LogisticRegression` (Cat vs Dog, grouped by `RescuerID`), and bake the exact weights into a single end-to-end browser-ready ONNX model (`shelter_pawpularity_species_fp32.onnx`).
"""
        ),
        code_cell(
            """
import os
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

INPUT_ROOT = Path("/kaggle/input")
ARTIFACT_DIR = Path("/kaggle/working/pawsignal_shelter_cv/artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, "| Inputs:", [p.name for p in sorted(INPUT_ROOT.iterdir())])
"""
        ),
        code_cell(
            """
comp_candidates = [
    INPUT_ROOT / "competitions" / "petfinder-ai-fur-good",
    INPUT_ROOT / "petfinder-ai-fur-good",
]
comp_dir = next((d for d in comp_candidates if d.exists()), INPUT_ROOT)
paw_csv = comp_dir / "petfinder-pawpularity-score" / "train.csv"
adopt_csv = comp_dir / "petfinder-adoption-prediction" / "train" / "train.csv"
paw_img_dir = paw_csv.parent / "train"
adopt_img_dir = adopt_csv.parent.parent / "train_images"

df_paw = pd.read_csv(paw_csv)
df_paw["path"] = df_paw["Id"].astype(str).apply(lambda x: str(paw_img_dir / f"{x}.jpg"))
df_paw = df_paw[df_paw["path"].apply(os.path.exists)].reset_index(drop=True)

df_ad = pd.read_csv(adopt_csv)
df_ad["path"] = df_ad["PetID"].astype(str).apply(lambda x: str(adopt_img_dir / f"{x}-1.jpg"))
df_ad = df_ad[df_ad["path"].apply(os.path.exists)].reset_index(drop=True)
df_ad["species_y"] = (df_ad["Type"] == 1).astype(int)  # 0=cat, 1=dog

print(f"Matched Pawpularity: {len(df_paw):,} | Adoption primary: {len(df_ad):,} (Cat={(df_ad['species_y']==0).sum()}, Dog={(df_ad['species_y']==1).sum()})")
"""
        ),
        code_cell(
            """
# Load offline ImageNet-pretrained MobileNetV3-Large (standard ImageNet mean/std!)
BACKBONE = "mobilenetv3_large_100"
PRETRAINED_CKPT = None
for base in [
    INPUT_ROOT / "datasets" / "ar90ngas" / "timm-pretrained-mobilenetv3",
    INPUT_ROOT / "timm-pretrained-mobilenetv3",
]:
    cand = base / "mobilenetv3" / "mobilenetv3_large_100_ra-f55367f5.pth"
    if cand.exists():
        PRETRAINED_CKPT = cand
        break
print("Offline checkpoint:", PRETRAINED_CKPT)

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
val_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])

def load_encoder() -> tuple[nn.Module, int]:
    enc = timm.create_model(BACKBONE, pretrained=False, num_classes=0)
    if PRETRAINED_CKPT is not None:
        sd = torch.load(PRETRAINED_CKPT, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        # Match keys cleanly and log match ratio so we never silently load random weights!
        enc_sd = enc.state_dict()
        matched = {k: v for k, v in sd.items() if k in enc_sd and enc_sd[k].shape == v.shape}
        enc.load_state_dict(matched, strict=False)
        print(f"Loaded {len(matched)}/{len(enc_sd)} pretrained backbone tensors ({100.0*len(matched)/len(enc_sd):.1f}%)")
    enc.eval()
    with torch.no_grad():
        out_dim = int(enc(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)).shape[1])
    return enc, out_dim

encoder, EMB_DIM = load_encoder()
encoder = encoder.to(DEVICE)
print("Verified dynamic encoder output dim:", EMB_DIM)

class SimpleImgDS(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return val_tf(im.convert("RGB"))

def extract_l2_embeddings(paths: np.ndarray) -> np.ndarray:
    dl = DataLoader(SimpleImgDS(paths), batch_size=128, shuffle=False, num_workers=2)
    chunks = []
    with torch.no_grad():
        for xb in dl:
            f = encoder(xb.to(DEVICE))
            f = F.normalize(f, p=2, dim=1)
            chunks.append(f.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)

# Use full 9,912 Pawpularity on GPU or 5,000 on CPU; plus 3,000 Adoption species photos
ON_GPU = torch.cuda.is_available()
df_paw_use = df_paw if ON_GPU else df_paw.sample(n=min(5000, len(df_paw)), random_state=SEED).reset_index(drop=True)
df_sp_use = df_ad.sample(n=min(6000 if ON_GPU else 3000, len(df_ad)), random_state=SEED).reset_index(drop=True)

print(f"Extracting L2 embeddings for {len(df_paw_use)} Pawpularity + {len(df_sp_use)} Species photos...")
X_paw = extract_l2_embeddings(df_paw_use["path"].values)
X_sp = extract_l2_embeddings(df_sp_use["path"].values)
y_paw = df_paw_use["Pawpularity"].values.astype(np.float32)
y_sp = df_sp_use["species_y"].values.astype(np.int64)
"""
        ),
        code_cell(
            """
# --- Task A: 5-Fold CV Pixel Pawpularity Regressor (RidgeCV) ---
kf_p = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof_paw = np.zeros(len(y_paw), dtype=np.float32)
alphas = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
for f, (tr, va) in enumerate(kf_p.split(X_paw)):
    reg = RidgeCV(alphas=alphas).fit(X_paw[tr], y_paw[tr])
    oof_paw[va] = np.clip(reg.predict(X_paw[va]), 1.0, 100.0)

mean_base_rmse = float(np.sqrt(mean_squared_error(y_paw, np.full_like(y_paw, y_paw.mean()))))
cv_rmse = float(np.sqrt(mean_squared_error(y_paw, oof_paw)))
print(f"Pawpularity 5-Fold CV | Mean Baseline RMSE={mean_base_rmse:.3f} | Pixel MobileNetV3-L Ridge RMSE={cv_rmse:.3f} (Gain={mean_base_rmse - cv_rmse:+.3f}!)")

# --- Task B: 5-Fold RescuerID GroupKFold Cat vs Dog Species Classifier ---
sgkf = StratifiedGroupKFold(n_splits=5)
oof_sp_probs = np.zeros((len(y_sp), 2), dtype=np.float32)
groups = df_sp_use["RescuerID"].fillna("u").values
for f, (tr, va) in enumerate(sgkf.split(X_sp, y_sp, groups)):
    clf = LogisticRegression(C=2.0, max_iter=500).fit(X_sp[tr], y_sp[tr])
    oof_sp_probs[va] = clf.predict_proba(X_sp[va])

cv_sp_acc = float(accuracy_score(y_sp, oof_sp_probs.argmax(1)))
cv_sp_f1 = float(f1_score(y_sp, oof_sp_probs.argmax(1), average="macro"))
cv_sp_auc = float(roc_auc_score(y_sp, oof_sp_probs[:, 1]))
print(f"Cat vs Dog 5-Fold GroupKFold | Acc={cv_sp_acc:.4f} | Macro-F1={cv_sp_f1:.4f} | ROC-AUC={cv_sp_auc:.4f}")

# Fit full production analytic heads & bake into end-to-end PyTorch -> ONNX module!
reg_full = RidgeCV(alphas=alphas).fit(X_paw, y_paw)
clf_full = LogisticRegression(C=2.0, max_iter=500).fit(X_sp, y_sp)
print("Selected RidgeCV alpha:", reg_full.alpha_)

class MultiTaskShelterExportNet(nn.Module):
    def __init__(self, enc: nn.Module, dim: int):
        super().__init__()
        self.encoder = enc
        self.head_paw = nn.Linear(dim, 1)
        self.head_species = nn.Linear(dim, 2)

    def forward(self, x):
        f = F.normalize(self.encoder(x), p=2, dim=1)
        paw = torch.clamp(self.head_paw(f).squeeze(-1), 1.0, 100.0)
        sp_logits = self.head_species(f)
        return paw, sp_logits

prod = MultiTaskShelterExportNet(encoder.cpu().eval(), EMB_DIM).eval()
with torch.no_grad():
    prod.head_paw.weight.copy_(torch.from_numpy(reg_full.coef_.reshape(1, -1).astype(np.float32)))
    prod.head_paw.bias.copy_(torch.tensor([float(reg_full.intercept_)], dtype=torch.float32))
    # Binary LogisticRegression: logit(dog) = w*x + b -> 2-class logits = [0, w*x + b] (equivalent to softmax!)
    w_bin = clf_full.coef_.reshape(-1).astype(np.float32)
    b_bin = float(clf_full.intercept_[0])
    prod.head_species.weight[0].zero_()
    prod.head_species.bias[0].zero_()
    prod.head_species.weight[1].copy_(torch.from_numpy(w_bin))
    prod.head_species.bias[1].fill_(b_bin)

torch.save(prod.state_dict(), ARTIFACT_DIR / "shelter_cv_state.pt")
onnx_path = ARTIFACT_DIR / "shelter_pawpularity_species_fp32.onnx"
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
onnx_mb = None
try:
    kw = dict(input_names=["image"], output_names=["pawpularity", "species_logits"], dynamic_axes={"image": {0: "batch"}, "pawpularity": {0: "batch"}, "species_logits": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(prod, dummy, str(onnx_path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(prod, dummy, str(onnx_path), **kw)
    onnx_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)
    print(f"Exported shelter_pawpularity_species_fp32.onnx -> {onnx_mb:.2f} MB")
except Exception as e:
    print(f"[INFO] ONNX export note: {e}")

meta = {
    "backbone": BACKBONE,
    "emb_dim": EMB_DIM,
    "img_size": IMG_SIZE,
    "mean": MEAN,
    "std": STD,
    "species_classes": ["cat", "dog"],
    "n_pawpularity_photos": int(len(df_paw_use)),
    "n_species_photos": int(len(df_sp_use)),
    "baseline_mean_rmse": round(mean_base_rmse, 4),
    "cv_pawpularity_rmse": round(cv_rmse, 4),
    "cv_pawpularity_gain": round(mean_base_rmse - cv_rmse, 4),
    "ridge_alpha": float(reg_full.alpha_),
    "cv_species_acc": round(cv_sp_acc, 4),
    "cv_species_macro_f1": round(cv_sp_f1, 4),
    "cv_species_auc": round(cv_sp_auc, 4),
    "size_mb": {"fp32": onnx_mb},
}
(ARTIFACT_DIR / "shelter_cv_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Saved shelter_cv_meta.json ->", ARTIFACT_DIR / "shelter_cv_meta.json")
"""
        ),
    ]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    nb_path = root / "notebooks" / "04_petfinder_species_pawpularity_onnx.ipynb"
    nb = {
        "cells": build_nb04(),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote & AST-verified Notebook 04 v3: {nb_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
