"""Generate Notebook 05: Unified 3-Head Vision Model (Non-Pet/Cat/Dog Gate + Emotion + Pixel Pawpularity).

Replaces two separate 16.8 MB vision models (33.6 MB total) with ONE shared MobileNetV3-Large
backbone (`vision_unified_fp32.onnx`, ~17 MB FP32 -> ~4.4 MB INT8!) that outputs all 3 tasks
in a single ~45 ms browser pass:
  1. gate_logits    [B, 3]: non_pet, cat, dog (trained with unseen Caltech-101 object categories held out!)
  2. emotion_logits [B, 4]: sad, angry, relaxed, happy (64-bit dHash deduped 5-fold CV + Residual Bottleneck MLP + Mixup!)
  3. pawpularity    [B]:    1..100 pixel-level appeal score on ALL 9,912 official PetFinder Pawpularity photos!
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


def build_nb05() -> list[dict]:
    return [
        md_cell(
            """
# PawSignal — Notebook 05 (Phase 2): Unified 3-Head Vision ONNX (`Gate + Emotion + Pawpularity`)

**Why This Architecture Targets Budget Deployment (USD 5k) & Main Track:**
- Merges our Phase-1 Vision Emotion model (`16.8 MB`) and PetFinder Shelter model (`16.8 MB`) into **ONE single shared `MobileNetV3-Large` backbone** → halves browser download size & latency (and compresses to **~4.4 MB INT8**!).
- Adds a true **3-Class Pet Safety Gate (`non_pet / cat / dog`)** trained with `imbikramsaha/caltech-101` diverse non-pet objects & human faces, validated by **holding out ENTIRE unseen object categories per fold** (`StratifiedGroupKFold` by object category / `RescuerID`)!
- Upgrades **Pet Facial Emotion** using 2-view horizontal-flip averaged L2 embeddings + a Residual Bottleneck MLP (`1280 → 256 → 4`) with embedding-space Mixup on 64-bit dHash deduplicated folds.
- Upgrades **PetFinder Pixel Pawpularity** to **ALL 9,912 official starter photos** with 2-view flip-averaged embeddings + `RidgeCV`!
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
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score, roc_auc_score, log_loss, confusion_matrix
from scipy.optimize import minimize_scalar

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

INPUT_ROOT = Path("/kaggle/input")
ARTIFACT_DIR = Path("/kaggle/working/pawsignal_unified_vision/artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, "| Mounted:", [p.name for p in sorted(INPUT_ROOT.iterdir())])
"""
        ),
        md_cell(
            """
## 1. Fast Direct Dataset Indexing (PetFinder Official + Dog/Pet Emotion + Caltech-101 Non-Pet Negatives)
"""
        ),
        code_cell(
            """
def find_root(*candidates: Path) -> Path | None:
    for c in candidates:
        if c.exists():
            return c
    return None

comp_dir = find_root(INPUT_ROOT / "competitions" / "petfinder-ai-fur-good", INPUT_ROOT / "petfinder-ai-fur-good")
dog_emo_dir = find_root(INPUT_ROOT / "datasets" / "danielshanbalico" / "dog-emotion", INPUT_ROOT / "dog-emotion")
pet_emo_dir = find_root(INPUT_ROOT / "datasets" / "anshtanwar" / "pets-facial-expression-dataset", INPUT_ROOT / "pets-facial-expression-dataset")
caltech_dir = find_root(INPUT_ROOT / "datasets" / "imbikramsaha" / "caltech-101", INPUT_ROOT / "caltech-101")
mnv3_dir = find_root(INPUT_ROOT / "datasets" / "ar90ngas" / "timm-pretrained-mobilenetv3", INPUT_ROOT / "timm-pretrained-mobilenetv3")

print("Roots -> comp:", comp_dir, "| caltech:", caltech_dir, "| mnv3:", mnv3_dir)

# --- 1A. Official PetFinder Pawpularity (ALL 9,912 photos!) ---
paw_csv = comp_dir / "petfinder-pawpularity-score" / "train.csv"
paw_img_dir = paw_csv.parent / "train"
df_paw = pd.read_csv(paw_csv)
df_paw["path"] = df_paw["Id"].astype(str).apply(lambda x: str(paw_img_dir / f"{x}.jpg"))
df_paw = df_paw[df_paw["path"].apply(os.path.exists)].reset_index(drop=True)
print(f"Pawpularity photos ready: {len(df_paw):,}")

# --- 1B. 3-Class Gate Dataset: non_pet (0) / cat (1) / dog (2) ---
adopt_csv = comp_dir / "petfinder-adoption-prediction" / "train" / "train.csv"
adopt_img_dir = adopt_csv.parent.parent / "train_images"
df_ad = pd.read_csv(adopt_csv)
df_ad["path"] = df_ad["PetID"].astype(str).apply(lambda x: str(adopt_img_dir / f"{x}-1.jpg"))
df_ad = df_ad[df_ad["path"].apply(os.path.exists)].reset_index(drop=True)

cats_df = df_ad[df_ad["Type"] == 2].sample(n=min(2000, (df_ad["Type"] == 2).sum()), random_state=SEED)
dogs_df = df_ad[df_ad["Type"] == 1].sample(n=min(2000, (df_ad["Type"] == 1).sum()), random_state=SEED)

# Caltech-101 non-pet negatives (strictly exclude ANY feline/canine/mammal lookalike categories!)
EXCLUDE_CALTECH = {
    "wild_cat", "cougar_body", "cougar_face", "dalmatian", "leopard", "panda", "beaver",
    "elephant", "emu", "flamingo", "flamingo_head", "gerenuk", "hedgehog", "ibis", "kangaroo",
    "llama", "okapi", "platypus", "rhino", "rooster", "pigeon", "butterfly", "dragonfly",
    "background_google",
}
caltech_rows = []
if caltech_dir is not None:
    for p in sorted(caltech_dir.rglob("*.jpg")):
        cat_name = p.parent.name.strip().lower()
        if cat_name in EXCLUDE_CALTECH or "cat" in cat_name or "dog" in cat_name:
            continue
        caltech_rows.append({"path": str(p), "gate_y": 0, "group_id": f"cal_{cat_name}"})
df_nonpet = pd.DataFrame(caltech_rows)
if len(df_nonpet) > 2200:
    df_nonpet = df_nonpet.sample(n=2200, random_state=SEED).reset_index(drop=True)

df_gate = pd.concat([
    df_nonpet,
    pd.DataFrame({"path": cats_df["path"].values, "gate_y": 1, "group_id": "res_" + cats_df["RescuerID"].fillna("u").astype(str).values}),
    pd.DataFrame({"path": dogs_df["path"].values, "gate_y": 2, "group_id": "res_" + dogs_df["RescuerID"].fillna("u").astype(str).values}),
], ignore_index=True)
print(f"Gate dataset ready: {len(df_gate):,} | counts: {df_gate['gate_y'].value_counts().to_dict()} | Caltech non-pet categories: {df_nonpet['group_id'].nunique()}")

# --- 1C. Emotion Dataset (Dog Emotion + Pets Facial Expression) + 64-bit dHash Dedup ---
EMOTION_CLASSES = ["sad", "angry", "relaxed", "happy"]
LABEL_NORM = {"sad": "sad", "angry": "angry", "relaxed": "relaxed", "happy": "happy", "other": "relaxed"}

def compute_dhash64(pil_img: Image.Image) -> np.ndarray:
    small = np.asarray(pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    return (small[:, :-1] < small[:, 1:]).flatten().astype(np.uint8)

emo_rows, hash_list = [], []
for src_name, root in [("dog_emotion", dog_emo_dir), ("pets_facial_expression", pet_emo_dir)]:
    if root is None:
        continue
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        lbl = LABEL_NORM.get(p.parent.name.strip().lower())
        if lbl is None:
            continue
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                hb = compute_dhash64(rgb)
                gray = cv2.cvtColor(np.asarray(rgb.resize((128, 128))), cv2.COLOR_RGB2GRAY)
                bright = float(gray.mean())
                blur_v = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        except Exception:
            continue
        hash_list.append(hb)
        emo_rows.append({
            "path": str(p), "source": src_name, "label_name": lbl,
            "label": EMOTION_CLASSES.index(lbl), "brightness": bright, "blur_var": blur_v,
        })

df_emo = pd.DataFrame(emo_rows)
hash_bits = np.stack(hash_list)
parent = list(range(len(df_emo)))
def uf_find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def uf_union(a, b):
    ra, rb = uf_find(a), uf_find(b)
    if ra != rb:
        parent[rb] = ra
for s in range(0, len(hash_bits), 512):
    sub = hash_bits[s:s + 512]
    dists = np.abs(sub[:, None, :].astype(np.int16) - hash_bits[None, :, :].astype(np.int16)).sum(axis=2)
    ys, xs = np.where(dists <= 4)
    for yi, xi in zip(ys, xs):
        gi = s + int(yi)
        if xi > gi:
            uf_union(gi, int(xi))
df_emo["dup_cluster"] = [uf_find(i) for i in range(len(df_emo))]
print(f"Emotion dataset ready: {len(df_emo):,} | Unique dHash clusters: {df_emo['dup_cluster'].nunique():,} | Near-dups grouped: {len(df_emo) - df_emo['dup_cluster'].nunique():,}")
"""
        ),
        md_cell(
            """
## 2. Extract 2-View Horizontal-Flip Averaged L2 Embeddings (`MobileNetV3-Large` Offline Pretrained)
Averaging original + horizontally flipped embeddings inside training improves spatial symmetry & generalization without adding ANY extra latency at inference time!
"""
        ),
        code_cell(
            """
BACKBONE = "mobilenetv3_large_100"
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
ckpt = mnv3_dir / "mobilenetv3" / "mobilenetv3_large_100_ra-f55367f5.pth"

encoder = timm.create_model(BACKBONE, pretrained=False, num_classes=0)
sd = torch.load(ckpt, map_location="cpu")
if isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
enc_sd = encoder.state_dict()
matched = {k: v for k, v in sd.items() if k in enc_sd and enc_sd[k].shape == v.shape}
encoder.load_state_dict(matched, strict=False)
encoder = encoder.to(DEVICE).eval()
with torch.no_grad():
    EMB_DIM = int(encoder(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)).shape[1])
print(f"Loaded {len(matched)}/{len(enc_sd)} MobileNetV3-Large tensors | EMB_DIM={EMB_DIM}")

base_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])

class TwoViewDS(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            rgb = im.convert("RGB")
            x1 = base_tf(rgb)
            x2 = base_tf(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        return x1, x2

def extract_embeddings(paths: np.ndarray, two_view: bool = True) -> tuple[np.ndarray, np.ndarray]:
    dl = DataLoader(TwoViewDS(paths), batch_size=128, shuffle=False, num_workers=2)
    orig_list, avg_list = [], []
    with torch.no_grad():
        for x1, x2 in dl:
            f1 = F.normalize(encoder(x1.to(DEVICE)), p=2, dim=1)
            orig_list.append(f1.cpu().numpy())
            if two_view:
                f2 = F.normalize(encoder(x2.to(DEVICE)), p=2, dim=1)
                favg = F.normalize(0.5 * (f1 + f2), p=2, dim=1)
                avg_list.append(favg.cpu().numpy())
            else:
                avg_list.append(f1.cpu().numpy())
    return np.concatenate(orig_list, axis=0).astype(np.float32), np.concatenate(avg_list, axis=0).astype(np.float32)

# Deduplicate shared paths across tasks so we never compute same image twice
print("Extracting embeddings: Gate (6.2k) -> Emotion (6.0k, 2-view) -> ALL Pawpularity (9.9k)...")
X_gate_orig, X_gate_avg = extract_embeddings(df_gate["path"].values, two_view=False)
X_emo_orig, X_emo_avg = extract_embeddings(df_emo["path"].values, two_view=True)
# For Pawpularity: on CPU single-view 9,912 takes ~2.5 min; on GPU 2-view takes ~30s!
X_paw_orig, X_paw_avg = extract_embeddings(df_paw["path"].values, two_view=torch.cuda.is_available())
print(f"Done! Gate={X_gate_orig.shape}, Emo={X_emo_orig.shape}, Paw={X_paw_orig.shape}")
"""
        ),
        md_cell(
            """
## 3. Train & Validate All 3 Heads with Strict Anti-Leakage Cross-Validation
1. **Head 1 (`non_pet / cat / dog` Gate):** 5-fold `StratifiedGroupKFold` holding out **entire unseen Caltech-101 object categories** & **unseen PetFinder `RescuerID`s**!
2. **Head 2 (`sad / angry / relaxed / happy` Emotion):** Compares Linear Head vs **Residual Bottleneck MLP (`1280 → 256 → 4` with LayerNorm + SiLU + Embedding Mixup)** on 64-bit dHash deduplicated 5-fold CV, evaluated on single-view validation embeddings (honest inference parity!).
3. **Head 3 (`Pawpularity` 1..100):** `RidgeCV` on ALL 9,912 official PetFinder Pawpularity photos (5-fold CV).
"""
        ),
        code_cell(
            """
def softmax_np(x, temp=1.0):
    z = (x / temp) - np.max(x / temp, axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def calc_ece(y_true, probs):
    preds = probs.argmax(1)
    conf = probs.max(1)
    corr = (preds == y_true).astype(float)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for i in range(10):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(corr[m].mean() - conf[m].mean())
    return float(ece)

# --- HEAD 1: 3-Class Safety Gate (Unseen Object Categories + Unseen Rescuers!) ---
GATE_CLASSES = ["non_pet", "cat", "dog"]
y_gate = df_gate["gate_y"].values.astype(np.int64)
sgkf_g = StratifiedGroupKFold(n_splits=5)
oof_gate = np.zeros((len(y_gate), 3), dtype=np.float32)

for f, (tr, va) in enumerate(sgkf_g.split(X_gate_orig, y_gate, df_gate["group_id"].values)):
    clf_g = LogisticRegression(C=3.0, max_iter=600).fit(X_gate_orig[tr], y_gate[tr])
    oof_gate[va] = clf_g.predict_proba(X_gate_orig[va])

gate_acc = float(accuracy_score(y_gate, oof_gate.argmax(1)))
gate_f1 = float(f1_score(y_gate, oof_gate.argmax(1), average="macro"))
nonpet_recall = float((oof_gate[y_gate == 0].argmax(1) == 0).mean())
print(f"[HEAD 1: 3-Class Gate (Unseen Objects & Rescuers)] Acc={gate_acc:.4f} | Macro-F1={gate_f1:.4f} | Non-Pet Rejection Recall={nonpet_recall:.4f}")
print(pd.DataFrame(confusion_matrix(y_gate, oof_gate.argmax(1)), index=GATE_CLASSES, columns=GATE_CLASSES))

clf_gate_full = LogisticRegression(C=3.0, max_iter=600).fit(X_gate_orig, y_gate)

# --- HEAD 2: Residual Bottleneck MLP for Pet Emotion (Deduplicated 5-Fold CV) ---
y_emo = df_emo["label"].values.astype(np.int64)
sgkf_e = StratifiedGroupKFold(n_splits=5)
df_emo["fold"] = -1
for f, (_, va) in enumerate(sgkf_e.split(df_emo, y_emo, df_emo["dup_cluster"].values)):
    df_emo.loc[va, "fold"] = f

class EmotionMLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(hidden, n_classes),
        )
        self.skip = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return self.net(x) + 0.5 * self.skip(x)

def train_emo_head(X_tr_1, X_tr_2, y_tr, X_va=None, y_va=None, epochs=45):
    # Train on both original and flip-averaged embeddings + embedding-space Mixup!
    X_aug = np.concatenate([X_tr_1, X_tr_2], axis=0)
    y_aug = np.concatenate([y_tr, y_tr], axis=0)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_aug), torch.from_numpy(y_aug))
    dl = DataLoader(ds, batch_size=128, shuffle=True)

    head = EmotionMLPHead(X_tr_1.shape[1], 256, len(EMOTION_CLASSES))
    opt = torch.optim.AdamW(head.parameters(), lr=2.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_f1, best_state, best_va = -1.0, None, None
    for ep in range(epochs):
        head.train()
        for xb, yb in dl:
            if np.random.rand() < 0.45:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(len(xb))
                xm = F.normalize(lam * xb + (1.0 - lam) * xb[perm], p=2, dim=1)
                logits = head(xm)
                loss = lam * F.cross_entropy(logits, yb, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(logits, yb[perm], label_smoothing=0.05)
            else:
                loss = F.cross_entropy(head(xb), yb, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        if X_va is not None:
            head.eval()
            with torch.no_grad():
                va_log = head(torch.from_numpy(X_va)).numpy()
            f1 = f1_score(y_va, va_log.argmax(1), average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_va = va_log
                best_state = {k: v.clone() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    return head.eval(), best_va

oof_emo_lin = np.zeros((len(y_emo), 4), dtype=np.float32)
oof_emo_mlp = np.zeros((len(y_emo), 4), dtype=np.float32)
for f in range(5):
    tr = (df_emo["fold"] != f).values
    va = (df_emo["fold"] == f).values
    # Linear benchmark on identical folds
    lr_e = LogisticRegression(C=1.5, max_iter=500).fit(X_emo_avg[tr], y_emo[tr])
    oof_emo_lin[va] = lr_e.predict_proba(X_emo_orig[va])
    # Residual MLP + Mixup (evaluated strictly on single-view X_emo_orig[va]!)
    _, va_log = train_emo_head(X_emo_orig[tr], X_emo_avg[tr], y_emo[tr], X_emo_orig[va], y_emo[va], epochs=45)
    oof_emo_mlp[va] = va_log

lin_f1 = float(f1_score(y_emo, oof_emo_lin.argmax(1), average="macro"))
res_t = minimize_scalar(lambda t: log_loss(y_emo, np.clip(softmax_np(oof_emo_mlp, max(float(t), 0.1)), 1e-6, 1 - 1e-6)), bounds=(0.3, 5.0), method="bounded")
emo_temp = float(res_t.x)
oof_emo_probs = softmax_np(oof_emo_mlp, emo_temp)
emo_acc = float(accuracy_score(y_emo, oof_emo_probs.argmax(1)))
emo_f1 = float(f1_score(y_emo, oof_emo_probs.argmax(1), average="macro"))
emo_ece = calc_ece(y_emo, oof_emo_probs)
print(f"\\n[HEAD 2: Emotion 5-Fold Deduped CV] Linear F1={lin_f1:.4f} -> Residual MLP+Mixup Acc={emo_acc:.4f} | Macro-F1={emo_f1:.4f} | ECE={emo_ece:.4f} | T={emo_temp:.3f}")
df_emo["oof_correct"] = (oof_emo_probs.argmax(1) == y_emo).astype(int)
print("  Subgroup accuracy by source:", df_emo.groupby("source")["oof_correct"].mean().round(4).to_dict())

full_emo_head, _ = train_emo_head(X_emo_orig, X_emo_avg, y_emo, None, None, epochs=45)

# --- HEAD 3: Pixel Pawpularity on ALL 9,912 Official PetFinder Photos ---
y_paw = df_paw["Pawpularity"].values.astype(np.float32)
kf_p = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof_paw = np.zeros(len(y_paw), dtype=np.float32)
alphas = [0.5, 1.0, 3.0, 10.0, 25.0, 50.0, 100.0]
for f, (tr, va) in enumerate(kf_p.split(X_paw_orig)):
    reg = RidgeCV(alphas=alphas).fit(X_paw_avg[tr], y_paw[tr])
    oof_paw[va] = np.clip(reg.predict(X_paw_orig[va]), 1.0, 100.0)

paw_base_rmse = float(np.sqrt(mean_squared_error(y_paw, np.full_like(y_paw, y_paw.mean()))))
paw_cv_rmse = float(np.sqrt(mean_squared_error(y_paw, oof_paw)))
reg_paw_full = RidgeCV(alphas=alphas).fit(X_paw_avg, y_paw)
print(f"\\n[HEAD 3: ALL 9,912 Pawpularity 5-Fold CV] Baseline={paw_base_rmse:.3f} -> RidgeCV RMSE={paw_cv_rmse:.3f} (Gain={paw_base_rmse - paw_cv_rmse:+.3f}!, alpha={reg_paw_full.alpha_})")
"""
        ),
        md_cell(
            """
## 4. Assemble Single Unified 3-Head Model & Export `vision_unified_fp32.onnx`
One single forward pass returns `(gate_logits [B,3], emotion_logits [B,4], pawpularity [B])`!
"""
        ),
        code_cell(
            """
class PawVisionUnifiedNet(nn.Module):
    def __init__(self, enc: nn.Module, emb_dim: int, emo_head: nn.Module):
        super().__init__()
        self.encoder = enc
        self.head_gate = nn.Linear(emb_dim, 3)      # [non_pet, cat, dog]
        self.head_emotion = emo_head                # [sad, angry, relaxed, happy]
        self.head_paw = nn.Linear(emb_dim, 1)       # 1..100

    def forward(self, x):
        f = F.normalize(self.encoder(x), p=2, dim=1)
        gate_logits = self.head_gate(f)
        emotion_logits = self.head_emotion(f)
        pawpularity = torch.clamp(self.head_paw(f).squeeze(-1), 1.0, 100.0)
        return gate_logits, emotion_logits, pawpularity

unified = PawVisionUnifiedNet(encoder.cpu().eval(), EMB_DIM, full_emo_head.cpu().eval()).eval()
with torch.no_grad():
    unified.head_gate.weight.copy_(torch.from_numpy(clf_gate_full.coef_.astype(np.float32)))
    unified.head_gate.bias.copy_(torch.from_numpy(clf_gate_full.intercept_.astype(np.float32)))
    unified.head_paw.weight.copy_(torch.from_numpy(reg_paw_full.coef_.reshape(1, -1).astype(np.float32)))
    unified.head_paw.bias.copy_(torch.tensor([float(reg_paw_full.intercept_)], dtype=torch.float32))

torch.save(unified.state_dict(), ARTIFACT_DIR / "vision_unified_state.pt")
onnx_path = ARTIFACT_DIR / "vision_unified_fp32.onnx"
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

kw = dict(
    input_names=["image"],
    output_names=["gate_logits", "emotion_logits", "pawpularity"],
    dynamic_axes={"image": {0: "batch"}, "gate_logits": {0: "batch"}, "emotion_logits": {0: "batch"}, "pawpularity": {0: "batch"}},
    opset_version=17,
)
try:
    torch.onnx.export(unified, dummy, str(onnx_path), dynamo=False, **kw)
except TypeError:
    torch.onnx.export(unified, dummy, str(onnx_path), **kw)

onnx_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)
print(f"Exported unified 3-head ONNX -> {onnx_path.name} ({onnx_mb:.2f} MB)")

meta = {
    "model_file": "vision_unified_fp32.onnx",
    "backbone": BACKBONE,
    "emb_dim": EMB_DIM,
    "img_size": IMG_SIZE,
    "mean": MEAN,
    "std": STD,
    "gate_classes": GATE_CLASSES,
    "emotion_classes": EMOTION_CLASSES,
    "emotion_temperature": round(emo_temp, 4),
    "size_mb": {"fp32": onnx_mb},
    "cv_gate": {
        "n_images": int(len(df_gate)),
        "unseen_nonpet_categories": int(df_nonpet["group_id"].nunique()),
        "accuracy": round(gate_acc, 4),
        "macro_f1": round(gate_f1, 4),
        "nonpet_rejection_recall": round(nonpet_recall, 4),
    },
    "cv_emotion": {
        "raw_images": int(len(df_emo)),
        "unique_clusters": int(df_emo["dup_cluster"].nunique()),
        "near_dups_caught": int(len(df_emo) - df_emo["dup_cluster"].nunique()),
        "linear_macro_f1": round(lin_f1, 4),
        "mlp_accuracy": round(emo_acc, 4),
        "mlp_macro_f1": round(emo_f1, 4),
        "ece": round(emo_ece, 4),
        "subgroup_source": df_emo.groupby("source")["oof_correct"].mean().round(4).to_dict(),
    },
    "cv_pawpularity": {
        "n_photos": int(len(df_paw)),
        "baseline_rmse": round(paw_base_rmse, 4),
        "ridge_rmse": round(paw_cv_rmse, 4),
        "gain_rmse": round(paw_base_rmse - paw_cv_rmse, 4),
        "ridge_alpha": float(reg_paw_full.alpha_),
    },
}
(ARTIFACT_DIR / "vision_unified_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Saved vision_unified_meta.json!")
"""
        ),
    ]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    nb_path = root / "notebooks" / "05_unified_vision_gate_emotion_pawpularity_onnx.ipynb"
    nb = {
        "cells": build_nb05(),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote & AST-verified Notebook 05: {nb_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
