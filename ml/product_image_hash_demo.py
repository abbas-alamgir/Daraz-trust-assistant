"""Piece 6 (images): does a perceptual hash find re-used product photos?   Run from the project root.

No real Daraz photos are stored in this project, so this is a controlled experiment on GENERATED images:
  * 300 different base images (random smooth shapes and gradients)
  * "same photo" variants: resized, JPEG-compressed, brightness-shifted, slightly cropped, watermarked
  * pairs: 1500 near-duplicate pairs (a base image and a variant), 1500 pairs of different EASY images, and
    1500 pairs of different HARD images (plain white background with one coloured object, like many catalogue photos)
We measure how well the Hamming distance separates them and pick the distance threshold.
It shows the method works on edited copies; it says nothing about real Daraz listings.
"""
import io
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.image_hash import dhash, hamming  # noqa: E402

rng = np.random.default_rng(42)
N, SIZE = 300, 256


def make_image():
    """Smooth random colour field plus a few shapes: structured like a product photo, different every time."""
    chans = [gaussian_filter(rng.random((SIZE, SIZE)), sigma=rng.uniform(12, 30)) for _ in range(3)]
    arr = np.stack(chans, axis=-1)
    arr = (arr - arr.min()) / (arr.max() - arr.min()) * 255
    img = Image.fromarray(arr.astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(rng.integers(2, 5)):
        x, y = rng.integers(20, SIZE - 90, 2)
        w, h = rng.integers(30, 90, 2)
        d.rectangle([x, y, x + w, y + h], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return img


def variant(img, kind):
    if kind == "resize":
        s = int(rng.integers(120, 400))
        return img.resize((s, s))
    if kind == "jpeg":
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=int(rng.integers(25, 70))); return Image.open(io.BytesIO(buf.getvalue()))
    if kind == "brightness":
        return ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.75, 1.3)))
    if kind == "crop":
        m = int(rng.integers(4, 14))
        return img.crop((m, m, SIZE - m, SIZE - m))
    out = img.copy()  # watermark
    ImageDraw.Draw(out).text((10, SIZE - 25), "SELLER SHOP", fill=(255, 255, 255))
    return out


def make_catalogue_image():
    """Plain light background with ONE object: different products, but most pixels are identical."""
    img = Image.new("RGB", (SIZE, SIZE), (245, 245, 245))
    x, y = rng.integers(40, SIZE - 120, 2)
    w, h = rng.integers(40, 110, 2)
    ImageDraw.Draw(img).rectangle([x, y, x + w, y + h], fill=tuple(int(v) for v in rng.integers(0, 200, 3)))
    return img


KINDS = ["resize", "jpeg", "brightness", "crop", "watermark"]
bases = [make_image() for _ in range(N)]
base_h = [dhash(b) for b in bases]

dup, kinds = [], []
for _ in range(1500):
    i, k = int(rng.integers(N)), KINDS[int(rng.integers(len(KINDS)))]
    dup.append(hamming(base_h[i], dhash(variant(bases[i], k)))); kinds.append(k)
diff = []
for _ in range(1500):
    i, j = rng.choice(N, 2, replace=False)
    diff.append(hamming(base_h[i], base_h[j]))
cat = [make_catalogue_image() for _ in range(N)]
cat_h = [dhash(c) for c in cat]
hard = []
for _ in range(1500):
    i, j = rng.choice(N, 2, replace=False)
    hard.append(hamming(cat_h[i], cat_h[j]))
dup, diff, hard = np.array(dup), np.array(diff), np.array(hard)

y = np.r_[np.ones(len(dup)), np.zeros(len(diff))]
auc = roc_auc_score(y, -np.r_[dup, diff])
yh = np.r_[np.ones(len(dup)), np.zeros(len(hard))]
auc_h = roc_auc_score(yh, -np.r_[dup, hard])
print(f"Hamming distance (0-64): same photo median {np.median(dup):.0f}, 95th pct {np.percentile(dup, 95):.0f}; "
      f"different EASY photos median {np.median(diff):.0f}, 5th pct {np.percentile(diff, 5):.0f}; "
      f"different HARD (white background) photos median {np.median(hard):.0f}, 5th pct {np.percentile(hard, 5):.0f}")
print(f"ROC-AUC of 'small distance = same photo': easy negatives {auc:.3f}, hard negatives {auc_h:.3f}")
print("  The easy result is a property of my generated images (different images look nothing alike). With plain "
      "catalogue backgrounds, different products look alike to the hash: read the HARD column.")
rows = []
for thr in (4, 6, 8, 10, 12, 16):
    rows.append({"max_distance": thr, "recall_same_photo": (dup <= thr).mean(),
                 "false_match_easy": (diff <= thr).mean(), "false_match_hard": (hard <= thr).mean()})
tab = pd.DataFrame(rows).set_index("max_distance").round(3)
print("\nThreshold table (flag as near-duplicate when distance <= max_distance):")
print(tab.to_string())
per = pd.DataFrame({"kind": kinds, "d": dup}).groupby("kind")["d"].agg(median="median", p95=lambda s: np.percentile(s, 95),
                                                                         recall_at_10=lambda s: (s <= 10).mean()).round(2)
print("\nBy kind of edit (distance of an edited copy to its original):")
print(per.to_string())
tab.to_csv(ROOT / "docs" / "product_image_hash_results.csv")

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.hist(diff, bins=np.arange(0, 66, 2), alpha=.5, label="different photos (easy)")
ax.hist(hard, bins=np.arange(0, 66, 2), alpha=.5, label="different photos (white background)")
ax.hist(dup, bins=np.arange(0, 66, 2), alpha=.6, label="same photo, edited")
ax.axvline(10, color="crimson", ls="--", label="threshold 10")
ax.set_xlabel("Hamming distance between 64-bit hashes"); ax.set_ylabel("pairs"); ax.legend()
ax.set_title("Image hashing on generated images")
plt.tight_layout(); plt.savefig(ROOT / "docs" / "figures" / "product_image_hash.png", dpi=150)
print("\nSaved docs/product_image_hash_results.csv and docs/figures/product_image_hash.png")
