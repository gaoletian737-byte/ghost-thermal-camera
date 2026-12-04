"""Save each band of a few representative haunted scenes as a 0-255 grey PNG.

The stretch is the author's `save_bands_as_png` from the earlier notebooks
(e.g. 03 无监督dip/01 dip.ipynb), unchanged: per band, 2%-98% of the pixels > 0 -> 0-255.
Output: data/haunted/band_png/<scene>/<scene>_Band_01.png ... _Band_12.png, plus a sheet.

Run:  python scripts/save_band_pngs.py
"""
# %% 0. Settings
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "haunted"
OUT = DATA / "band_png"
WL = [3.281, 3.435, 3.592, 3.741, 3.900, 4.056, 4.178, 4.518, 4.672, 4.823, 4.970, 5.118]


# %% 1. The author's stretch (copied from the notebook, unchanged)
def save_bands_as_png(data_cube, output_dir, prefix_name):
    """
    将三维数据立方体的各个波段进行 2%-98% 拉伸并保存为灰度PNG。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    num_bands = data_cube.shape[2]

    for i in range(num_bands):
        band_data = data_cube[:, :, i]

        # 2%-98% 线性拉伸逻辑：过滤异常噪点，提升图像视觉对比度
        valid_pixels = band_data[band_data > 0]
        if valid_pixels.size > 0:
            p2, p98 = np.percentile(valid_pixels, (2, 98))
            if p98 > p2:
                # 拉伸到 0-255 范围
                stretched = (band_data - p2) / (p98 - p2) * 255.0
            else:
                stretched = np.zeros_like(band_data)
        else:
            stretched = np.zeros_like(band_data)

        # 转换为 8位无符号整数格式并截断上下限
        band_png = np.clip(stretched, 0, 255).astype(np.uint8)

        # 保存图片，如 True_Band_01.png
        img = Image.fromarray(band_png)
        img.save(os.path.join(output_dir, f'{prefix_name}_Band_{i+1:02d}.png'))


# %% 2. Pick representative scenes from the index
index = json.loads((DATA / "index.json").read_text())
train = [s for s in index if s["split"] == "train"]
kinds = ("fire", "pumpkin", "ghost", "house", "graveyard", "bat")
picks = {
    "all_targets": max(train, key=lambda s: (sum(s[k] > 0 for k in kinds),
                                             sum(s[k] for k in kinds))),
    "no_fire": max((s for s in train if s["fire"] == 0), key=lambda s: s["ghost"] + s["pumpkin"]),
    "most_fire": max(train, key=lambda s: (s["fire"], s["fire_rule_px"])),
    "pumpkin_patch": max(train, key=lambda s: s["pumpkin"]),
}
seen = set()
for tag, s in list(picks.items()):
    if s["file"] in seen:  # keep the four picks distinct
        rest = [t for t in train if t["file"] not in seen and t["fire"] == 0] if tag == "no_fire" \
            else [t for t in train if t["file"] not in seen]
        picks[tag] = s = max(rest, key=lambda t: sum(t[k] for k in kinds))
    seen.add(s["file"])
    print(tag, s)

# %% 3. Save 12 grey PNGs per scene, and one sheet per scene for a quick look
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

for tag, s in picks.items():
    name = Path(s["file"]).stem
    with h5py.File(DATA / s["file"], "r") as h:
        X = h["gt_cube"][()]
    d = OUT / f"{tag}_{name}"
    save_bands_as_png(X, str(d), name)
    fig, ax = plt.subplots(3, 4, figsize=(16, 12.6))
    for i, a in enumerate(ax.ravel()):
        img = np.array(Image.open(d / f"{name}_Band_{i + 1:02d}.png"))
        a.imshow(img, cmap="gray", vmin=0, vmax=255)
        a.set_title(f"Band {i + 1:02d}  {WL[i]:.3f} um", fontsize=11)
        a.axis("off")
    objs = ", ".join(f"{k} {s[k]}" for k in kinds if s[k])
    fig.suptitle(f"{name}  ({tag}: {objs})", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_{name}_sheet.png", dpi=80)
    plt.close(fig)
    print("saved", d)
