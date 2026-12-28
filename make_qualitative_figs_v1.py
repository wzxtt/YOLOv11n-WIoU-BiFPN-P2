"""Generate real qualitative PLOS ONE figures from trained KITTI checkpoints.

Fig 9: detection comparison across models (real predictions on real KITTI val images).
Fig 10: ordered ablation visual comparison + real quantitative ablation bars.
Fig 11: real feature activation heatmaps (baseline P3 vs ours P3/P2).

All boxes and heatmaps come from saved best.pt checkpoints; no synthetic annotations.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import torch
import cv2
from PIL import Image

ROOT = Path(r'C:\Users\28100\Desktop\雷达信息')
sys.path.insert(0, str(ROOT / 'yolo12_exp'))
sys.path.insert(0, str(ROOT / 'wj_ch2'))
from ultralytics import YOLO
import wj_modules

wj_modules.install(wiou=True)

OUT = ROOT / 'wj_ch2' / 'plos_paper' / 'figures'
RUNS = ROOT / 'wj_ch2' / 'runs'
VAL_IMG = Path(r'C:\Users\28100\Desktop\MDPI水\datasets\kitti\images\val')
VAL_LBL = Path(r'C:\Users\28100\Desktop\MDPI水\datasets\kitti\labels\val')
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
    'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'figure.dpi': 300, 'savefig.dpi': 300,
})

CLASS_NAMES = {0: 'car', 1: 'van', 2: 'truck', 3: 'pedestrian',
               4: 'person_sitting', 5: 'cyclist', 6: 'tram', 7: 'misc'}
SCENES = ['005663', '000535']  # crowded small-box KITTI val scenes (18/15 boxes < 64 px)
CONF = 0.25
IOU = 0.6

C_GT = (42, 157, 143)     # teal
C_PRED = (230, 57, 70)    # red


def load_rgb(stem):
    p = VAL_IMG / (stem + '.png')
    bgr = cv2.imread(str(p))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def gt_boxes(stem):
    arr = np.loadtxt(VAL_LBL / (stem + '.txt'), ndmin=2)
    boxes = []
    for row in arr:
        cls, cx, cy, w, h = int(row[0]), row[1] * 640, row[2] * 640, row[3] * 640, row[4] * 640
        boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, CLASS_NAMES.get(cls, str(cls))))
    return boxes


def pred_boxes(model, img_rgb):
    res = model.predict(img_rgb, imgsz=640, conf=CONF, iou=IOU, max_det=300,
                        verbose=False, augment=False)[0]
    out = []
    if res.boxes is not None:
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cls = int(b.cls[0].item())
            conf = float(b.conf[0].item())
            out.append((x1, y1, x2, y2, f'{CLASS_NAMES.get(cls, str(cls))} {conf:.2f}'))
    return out


def draw_box(img, x1, y1, x2, y2, label, color, dashed=False):
    x1, y1, x2, y2 = [int(round(v)) for v in (x1, y1, x2, y2)]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1] - 1, x2), min(img.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return
    style = cv2.LINE_AA if not dashed else cv2.LINE_8
    thick = 2 if not dashed else 1
    if dashed:
        step = 8
        for x in range(x1, x2, step * 2):
            cv2.line(img, (x, y1), (min(x + step, x2), y1), color, 1, lineType=style)
            cv2.line(img, (x, y2), (min(x + step, x2), y2), color, 1, lineType=style)
        for y in range(y1, y2, step * 2):
            cv2.line(img, (x1, y), (x1, min(y + step, y2)), color, 1, lineType=style)
            cv2.line(img, (x2, y), (x2, min(y + step, y2)), color, 1, lineType=style)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick, lineType=style)
    if label:
        tx, ty = x1, max(0, y1 - 11)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.rectangle(img, (tx, ty), (tx + tw + 3, ty + th + 3), color, -1)
        cv2.putText(img, label, (tx + 1, ty + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (255, 255, 255), 1, cv2.LINE_AA)


def annotated(stem, model=None, show_gt_overlay=True):
    img = load_rgb(stem).copy()
    gts = gt_boxes(stem)
    if model is None:
        for x1, y1, x2, y2, lab in gts:
            draw_box(img, x1, y1, x2, y2, lab, C_GT)
    else:
        if show_gt_overlay:
            for x1, y1, x2, y2, lab in gts:
                draw_box(img, x1, y1, x2, y2, None, C_GT, dashed=True)
        for x1, y1, x2, y2, lab in pred_boxes(model, img.copy()):
            draw_box(img, x1, y1, x2, y2, lab, C_PRED)
    return img


def save(fig, name, width_in, height_in):
    fig.set_size_inches(width_in, height_in)
    png = OUT / (name + '_sketch.png')
    tif = OUT / (name + '.tif')
    fig.savefig(png, dpi=300, bbox_inches='tight', pad_inches=0.05)
    fig.savefig(tif, dpi=300, bbox_inches='tight', pad_inches=0.05,
                pil_kwargs={'compression': 'tiff_lzw'})
    im = Image.open(tif)
    print(f'{name}: {im.size} px, {os.path.getsize(tif)/1024:.1f} KB')
    plt.close(fig)


def model_from(run):
    ckpt = RUNS / run / 'weights' / 'best.pt'
    assert ckpt.exists(), ckpt
    return YOLO(str(ckpt))


def detect_source(model, scale_idx):
    """Return the sequential layer index feeding Detect at scale_idx."""
    seq = model.model.model
    det = seq[-1]
    return int(det.f[scale_idx])


def letterbox_square(img_rgb, size=640, fill=114):
    """Square letterbox matching YOLO imgsz=640 evaluation preprocessing."""
    h, w = img_rgb.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    out = np.full((size, size, 3), fill, dtype=np.uint8)
    out[:nh, :nw] = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def activation_map(model, letterboxed, layer_idx):
    """Mean absolute channel activation of a real feature layer at layer_idx."""
    det_model = model.model
    x = torch.from_numpy(np.ascontiguousarray(letterboxed.transpose(2, 0, 1))).unsqueeze(0).float() / 255.0
    y = []
    with torch.no_grad():
        for m in det_model.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in det_model.save else None)
            if m.i == layer_idx:
                break
    feat = x[0] if isinstance(x, (list, tuple)) else x
    act = feat[0].abs().mean(dim=0).cpu().numpy()
    act = (act - act.min()) / max(act.max() - act.min(), 1e-6)
    act = cv2.resize(act, (640, 640), interpolation=cv2.INTER_LINEAR)
    return act


def heatmap_overlay(img_rgb, act):
    cmap = plt.get_cmap('jet')
    rgba = cmap(act)[..., :3]
    heat = (rgba * 255).astype(np.float32)
    overlay = cv2.addWeighted(img_rgb.astype(np.float32), 0.55, heat, 0.45, 0)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def main():
    # ---------- Fig 9: cross-model detection comparison ----------
    comp = [
        ('YOLOv3-tinyu', 'cmp_yolov3tinyu_kitti_e100'),
        ('YOLOv8n', 'cmp_yolov8n_kitti_e100'),
        ('YOLOv10n', 'cmp_yolov10n_kitti_e100'),
        ('Ours (WIoU+BiFPN+P2)', 'v2_wiou_bifpn_p2_b16'),
    ]
    models = {name: model_from(run) for name, run in comp}
    ncols = 1 + len(comp)
    fig, axes = plt.subplots(2, ncols)
    for r, stem in enumerate(SCENES):
        axes[r, 0].imshow(annotated(stem))
        axes[r, 0].set_title(f'Ground truth ({stem})' if r == 0 else f'Scene {stem}', fontsize=8.5)
        for c, (name, _) in enumerate(comp, 1):
            axes[r, c].imshow(annotated(stem, models[name]))
            axes[r, c].set_title(name, fontsize=8.5)
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle('Real KITTI val detections: teal dashed = GT, red = predictions', fontsize=9)
    fig.text(0.5, 0.012, 'conf = 0.25, IoU = 0.6; all panels from 100-epoch best checkpoints',
             ha='center', fontsize=7.5, color='#555555')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.05, wspace=0.02, hspace=0.16)
    save(fig, 'Fig9', 7.2, 3.35)

    # ---------- Fig 10: ordered ablation visual + quantitative bars ----------
    abl = [
        ('A: baseline', 'wj_baseline_kitti_e100'),
        ('B: +WIoU v3', 'v2_wiou'),
        ('C: +weighted BiFPN', 'v2_wiou_bifpn'),
        ('D: +P2 (ours)', 'v2_wiou_bifpn_p2_b16'),
    ]
    abl_models = {name: model_from(run) for name, run in abl}
    fig = plt.figure()
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.05], hspace=0.16, wspace=0.02)
    for r, stem in enumerate(SCENES):
        for c, (name, _) in enumerate(abl):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(annotated(stem, abl_models[name]))
            ax.set_title(name if r == 0 else '', fontsize=8.5)
            ax.axis('off')
    axb = fig.add_subplot(gs[2, :])
    labels = ['A: baseline', 'B: +WIoU', 'C: +BiFPN', 'D: +P2 (ours)']
    m50 = [0.8695, 0.8835, 0.8969, 0.9099]
    m5095 = [0.6207, 0.6246, 0.6379, 0.6605]
    x = np.arange(len(labels)); w = 0.36
    b1 = axb.bar(x - w/2, m50, w, label='mAP@0.5', color='#2b5b8c')
    b2 = axb.bar(x + w/2, m5095, w, label='mAP@0.5:0.95', color='#6fa8dc')
    b1[-1].set_color('#c62828'); b2[-1].set_color('#ef9a9a')
    for bars in (b1, b2):
        for bar in bars:
            axb.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006,
                     f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=7)
    axb.set_xticks(x); axb.set_xticklabels(labels, fontsize=8)
    axb.set_ylabel('KITTI val mAP'); axb.set_ylim(0.55, 0.98)
    axb.legend(frameon=False, ncol=2, loc='upper left')
    axb.grid(axis='y', alpha=0.25, linestyle='--')
    fig.suptitle('Ordered ablation: real KITTI detections and final metrics', fontsize=9)
    fig.text(0.5, 0.008, 'teal dashed = GT, red = predictions (conf = 0.25, IoU = 0.6)',
             ha='center', fontsize=7.5, color='#555555')
    fig.subplots_adjust(left=0.04, right=0.99, top=0.93, bottom=0.055)
    save(fig, 'Fig10', 6.4, 4.95)

    # ---------- Fig 11: real feature activation heatmaps ----------
    base = model_from('wj_baseline_kitti_e100')
    ours = model_from('v2_wiou_bifpn_p2_b16')
    base_p3 = detect_source(base, 0)
    ours_p2 = detect_source(ours, 0)
    ours_p3 = detect_source(ours, 1)
    print(f'heatmap layer indices: baseline P3={base_p3}, ours P2={ours_p2}, ours P3={ours_p3}')
    fig, axes = plt.subplots(2, 4)
    for r, stem in enumerate(SCENES):
        rgb = letterbox_square(load_rgb(stem))
        a_base = activation_map(base, rgb, base_p3)
        a_ours_p3 = activation_map(ours, rgb, ours_p3)
        a_ours_p2 = activation_map(ours, rgb, ours_p2)
        axes[r, 0].imshow(rgb)
        axes[r, 1].imshow(heatmap_overlay(rgb, a_base))
        axes[r, 2].imshow(heatmap_overlay(rgb, a_ours_p3))
        axes[r, 3].imshow(heatmap_overlay(rgb, a_ours_p2))
    titles = ['Input image', 'Baseline P3 (stride 8)', 'Ours P3 (stride 8)', 'Ours P2 (stride 4)']
    for c, t in enumerate(titles):
        axes[0, c].set_title(t, fontsize=8.5)
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle('Real feature activation heatmaps on KITTI val scenes', fontsize=9)
    fig.text(0.5, 0.012, 'mean absolute channel response of the final feature layer at each stride, upsampled to 640x640',
             ha='center', fontsize=7.5, color='#555555')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.05, wspace=0.02, hspace=0.16)
    save(fig, 'Fig11', 7.2, 3.45)


if __name__ == '__main__':
    main()
