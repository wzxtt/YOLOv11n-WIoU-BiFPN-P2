"""Redraw PLOS ONE qualitative figures Fig9-Fig11 from real trained KITTI checkpoints.

This version zooms into crowded validation regions and draws boxes directly in
matplotlib coordinates with TP/FP colouring, so small road users remain legible.

Fig9 : real detections of YOLOv8n, YOLOv10n and the proposed model on two crops.
Fig10: ordered ablation A-D on two crops, plus measured KITTI mAP bars.
Fig11: real feature activation maps (baseline P3, ours P3, ours P2) on two crops.

All boxes, TP/FP decisions and activation maps come from saved best.pt checkpoints.
No synthetic annotations, detections or heatmaps are used.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.patheffects as pe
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
    'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 9,
    'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'figure.dpi': 300, 'savefig.dpi': 300,
})

CLASS_NAMES = {0: 'car', 1: 'van', 2: 'truck', 3: 'pedestrian',
               4: 'person sitting', 5: 'cyclist', 6: 'tram', 7: 'misc'}
CONF = 0.25
IOU_NMS = 0.6
MATCH_IOU = 0.5

GT_COLOR = '#00D4FF'    # cyan
TP_COLOR = '#19E36B'    # green
FP_COLOR = '#FF3355'    # red
BG_DARK = '#222222'


def load_rgb(stem):
    bgr = cv2.imread(str(VAL_IMG / (stem + '.png')))
    assert bgr is not None, stem
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def gt_pixels(stem):
    """Return ground-truth boxes in original image pixel coordinates."""
    rgb = load_rgb(stem)
    H, W = rgb.shape[:2]
    arr = np.loadtxt(VAL_LBL / (stem + '.txt'), ndmin=2)
    boxes, cls = [], []
    for row in arr:
        c, cx, cy, w, h = int(row[0]), row[1] * W, row[2] * H, row[3] * W, row[4] * H
        boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        cls.append(CLASS_NAMES.get(c, str(c)))
    return rgb, boxes, cls


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    a2 = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(a1 + a2 - inter, 1e-9)


def model_from(run):
    ckpt = RUNS / run / 'weights' / 'best.pt'
    assert ckpt.exists(), ckpt
    return YOLO(str(ckpt))


def predict_full(model, rgb):
    """Full-frame inference; returns confidence-sorted boxes (xyxy, cls, conf)."""
    res = model.predict(rgb.copy(), imgsz=640, conf=CONF, iou=IOU_NMS,
                        max_det=300, verbose=False, augment=False)[0]
    out = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(-confs)
        for i in order:
            c = CLASS_NAMES.get(int(clss[i]), str(int(clss[i])))
            out.append({'box': tuple(float(v) for v in xyxy[i]), 'cls': c,
                        'conf': float(confs[i])})
    return out


def match_full(preds, gt_boxes, gt_cls):
    """Confidence-ordered greedy one-to-one matching at IoU 0.5 (visualisation only)."""
    used = set()
    out = []
    for p in preds:
        best, bi = 0.0, -1
        for j, (gb, gc) in enumerate(zip(gt_boxes, gt_cls)):
            if gc != p['cls']:
                continue
            v = iou(p['box'], gb)
            if v > best:
                best, bi = v, j
        if best >= MATCH_IOU and bi not in used:
            used.add(bi)
            out.append(dict(p, status='tp', best_iou=best, gt_index=bi))
        else:
            out.append(dict(p, status='fp', best_iou=best, gt_index=bi))
    return out


def in_crop(box, crop):
    x0, y0, x1, y1 = crop
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return x0 <= cx <= x1 and y0 <= cy <= y1


def style_image_axis(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#888888'); s.set_linewidth(0.6)


def draw_scene(ax, stem, crop, preds=None, gt=None, show_gt_dashed=True,
               crop_is_gt=False):
    """Draw one zoomed crop with GT and/or predictions in pixel coordinates."""
    x0, y0, x1, y1 = crop
    rgb = load_rgb(stem)[y0:y1, x0:x1]
    H, W = rgb.shape[:2]
    ax.imshow(rgb, extent=(0, W, H, 0), interpolation='lanczos', aspect='equal')
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#666666'); s.set_linewidth(0.7)
    if gt is None:
        _, gt_boxes, gt_cls = gt_pixels(stem)
    else:
        gt_boxes, gt_cls = gt
    # ground truth inside crop view (draw clipped by axes)
    for g in gt_boxes:
        gx1, gy1, gx2, gy2 = g
        if gx2 < x0 or gx1 > x1 or gy2 < y0 or gy1 > y1:
            continue
        r = Rectangle((gx1 - x0, gy1 - y0), gx2 - gx1, gy2 - gy1,
                      fill=False, edgecolor=GT_COLOR,
                      linewidth=1.7 if crop_is_gt else 1.15,
                      linestyle='solid' if crop_is_gt else (0, (3.2, 1.8)),
                      zorder=4)
        ax.add_patch(r)
    if preds is not None:
        for p in preds:
            b = p['box']
            if not in_crop(b, crop):
                continue
            bx1, by1, bx2, by2 = b
            if bx2 < x0 or bx1 > x1 or by2 < y0 or by1 > y1:
                continue
            col = TP_COLOR if p['status'] == 'tp' else FP_COLOR
            r = Rectangle((bx1 - x0, by1 - y0), bx2 - bx1, by2 - by1,
                          fill=False, edgecolor=col, linewidth=1.9, zorder=6)
            ax.add_patch(r)


def badge(ax, text):
    ax.text(0.025, 0.965, text, transform=ax.transAxes, ha='left', va='top',
            fontsize=8, color='black', zorder=20,
            bbox=dict(boxstyle='round,pad=0.28', facecolor='white',
                      edgecolor='none', alpha=0.86))


def save(fig, name):
    png = OUT / (name + '_sketch.png')
    tif = OUT / (name + '.tif')
    fig.savefig(png, dpi=300, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(tif, dpi=300, bbox_inches='tight', pad_inches=0.04,
                pil_kwargs={'compression': 'tiff_lzw'})
    im = Image.open(tif)
    print(f'{name}: {im.size} px, {os.path.getsize(tif) / 1024:.1f} KB')
    plt.close(fig)


def detection_legend(fig, y=0.985):
    h = [Line2D([], [], color=GT_COLOR, lw=1.5, linestyle=(0, (3.2, 1.8)),
                label='Ground truth'),
         Line2D([], [], color=TP_COLOR, lw=2.0, label='Matched prediction (TP)'),
         Line2D([], [], color=FP_COLOR, lw=2.0,
                label='Unmatched / duplicate prediction')]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, y), ncol=3,
               frameon=False, handlelength=1.8, columnspacing=1.4, fontsize=8)


def local_counts(matched, crop):
    tp = sum(1 for p in matched if p['status'] == 'tp' and in_crop(p['box'], crop))
    fp = sum(1 for p in matched if p['status'] == 'fp' and in_crop(p['box'], crop))
    return tp, fp


# ----------------------------------------------------------------------------
# Fig 9: comparison-model real detections on two zoomed KITTI crops
# ----------------------------------------------------------------------------
def make_fig9():
    scenes = [
        ('004283', (400, 120, 980, 360)),
        ('001714', (40, 120, 480, 360)),
    ]
    comps = [
        ('YOLOv8n', 'cmp_yolov8n_kitti_e100'),
        ('YOLOv10n', 'cmp_yolov10n_kitti_e100'),
        ('Ours', 'v2_wiou_bifpn_p2_b16'),
    ]
    models = {name: model_from(run) for name, run in comps}
    cache = {}
    for stem, crop in scenes:
        rgb, gt_boxes, gt_cls = gt_pixels(stem)
        cache[stem] = (gt_boxes, gt_cls)
        for name, m in models.items():
            raw = predict_full(m, rgb)
            cache[(stem, name)] = match_full(raw, gt_boxes, gt_cls)

    # physical heights proportional to crop aspect at ~1.72 in panel width
    h1 = 240 / 580
    h2 = 240 / 440
    fig = plt.figure(figsize=(7.2, 2.52))
    gs = fig.add_gridspec(2, 4, height_ratios=[h1, h2],
                          left=0.012, right=0.992, top=0.825, bottom=0.065,
                          wspace=0.025, hspace=0.30)
    for r, ((stem, crop), (gt_boxes, gt_cls)) in enumerate(
            [(scenes[0], cache[scenes[0][0]]), (scenes[1], cache[scenes[1][0]])]):
        ax = fig.add_subplot(gs[r, 0])
        draw_scene(ax, stem, crop, gt=(gt_boxes, gt_cls), crop_is_gt=True)
        n_gt = sum(1 for b in gt_boxes if in_crop(b, crop))
        badge(ax, f'GT {n_gt} boxes')
        ax.set_title(f'Ground truth (scene {stem})' if r == 0
                     else f'Ground truth (scene {stem})', fontsize=8.5, pad=3)
        for c, (name, _) in enumerate(comps, 1):
            ax = fig.add_subplot(gs[r, c])
            matched = cache[(stem, name)]
            draw_scene(ax, stem, crop, preds=matched,
                       gt=(gt_boxes, gt_cls))
            tp, fp = local_counts(matched, crop)
            badge(ax, f'TP {tp} / FP {fp}')
            ax.set_title(name if r == 0 else '', fontsize=8.8, pad=3)
    detection_legend(fig, y=0.995)
    fig.text(0.5, 0.015,
             'Real full-frame predictions shown on zoomed crops; conf = 0.25, NMS IoU = 0.6, TP matched at IoU = 0.5',
             ha='center', fontsize=7.4, color='#555555')
    save(fig, 'Fig9')


# ----------------------------------------------------------------------------
# Fig 10: ordered ablation A-D on zoomed crops + real KITTI mAP bars
# ----------------------------------------------------------------------------
def make_fig10():
    scenes = [
        ('002206', (270, 130, 770, 330)),
        ('003753', (440, 120, 810, 360)),
    ]
    steps = [
        ('A: baseline', 'wj_baseline_kitti_e100'),
        ('B: +WIoU v3', 'v2_wiou'),
        ('C: +weighted BiFPN', 'v2_wiou_bifpn'),
        ('D: +P2 (ours)', 'v2_wiou_bifpn_p2_b16'),
    ]
    models = {name: model_from(run) for name, run in steps}
    cache = {}
    for stem, crop in scenes:
        rgb, gt_boxes, gt_cls = gt_pixels(stem)
        cache[stem] = (gt_boxes, gt_cls)
        for name, m in models.items():
            raw = predict_full(m, rgb)
            cache[(stem, name)] = match_full(raw, gt_boxes, gt_cls)
        print(f'Fig10 scene {stem} crop={crop}: ' + ', '.join(
            f'{name.split(":")[0]} {local_counts(cache[(stem, name)], crop)}'
            for name, _ in steps))

    # physical heights proportional to crop aspect at ~1.71 in panel width
    r1 = 200 / 500 * 1.71
    r2 = 240 / 370 * 1.71
    fig = plt.figure(figsize=(7.2, 5.00))
    gs = fig.add_gridspec(3, 4, height_ratios=[r1, r2, 1.25],
                          left=0.052, right=0.992, top=0.855, bottom=0.095,
                          wspace=0.025, hspace=0.34)
    for r, (stem, crop) in enumerate(scenes):
        gt_boxes, gt_cls = cache[stem]
        for c, (name, _) in enumerate(steps):
            ax = fig.add_subplot(gs[r, c])
            matched = cache[(stem, name)]
            draw_scene(ax, stem, crop, preds=matched, gt=(gt_boxes, gt_cls))
            tp, fp = local_counts(matched, crop)
            badge(ax, f'TP {tp} / FP {fp}')
            if r == 0:
                ax.set_title(name, fontsize=8.5, pad=3)
            elif c == 0:
                ax.set_title(f'Scene {stem}', fontsize=8.2, pad=3)
    # make bottom-left cell blank in bar row by placing bars across all 4 cols
    axb = fig.add_subplot(gs[2, :])
    labels = ['A: baseline', 'B: +WIoU v3', 'C: +BiFPN', 'D: +P2 (ours)']
    m50 = [0.8695, 0.8835, 0.8969, 0.9099]
    m5095 = [0.6207, 0.6246, 0.6379, 0.6605]
    x = np.arange(len(labels)); w = 0.38
    b1 = axb.bar(x - w / 2, m50, w, label='mAP@0.5', color='#2b5b8c', zorder=3)
    b2 = axb.bar(x + w / 2, m5095, w, label='mAP@0.5:0.95', color='#6fa8dc', zorder=3)
    b1[-1].set_color('#c62828'); b2[-1].set_color('#ef9a9a')
    for bars in (b1, b2):
        for bar in bars:
            axb.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                     f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=7.6)
    axb.set_xticks(x); axb.set_xticklabels(labels, fontsize=8.2)
    axb.set_ylabel('KITTI val mAP', fontsize=8.5)
    axb.set_ylim(0.56, 0.985)
    axb.legend(frameon=False, ncol=2, loc='upper left', fontsize=8)
    axb.grid(axis='y', alpha=0.25, linestyle='--', zorder=0)
    axb.tick_params(axis='y', labelsize=8)
    axb.set_title('Whole KITTI validation set: ordered ablation metrics (Table 3)',
                  fontsize=8.5, pad=4)
    detection_legend(fig, y=0.995)
    fig.text(0.5, 0.018,
             'Real full-frame predictions on zoomed crops; conf 0.25, NMS IoU 0.6; green/red = same-class IoU 0.5 TP/FP',
             ha='center', fontsize=7.2, color='#555555')
    save(fig, 'Fig10')


# ----------------------------------------------------------------------------
# Fig 11: real feature activation heatmaps on zoomed crops
# ----------------------------------------------------------------------------
def detect_source(model, scale_idx):
    seq = model.model.model
    det = seq[-1]
    return int(det.f[scale_idx])


def activation_from_crop(model, crop_rgb, layer_idx, size=640):
    """Mean absolute channel activation of a layer on the 640x640 resized crop."""
    img640 = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    det_model = model.model
    x = torch.from_numpy(np.ascontiguousarray(img640.transpose(2, 0, 1)))
    x = x.unsqueeze(0).float().div_(255.0)
    y = []
    feat = None
    with torch.no_grad():
        for m in det_model.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in det_model.save else None)
            if m.i == layer_idx:
                feat = x
                break
    if isinstance(feat, (list, tuple)):
        feat = feat[0]
    act = feat[0].abs().mean(dim=0).cpu().numpy()
    act = (act - act.min()) / max(act.max() - act.min(), 1e-6)
    return cv2.resize(act, (size, size), interpolation=cv2.INTER_LINEAR)


def make_fig11():
    scenes = [
        ('004170', (310, 0, 680, 370)),
        ('005418', (560, 0, 930, 370)),
    ]
    base = model_from('wj_baseline_kitti_e100')
    ours = model_from('v2_wiou_bifpn_p2_b16')
    base_p3 = detect_source(base, 0)
    ours_p2 = detect_source(ours, 0)
    ours_p3 = detect_source(ours, 1)
    print(f'heatmap layer indices: baseline P3={base_p3}, ours P3={ours_p3}, ours P2={ours_p2}')

    cmap = plt.get_cmap('turbo')
    fig = plt.figure(figsize=(7.2, 4.1))
    gs = fig.add_gridspec(2, 4, left=0.03, right=0.875, top=0.86, bottom=0.10,
                          wspace=0.035, hspace=0.16)
    for r, (stem, crop) in enumerate(scenes):
        x0, y0, x1, y1 = crop
        crop_rgb = load_rgb(stem)[y0:y1, x0:x1]
        size = 640
        base_a = activation_from_crop(base, crop_rgb, base_p3)
        ours_p3_a = activation_from_crop(ours, crop_rgb, ours_p3)
        ours_p2_a = activation_from_crop(ours, crop_rgb, ours_p2)
        disp = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)
        panels = [disp, base_a, ours_p3_a, ours_p2_a]
        for c, panel in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            if c == 0:
                ax.imshow(panel)
            else:
                heat = cmap(panel)[..., :3] * 255.0
                overlay = np.clip(disp * (1 - 0.52) + heat * 0.52, 0, 255).astype(np.uint8)
                ax.imshow(overlay)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color('#666666'); s.set_linewidth(0.7)
            if r == 0:
                titles = ['Input crop', 'Baseline P3 (stride 8)',
                          'Ours P3 (stride 8)', 'Ours P2 (stride 4)']
                ax.set_title(titles[c], fontsize=8.8, pad=3)
            elif c == 0:
                ax.set_title(f'Scene {stem} (same 370x370 crop)', fontsize=8.4, pad=3)
        if r == 0:
            pass
    # shared vertical colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cax = fig.add_axes([0.895, 0.10, 0.017, 0.76])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=8)
    cb.set_label('Normalized mean |activation|', fontsize=8.5)
    fig.text(0.5, 0.015,
             'Real layer responses on 370x370 KITTI crops resized to 640x640; each map is min-max normalized independently',
             ha='center', fontsize=7.4, color='#555555')
    save(fig, 'Fig11')


def main():
    make_fig9()
    make_fig10()
    make_fig11()


if __name__ == '__main__':
    main()
