"""Additional real feature-activation heatmaps for the PLOS ONE manuscript.

Three new figures are generated from saved checkpoints only:
  Fig9_extra_kitti_heatmaps : three additional KITTI validation scenes
  Fig10_multiscale_heatmaps : baseline vs proposed across P2-P5 on one scene
  Fig11_soda10m_heatmaps    : YOLOv8n comparator vs proposed on two SODA10M scenes

All maps are mean absolute channel activations of the last feature layer
feeding the detection head, min-max normalized independently. No synthetic
images or heatmaps are used.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'wj_ch2'))
import make_qualitative_figs as q

DATA = Path('C:/Users/28100/Desktop') / ('MDPI' + chr(0x6c34)) / 'datasets'
KITTI_IMG = DATA / 'kitti' / 'images' / 'val'
SODA_IMG = DATA / 'soda10m_yolo' / 'images' / 'val'

CMAP = plt.get_cmap('turbo')


def load_image(path):
    bgr = cv2.imread(str(path))
    assert bgr is not None, path
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_kitti(stem):
    matches = sorted(KITTI_IMG.glob(stem + '.*'))
    assert matches, stem
    return load_image(matches[0])


def load_soda(stem):
    return load_image(SODA_IMG / (stem + '.jpg'))


def model_eval(run):
    m = q.model_from(run)
    m.model.eval()
    return m


def crop_to_square(rgb, crop):
    x0, y0, x1, y1 = crop
    out = rgb[y0:y1, x0:x1]
    assert out.shape[0] == out.shape[1] == 370, out.shape
    return out


def overlay(disp, act):
    heat = CMAP(act)[..., :3] * 255.0
    return np.clip(disp * (1 - 0.52) + heat * 0.52, 0, 255).astype(np.uint8)


def style_axis(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#666666'); s.set_linewidth(0.7)


def add_colorbar(fig, bottom, top):
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cax = fig.add_axes([0.895, bottom, 0.017, top - bottom])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=8)
    cb.set_label('Normalized mean |activation|', fontsize=8.5)


# ---------------------------------------------------------------------------
# Fig 9: three additional KITTI validation scenes
# ---------------------------------------------------------------------------
def make_extra_kitti():
    scenes = [
        ('001611', (460, 0, 830, 370)),
        ('003454', (300, 0, 670, 370)),
        ('004583', (430, 0, 800, 370)),
    ]
    base = model_eval('wj_baseline_kitti_e100')
    ours = model_eval('v2_wiou_bifpn_p2_b16')
    base_p3 = q.detect_source(base, 0)
    ours_p2 = q.detect_source(ours, 0)
    ours_p3 = q.detect_source(ours, 1)
    print(f'[extra KITTI] layers baseline P3={base_p3}, ours P3={ours_p3}, ours P2={ours_p2}')

    size = 640
    fig = plt.figure(figsize=(7.2, 5.55))
    gs = fig.add_gridspec(3, 4, left=0.03, right=0.875, top=0.94, bottom=0.055,
                          wspace=0.035, hspace=0.17)
    for r, (stem, crop) in enumerate(scenes):
        crop_rgb = crop_to_square(load_kitti(stem), crop)
        disp = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)
        acts = [
            q.activation_from_crop(base, crop_rgb, base_p3, size=size),
            q.activation_from_crop(ours, crop_rgb, ours_p3, size=size),
            q.activation_from_crop(ours, crop_rgb, ours_p2, size=size),
        ]
        panels = [disp] + [overlay(disp, a) for a in acts]
        for c, panel in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(panel)
            style_axis(ax)
            if c == 0:
                ax.set_title(f'Scene {stem} (input)', fontsize=8.4, pad=3)
            elif r == 0:
                titles = ['Baseline P3 (stride 8)', 'Ours P3 (stride 8)',
                          'Ours P2 (stride 4)']
                ax.set_title(titles[c - 1], fontsize=8.8, pad=3)
    add_colorbar(fig, 0.055, 0.91)
    fig.text(0.5, 0.012,
             'Real layer responses on 370x370 KITTI crops resized to 640x640; each map is min-max normalized independently',
             ha='center', fontsize=7.2, color='#555555')
    q.save(fig, 'Fig9_extra_kitti_heatmaps')


# ---------------------------------------------------------------------------
# Fig 10: baseline vs proposed across P2-P5 on one KITTI scene
# ---------------------------------------------------------------------------
def make_multiscale():
    stem, crop = '003114', (360, 0, 730, 370)
    base = model_eval('wj_baseline_kitti_e100')
    ours = model_eval('v2_wiou_bifpn_p2_b16')
    base_src = [q.detect_source(base, k) for k in range(3)]
    ours_src = [q.detect_source(ours, k) for k in range(4)]
    print(f'[multi-scale] baseline sources P3-P5={base_src}; ours sources P2-P5={ours_src}')

    size = 640
    crop_rgb = crop_to_square(load_kitti(stem), crop)
    disp = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)
    base_maps = [q.activation_from_crop(base, crop_rgb, idx, size=size)
                 for idx in base_src]
    ours_maps = [q.activation_from_crop(ours, crop_rgb, idx, size=size)
                 for idx in ours_src]

    fig = plt.figure(figsize=(7.2, 3.35))
    gs = fig.add_gridspec(2, 5, left=0.065, right=0.875, top=0.85, bottom=0.09,
                          wspace=0.04, hspace=0.18)
    col_titles = ['Input crop', 'P2 (stride 4)', 'P3 (stride 8)',
                  'P4 (stride 16)', 'P5 (stride 32)']

    # Baseline row: input, no P2, P3, P4, P5
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(disp); style_axis(ax)
    ax.set_title(col_titles[0], fontsize=8.8, pad=3)
    ax = fig.add_subplot(gs[0, 1])
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor='#eeeeee', edgecolor='#888888', lw=0.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, 0.5, 'No P2\nhead', ha='center', va='center', fontsize=8.2, color='#555555')
    ax.set_title(col_titles[1], fontsize=8.8, pad=3)
    for c, act in enumerate(base_maps, start=2):
        ax = fig.add_subplot(gs[0, c]); ax.imshow(overlay(disp, act)); style_axis(ax)
        ax.set_title(col_titles[c], fontsize=8.8, pad=3)

    # Proposed row: input, P2, P3, P4, P5
    ax = fig.add_subplot(gs[1, 0]); ax.imshow(disp); style_axis(ax)
    for c, act in enumerate(ours_maps, start=1):
        ax = fig.add_subplot(gs[1, c]); ax.imshow(overlay(disp, act)); style_axis(ax)

    fig.text(0.018, 0.665, 'Baseline', ha='center', va='center', rotation=90,
             fontsize=9, fontweight='bold')
    fig.text(0.018, 0.295, 'Proposed', ha='center', va='center', rotation=90,
             fontsize=9, fontweight='bold')
    add_colorbar(fig, 0.09, 0.73)
    fig.text(0.5, 0.015,
             'Real layer responses on a 370x370 KITTI crop (scene 003114) resized to 640x640; each map is min-max normalized independently',
             ha='center', fontsize=7.0, color='#555555')
    q.save(fig, 'Fig10_multiscale_heatmaps')


# ---------------------------------------------------------------------------
# Fig 11: SODA10M heatmaps, YOLOv8n comparator vs proposed
# ---------------------------------------------------------------------------
def make_soda_heatmaps():
    scenes = [
        ('HT_VAL_000617_SH_001', (1240, 300, 1610, 670)),
        ('HT_VAL_000213_SZ_001', (860, 300, 1230, 670)),
    ]
    y8 = model_eval('cmp_yolov8n_soda10m_e100')
    ours = model_eval('ours_wiou_bifpn_p2_soda10m_e100')
    y8_p3 = q.detect_source(y8, 0)
    ours_p2 = q.detect_source(ours, 0)
    ours_p3 = q.detect_source(ours, 1)
    print(f'[SODA10M] layers YOLOv8n P3={y8_p3}, ours P3={ours_p3}, ours P2={ours_p2}')

    size = 640
    fig = plt.figure(figsize=(7.2, 4.15))
    gs = fig.add_gridspec(2, 4, left=0.03, right=0.875, top=0.92, bottom=0.075,
                          wspace=0.035, hspace=0.18)
    for r, (stem, crop) in enumerate(scenes):
        crop_rgb = crop_to_square(load_soda(stem), crop)
        disp = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)
        acts = [
            q.activation_from_crop(y8, crop_rgb, y8_p3, size=size),
            q.activation_from_crop(ours, crop_rgb, ours_p3, size=size),
            q.activation_from_crop(ours, crop_rgb, ours_p2, size=size),
        ]
        panels = [disp] + [overlay(disp, a) for a in acts]
        for c, panel in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(panel)
            style_axis(ax)
            if c == 0:
                ax.set_title(f'Scene {stem}', fontsize=8.4, pad=3)
            elif r == 0:
                titles = ['YOLOv8n P3 (stride 8)', 'Ours P3 (stride 8)',
                          'Ours P2 (stride 4)']
                ax.set_title(titles[c - 1], fontsize=8.8, pad=3)
    add_colorbar(fig, 0.075, 0.90)
    fig.text(0.5, 0.015,
             'Real layer responses on 370x370 SODA10M crops resized to 640x640; each map is min-max normalized independently',
             ha='center', fontsize=7.2, color='#555555')
    q.save(fig, 'Fig11_soda10m_heatmaps')


def main():
    make_extra_kitti()
    make_multiscale()
    make_soda_heatmaps()


if __name__ == '__main__':
    main()
