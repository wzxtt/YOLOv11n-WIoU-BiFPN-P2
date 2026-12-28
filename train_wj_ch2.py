"""Train Wen Jing Chapter 2 ablation on KITTI (real runs).

Ablation rows (thesis Table 2-2, YOLOv11n base):
  A: baseline
  B: +C3k2-R
  C: +C3k2-R + DyHead
  D: +C3k2-R + DyHead + WIoU

Thesis settings (Ch2): SGD momentum 0.937, 100 epochs, batch 30.
lr0/imgsz not explicitly stated in extracted text; we use lr0=0.01, imgsz=640 and record.
"""
import argparse, csv, json, random, subprocess, threading, time, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"C:\Users\28100\Desktop\雷达信息")
YOLO_ROOT = ROOT / "yolo12_exp"
THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(YOLO_ROOT))
sys.path.insert(0, str(THIS))

from ultralytics import YOLO
from wj_modules import build_wj_model, install
from train_yolo import measure_latency, set_seed


def gpu_sampler(stop, samples, interval=2.0):
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                 '--format=csv,noheader,nounits'], text=True, timeout=10)
            row = out.strip().splitlines()[0].split(',')
            samples.append({
                't': time.time(),
                'gpu_util_pct': float(row[0].strip()),
                'mem_used_mb': float(row[1].strip()),
                'power_w': float(row[2].strip()),
            })
        except Exception:
            pass
        stop.wait(interval)


def make_model(mode, weights, nc, wiou=False):
    install(wiou=wiou)
    use_c3k2_r = mode in ('c3k2r', 'c3k2r_dyhead', 'c3k2r_dyhead_wiou')
    use_dyhead = mode in ('c3k2r_dyhead', 'c3k2r_dyhead_wiou')
    use_bifpn = mode in ('wiou_bifpn', 'wiou_bifpn_ema', 'wiou_bifpn_dcn', 'wiou_bifpn_p2')
    use_ema = mode in ('wiou_bifpn_ema',)
    use_dcn = mode in ('wiou_bifpn_dcn',)
    use_p2 = mode in ('wiou_bifpn_p2',)
    return build_wj_model(weights, nc=nc, use_c3k2_r=use_c3k2_r, use_dyhead=use_dyhead,
                          use_bifpn=use_bifpn, use_ema=use_ema, use_dcn=use_dcn, use_p2=use_p2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True,
                    choices=['baseline', 'c3k2r', 'c3k2r_dyhead', 'c3k2r_dyhead_wiou',
                             'wiou', 'wiou_bifpn', 'wiou_bifpn_ema', 'wiou_bifpn_dcn', 'wiou_bifpn_p2'])
    ap.add_argument('--data', default='kitti.yaml')
    ap.add_argument('--nc', type=int, default=8, help='number of foreground classes')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=30)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lr0', type=float, default=0.01)
    ap.add_argument('--run-name', default=None)
    ap.add_argument('--result-name', default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--cache', default='ram', choices=['ram', 'disk', 'none'])
    ap.add_argument('--no-val', action='store_true', help='skip per-epoch validation (faster; final val still run)')
    args = ap.parse_args()

    mode = args.mode
    run_name = args.run_name or f'{mode}_kitti'
    result_name = args.result_name or f'{mode}_kitti.json'
    wiou = mode in ('c3k2r_dyhead_wiou', 'wiou', 'wiou_bifpn', 'wiou_bifpn_ema', 'wiou_bifpn_dcn', 'wiou_bifpn_p2')

    set_seed(42)
    weights = YOLO_ROOT / 'weights' / 'yolo11n.pt'
    model = make_model(mode, weights, nc=args.nc, wiou=wiou)
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f'[wj-ch2] mode={mode} params={n_params} ({n_params/1e6:.3f}M) wiou={wiou}')

    # Monkeypatch trainer to preserve our prebuilt model
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    _orig_get_model = DetectionTrainer.get_model

    def _get_model_no_rebuild(self, cfg=None, weights=None, verbose=True):
        return model.model

    DetectionTrainer.get_model = _get_model_no_rebuild

    # GPU util sampler
    stop = threading.Event()
    samples = []
    sampler = threading.Thread(target=gpu_sampler, args=(stop, samples), daemon=True)
    sampler.start()

    t0 = time.time()
    train_args = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=42,
        deterministic=True,
        optimizer='SGD',
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        cos_lr=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=0.0, translate=0.1, scale=0.5, shear=0.0,
        perspective=0.0, flipud=0.0, fliplr=0.5,
        mosaic=1.0, mixup=0.0,
        cache=(False if args.cache == 'none' else args.cache),
        project=str(THIS / 'runs'),
        name=run_name,
        exist_ok=True,
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
        val=not args.no_val,
    )
    if args.resume:
        train_args['resume'] = True
    try:
        model.train(**train_args)
    finally:
        DetectionTrainer.get_model = _orig_get_model
        stop.set()
        sampler.join(timeout=5)
    train_seconds = time.time() - t0

    run_dir = THIS / 'runs' / run_name
    best = run_dir / 'weights' / 'best.pt'
    ckpt = str(best if best.exists() else run_dir / 'weights' / 'last.pt')

    # Eval (need custom modules registered for C3k2_R/DyHeadBlock; WIoU not needed for eval)
    install(wiou=False)
    eval_model = YOLO(ckpt)
    metrics = eval_model.val(data=args.data, split='val', imgsz=args.imgsz,
                             batch=args.batch, conf=0.001, iou=0.6,
                             max_det=300, device=args.device, plots=False)
    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    # speed on val images
    val_imgs = []
    try:
        from ultralytics.utils import SETTINGS
        ds_dir = Path(SETTINGS.get('datasets_dir', ROOT / 'datasets'))
        data_path = Path(args.data)
        candidates = [data_path.parent / 'images' / 'val',
                      ds_dir / 'kitti' / 'images' / 'val',
                      ROOT / 'datasets' / 'kitti' / 'images' / 'val']
        for cand in candidates:
            if cand.exists():
                val_imgs = sorted(cand.glob('*.*'))[:200]
                break
    except Exception:
        pass
    speed = {'fps': None, 'latency_ms': None}
    if val_imgs:
        # warmup
        for im in val_imgs[:3]:
            eval_model.predict(source=str(im), imgsz=args.imgsz, device=args.device, verbose=False)
        times = []
        for im in val_imgs[:100]:
            t1 = time.time()
            eval_model.predict(source=str(im), imgsz=args.imgsz, device=args.device, verbose=False)
            times.append(time.time() - t1)
        if times:
            ms = float(np.mean(times) * 1000)
            speed = {'fps': round(1000.0 / ms, 2), 'latency_ms': round(ms, 3), 'n_images': len(times)}

    # save gpu util
    util_csv = run_dir / 'gpu_util.csv'
    if samples:
        with util_csv.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(samples[0].keys()))
            w.writeheader(); w.writerows(samples)
    avg_util = float(np.mean([s['gpu_util_pct'] for s in samples])) if samples else None
    max_util = float(np.max([s['gpu_util_pct'] for s in samples])) if samples else None

    result = {
        'model': f'YOLOv11n+{mode}',
        'chapter': 2,
        'paper': 'Wen Jing, BJTU, 2025 (Ch.2)',
        'dataset': args.data,
        'mode': mode,
        'params': n_params,
        'map50': map50,
        'map50_95': map5095,
        'precision': p,
        'recall': r,
        'fps': speed.get('fps'),
        'latency_ms': speed.get('latency_ms'),
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'optimizer': 'SGD',
        'lr0': args.lr0,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'seed': 42,
        'device': args.device,
        'train_seconds': train_seconds,
        'gpu_util_avg_pct': avg_util,
        'gpu_util_max_pct': max_util,
        'gpu_util_samples': len(samples),
        'checkpoint': ckpt,
        'note': f'Real training run. Wen Jing Ch2 proposed model on {Path(args.data).stem} val, conf=0.001 iou=0.6 max_det=300.'
    }
    out = THIS / 'results' / result_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('RESULT', json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
