"""Train standard Ultralytics comparison models on KITTI with the same Ch2 protocol."""
import argparse, csv, json, subprocess, threading, time, sys
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\28100\Desktop\雷达信息")
THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "yolo12_exp"))
from train_yolo import set_seed

def gpu_sampler(stop, samples, interval=2.0):
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                 '--format=csv,noheader,nounits'], text=True, timeout=10)
            row = out.strip().splitlines()[0].split(',')
            samples.append({'t': time.time(), 'gpu_util_pct': float(row[0].strip()),
                            'mem_used_mb': float(row[1].strip()), 'power_w': float(row[2].strip())})
        except Exception:
            pass
        stop.wait(interval)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='model name or path, e.g. yolov8n.pt')
    ap.add_argument('--data', default='kitti.yaml')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=30)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lr0', type=float, default=0.01)
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--result-name', required=True)
    ap.add_argument('--cache', default='none', choices=['ram','disk','none'])
    ap.add_argument('--resume', default='', help='path to last.pt to resume (Ultralytics native resume)')
    args = ap.parse_args()

    from ultralytics import YOLO
    set_seed(42)
    resume_path = args.resume.strip()
    model = YOLO(resume_path if resume_path else args.model)
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f'[cmp] model={resume_path or args.model} params={n_params} ({n_params/1e6:.3f}M)')

    stop = threading.Event(); samples = []
    sampler = threading.Thread(target=gpu_sampler, args=(stop, samples), daemon=True)
    sampler.start()
    t0 = time.time()
    try:
        if resume_path:
            model.train(resume=True)
        else:
            model.train(
                data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=args.workers, seed=42, deterministic=True,
                optimizer='SGD', lr0=args.lr0, lrf=0.01, momentum=0.937, weight_decay=0.0005,
                warmup_epochs=3.0, cos_lr=True,
                hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5,
                shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, mosaic=1.0, mixup=0.0,
                cache=(False if args.cache == 'none' else args.cache),
                project=str(THIS / 'runs'), name=args.run_name, exist_ok=True,
                save=True, save_period=10, plots=True, verbose=True, val=True,
            )
    finally:
        stop.set(); sampler.join(timeout=5)
    train_seconds = time.time() - t0

    run_dir = THIS / 'runs' / args.run_name
    best = run_dir / 'weights' / 'best.pt'
    ckpt = str(best if best.exists() else run_dir / 'weights' / 'last.pt')
    ev = YOLO(ckpt)
    metrics = ev.val(data=args.data, split='val', imgsz=args.imgsz, batch=args.batch,
                     conf=0.001, iou=0.6, max_det=300, device=args.device, plots=False)
    p = float(metrics.box.mp); r = float(metrics.box.mr)
    map50 = float(metrics.box.map50); map5095 = float(metrics.box.map)

    # speed
    from ultralytics.utils import SETTINGS
    ds_dir = Path(SETTINGS.get('datasets_dir', ROOT / 'datasets'))
    val_imgs = []
    for cand in [ds_dir / 'kitti' / 'images' / 'val']:
        if cand.exists():
            val_imgs = sorted(cand.glob('*.*'))[:200]; break
    fps = latency_ms = None
    if val_imgs:
        for im in val_imgs[:3]:
            ev.predict(source=str(im), imgsz=args.imgsz, device=args.device, verbose=False)
        times = []
        for im in val_imgs[:100]:
            t1=time.time(); ev.predict(source=str(im), imgsz=args.imgsz, device=args.device, verbose=False); times.append(time.time()-t1)
        latency_ms = round(float(np.mean(times)*1000), 3)
        fps = round(1000.0/latency_ms, 2)

    if samples:
        with (run_dir / 'gpu_util.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(samples[0].keys())); w.writeheader(); w.writerows(samples)
    avg_util = float(np.mean([s['gpu_util_pct'] for s in samples])) if samples else None
    max_util = float(np.max([s['gpu_util_pct'] for s in samples])) if samples else None

    result = {
        'model': args.model, 'dataset': args.data, 'params': n_params,
        'map50': map50, 'map50_95': map5095, 'precision': p, 'recall': r,
        'fps': fps, 'latency_ms': latency_ms,
        'epochs': args.epochs, 'batch': args.batch, 'imgsz': args.imgsz,
        'optimizer': 'SGD', 'lr0': args.lr0, 'momentum': 0.937, 'weight_decay': 0.0005,
        'seed': 42, 'device': args.device,
        'train_seconds': train_seconds, 'gpu_util_avg_pct': avg_util,
        'gpu_util_max_pct': max_util, 'gpu_util_samples': len(samples),
        'checkpoint': ckpt,
        'note': f'Real training run. {Path(args.data).stem} val, conf=0.001 iou=0.6 max_det=300.'
    }
    out = THIS / 'results' / args.result_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('RESULT ' + json.dumps(result, ensure_ascii=False))

if __name__ == '__main__':
    main()
