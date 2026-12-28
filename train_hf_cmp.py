"""Train HuggingFace detection models (RT-DETRv2 / D-FINE) on KITTI YOLO-format labels.

Protocol: 100 epochs, 640x640, AdamW lr 1e-4 cosine, grad clip 0.1, bf16 AMP, seed 42.
mAP computed with pycocotools COCOeval(maxDets=100); P not reported (not comparable).
"""
import argparse, csv, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = Path(r"C:\Users\28100\Desktop\雷达信息")
THIS = Path(__file__).resolve().parent


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class KittiYoloDataset(Dataset):
    """Returns PIL image and target dict in HF DETR format: boxes cxcywh normalized, class_labels 0-based."""

    def __init__(self, img_dir, label_dir, imgsz=640, limit=0):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.imgsz = imgsz
        exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        self.imgs = sorted([p for p in self.img_dir.iterdir() if p.suffix.lower() in exts])
        if limit:
            self.imgs = self.imgs[:limit]

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        p = self.imgs[i]
        img = Image.open(p).convert('RGB').resize((self.imgsz, self.imgsz), Image.BILINEAR)
        label = self.label_dir / (p.stem + '.txt')
        boxes, labels = [], []
        if label.exists():
            for line in label.read_text().strip().splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                cls = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
                cx = max(0.0, min(1.0, cx)); cy = max(0.0, min(1.0, cy))
                bw = max(1e-4, min(1.0, bw)); bh = max(1e-4, min(1.0, bh))
                boxes.append([cx, cy, bw, bh]); labels.append(cls)
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            'class_labels': torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            'image_id': i,
        }
        return img, target


class HFImageDataset(Dataset):
    """Helper that mimics a dataset of (pixel_values, labels) for model eval; uses underlying dataset."""

    def __init__(self, base):
        self.base = base
        self.imgsz = base.imgsz

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return self.base[i]


def _coco_ann(t, imgsz):
    boxes = t['boxes']; labels = t['class_labels']
    anns = []
    for b, l in zip(boxes.tolist(), labels.tolist()):
        cx, cy, w, h = b
        x = (cx - w / 2) * imgsz; y = (cy - h / 2) * imgsz
        bw = w * imgsz; bh = h * imgsz
        anns.append({'category_id': int(l), 'bbox': [x, y, bw, bh],
                     'area': float(bw * bh), 'iscrowd': 0})
    return {'image_id': int(t.get('image_id', 0)), 'annotations': anns}


class ProcessorCollator:
    def __init__(self, processor, imgsz):
        self.processor = processor
        self.imgsz = imgsz

    def __call__(self, batch):
        images = [b[0] for b in batch]
        targets = [b[1] for b in batch]
        ann = [_coco_ann(t, self.imgsz) for t in targets]
        enc = self.processor(images=images, annotations=ann, return_tensors='pt',
                             do_resize=True, size={'height': self.imgsz, 'width': self.imgsz})
        labels = enc.pop('labels')
        if isinstance(labels, list):
            lab = []
            for l in labels:
                d = {k: (v.clone().detach() if torch.is_tensor(v) else v) for k, v in l.items()}
                if 'class_labels' in d:
                    d['class_labels'] = d['class_labels'].long()
                if 'boxes' in d and torch.is_tensor(d['boxes']):
                    d['boxes'] = d['boxes'].float()
                lab.append(d)
            labels = lab
        else:
            if 'class_labels' in labels:
                labels['class_labels'] = labels['class_labels'].long()
            if 'boxes' in labels and torch.is_tensor(labels['boxes']):
                labels['boxes'] = labels['boxes'].float()
        return enc['pixel_values'], labels


class EvalCollator:
    def __init__(self, processor, imgsz):
        self.processor = processor
        self.imgsz = imgsz

    def __call__(self, batch):
        images = [b[0] for b in batch]
        ann = [_coco_ann(b[1], self.imgsz) for b in batch]
        enc = self.processor(images=images, annotations=ann, return_tensors='pt', do_resize=True,
                             size={'height': self.imgsz, 'width': self.imgsz})
        enc.pop('labels', None)
        ids = torch.tensor([b[1]['image_id'] for b in batch], dtype=torch.int64)
        return enc['pixel_values'], ids


@torch.no_grad()
def evaluate_coco(model, processor, dataset, loader, device, num_classes, imgsz, batch):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    model.eval()
    coco_gt = COCO()
    coco_gt.dataset = {'images': [], 'annotations': [], 'categories': []}
    ann_id = 1
    for i in range(len(dataset)):
        _, t = dataset[i]
        coco_gt.dataset['images'].append({'id': i, 'width': imgsz, 'height': imgsz})
        boxes = t['boxes']; labels = t['class_labels']
        for b, l in zip(boxes.tolist(), labels.tolist()):
            cx, cy, w, h = b
            x1 = (cx - w / 2) * imgsz; y1 = (cy - h / 2) * imgsz
            bw = w * imgsz; bh = h * imgsz
            coco_gt.dataset['annotations'].append({
                'id': ann_id, 'image_id': i, 'category_id': int(l) + 1,
                'bbox': [x1, y1, bw, bh], 'area': float(bw * bh), 'iscrowd': 0,
            })
            ann_id += 1
    for c in range(1, num_classes + 1):
        coco_gt.dataset['categories'].append({'id': c, 'name': str(c)})
    if not coco_gt.dataset['images']:
        return {'map50': 0.0, 'map50_95': 0.0, 'recall': 0.0}
    coco_gt.createIndex()
    results = []
    for imgs, targets in loader:
        images = [Image.open(p).convert('RGB').resize((imgsz, imgsz), Image.BILINEAR)
                  for p in [dataset.base.imgs[i] for i in targets['image_id']]] if False else None
        # loader yields pixel_values + labels via processor collate; use rec ids stored
        pixel_values = imgs.to(device)
        outputs = model(pixel_values=pixel_values)
        # process each image's outputs
        logits = outputs.logits
        pred_boxes = outputs.pred_boxes
        for j in range(pixel_values.shape[0]):
            from types import SimpleNamespace
            res = processor.post_process_object_detection(
                SimpleNamespace(logits=logits[j:j + 1], pred_boxes=pred_boxes[j:j + 1]),
                threshold=0.001, target_sizes=torch.tensor([[imgsz, imgsz]], device=device))
            r = res[0]
            img_id = int(targets['image_id'][j].item()) if torch.is_tensor(targets['image_id']) else int(targets['image_id'][j])
            for b, s, l in zip(r['boxes'].detach().cpu().numpy(), r['scores'].detach().cpu().numpy(), r['labels'].detach().cpu().numpy()):
                x1, y1, x2, y2 = b.tolist()
                results.append({'image_id': img_id, 'category_id': int(l) + 1,
                                'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(s)})
    if not results:
        return {'map50': 0.0, 'map50_95': 0.0, 'recall': 0.0}
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return {'map50': float(ev.stats[1]), 'map50_95': float(ev.stats[0]), 'recall': float(ev.stats[8])}


def make_eval_loader(processor, val_base, imgsz, batch, workers):
    return DataLoader(val_base, batch_size=batch, shuffle=False, num_workers=workers,
                      collate_fn=EvalCollator(processor, imgsz))


@torch.no_grad()
def evaluate_coco2(model, processor, val_base, eval_loader, device, num_classes, imgsz):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    model.eval()
    coco_gt = COCO()
    coco_gt.dataset = {'images': [], 'annotations': [], 'categories': []}
    ann_id = 1
    for i in range(len(val_base)):
        _, t = val_base[i]
        coco_gt.dataset['images'].append({'id': i, 'width': imgsz, 'height': imgsz})
        boxes = t['boxes']; labels = t['class_labels']
        for b, l in zip(boxes.tolist(), labels.tolist()):
            cx, cy, w, h = b
            x1 = (cx - w / 2) * imgsz; y1 = (cy - h / 2) * imgsz
            bw = w * imgsz; bh = h * imgsz
            coco_gt.dataset['annotations'].append({
                'id': ann_id, 'image_id': i, 'category_id': int(l) + 1,
                'bbox': [x1, y1, bw, bh], 'area': float(bw * bh), 'iscrowd': 0,
            })
            ann_id += 1
    for c in range(1, num_classes + 1):
        coco_gt.dataset['categories'].append({'id': c, 'name': str(c)})
    coco_gt.createIndex()
    results = []
    for pixel_values, ids in eval_loader:
        pixel_values = pixel_values.to(device)
        outputs = model(pixel_values=pixel_values)
        if isinstance(outputs, dict):
            logits = outputs['logits']; pred_boxes = outputs['pred_boxes']
        else:
            logits = outputs.logits; pred_boxes = outputs.pred_boxes
        for j in range(pixel_values.shape[0]):
            from types import SimpleNamespace
            res = processor.post_process_object_detection(
                SimpleNamespace(logits=logits[j:j + 1], pred_boxes=pred_boxes[j:j + 1]),
                threshold=0.001, target_sizes=torch.tensor([[imgsz, imgsz]], device=device))
            r = res[0]
            img_id = int(ids[j].item())
            for b, s, l in zip(r['boxes'].detach().cpu().numpy(), r['scores'].detach().cpu().numpy(), r['labels'].detach().cpu().numpy()):
                x1, y1, x2, y2 = b.tolist()
                results.append({'image_id': img_id, 'category_id': int(l) + 1,
                                'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(s)})
    if not results:
        return {'map50': 0.0, 'map50_95': 0.0, 'recall': 0.0}
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return {'map50': float(ev.stats[1]), 'map50_95': float(ev.stats[0]), 'recall': float(ev.stats[8])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='HF repo id, e.g. PekingU/rtdetr_v2_r18vd')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--lr0', type=float, default=1e-4)
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--result-name', required=True)
    ap.add_argument('--smoke', type=int, default=0, help='train/val image count for smoke test')
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--resume-from', default='', help='path to a previous best.pt to resume weights (optimizer state not preserved)')
    ap.add_argument('--start-epoch', type=int, default=0, help='0-based epoch index to resume from')
    ap.add_argument('--data-root', default=os.environ.get('KITTI_YOLO_ROOT', ''))
    ap.add_argument('--dataset-name', default='kitti')
    ap.add_argument('--nc', type=int, default=8, help='number of foreground classes')
    args = ap.parse_args()

    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    set_seed(42)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    ds_root = Path(args.data_root) if args.data_root else Path(os.environ.get('KITTI_YOLO_ROOT', ''))
    if not (ds_root / 'images' / 'train').is_dir():
        try:
            from ultralytics.utils import SETTINGS as _S
            ds_root = Path(_S.get('datasets_dir')) / args.dataset_name
        except Exception:
            ds_root = Path(args.dataset_name)
    print(f'[hf] dataset root={ds_root}', flush=True)
    train_ds = KittiYoloDataset(ds_root / 'images' / 'train', ds_root / 'labels' / 'train', imgsz=args.imgsz,
                                limit=args.smoke)
    val_ds = KittiYoloDataset(ds_root / 'images' / 'val', ds_root / 'labels' / 'val', imgsz=args.imgsz,
                              limit=args.smoke)
    print(f'[hf] train={len(train_ds)} val={len(val_ds)}', flush=True)

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForObjectDetection.from_pretrained(args.model, num_labels=args.nc, ignore_mismatched_sizes=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[hf] model={args.model} params={n_params} ({n_params/1e6:.2f}M) device={device}', flush=True)
    model.to(device)
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    run_dir = THIS / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_map = -1.0
    resumed_seconds = 0.0
    log_rows = []
    if args.resume_from:
        resume_ckpt = Path(args.resume_from)
        if not resume_ckpt.exists():
            raise FileNotFoundError(f'resume checkpoint not found: {resume_ckpt}')
        state = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        start_epoch = max(int(args.start_epoch), int(state.get('epoch', 0)))
        best_map = float(state.get('map50_95', -1.0))
        print(f'[hf] resumed from {resume_ckpt} (epoch={start_epoch}, best={best_map:.4f})', flush=True)
        src_csv = resume_ckpt.parent / 'results.csv'
        if src_csv.exists():
            seed_rows = []
            with src_csv.open(newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    ep = int(r['epoch'])
                    if ep > start_epoch:
                        continue
                    m50 = r.get('metrics/mAP50(B)', '')
                    m5095 = r.get('metrics/mAP50-95(B)', '')
                    seed_rows.append({'epoch': ep, 'loss': float(r['loss']), 'lr': float(r['lr']),
                                      'epoch_sec': 0.0, 'time': float(r['time']),
                                      'map50': float(m50) if m50 else None,
                                      'map5095': float(m5095) if m5095 else None})
            with (run_dir / 'results.csv').open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=['epoch', 'time', 'loss', 'lr', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)'])
                w.writeheader()
                for r in seed_rows:
                    resumed_seconds = max(resumed_seconds, r['time'])
                    log_rows.append(r)
                    w.writerow({'epoch': r['epoch'], 'time': round(r['time'], 2), 'loss': r['loss'], 'lr': r['lr'],
                                'metrics/mAP50(B)': r['map50'] if r['map50'] is not None else '',
                                'metrics/mAP50-95(B)': r['map5095'] if r['map5095'] is not None else ''})
            print(f'[hf] seeded {len(seed_rows)} epochs from {src_csv}', flush=True)
        else:
            print('[hf] no previous results.csv found; seeded log rows skipped', flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              collate_fn=ProcessorCollator(processor, args.imgsz), pin_memory=True, drop_last=True)
    eval_loader = make_eval_loader(processor, val_ds, args.imgsz, batch=args.batch, workers=args.workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr0, betas=(0.9, 0.999), weight_decay=1e-4)
    for g in optimizer.param_groups:
        g.setdefault('initial_lr', g['lr'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6,
                                                      last_epoch=start_epoch - 1)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    best_map = best_map if args.resume_from else -1.0
    log_rows = log_rows  # seeded from previous results.csv when resuming
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        losses = []
        t_ep = time.time()
        for pixel_values, labels in train_loader:
            pixel_values = pixel_values.to(device, non_blocking=True)
            if isinstance(labels, list):
                labels = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in l.items()} for l in labels]
            else:
                labels = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in labels.items()}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                out = model(pixel_values=pixel_values, labels=labels)
                loss = out.loss
            if not torch.isfinite(loss):
                print('[hf] non-finite loss, skip batch', flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        sched.step()
        dt = time.time() - t_ep
        map50 = map5095 = None
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1 or args.smoke:
            met = evaluate_coco2(model, processor, val_ds, eval_loader, device, args.nc, args.imgsz)
            map50, map5095 = met['map50'], met['map50_95']
            if map5095 > best_map:
                best_map = map5095
                torch.save({'model': model.state_dict(), 'epoch': epoch + 1, 'map50': map50, 'map50_95': map5095},
                           run_dir / 'best.pt')
            print(f'[hf] val ep{epoch+1}: mAP50={map50:.4f} mAP50-95={map5095:.4f}', flush=True)
        row = {'epoch': epoch + 1, 'loss': float(np.mean(losses)) if losses else float('nan'),
               'lr': optimizer.param_groups[0]['lr'], 'epoch_sec': round(dt, 2),
               'map50': map50, 'map5095': map5095}
        log_rows.append(row)
        print(f'epoch {epoch+1}/{args.epochs} loss={row["loss"]:.4f} t={dt:.1f}s map50={map50} map5095={map5095}', flush=True)
        # write monitor-compatible csv
        with (run_dir / 'results.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['epoch', 'time', 'loss', 'lr', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)'])
            w.writeheader(); cum = 0.0
            for r in log_rows:
                if 'time' in r:
                    cum = float(r['time'])
                else:
                    cum += r['epoch_sec']
                w.writerow({'epoch': r['epoch'], 'time': round(r.get('time', cum), 2), 'loss': r['loss'], 'lr': r['lr'],
                            'metrics/mAP50(B)': r['map50'] if r['map50'] is not None else '',
                            'metrics/mAP50-95(B)': r['map5095'] if r['map5095'] is not None else ''})

    train_seconds = resumed_seconds + time.time() - t0
    ckpt = run_dir / 'best.pt'
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
    final = evaluate_coco2(model, processor, val_ds, eval_loader, device, args.nc, args.imgsz)

    # speed single-image forward (model only)
    model.eval()
    img0, _ = train_ds[0]
    inp = processor(images=[img0], return_tensors='pt', do_resize=True,
                    size={'height': args.imgsz, 'width': args.imgsz})['pixel_values'].to(device)
    for _ in range(5):
        _ = model(pixel_values=inp)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    times = []
    n_speed = min(50, len(val_ds))
    for i in range(n_speed):
        im, _ = val_ds[i]
        x = processor(images=[im], return_tensors='pt', do_resize=True,
                      size={'height': args.imgsz, 'width': args.imgsz})['pixel_values'].to(device)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.time()
        _ = model(pixel_values=x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times.append(time.time() - t1)
    latency_ms = round(float(np.mean(times) * 1000), 3)
    fps = round(1000.0 / latency_ms, 2)

    result = {
        'model': args.model, 'framework': 'transformers', 'dataset': args.dataset_name,
        'params': n_params, 'map50': final['map50'], 'map50_95': final['map50_95'],
        'precision': None, 'recall': final.get('recall'),
        'fps': fps, 'latency_ms': latency_ms,
        'epochs': args.epochs, 'epochs_completed': len(log_rows), 'batch': args.batch,
        'imgsz': args.imgsz, 'optimizer': 'AdamW', 'lr0': args.lr0,
        'weight_decay': 1e-4, 'seed': 42, 'device': str(device),
        'train_seconds': train_seconds, 'best_map50_95': best_map,
        'checkpoint': str(run_dir / 'best.pt'),
        'note': f'Real training run. HF DETR-family recipe AdamW 1e-4 cosine, grad clip 0.1, bf16. {args.dataset_name} val COCOeval(maxDets=100). P not reported (not comparable).' + (f' Resumed from epoch {start_epoch} after pause using best-checkpoint weights; optimizer state was not preserved.' if args.resume_from else '')
    }
    out = THIS / 'results' / args.result_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('RESULT ' + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
