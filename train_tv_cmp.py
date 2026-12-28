"""Train common torchvision detection models on KITTI (YOLO-format labels) for comparison."""
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = Path(r"C:\Users\28100\Desktop\雷达信息")
THIS = Path(__file__).resolve().parent

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

class KittiYoloDataset(Dataset):
    def __init__(self, img_dir, label_dir, imgsz=640):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.imgsz = imgsz
        exts = {'.jpg','.jpeg','.png','.bmp'}
        self.imgs = sorted([p for p in self.img_dir.iterdir() if p.suffix.lower() in exts])
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        p = self.imgs[i]
        img = Image.open(p).convert('RGB')
        w0,h0 = img.size
        img = img.resize((self.imgsz, self.imgsz), Image.BILINEAR)
        img_t = torch.from_numpy(np.array(img)).permute(2,0,1).float() / 255.0
        label = self.label_dir / (p.stem + '.txt')
        boxes=[]; labels=[]
        if label.exists():
            for line in label.read_text().strip().splitlines():
                if not line.strip(): continue
                parts = line.split()
                cls = int(float(parts[0])) + 1  # 1-based
                cx,cy,bw,bh = map(float, parts[1:5])
                x1 = (cx - bw/2) * self.imgsz
                y1 = (cy - bh/2) * self.imgsz
                x2 = (cx + bw/2) * self.imgsz
                y2 = (cy + bh/2) * self.imgsz
                x1 = max(0,min(self.imgsz-1,x1)); y1=max(0,min(self.imgsz-1,y1))
                x2 = max(0,min(self.imgsz-1,x2)); y2=max(0,min(self.imgsz-1,y2))
                if x2-x1 < 1 or y2-y1 < 1: continue
                boxes.append([x1,y1,x2,y2]); labels.append(cls)
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0,4), dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            'image_id': torch.tensor([i]),
        }
        return img_t, target

def collate(batch): return tuple(zip(*batch))

def get_model(name, num_classes):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, retinanet_resnet50_fpn, ssdlite320_mobilenet_v3_large
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead
    if name == 'fasterrcnn':
        m = fasterrcnn_resnet50_fpn(weights='DEFAULT')
        in_features = m.roi_heads.box_predictor.cls_score.in_features
        m.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return m
    if name == 'retinanet':
        m = retinanet_resnet50_fpn(weights='DEFAULT')
        in_ch = m.head.classification_head.conv[0][0].in_channels
        num_anchors = m.head.classification_head.num_anchors
        m.head.classification_head = RetinaNetClassificationHead(in_ch, num_anchors, num_classes)
        return m
    if name == 'ssdlite':
        # no pretrained full-detector weights for custom num_classes; use pretrained backbone
        m = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone='DEFAULT', num_classes=num_classes)
        return m
    raise ValueError(name)

@torch.no_grad()
def evaluate_coco(model, loader, device, num_classes, imgsz):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    model.eval()
    coco_gt = COCO()
    coco_gt.dataset = {'images': [], 'annotations': [], 'categories': []}
    ann_id = 1
    for i in range(len(loader.dataset)):
        _, t = loader.dataset[i]
        coco_gt.dataset['images'].append({'id': i, 'width': imgsz, 'height': imgsz})
        boxes = t['boxes']; labels = t['labels']
        for b,l in zip(boxes.tolist(), labels.tolist()):
            x1,y1,x2,y2 = b
            coco_gt.dataset['annotations'].append({
                'id': ann_id, 'image_id': i, 'category_id': int(l),
                'bbox': [x1,y1,x2-x1,y2-y1], 'area': float((x2-x1)*(y2-y1)), 'iscrowd': 0
            }); ann_id += 1
    for c in range(1, num_classes+1):
        coco_gt.dataset['categories'].append({'id': c, 'name': str(c)})
    if not coco_gt.dataset['images']:
        return {'map50':0.0,'map50_95':0.0,'recall':0.0}
    coco_gt.createIndex()
    results = []
    for imgs, targets in loader:
        imgs = [im.to(device) for im in imgs]
        outs = model(imgs)
        for out, tgt in zip(outs, targets):
            img_id = int(tgt['image_id'].item())
            boxes = out['boxes'].detach().cpu().numpy()
            scores = out['scores'].detach().cpu().numpy()
            labels = out['labels'].detach().cpu().numpy()
            for b,s,l in zip(boxes, scores, labels):
                x1,y1,x2,y2 = b.tolist()
                results.append({'image_id': img_id, 'category_id': int(l),
                                'bbox':[x1,y1,x2-x1,y2-y1], 'score': float(s)})
    if not results:
        return {'map50':0.0,'map50_95':0.0,'recall':0.0}
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.params.maxDets = [1,10,100]
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return {'map50': float(ev.stats[1]), 'map50_95': float(ev.stats[0]), 'recall': float(ev.stats[8])}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['fasterrcnn','retinanet','ssdlite'])
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lr0', type=float, default=0.01)
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--result-name', required=True)
    ap.add_argument('--data-root', default=os.environ.get('KITTI_YOLO_ROOT', 'C:/Users/28100/Desktop/MDPI水/datasets/kitti'))
    ap.add_argument('--dataset-name', default='kitti')
    ap.add_argument('--nc', type=int, default=8, help='number of foreground classes')
    args = ap.parse_args()

    set_seed(42)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    ds_root = Path(args.data_root)
    if not (ds_root / 'images' / 'train').is_dir():
        try:
            from ultralytics.utils import SETTINGS as _S
            _alt = Path(_S.get('datasets_dir')) / args.dataset_name
            if (_alt / 'images' / 'train').is_dir():
                ds_root = _alt
        except Exception:
            pass
    print(f'[tv] dataset root={ds_root}')
    train_img = ds_root / 'images' / 'train'
    val_img = ds_root / 'images' / 'val'
    train_lab = ds_root / 'labels' / 'train'
    val_lab = ds_root / 'labels' / 'val'
    num_classes = args.nc + 1  # foreground + background

    imgsz = 320 if args.model == 'ssdlite' else args.imgsz
    train_ds = KittiYoloDataset(train_img, train_lab, imgsz=imgsz)
    val_ds = KittiYoloDataset(val_img, val_lab, imgsz=imgsz)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              collate_fn=collate, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                            collate_fn=collate, pin_memory=True)

    model = get_model(args.model, num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[tv] model={args.model} params={n_params} ({n_params/1e6:.2f}M) imgsz={imgsz} train={len(train_ds)} val={len(val_ds)}')

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr0, momentum=0.937, weight_decay=0.0005)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = THIS / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_map = -1.0
    log_rows = []
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        losses = []
        t_ep = time.time()
        for imgs, targets in train_loader:
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k,v in t.items()} for t in targets]
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        lr_sched.step()
        dt = time.time() - t_ep
        map50 = map5095 = None
        if (epoch+1) % 5 == 0 or epoch == args.epochs-1:
            metrics = evaluate_coco(model, val_loader, device, num_classes, imgsz)
            map50, map5095 = metrics['map50'], metrics['map50_95']
            if map5095 > best_map:
                best_map = map5095
                torch.save({'model': model.state_dict(), 'epoch': epoch+1, 'map50': map50, 'map50_95': map5095},
                           run_dir / 'best.pt')
        row = {'epoch': epoch+1, 'loss': float(np.mean(losses)), 'lr': optimizer.param_groups[0]['lr'],
               'epoch_sec': round(dt,2), 'map50': map50, 'map50_95': map5095}
        log_rows.append(row)
        print(f'epoch {epoch+1}/{args.epochs} loss={row["loss"]:.4f} t={dt:.1f}s map50={map50} map5095={map5095}', flush=True)
        # write csv for monitor compatibility
        import csv as _csv
        csv_path = run_dir / 'results.csv'
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            w = _csv.DictWriter(f, fieldnames=['epoch','time','loss','lr','metrics/mAP50(B)','metrics/mAP50-95(B)'])
            w.writeheader()
            cum = 0.0
            for r in log_rows:
                cum += r['epoch_sec']
                w.writerow({'epoch': r['epoch'], 'time': round(cum,2), 'loss': r['loss'], 'lr': r['lr'],
                            'metrics/mAP50(B)': r['map50'] if r['map50'] is not None else '',
                            'metrics/mAP50-95(B)': r['map50_95'] if r['map50_95'] is not None else ''})
        if (epoch+1) % 10 == 0:
            with (run_dir / 'results.jsonl').open('a', encoding='utf-8') as f:
                for r in log_rows[-10:]: f.write(json.dumps(r)+'\n')
    train_seconds = time.time() - t0
    torch.save({'model': model.state_dict(), 'epoch': args.epochs}, run_dir / 'last.pt')

    ckpt = run_dir / 'best.pt'
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
    final = evaluate_coco(model, val_loader, device, num_classes, imgsz)
    # speed
    model.eval()
    imgs0,_ = val_ds[0]
    inp = [imgs0.to(device)]
    for _ in range(5): _ = model(inp)
    times=[]
    for i in range(min(100,len(val_ds))):
        im,_ = val_ds[i]; inp=[im.to(device)]
        t1=time.time(); _=model(inp); times.append(time.time()-t1)
    latency_ms = round(float(np.mean(times)*1000),3)
    fps = round(1000.0/latency_ms,2)

    result = {
        'model': args.model, 'framework': 'torchvision', 'dataset': args.dataset_name,
        'params': n_params, 'map50': final['map50'], 'map50_95': final['map50_95'],
        'precision': None, 'recall': final.get('recall'),
        'fps': fps, 'latency_ms': latency_ms,
        'epochs': args.epochs, 'batch': args.batch, 'imgsz': imgsz,
        'optimizer': 'SGD', 'lr0': args.lr0, 'momentum': 0.937, 'weight_decay': 0.0005,
        'seed': 42, 'device': str(device), 'train_seconds': train_seconds,
        'checkpoint': str(run_dir / 'best.pt'),
        'note': f'Real training run. {args.dataset_name} val. mAP via pycocotools COCOeval(maxDets=100). P not reported (not comparable to Ultralytics P). SSDLite uses imgsz=320 by model design.'
    }
    out = THIS / 'results' / args.result_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('RESULT ' + json.dumps(result, ensure_ascii=False))

if __name__ == '__main__':
    main()
