"""Convert SODA10M labeled set (COCO-style json) to YOLO format and write soda10m.yaml.

Usage:
  C:\Python314\python.exe -X utf8 wj_ch2/prepare_soda10m.py \
      --src "C:/Users/28100/Desktop/MDPI水/datasets/soda10m/SSLAD-2D/Labeled" \
      --out "C:/Users/28100/Desktop/MDPI水/datasets/soda10m_yolo"
"""
import argparse, json, os, shutil
from pathlib import Path

def convert_split(img_dir, ann_json, out_img_dir, out_label_dir, cat_id_to_yolo):
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(ann_json).read_text(encoding='utf-8'))
    images = {im['id']: im for im in data['images']}
    ann_by_img = {}
    for ann in data.get('annotations', []):
        if ann.get('iscrowd'):
            continue
        cid = ann['category_id']
        if cid not in cat_id_to_yolo:
            continue
        ann_by_img.setdefault(ann['image_id'], []).append(ann)
    n_imgs = n_box = 0
    for img_id, im in images.items():
        fname = im['file_name']
        src = Path(img_dir) / fname
        if not src.exists():
            src2 = Path(img_dir) / Path(fname).name
            if src2.exists():
                src = src2
            else:
                hits = list(Path(img_dir).rglob(Path(fname).name))
                if hits:
                    src = hits[0]
                else:
                    continue
        dst = out_img_dir / src.name
        if not dst.exists():
            try:
                os.link(src, dst)
            except Exception:
                shutil.copy2(src, dst)
        w, h = im['width'], im['height']
        lines = []
        for ann in ann_by_img.get(img_id, []):
            x, y, bw, bh = ann['bbox']
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h
            cx = min(max(cx, 0.0), 1.0); cy = min(max(cy, 0.0), 1.0)
            nw = min(max(nw, 0.0), 1.0); nh = min(max(nh, 0.0), 1.0)
            if nw <= 0 or nh <= 0:
                continue
            cls = cat_id_to_yolo[ann['category_id']]
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        (out_label_dir / (dst.stem + '.txt')).write_text('\n'.join(lines), encoding='utf-8')
        n_imgs += 1
        n_box += len(lines)
    return n_imgs, n_box

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    ann_dir = src / 'annotations'
    train_ann = ann_dir / 'instance_train.json'
    data = json.loads(train_ann.read_text(encoding='utf-8'))
    cats = sorted(data['categories'], key=lambda x: x['id'])
    cat_id_to_yolo = {c['id']: i for i, c in enumerate(cats)}
    names = {i: c['name'] for i, c in enumerate(cats)}
    print('categories:', names)
    print('cat_id_to_yolo:', cat_id_to_yolo)

    for split, json_name in [('train','instance_train.json'), ('val','instance_val.json'), ('test','instance_test.json')]:
        img_dir = src / split
        ann_json = ann_dir / json_name
        if not ann_json.exists() or not img_dir.exists():
            print('skip', split)
            continue
        n_imgs, n_box = convert_split(img_dir, ann_json, out/'images'/split, out/'labels'/split, cat_id_to_yolo)
        print(f'{split}: images={n_imgs} boxes={n_box}')

    lines = [f"path: {str(out).replace(chr(92), '/')}", "train: images/train", "val: images/val", "test: images/test", "", "names:"]
    for i, name in names.items():
        lines.append(f"  {i}: {name}")
    (out / 'soda10m.yaml').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('wrote', out / 'soda10m.yaml')

if __name__ == '__main__':
    main()
