# YOLOv11n-WIoU-BiFPN-P2

Code and measured result files for the manuscript **"Vehicle detection in driving scenes using a lightweight detector with weighted box regression, weighted feature fusion, and a high-resolution scale"**.

This repository contains the training, validation, latency-measurement, monitoring, dataset-preparation, and figure-generation scripts used in the study, together with the result JSON files for the reported 100-epoch runs.

## Contents

- `train_wj_ch2.py`: ordered ablation and final-model training for YOLOv11n with WIoU v3, learnable weighted bidirectional neck fusion, and the stride-4 P2 detection scale.
- `wj_modules.py`: custom loss, neck, and detection-head modules.
- `train_cmp.py`, `train_hf_cmp.py`, `train_tv_cmp.py`: comparison-model training and evaluation.
- `prepare_soda10m.py`: conversion of the labeled SODA10M trainval subset to YOLO format.
- `monitor_run.py`, `monitor.py`, `gpu_live_monitor.ps1`: ten-second GPU/VRAM/epoch-time monitoring.
- `make_qualitative_figs.py`, `make_extra_heatmap_figs.py`: generation of qualitative detection and real feature-activation heatmap figures from saved checkpoints.
- `results/*.json`: measured metrics, parameter counts, FPS values, batch sizes, and protocol metadata for the reported runs.

## Data

- KITTI object detection benchmark (standard YOLO-format split): https://www.cvlibs.net/datasets/kitti/
- SODA10M labeled trainval subset: https://soda-2d.github.io/

No new data were collected. Datasets are not redistributed in this repository; use the official sources and the included preparation script.

## Environment

The reported experiments used Python 3.14, PyTorch 2.12.0+CU126, Ultralytics 8.4.65, torchvision, Hugging Face Transformers, and pycocotools on a single NVIDIA GeForce RTX 4070 SUPER (12 GB).

## Notes

Scripts contain local absolute paths from the original training environment; adjust dataset and checkpoint paths for your own machine. Each result JSON records the batch size and training settings for its run. Some comparison runs used different batch sizes because of the 12 GB GPU memory limit; this limitation is stated in the manuscript.
