$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$ds = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m_yolo"
$yaml = "$ds\soda10m.yaml"
$log = "wj_ch2\results\soda10m_remaining_opt.log"
New-Item -ItemType Directory -Force -Path "wj_ch2\results" | Out-Null

function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

if (-not (Test-Path $yaml)) { throw "SODA10M yaml missing: $yaml" }

function Run-Yolo($model, $runName, $resultName, $batch, $imgsz=640) {
  $res = "wj_ch2\results\$resultName"
  if (Test-Path $res) { Log "SKIP $model (result exists)"; return }
  Log "START $model batch=$batch"
  $done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_cmp.py --model $model --data $yaml --epochs 100 --batch $batch --imgsz $imgsz --device 0 --workers 4 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code = $LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null
    Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END $model exit=$code"
}

function Run-HF($model, $runName, $resultName, $batch) {
  $res = "wj_ch2\results\$resultName"
  if (Test-Path $res) { Log "SKIP $model (result exists)"; return }
  Log "START $model batch=$batch"
  $done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_hf_cmp.py --model $model --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 4 --lr0 0.0001 --run-name $runName --result-name $resultName --data-root $ds --dataset-name soda10m --nc 6 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code = $LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null
    Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END $model exit=$code"
}

Log "SODA10M remaining optimized queue start (HF then YOLO/RT-DETR)"

# HF (optimized workers/batch; monitor enforces 11GB VRAM cap)
Run-HF "PekingU/rtdetr_v2_r18vd" "cmp_rtdetrv2_r18_soda10m_e100" "cmp_rtdetrv2_r18_soda10m_e100.json" 8
Run-HF "ustc-community/dfine-small-coco" "cmp_dfine_s_soda10m_e100" "cmp_dfine_s_soda10m_e100.json" 8
Run-HF "PekingU/rtdetr_v2_r50vd" "cmp_rtdetrv2_r50_soda10m_e100" "cmp_rtdetrv2_r50_soda10m_e100.json" 4

# YOLO/RT-DETR (Ultralytics) - workers raised to 4 for better GPU feed
Run-Yolo "yolov3-tinyu.pt" "cmp_yolov3tinyu_soda10m_e100" "cmp_yolov3tinyu_soda10m_e100.json" 48
Run-Yolo "yolov5nu.pt"     "cmp_yolov5nu_soda10m_e100"     "cmp_yolov5nu_soda10m_e100.json" 48
Run-Yolo "yolov6n.yaml"    "cmp_yolov6n_soda10m_e100"      "cmp_yolov6n_soda10m_e100.json" 48
Run-Yolo "yolov8n.pt"      "cmp_yolov8n_soda10m_e100"      "cmp_yolov8n_soda10m_e100.json" 48
Run-Yolo "yolov9t.pt"      "cmp_yolov9t_soda10m_e100"      "cmp_yolov9t_soda10m_e100.json" 48
Run-Yolo "yolov10n.pt"     "cmp_yolov10n_soda10m_e100"     "cmp_yolov10n_soda10m_e100.json" 48
Run-Yolo "yolo12n.pt"      "cmp_yolo12n_soda10m_e100"      "cmp_yolo12n_soda10m_e100.json" 48
Run-Yolo "yolo26n.pt"      "cmp_yolo26n_soda10m_e100"      "cmp_yolo26n_soda10m_e100.json" 48
Run-Yolo "yolov8s.pt"      "cmp_yolov8s_soda10m_e100"      "cmp_yolov8s_soda10m_e100.json" 24
Run-Yolo "yolo11s.pt"      "cmp_yolo11s_soda10m_e100"      "cmp_yolo11s_soda10m_e100.json" 24
Run-Yolo "rtdetr-l.pt"     "cmp_rtdetr_l_soda10m_e100_b2"  "cmp_rtdetr_l_soda10m_e100_b2.json" 4

Log "ALL DONE"
