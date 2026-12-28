﻿$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$yaml = "C:\Users\28100\Desktop\MDPI水\datasets\bitvehicle_yolo\bitvehicle.yaml"
$log = "wj_ch2\results\bitvehicle_queue.log"
New-Item -ItemType Directory -Force -Path "wj_ch2\results" | Out-Null
function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

if (-not (Test-Path $yaml)) { throw "missing $yaml" }

function Run-Yolo($model, $runName, $resultName, $batch) {
  if (Test-Path "wj_ch2\results\$resultName") { Log "SKIP $model (result exists)"; return }
  Log "START $model batch=$batch"
  $done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_cmp.py --model $model --data $yaml --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 4 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code = $LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null
    Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END $model exit=$code"
}

function Run-TV($runName, $resultName, $batch) {
  if (Test-Path "wj_ch2\results\$resultName") { Log "SKIP ssdlite (result exists)"; return }
  Log "START ssdlite batch=$batch"
  $done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_tv_cmp.py --data-root "C:\Users\28100\Desktop\MDPI水\datasets\bitvehicle_yolo" --dataset-name bitvehicle --nc 6 --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 4 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code = $LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null
    Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END ssdlite exit=$code"
}

function Run-HF($model, $runName, $resultName, $batch) {
  if (Test-Path "wj_ch2\results\$resultName") { Log "SKIP $model (result exists)"; return }
  Log "START $model batch=$batch"
  $done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_hf_cmp.py --model-id $model --data-root "C:\Users\28100\Desktop\MDPI水\datasets\bitvehicle_yolo" --dataset-name bitvehicle --nc 6 --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 4 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code = $LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null
    Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END $model exit=$code"
}

Log "BIT-Vehicle queue RESUME (yolo12n/yolo26n batch=20; no v8s/v11s/rtdetr-l/rtdetr-x)."

# OURS first
$oursResult = "ours_wiou_bifpn_p2_bitvehicle_e100.json"
if (-not (Test-Path "wj_ch2\results\$oursResult")) {
  Log "START ours wiou_bifpn_p2 batch=16"
  $runName="ours_wiou_bifpn_p2_bitvehicle_e100"; $done="wj_ch2\runs\$runName.done"; if(Test-Path $done){Remove-Item $done -Force}
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_wj_ch2.py --mode wiou_bifpn_p2 --data $yaml --nc 6 --epochs 100 --batch 16 --imgsz 640 --device 0 --workers 4 --lr0 0.01 --cache disk --run-name $runName --result-name $oursResult 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code=$LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null; Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END ours exit=$code"
} else { Log "SKIP ours (result exists)" }

# Comparisons (no v8s, no v11s, no rtdetr-l, no rtdetr-x)
Run-Yolo "yolov3-tinyu.pt" "cmp_yolov3tinyu_bitvehicle_e100" "cmp_yolov3tinyu_bitvehicle_e100.json" 30
Run-Yolo "yolov5nu.pt" "cmp_yolov5nu_bitvehicle_e100" "cmp_yolov5nu_bitvehicle_e100.json" 30
Run-Yolo "yolov6n.yaml" "cmp_yolov6n_bitvehicle_e100" "cmp_yolov6n_bitvehicle_e100.json" 30
Run-Yolo "yolov8n.pt" "cmp_yolov8n_bitvehicle_e100" "cmp_yolov8n_bitvehicle_e100.json" 30
Run-Yolo "yolov9t.pt" "cmp_yolov9t_bitvehicle_e100" "cmp_yolov9t_bitvehicle_e100.json" 30
Run-Yolo "yolov10n.pt" "cmp_yolov10n_bitvehicle_e100" "cmp_yolov10n_bitvehicle_e100.json" 30
Run-Yolo "yolo12n.pt" "cmp_yolo12n_bitvehicle_e100" "cmp_yolo12n_bitvehicle_e100.json" 20
Run-Yolo "yolo26n.pt" "cmp_yolo26n_bitvehicle_e100" "cmp_yolo26n_bitvehicle_e100.json" 20
Run-TV "cmp_ssdlite_bitvehicle_e100" "cmp_ssdlite_bitvehicle_e100.json" 16
Run-HF "PekingU/rtdetr_v2_r18vd" "cmp_rtdetrv2_r18_bitvehicle_e100" "cmp_rtdetrv2_r18_bitvehicle_e100.json" 8
Run-HF "PekingU/rtdetr_v2_r50vd" "cmp_rtdetrv2_r50_bitvehicle_e100" "cmp_rtdetrv2_r50_bitvehicle_e100.json" 4
Run-HF "ustc-community/dfine-small-coco" "cmp_dfine_s_bitvehicle_e100" "cmp_dfine_s_bitvehicle_e100.json" 8
Run-HF "ustc-community/dfine-medium-coco" "cmp_dfine_m_bitvehicle_e100" "cmp_dfine_m_bitvehicle_e100.json" 4

Log "ALL DONE"
