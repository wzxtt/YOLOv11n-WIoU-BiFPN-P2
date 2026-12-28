$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$ds = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m_yolo"
$yaml = "$ds\soda10m.yaml"
$log = "wj_ch2\results\soda10m_all.log"
New-Item -ItemType Directory -Force -Path "wj_ch2\results" | Out-Null

function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

function Wait-Download {
  $tar = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m\soda10m_trainval.tar"
  Log "waiting for download..."
  while ($true) {
    $p = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'gdown.*1oSJ0rbqNHLmlOOzpmQqXLDraCCQss4Q4' }
    $size = if (Test-Path $tar) { (Get-Item $tar).Length } else { 0 }
    Log "download running=$([bool]$p) size=$size"
    if (-not $p) { break }
    Start-Sleep -Seconds 60
  }
  if (-not (Test-Path $tar)) { throw "download file missing: $tar" }
  $sz = (Get-Item $tar).Length
  Log "download finished size=$sz"
  if ($sz -lt 100000000) { throw "download too small ($sz), likely failed" }
}

function Extract-And-Prepare {
  if (Test-Path $yaml) { Log "yaml exists, skip extract/prepare"; return }
  $tar = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m\soda10m_trainval.tar"
  $src = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m"
  Log "extracting..."
  & tar -xf $tar -C $src 2>&1 | Add-Content $log
  if ($LASTEXITCODE -ne 0) {
    Log "tar failed, trying python tarfile"
    & $py -X utf8 -c "import tarfile,sys; tarfile.open(sys.argv[1]).extractall(sys.argv[2])" $tar $src 2>&1 | Add-Content $log
  }
  $labeled = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m\SSLAD-2D\Labeled"
  if (-not (Test-Path $labeled)) {
    $found = Get-ChildItem -Path $src -Recurse -Directory -Filter "Labeled" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { $labeled = $found.FullName } else { throw "Labeled dir not found after extract" }
  }
  Log "converting to YOLO from $labeled"
  & $py -X utf8 wj_ch2/prepare_soda10m.py --src $labeled --out $ds 2>&1 | Tee-Object -FilePath "wj_ch2\results\soda10m_prepare.log" | Add-Content $log
  if (-not (Test-Path $yaml)) { throw "yaml not created" }
}

function Run-Yolo($model, $runName, $resultName, $batch, $imgsz=640) {
  $res = "wj_ch2\results\$resultName"
  if (Test-Path $res) { Log "SKIP $model (result exists)"; return }
  Log "START $model batch=$batch"
  $done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_cmp.py --model $model --data $yaml --epochs 100 --batch $batch --imgsz $imgsz --device 0 --workers 2 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code = $LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null
    Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END $model exit=$code"
}

function Run-TV($model, $runName, $resultName, $batch, $imgsz) {
  $res = "wj_ch2\results\$resultName"
  if (Test-Path $res) { Log "SKIP $model (result exists)"; return }
  Log "START $model batch=$batch"
  $done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_tv_cmp.py --model $model --epochs 100 --batch $batch --imgsz $imgsz --device 0 --workers 2 --lr0 0.01 --run-name $runName --result-name $resultName --data-root $ds --dataset-name soda10m --nc 6 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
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
    & $py -X utf8 wj_ch2\train_hf_cmp.py --model $model --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 2 --lr0 0.0001 --run-name $runName --result-name $resultName --data-root $ds --dataset-name soda10m --nc 6 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code = $LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null
    Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END $model exit=$code"
}

Wait-Download
Extract-And-Prepare

Run-Yolo "yolov3-tinyu.pt" "cmp_yolov3tinyu_soda10m_e100" "cmp_yolov3tinyu_soda10m_e100.json" 30
Run-Yolo "yolov5nu.pt"     "cmp_yolov5nu_soda10m_e100"     "cmp_yolov5nu_soda10m_e100.json" 30
Run-Yolo "yolov6n.yaml"    "cmp_yolov6n_soda10m_e100"      "cmp_yolov6n_soda10m_e100.json" 30
Run-Yolo "yolov8n.pt"      "cmp_yolov8n_soda10m_e100"      "cmp_yolov8n_soda10m_e100.json" 30
Run-Yolo "yolov9t.pt"      "cmp_yolov9t_soda10m_e100"      "cmp_yolov9t_soda10m_e100.json" 30
Run-Yolo "yolov10n.pt"     "cmp_yolov10n_soda10m_e100"     "cmp_yolov10n_soda10m_e100.json" 30
Run-Yolo "yolo12n.pt"      "cmp_yolo12n_soda10m_e100"      "cmp_yolo12n_soda10m_e100.json" 30
Run-Yolo "yolo26n.pt"      "cmp_yolo26n_soda10m_e100"      "cmp_yolo26n_soda10m_e100.json" 30
Run-Yolo "yolov8s.pt"      "cmp_yolov8s_soda10m_e100"      "cmp_yolov8s_soda10m_e100.json" 16
Run-Yolo "yolo11s.pt"      "cmp_yolo11s_soda10m_e100"      "cmp_yolo11s_soda10m_e100.json" 16
Run-Yolo "rtdetr-l.pt"     "cmp_rtdetr_l_soda10m_e100_b2"  "cmp_rtdetr_l_soda10m_e100_b2.json" 2
Run-Yolo "rtdetr-x.pt"     "cmp_rtdetr_x_soda10m_e100_b2"  "cmp_rtdetr_x_soda10m_e100_b2.json" 2
Run-TV "ssdlite" "cmp_ssdlite_soda10m_e100" "cmp_ssdlite_soda10m_e100.json" 16 320
Run-HF "PekingU/rtdetr_v2_r18vd" "cmp_rtdetrv2_r18_soda10m_e100" "cmp_rtdetrv2_r18_soda10m_e100.json" 4
Run-HF "ustc-community/dfine-small-coco" "cmp_dfine_s_soda10m_e100" "cmp_dfine_s_soda10m_e100.json" 4
Run-HF "PekingU/rtdetr_v2_r50vd" "cmp_rtdetrv2_r50_soda10m_e100" "cmp_rtdetrv2_r50_soda10m_e100.json" 2
Run-HF "ustc-community/dfine-medium-coco" "cmp_dfine_m_soda10m_e100" "cmp_dfine_m_soda10m_e100.json" 4

Log "ALL DONE"

