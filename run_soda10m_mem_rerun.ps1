$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$ds = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m_yolo"
$yaml = "$ds\soda10m.yaml"
$log = "wj_ch2\results\soda10m_mem_rerun.log"
New-Item -ItemType Directory -Force -Path "wj_ch2\results" | Out-Null

function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

if (-not (Test-Path $yaml)) { throw "SODA10M yaml missing: $yaml" }

function Run-Yolo($model, $runName, $resultName, $batch) {
  if (Test-Path "wj_ch2\results\$resultName") { Log "SKIP $model (result exists)"; return }
  Log "START $model batch=$batch (lowered after 11GB auto-stop)"
  $done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
  $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
  try {
    & $py -X utf8 wj_ch2\train_cmp.py --model $model --data $yaml --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 6 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
    $code = $LASTEXITCODE
  } finally {
    New-Item -ItemType File -Force -Path $done | Out-Null
    Start-Sleep -Seconds 12
    if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
  }
  Log "END $model exit=$code"
}

Log "SODA10M low-batch rerun start (4 models stopped by 11GB cap)"
Run-Yolo "yolov3-tinyu.pt" "cmp_yolov3tinyu_soda10m_e100" "cmp_yolov3tinyu_soda10m_e100.json" 30
Run-Yolo "yolov10n.pt"     "cmp_yolov10n_soda10m_e100"     "cmp_yolov10n_soda10m_e100.json" 30
Run-Yolo "yolo12n.pt"      "cmp_yolo12n_soda10m_e100"      "cmp_yolo12n_soda10m_e100.json" 30
Run-Yolo "rtdetr-l.pt"     "cmp_rtdetr_l_soda10m_e100_b2"  "cmp_rtdetr_l_soda10m_e100_b2.json" 3
Log "ALL DONE"
