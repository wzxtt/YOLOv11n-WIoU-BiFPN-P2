$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$ds = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m_yolo"
$log = "wj_ch2\results\dfine_m_resume.log"
$runName = "cmp_dfine_m_soda10m_e100"
$resultName = "cmp_dfine_m_soda10m_e100.json"
$resumeFrom = "wj_ch2\runs\cmp_dfine_m_soda10m_e100_partial\best.pt"
$done = "wj_ch2\runs\$runName.done"

function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

if (-not (Test-Path $resumeFrom)) { throw "resume checkpoint missing: $resumeFrom" }
if (Test-Path "wj_ch2\results\$resultName") { Log "result already exists, skip"; exit 0 }
if (Test-Path $done) { Remove-Item $done -Force }

Log "resume D-FINE-M from best epoch 10, batch=6 workers=4"
$mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
try {
  & $py -X utf8 wj_ch2\train_hf_cmp.py --model ustc-community/dfine-medium-coco --epochs 100 --batch 6 --imgsz 640 --device 0 --workers 4 --lr0 0.0001 --run-name $runName --result-name $resultName --data-root $ds --dataset-name soda10m --nc 6 --resume-from $resumeFrom --start-epoch 10 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log" | Out-Null
  $code = $LASTEXITCODE
} finally {
  New-Item -ItemType File -Force -Path $done | Out-Null
  Start-Sleep -Seconds 12
  if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
}
Log "D-FINE-M resume exit=$code"
