$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$yaml = "C:\Users\28100\Desktop\MDPI水\datasets\soda10m_yolo\soda10m.yaml"
$log = "wj_ch2\results\soda10m_ours.log"
$runName = "ours_wiou_bifpn_p2_soda10m_e100"
$resultName = "ours_wiou_bifpn_p2_soda10m_e100.json"

function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

if (Test-Path "wj_ch2\results\$resultName") { Log "ours result already exists, skip"; exit 0 }
$done = "wj_ch2\runs\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }

Log "RESUME ours (WIoU+BiFPN+P2) on SODA10M after pagefile crash at ~ep90, workers=4"
$mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
try {
  & $py -X utf8 wj_ch2\train_wj_ch2.py --mode wiou_bifpn_p2 --data $yaml --nc 6 --epochs 100 --batch 16 --imgsz 640 --device 0 --workers 4 --lr0 0.01 --run-name $runName --result-name $resultName --resume 2>&1 | Tee-Object -FilePath "wj_ch2\results\${runName}_resume.console.log" | Out-Null
  $code = $LASTEXITCODE
} finally {
  New-Item -ItemType File -Force -Path $done | Out-Null
  Start-Sleep -Seconds 12
  if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
}
Log "END ours resume exit=$code"
