$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$log = "wj_ch2\results\soda10m_after_ours.log"
function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

$ours = "wj_ch2\results\ours_wiou_bifpn_p2_soda10m_e100.json"
Log "watcher: waiting for OURS result, then run remaining 2 comparisons"
while ($true) {
  $py = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'train_wj_ch2\.py|train_cmp\.py|train_tv_cmp\.py|train_hf_cmp\.py' }
  if ((Test-Path $ours) -and -not $py) { break }
  $pids = ($py | ForEach-Object { $_.ProcessId }) -join ','
  Log "waiting... ours=$((Test-Path $ours)) train_pids=[$pids]"
  Start-Sleep -Seconds 60
}
Log "OURS done; launching remaining comparisons"
& powershell -ExecutionPolicy Bypass -File "wj_ch2\run_soda10m_mem_rerun_rest.ps1" 2>&1 | Tee-Object -FilePath "wj_ch2\results\soda10m_mem_rerun_rest_outer.log"
Log "watcher done exit=$LASTEXITCODE"
