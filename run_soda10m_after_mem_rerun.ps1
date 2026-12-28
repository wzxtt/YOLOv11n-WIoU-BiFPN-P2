$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$log = "wj_ch2\results\soda10m_after_mem_rerun.log"
function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

$need = @(
  "wj_ch2\results\cmp_yolov3tinyu_soda10m_e100.json",
  "wj_ch2\results\cmp_yolov10n_soda10m_e100.json",
  "wj_ch2\results\cmp_yolo12n_soda10m_e100.json",
  "wj_ch2\results\cmp_rtdetr_l_soda10m_e100_b2.json"
)
Log "watcher: waiting for 4 low-batch reruns, then run our proposed model"
while ($true) {
  $missing = @($need | Where-Object { -not (Test-Path $_) })
  $py = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'train_cmp\.py|train_tv_cmp\.py|train_hf_cmp\.py|train_wj_ch2\.py' }
  if ($missing.Count -eq 0 -and -not $py) { break }
  $pids = ($py | ForEach-Object { $_.ProcessId }) -join ','
  Log "waiting... missing=$($missing.Count) train_pids=[$pids]"
  Start-Sleep -Seconds 60
}
Log "all comparison runs done; launching OURS (WIoU+BiFPN+P2)"
& powershell -ExecutionPolicy Bypass -File "wj_ch2\run_soda10m_ours.ps1" 2>&1 | Tee-Object -FilePath "wj_ch2\results\soda10m_ours_outer.log"
Log "watcher done exit=$LASTEXITCODE"
