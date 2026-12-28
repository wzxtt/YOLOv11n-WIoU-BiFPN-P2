$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$log = "wj_ch2\results\soda10m_after_current.log"
function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

$ssdliteJson = "wj_ch2\results\cmp_ssdlite_soda10m_e100.json"
$allLog = "wj_ch2\results\soda10m_all.log"

Log "watcher v2: waiting for SSDLite to finish, then will switch to optimized remaining queue"
while ($true) {
  $ssdliteDone = Test-Path $ssdliteJson
  $ssdliteEndLog = $false
  if (Test-Path $allLog) { $ssdliteEndLog = (Select-String -Path $allLog -Pattern 'END ssdlite' -Quiet -ErrorAction SilentlyContinue) }
  $ssdlitePy = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'train_tv_cmp\.py.*ssdlite.*soda10m' }
  if ($ssdliteDone -or ($ssdliteEndLog -and -not $ssdlitePy)) {
    Log "SSDLite finished (json=$ssdliteDone endLog=$ssdliteEndLog runningPy=$([bool]$ssdlitePy))"
    break
  }
  $p = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'run_soda10m_all\.ps1' }
  if (-not $p -and -not $ssdlitePy) {
    Log "pipeline gone but ssdlite not confirmed finished; proceeding"
    break
  }
  $tpids = ($ssdlitePy | ForEach-Object { $_.ProcessId }) -join ','
  Log "waiting... ssdlite_py=[$tpids] json=$ssdliteDone"
  Start-Sleep -Seconds 30
}

# Stop the old pipeline so it doesn't launch HF with suboptimal params
$pipeline = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'run_soda10m_all\.ps1' }
foreach ($proc in $pipeline) {
  Log "killing pipeline process $($proc.ProcessId)"
  try { Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue } catch {}
}
Start-Sleep -Seconds 5

# If an HF soda10m run started in the tiny race window (and has no result), stop it
$hfPy = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'train_hf_cmp\.py.*soda10m' }
foreach ($proc in $hfPy) {
  Log "killing stray HF process $($proc.ProcessId) (will be rerun by optimized queue)"
  try { Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue } catch {}
}

# wait for any soda10m training to exit
while ($true) {
  $t = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'train_cmp\.py|train_tv_cmp\.py|train_hf_cmp\.py' -and $_.CommandLine -match 'soda10m' }
  if (-not $t) { break }
  $tpids = ($t | ForEach-Object { $_.ProcessId }) -join ','
  Log "waiting for training procs to exit: [$tpids]"
  Start-Sleep -Seconds 15
}

Log "launching optimized remaining queue (HF+YOLO)"
& powershell -ExecutionPolicy Bypass -File "wj_ch2\run_soda10m_remaining_opt.ps1" 2>&1 | Tee-Object -FilePath "wj_ch2\results\soda10m_remaining_opt_outer.log"
Log "watcher done exit=$LASTEXITCODE"
