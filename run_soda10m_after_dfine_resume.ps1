$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$log = "wj_ch2\results\soda10m_after_dfine_resume.log"
function Log($m){ $ts=Get-Date -Format "yyyy-MM-dd HH:mm:ss"; Add-Content $log "[$ts] $m"; Write-Host "[$ts] $m" }

$result = "wj_ch2\results\cmp_dfine_s_soda10m_e100.json"
Log "watcher: waiting for D-FINE-S resume result"
while ($true) {
  $py = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'train_hf_cmp\.py.*dfine-small.*soda10m' }
  if ((Test-Path $result) -and -not $py) { break }
  if (-not $py -and -not (Test-Path $result)) {
    # process gone without result; check resume log for exit line
    $rl = "wj_ch2\results\dfine_s_resume.log"
    if (Test-Path $rl) {
      $last = Get-Content $rl -Tail 1
      if ($last -match 'exit=0') { break }
      if ($last -notmatch 'resume D-FINE-S from epoch') { Log "D-FINE-S exited without result: $last"; exit 1 }
    }
  }
  $pids = ($py | ForEach-Object { $_.ProcessId }) -join ','
  Log "waiting... result=$((Test-Path $result)) py=[$pids]"
  Start-Sleep -Seconds 60
}
Log "D-FINE-S result ready; launching remaining optimized queue"
& powershell -ExecutionPolicy Bypass -File "wj_ch2\run_soda10m_remaining_opt.ps1" 2>&1 | Tee-Object -FilePath "wj_ch2\results\soda10m_remaining_opt_outer.log"
Log "watcher done exit=$LASTEXITCODE"
