$log = 'wj_ch2/results/gpu_live.log'
while($true){
  $t = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
  $q = (nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits 2>$null)
  Add-Content $log "$t | $q"
  Start-Sleep -Seconds 5
}
