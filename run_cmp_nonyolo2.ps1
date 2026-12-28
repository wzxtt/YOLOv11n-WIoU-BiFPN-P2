$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$log = "wj_ch2\results\cmp_nonyolo2.log"
New-Item -ItemType Directory -Force -Path "wj_ch2\results" | Out-Null
function Run-RT($model, $runName, $resultName, $batch, $resume='') {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts] START $model batch=$batch resume=$resume"
    $done = "wj_ch2\results\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
    $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
    try {
        $args = @('-X','utf8','wj_ch2\train_cmp.py','--model',$model,'--epochs','100','--batch',"$batch",'--imgsz','640','--device','0','--workers','2','--cache','none','--run-name',$runName,'--result-name',$resultName)
        if ($resume -ne '') { $args += @('--resume',$resume) }
        & $py @args 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log"
        $code = $LASTEXITCODE
    } finally {
        New-Item -ItemType File -Force -Path $done | Out-Null
        Start-Sleep -Seconds 12
        if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
    }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] END $model exit=$code"
}
function Run-TV($model, $runName, $resultName, $batch) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts] START $model batch=$batch"
    $done = "wj_ch2\results\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
    $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
    try {
        & $py -X utf8 wj_ch2\train_tv_cmp.py --model $model --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 2 --lr0 0.01 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log"
        $code = $LASTEXITCODE
    } finally {
        New-Item -ItemType File -Force -Path $done | Out-Null
        Start-Sleep -Seconds 12
        if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
    }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] END $model exit=$code"
}

# SSDLite r2 already completed (see cmp_ssdlite_kitti_e100_r2.json). Skip.
Run-RT "rtdetr-l.pt" "cmp_rtdetr_l_kitti_e100_b2" "cmp_rtdetr_l_kitti_e100_b2.json" 2 "wj_ch2\runs\cmp_rtdetr_l_kitti_e100_b2\weights\last.pt"
Run-TV "fasterrcnn" "cmp_fasterrcnn_kitti_e100" "cmp_fasterrcnn_kitti_e100.json" 4
Run-TV "retinanet" "cmp_retinanet_kitti_e100" "cmp_retinanet_kitti_e100.json" 4
Add-Content $log "ALL DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
