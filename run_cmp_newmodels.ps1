$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$log = "wj_ch2\results\cmp_newmodels.log"
New-Item -ItemType Directory -Force -Path "wj_ch2\results" | Out-Null
function Run-HF($model, $runName, $resultName, $batch, $lr0=1e-4) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts] START $model batch=$batch lr0=$lr0"
    $done = "wj_ch2\results\$runName.done"; if (Test-Path $done) { Remove-Item $done -Force }
    $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
    try {
        & $py -X utf8 wj_ch2\train_hf_cmp.py --model $model --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 2 --lr0 $lr0 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log"
        $code = $LASTEXITCODE
    } finally {
        New-Item -ItemType File -Force -Path $done | Out-Null
        Start-Sleep -Seconds 12
        if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
    }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] END $model exit=$code"
}

Run-HF "PekingU/rtdetr_v2_r18vd" "cmp_rtdetrv2_r18_kitti_e100" "cmp_rtdetrv2_r18_kitti_e100.json" 4
Run-HF "ustc-community/dfine-small-coco" "cmp_dfine_s_kitti_e100" "cmp_dfine_s_kitti_e100.json" 4
Run-HF "PekingU/rtdetr_v2_r50vd" "cmp_rtdetrv2_r50_kitti_e100" "cmp_rtdetrv2_r50_kitti_e100.json" 2
Run-HF "ustc-community/dfine-medium-coco" "cmp_dfine_m_kitti_e100" "cmp_dfine_m_kitti_e100.json" 4
Add-Content $log "ALL DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
