$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$log = "wj_ch2\results\cmp_all.log"
New-Item -ItemType Directory -Force -Path "wj_ch2\results" | Out-Null
function Run-One($model, $runName, $resultName, $batch) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts] START $model batch=$batch"
    $done = "wj_ch2\results\$runName.done"
    if (Test-Path $done) { Remove-Item $done -Force }
    # start monitor
    $mon = Start-Process -FilePath $py -ArgumentList @('-X','utf8','wj_ch2\monitor_run.py',"wj_ch2\runs\$runName",$runName) -PassThru -WindowStyle Hidden
    try {
        & $py -X utf8 wj_ch2\train_cmp.py --model $model --epochs 100 --batch $batch --imgsz 640 --device 0 --workers 4 --cache none --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log"
        $code = $LASTEXITCODE
    } finally {
        New-Item -ItemType File -Force -Path $done | Out-Null
        Start-Sleep -Seconds 12
        if ($mon -and -not $mon.HasExited) { try { Stop-Process -Id $mon.Id -Force } catch {} }
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts2] END $model exit=$code"
}
Run-One "yolov3-tinyu.pt" "cmp_yolov3tinyu_kitti_e100" "cmp_yolov3tinyu_kitti_e100.json" 30
Run-One "yolov5nu.pt"     "cmp_yolov5nu_kitti_e100"     "cmp_yolov5nu_kitti_e100.json"     30
Run-One "yolov6n.yaml"    "cmp_yolov6n_kitti_e100"      "cmp_yolov6n_kitti_e100.json"      30
Run-One "yolov8n.pt"      "cmp_yolov8n_kitti_e100"      "cmp_yolov8n_kitti_e100.json"      30
Run-One "yolov9t.pt"      "cmp_yolov9t_kitti_e100"      "cmp_yolov9t_kitti_e100.json"      30
Run-One "yolov10n.pt"     "cmp_yolov10n_kitti_e100"     "cmp_yolov10n_kitti_e100.json"     30
Run-One "yolo12n.pt"      "cmp_yolo12n_kitti_e100"      "cmp_yolo12n_kitti_e100.json"      30
Run-One "yolo26n.pt"      "cmp_yolo26n_kitti_e100"      "cmp_yolo26n_kitti_e100.json"      30
Run-One "yolov8s.pt"      "cmp_yolov8s_kitti_e100"      "cmp_yolov8s_kitti_e100.json"      16
Run-One "yolo11s.pt"      "cmp_yolo11s_kitti_e100"      "cmp_yolo11s_kitti_e100.json"      16
Add-Content $log "ALL DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
