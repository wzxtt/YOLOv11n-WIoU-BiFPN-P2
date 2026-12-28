$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$log = "wj_ch2\results\run_all.log"
New-Item -ItemType Directory -Force -Path "wj_ch2\results" | Out-Null
function Run-One($mode, $runName, $resultName) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts] START $mode"
    & $py -X utf8 wj_ch2\train_wj_ch2.py --mode $mode --epochs 100 --batch 30 --imgsz 640 --device 0 --workers 4 --run-name $runName --result-name $resultName 2>&1 | Tee-Object -FilePath "wj_ch2\results\$runName.console.log"
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts2] END $mode exit=$LASTEXITCODE"
}
Run-One "baseline" "wj_baseline_kitti_e100" "wj_baseline_kitti_e100.json"
Run-One "c3k2r" "wj_c3k2r_kitti_e100" "wj_c3k2r_kitti_e100.json"
Run-One "c3k2r_dyhead" "wj_c3k2r_dyhead_kitti_e100" "wj_c3k2r_dyhead_kitti_e100.json"
Run-One "c3k2r_dyhead_wiou" "wj_c3k2r_dyhead_wiou_kitti_e100" "wj_c3k2r_dyhead_wiou_kitti_e100.json"
Add-Content $log "ALL DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
