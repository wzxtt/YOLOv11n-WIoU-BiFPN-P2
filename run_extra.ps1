$ErrorActionPreference = "Continue"
$root = "C:\Users\28100\Desktop\雷达信息"
Set-Location $root
$py = "C:\Python314\python.exe"
$log = "wj_ch2\results\run_extra.log"
function Run-One($argsList, $tag) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts] START $tag"
    & $py -X utf8 wj_ch2\train_wj_ch2.py @argsList 2>&1 | Tee-Object -FilePath "wj_ch2\results\$tag.console.log"
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts2] END $tag exit=$LASTEXITCODE"
}
# 1) full model without WIoU (isolates WIoU), same protocol as the reported final run (no per-epoch val)
Run-One @('--mode','c3k2r_dyhead','--epochs','100','--batch','30','--imgsz','640','--device','0','--workers','4','--cache','none','--no-val','--run-name','wj_c3k2r_dyhead_kitti_e100','--result-name','wj_c3k2r_dyhead_kitti_e100.json') 'wj_c3k2r_dyhead_kitti_e100'
# 2) full model with per-epoch validation (best.pt selected by val)
Run-One @('--mode','c3k2r_dyhead_wiou','--epochs','100','--batch','30','--imgsz','640','--device','0','--workers','4','--cache','none','--run-name','wj_final_kitti_e100_val','--result-name','wj_final_kitti_e100_val.json') 'wj_final_kitti_e100_val'
Add-Content $log "ALL DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
