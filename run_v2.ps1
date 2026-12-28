$ErrorActionPreference = "Continue"
Set-Location "C:\Users\28100\Desktop\雷达信息"
$py = "C:\Python314\python.exe"
$log = "wj_ch2\results\run_v2.log"
function Run-One($argsList, $tag) {
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START $tag"
    & $py -X utf8 wj_ch2\train_wj_ch2.py @argsList 2>&1 | Tee-Object -FilePath "wj_ch2\results\$tag.console.log"
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] END $tag exit=$LASTEXITCODE"
}
$common = @('--epochs','100','--batch','30','--imgsz','640','--device','0','--workers','4','--cache','none')
Run-One ($common + @('--mode','wiou','--run-name','v2_wiou','--result-name','v2_wiou.json')) 'v2_wiou'
Run-One ($common + @('--mode','wiou_bifpn','--run-name','v2_wiou_bifpn','--result-name','v2_wiou_bifpn.json')) 'v2_wiou_bifpn'
Run-One ($common + @('--mode','wiou_bifpn_ema','--run-name','v2_wiou_bifpn_ema','--result-name','v2_wiou_bifpn_ema.json')) 'v2_wiou_bifpn_ema'
Add-Content $log "ALL DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
