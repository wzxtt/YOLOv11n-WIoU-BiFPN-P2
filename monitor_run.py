import csv, subprocess, time, sys
from pathlib import Path

run_dir = Path(sys.argv[1])          # e.g. wj_ch2/runs/cmp_yolov8n
tag = sys.argv[2] if len(sys.argv) > 2 else run_dir.name
ROOT = Path(r"C:\Users\28100\Desktop\雷达信息")
LOG = ROOT / "wj_ch2" / "results" / f"monitor_{tag}.log"
CSVOUT = ROOT / "wj_ch2" / "results" / f"monitor_{tag}.csv"
RESULTS = run_dir / "results.csv"
MEM_LIMIT_MB = 11000
SLOW_FACTOR = 2.5
BASELINE_EPOCHS = 3

def smi():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=15)
    p = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    return float(p[0]), float(p[1]), float(p[2]), float(p[3])

def epochs():
    if not RESULTS.exists(): return []
    try:
        with RESULTS.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return []
    out = []; prev = 0.0
    for r in rows:
        try:
            t = float(r["time"]); ep = int(float(r["epoch"]))
        except Exception:
            continue
        out.append((ep, t-prev, t)); prev = t
    return out

log = LOG.open("a", encoding="utf-8", buffering=1)
new = not CSVOUT.exists()
fcsv = CSVOUT.open("a", newline="", encoding="utf-8")
w = csv.writer(fcsv)
if new: w.writerow(["ts","gpu_util_pct","mem_used_mb","power_w","temp_c","epoch","epoch_sec"])
def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); log.write(line+"\n")

say(f"monitor start run_dir={run_dir}")
base=[]; mem_bad=0; slow_bad=0; samples=0
while True:
    if not run_dir.exists() and samples > 30:
        # maybe not started yet, keep waiting
        pass
    try:
        util, mem, pw, temp = smi()
    except Exception as e:
        say(f"nvidia-smi failed: {e}"); time.sleep(15); continue
    eps = epochs(); ep = eps[-1][0] if eps else -1; dt = eps[-1][1] if eps else 0.0
    w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), util, mem, pw, temp, ep, round(dt,1)]); fcsv.flush(); samples+=1
    if len(base) < BASELINE_EPOCHS and dt > 0: base.append(dt)
    med = sorted(base)[len(base)//2] if base else 0
    flags=[]
    if mem >= MEM_LIMIT_MB: mem_bad+=1; flags.append(f"MEM {mem:.0f}MB>={MEM_LIMIT_MB}")
    else: mem_bad=0
    if med and dt > SLOW_FACTOR*med: slow_bad+=1; flags.append(f"SLOW {dt:.0f}s>{SLOW_FACTOR}x{med:.0f}s")
    else: slow_bad=0
    if samples % 6 == 0:
        say(f"ep={ep} gpu={util:.0f}% mem={mem:.0f}MB pwr={pw:.0f}W T={temp:.0f}C epoch={dt:.0f}s base={med:.0f}s")
    if flags:
        say("ALERT "+" | ".join(flags))
        if mem_bad>=3 or slow_bad>=3:
            say("ALERT sustained -> stopping training")
            try:
                subprocess.run(["powershell","-NoProfile","-Command",
                    "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_cmp\\.py|train_tv_cmp\\.py|train_hf_cmp\\.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"],
                    timeout=30)
            except Exception as e:
                say(f"stop failed: {e}")
            break
    # exit when training finished (result json appears) - caller will touch a .done file
    done = ROOT / "wj_ch2" / "results" / f"{tag}.done"
    if done.exists():
        say("done marker seen, exiting monitor"); break
    time.sleep(10)
