import subprocess
import sys

STEPS = [["b01_system_info.py"], ["b02_latency.py"], ["b03_throughput.py"], ["b04_threads.py"],
         ["b05_roofline.py"] + sys.argv[1:],
         ["b06_carbon.py"], ["b07_pt_vs_ort.py"]]
for s in STEPS:
    print("\n=====", " ".join(s), "=====", flush=True)
    r = subprocess.run([sys.executable, *s])
    if r.returncode:
        sys.exit(f"{s[0]} failed (exit code {r.returncode})")