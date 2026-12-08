import subprocess, sys

for s in ["run_01_baseline.py", "run_02_pruning.py", "run_03_latency.py",
          "run_04_distillation.py", "run_05_summary.py"]:
    print(f"\n===== {s} =====")
    subprocess.run([sys.executable, s], check=True)