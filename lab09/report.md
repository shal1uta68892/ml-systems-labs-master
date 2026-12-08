# Lab 9: Benchmarking and acceleration concepts

**Student:** Kyrylo Shaliuta  
**Student ID:** 68892

Protocol: see `PROTOCOL.md`. All numbers below come from one plugged-in session on the machine described in the protocol (i5-12450H, 8 GB LPDDR5-4800, Windows, PyTorch 2.3.1+cpu, ONNX Runtime 1.18.0). Raw data is in `results/`.

## How to run
```
cd lab09
pip install codecarbon psutil scipy "numpy==1.26.4" "ml_dtypes>=0.5,<0.6"
python b01_system_info.py
python b02_latency.py
python b03_throughput.py
python b04_threads.py
python b05_roofline.py --peak-gflops 560 --peak-bw-gbs 76.8
python b06_carbon.py --country POL
python b07_pt_vs_ort.py
```
The model is read from `lab08/models/baseline.pt` and the ONNX file from `lab08/models/baseline.onnx`.

## 1. Benchmark protocol (Task 1)
Written in `PROTOCOL.md`: workload, metrics, fixed parameters (seed 42, warm-up 10, 100 repetitions), environment, controlled conditions, procedure, analysis plan, peaks and limitations. A first session on battery power with 38.9% initial CPU load was discarded because it violated the protocol (its latencies were also inconsistent between scripts, for example 2.06 ms vs 1.08 ms for the same one-thread configuration).

## 2. Single-sample latency (Task 2)
1 thread, batch 1, 100 repetitions after 10 warm-up calls.

| p50 | p95 | p99 | max | mean | std |
|---|---|---|---|---|---|
| 0.743 ms | 0.863 ms | 1.217 ms | 1.387 ms | 0.764 ms | 0.087 ms |

![Latency histogram and cold start](results/latency_hist.png)

**Findings**
- The distribution is right-skewed: most calls lie between 0.71 and 0.78 ms, with a thin tail up to 1.39 ms. The p99 (1.217 ms) is 64% above p50, so tail latency matters more than the median for a service-level target.
- **Cold start:** the first call took 64.97 ms, 87.5x the p50. The ten warm-up calls were 64.97, 3.55, 2.21, 1.86, 1.56, 1.40, 1.32, 1.31, 1.23, 1.25 ms. The first call includes one-time initialisation work (thread pool and kernel set-up, memory allocation, cold caches); I did not separate these causes.
- Ten warm-up calls were not quite enough: the first measured calls (about 1.2 ms) are still above the steady state of about 0.75 ms (right panel), so the protocol's warm-up is slightly too short for this machine.
- With 100 repetitions the p99 rests on about one sample and is almost the maximum.

## 3. Throughput vs batch size (Task 3)
PyTorch default threads (8).

| Batch | p50, ms | Throughput, samples/s |
|---|---|---|
| 1 | 0.818 | 1223 |
| 2 | 1.260 | 1588 |
| 4 | 1.661 | 2408 |
| 8 | 2.054 | 3896 |
| 16 | 2.665 | 6005 |
| 32 | 5.122 | 6248 |
| 64 | 9.594 | 6671 |
| 128 | 19.308 | 6629 |

![Throughput vs batch size](results/throughput.png)

**Findings**
- Throughput grows about 4.9x from batch 1 to batch 16. Batch 16 to 32 adds only 4% (below the 10% rule from the protocol), so throughput stops improving after **batch 16**. The maximum is at batch 64 (6671 samples/s, +6.8% over batch 32), and batch 128 is slightly lower (-0.6%).
- At small batches the time is dominated by per-call overhead and poor use of the cores, so the batch latency grows slowly (0.82 ms to 2.67 ms for 16x more samples). At large batches the latency grows proportionally to batch size (right panel), meaning the CPU is saturated.
- Trade-off: batch 64 gives 5.5x the throughput of batch 1, but one request waits 9.6 ms instead of 0.8 ms.

## 4. Thread scaling (Task 4)
Logical CPUs = 12, physical cores = 8.

| Threads | Batch 1 speedup | Batch 1 efficiency | Batch 64 speedup | Batch 64 efficiency |
|---|---|---|---|---|
| 1 | 1.00 | 100% | 1.00 | 100% |
| 2 | 1.14 | 57% | 1.90 | 95% |
| 4 | 1.01 | 25% | 3.18 | 80% |
| 8 | 0.88 | 11% | 3.73 | 47% |
| 12 | 0.99 | 8% | 4.06 | 34% |

![Thread scaling](results/threads.png)

**Findings**
- Batch 1: extra threads do not help. The best case is 1.14x with 2 threads, and 8 threads are slower than 1 (0.88x). One sample takes under 1 ms, so there is too little work to share and thread synchronisation costs about as much as it saves.
- Batch 64: scaling is close to ideal up to 2 threads (95%) and good at 4 (80%), then flattens (3.73x at 8, 4.06x at 12 threads, against ideal 8x and 12x).
- A plausible reason for the knee after 4 threads is the CPU layout: 4 fast P-cores with hyper-threading plus 4 slower E-cores, so threads beyond the first 4 land on slower or shared resources. This was not tested separately, and memory bandwidth or other overheads may also contribute.

## 5. Roofline-style experiment (Task 5)
Peaks: 560 GFLOP/s (4 P-cores x 4.4 GHz x 32 FLOP/cycle, E-cores excluded, theoretical) and 76.8 GB/s (LPDDR5-4800, 128-bit). Ridge point = 560 / 76.8 = **7.29 FLOP/byte**. All threads.

| Workload | Time, ms | Achieved GFLOP/s | % of peak FLOP/s | Arithmetic intensity, FLOP/byte | Classification |
|---|---|---|---|---|---|
| matmul 128 | 0.061 | 68.6 | 12% | 21.3 | compute-bound |
| matmul 256 | 0.246 | 136.7 | 24% | 42.7 | compute-bound |
| matmul 512 | 0.812 | 330.7 | 59% | 85.3 | compute-bound |
| matmul 1024 | 5.085 | 422.3 | 75% | 170.7 | compute-bound |
| matmul 2048 | 60.78 | 282.6 | 50% | 341.3 | compute-bound |
| add, N = 2^25 | 15.47 | 2.17 | 0.4% | 0.083 | memory-bound |

The element-wise add reaches 26.0 GB/s, which is 34% of the 76.8 GB/s peak.

![Roofline](results/roofline.png)

**Findings**
- All matrix multiplications have arithmetic intensity (21 to 341 FLOP/byte) well above the ridge point (7.29), so they are compute-bound; the element-wise add (0.083 FLOP/byte, about 88x below the ridge point) is memory-bound. This matches the plot: matmul points lie under the flat compute roof, and the add point lies under the sloped memory roof.
- Matmul efficiency rises with size (12% to 75%) because small matrices are dominated by overheads, and peaks at 1024 (422 GFLOP/s). At 2048 it falls to 283 GFLOP/s. I did not investigate the cause (possible thermal or power limits during the longer run, or cache effects).
- Arithmetic intensity of matmul is computed for ideal data movement (each matrix read or written once), so it is an upper bound. Real traffic is higher.
- Both peaks are theoretical: the FLOP/s peak assumes the 4 P-cores at max turbo and the E-cores are ignored. Achieved values are lower by construction.
- Where the CNN sits (rough estimate): about 7.4 M multiply-accumulates per image (see Lab 8), so about 14.8 MFLOP. At batch 1 (0.73 ms) this is about 20 GFLOP/s, around 4% of the FLOP/s peak. At batch 64 (9.59 ms) it is about 99 GFLOP/s, around 18%. The model is far from both limits at batch 1, which is consistent with overhead-dominated execution.

## 6. Energy and carbon (Task 6)
CodeCarbon 2.4.2 in offline mode, country POL (grid intensity of Poland). One training epoch of a fresh CNN (60,000 images, batch 128) and 20,000 single-sample inferences (default thread count).

| Run | Duration | Energy | CO2e | CPU energy | RAM energy |
|---|---|---|---|---|---|
| Training, 1 epoch | 44.8 s | 0.564 Wh | 0.357 g | 0.528 Wh | 0.036 Wh |
| Inference, 20,000 calls | 26.7 s | 0.337 Wh | 0.213 g | 0.315 Wh | 0.021 Wh |

- One inference: about 1.7e-5 Wh and 1.1e-5 g CO2e. One training epoch costs about 3.4e4 times the energy of one inference.
- This is one epoch only, not the full training from Lab 7; full training scales with the number of epochs.
- Inference energy accumulates with volume: 20,000 calls already used 60% of the energy of a training epoch, so for a deployed model that serves many requests, total inference energy can exceed the one-off training cost.

**Why these are estimates**
- CodeCarbon reported a constant CPU power of 42.5 W in both runs. A constant value means it could not read real power counters (RAPL) on this Windows laptop and estimated power from the CPU's TDP and load; it is not a wall-socket measurement.
- Power is modelled for the machine or process approximately; background processes are included.
- Carbon intensity is a yearly country average (about 0.63 kg CO2e per kWh implied here), not the hourly or local value.
- Embodied carbon of the hardware, cooling, data-centre overheads, network and storage are not included.
- Runs of seconds are short compared with the 1-second sampling interval.

## 7. PyTorch vs ONNX Runtime (Task 7)
Same protocol for both: 1 thread, batch 1, warm-up 10, 100 repetitions per run, 10 independent runs, order alternating each run. Maximum absolute output difference between the two runtimes: 4.29e-6.

| Runtime | Mean of run medians | Run-to-run std |
|---|---|---|
| PyTorch | 0.748 ms | 0.010 ms |
| ONNX Runtime | 0.280 ms | 0.032 ms |

![PyTorch vs ONNX Runtime](results/pt_vs_ort.png)

- Difference of means: 0.468 ms (ONNX Runtime is about 2.7x faster). Run-to-run noise of the difference: sqrt(0.010^2 + 0.032^2) = 0.033 ms. The difference is about 14 times the noise, and Welch's t-test gives p = 1.3e-13. **The difference exceeds the run-to-run variation** (criterion: |difference| > 2 x noise and p < 0.01).
- Run 10 of ONNX Runtime (0.369 ms) is an outlier; the other nine runs lie between 0.265 and 0.286 ms (mean about 0.270 ms). The outlier increases the noise estimate but does not change the conclusion.
- The result applies to this model, batch 1, one thread and this CPU. It may differ for other batch sizes, thread counts or models.

## 8. Limitations
- A single machine and a single session; no confidence intervals beyond the 10-run comparison in Task 7.
- Roofline peaks are theoretical and based on my own calculation for the P-cores; the published peak GFLOP/s of the exact CPU was not available from the manufacturer.
- Latency percentiles rest on 100 samples (p99 is almost the maximum). The 10-call warm-up leaves a small residual warm-up effect.
- Turbo boost, thermal throttling and background OS activity were not fully controlled.
- Explanations marked as plausible (E-core/hyper-threading effect, the drop at matmul 2048, causes of cold start) were not tested.
- Energy and carbon values are estimates (see section 6).