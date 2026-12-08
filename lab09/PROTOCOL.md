# Lab 9: Benchmark protocol

## 1. Objective
Measure single-sample latency (percentiles) and throughput of the Fashion-MNIST CNN on CPU, determine how performance scales with batch size and thread count, classify workloads as compute-bound or memory-bound with a roofline-style experiment, estimate energy and carbon, and compare PyTorch with ONNX Runtime.

## 2. Workload
- Model: Fashion-MNIST CNN from Lab 7/8 (`lab08/models/baseline.pt`), fp32, 3 conv + 2 FC layers, input 1x28x28.
- ONNX export: `lab08/models/baseline.onnx` (opset 17, dynamic batch).
- Single-sample inference (batch 1) for latency; batch sizes 1-128 for throughput.
- Input: fixed random tensor `torch.randn(batch, 1, 28, 28)` generated with seed 42. Latency does not depend on pixel values.

## 3. Metrics
- Latency: p50, p95, p99 (ms); also mean, std, min, max.
- Throughput: samples/s = batch size / p50 batch latency.
- Thread speedup relative to 1 thread, compared with ideal linear speedup.
- Achieved FLOP/s (2*n^3 / time for matmul) and achieved memory bandwidth (3*4*N / time for element-wise add).
- Energy (kWh) and CO2-equivalent emissions (kg) from CodeCarbon.

## 4. Fixed parameters
| Parameter | Value |
|---|---|
| Seed | 42 (`random`, `numpy`, `torch`) |
| Warm-up | 10 calls, excluded from statistics |
| Repetitions | 100 per configuration (PyTorch vs ONNX Runtime: 10 independent runs x 100) |
| Timer | `time.perf_counter_ns` |
| Threads (latency, PT vs ORT) | 1 |
| Threads (throughput, roofline) | PyTorch default (8) |
| Thread sweep | 1, 2, 4, 8, 12 (max) at batch 1 and batch 64 |
| Batch sizes | 1, 2, 4, 8, 16, 32, 64, 128 |
| Matmul sizes | 128, 256, 512, 1024, 2048 |
| Element-wise add size | N = 2^25 float32 elements |
| Precision | float32 |
| Gradients | disabled (`torch.set_grad_enabled(False)`) |
| Garbage collector | `gc.collect()` before, disabled during each timed loop |

## 5. Hardware and software environment
- CPU: 12th Gen Intel(R) Core(TM) i5-12450H, 8 physical cores / 12 logical threads (4 P-cores with hyper-threading + 4 E-cores).
- RAM: 8 GB LPDDR5-4800 (8.3 GB reported by the OS).
- OS: Windows (10.0.26200); Python 3.11.8.
- PyTorch 2.3.1+cpu; ONNX Runtime 1.18.0; NumPy 1.26.4; CodeCarbon 2.4.2.
- Full machine description is saved by `b01_system_info.py` in `results/system_info.json`.

## 6. Controlled conditions
- [x] Laptop plugged in (verified by `b01_system_info.py`: `battery_plugged_in: true`).
- [x] Windows power mode set to "Best performance".
- [x] Browser, messengers and other applications closed; measurements run from a standalone terminal, not from the IDE.
- [x] CPU load before measurement below 15% (verified by `b01_system_info.py`: 10.9%).
- [x] Same virtual environment (`.venv`) for all scripts.
- [x] PyTorch and ONNX Runtime alternate within each run (order flips every run) so that frequency or temperature drift does not favour one of them.
- A first measurement session was performed on battery power with 38.9% initial CPU load. It violated this protocol and was discarded; all reported numbers come from the plugged-in session.

## 7. Procedure
1. `python b01_system_info.py`: record the environment.
2. `python b02_latency.py`: latency percentiles, histogram, cold start.
3. `python b03_throughput.py`: throughput vs batch size.
4. `python b04_threads.py`: thread scaling.
5. `python b05_roofline.py --peak-gflops 560 --peak-bw-gbs 76.8`: roofline experiment.
6. `python b06_carbon.py --country POL`: energy and carbon.
7. `python b07_pt_vs_ort.py`: PyTorch vs ONNX Runtime.

## 8. Analysis plan
- Cold start = first call compared with the p50 of the warmed-up measurements.
- "Throughput stops improving" = first batch size after which doubling the batch gives less than 10% more samples/s.
- A workload is compute-bound if its arithmetic intensity (FLOP/byte) is above the ridge point = peak FLOP/s / peak bandwidth, otherwise memory-bound.
- PyTorch vs ONNX Runtime: the difference is considered real only if |difference of means| > 2 x run-to-run noise (sqrt(sd_PT^2 + sd_ORT^2) of the 10 run medians) and Welch's t-test p < 0.01.

## 9. Published peaks used for the roofline
- Peak FP32: 4 P-cores x 4.4 GHz (max turbo) x 32 FLOP/cycle/core (AVX2, 2 FMA units, 8 fp32 lanes) = 563 GFLOP/s, rounded to 560 GFLOP/s. The 4 E-cores are not counted, so this is a theoretical upper bound for the performance cores and is not reachable under sustained load.
- Peak memory bandwidth: 76.8 GB/s (LPDDR5-4800 on a 128-bit bus, the maximum memory bandwidth listed by Intel for this CPU).
- Ridge point = 560 / 76.8 = 7.29 FLOP/byte.

## 10. Known limitations
- 100 repetitions: p99 is determined by roughly one sample and is almost the maximum.
- One device and one operating system; turbo boost and thermal throttling cannot be fully controlled.
- Background OS processes cannot be fully eliminated.
- The 10-call warm-up does not fully stabilise the first few measured calls (see README).
- Published peaks are theoretical; achieved values are always lower.
- CodeCarbon provides an estimate, not a measurement.