# Lab 8: Quantization and export

**Student:** Kyrylo Shaliuta  
**Student ID:** 68892

## 0. Setup

- Model: Fashion-MNIST CNN from Lab 7 (3 conv + 2 FC layers, ~1.04 M parameters), fp32 baseline.
- Lab 7 variants: `baseline`, `global_0.5` (unstructured pruning, 50%), `structured_0.25` (structured pruning), `student_kd` (distilled).
- CPU: 12th Gen Intel(R) Core(TM) i5-12450H; OS: Windows; Python 3.11; PyTorch 2.3.1+cpu; NumPy 1.26.4; ONNX Runtime 1.18.0.
- Quantization backend: **fbgemm** (Intel/AMD x86).
- All measurements: CPU, 1 thread, batch size 1; accuracy on the full 10,000-image test set.

## 1. Manual quantization of one weight tensor (Task 1)

Tensor: `fc1.weight`, shape (150, 6272). Symmetric quantization with zero-point 0 and
`scale = max|W| / (2^(b-1) - 1)` (127 / 7 / 1 for 8 / 4 / 2 bits). Weights are mapped to int8, mapped back, and compared with the original by MSE.
Per-tensor uses one scale for the whole tensor; per-channel uses one scale per row (output neuron).

| Bits | Per-tensor MSE | Per-channel MSE | Per-channel gain | q_min / q_max (per-tensor) |
|---|---|---|---|---|
| 8 | 1.03e-06 | 3.10e-07 | 3.3x | -127 / 120 |
| 4 | 2.44e-04 | 1.01e-04 | 2.4x | -7 / 7 |
| 2 | 2.06e-03 | 1.87e-03 | 1.1x | -1 / 1 |

![MSE vs bits](results/t1_mse.png)

**Findings**
- Reducing the bit width increases the error sharply. Per-tensor MSE grows ~237x from 8 to 4 bits and ~8x from 4 to 2 bits.
  The quantization step doubles with every bit removed, and for uniform rounding error MSE is proportional to step^2 / 12, i.e. ~4x per bit (256x for 4 bits).
  The 8 -> 4 result is close to this. At 2 bits only three levels (-1, 0, 1) remain, so the error is no longer uniform and the rule breaks down
  (this explanation was not tested separately).
- Per-channel scaling is better at every bit width because each row gets a scale matched to its own maximum, so a single large weight
  in another row does not coarsen the grid for all rows. The advantage shrinks as bits decrease (3.3x -> 2.4x -> 1.1x): with 3 levels the error
  is dominated by rounding to zero, not by the scale.
- At 8 bits per-tensor the maximum quantized value is 120, not 127. The largest-magnitude weight is negative, so the positive range is not fully used.
- The values are stored in an int8 container, so 4-bit and 2-bit tensors were not bit-packed; only the value range is restricted.

## 2. Post-training dynamic quantization (Task 2)

Backend: **fbgemm**. `torch.quantization.quantize_dynamic` on `nn.Linear` layers, int8 weights; activations are quantized at run time.

| Model | Accuracy, % | Size, MB | Latency, ms |
|---|---|---|---|
| baseline fp32 | 92.02 | 4.1438 | 1.3549 |
| dynamic int8 | 91.99 | 1.3184 | 1.2073 |

- Accuracy: -0.03 pp. Size: 3.1x smaller (4.14 -> 1.32 MB).
- Only the two Linear layers are quantized; the convolutions stay in float. `fc1` holds 6272 x 150 = 940,800 of ~1.04 M parameters, which explains the size reduction.
  The convolutions account for most of the multiply-accumulate operations (about 7.4 M MACs by architecture, against ~0.94 M in `fc1`), so little latency gain is expected.
- Latency here is noisy (see section 7): this script measured -11%, while the comparison script (section 5) measured a slower dynamic model.

## 3. Post-training static quantization (Task 3)

Backend: **fbgemm**, default fbgemm qconfig. Conv+ReLU and Linear+ReLU pairs fused; calibration on 500 random training images (fixed seed); then convert to int8.

| Model | Accuracy, % | Size, MB | Latency, ms |
|---|---|---|---|
| baseline fp32 | 92.02 | 4.1438 | 1.3401 |
| static int8 | 91.99 | 1.0518 | 1.1814 |

- Accuracy: -0.03 pp. Size: 3.9x smaller. Static quantization quantizes the convolutions too, so it is smaller than dynamic quantization.

**Why the calibration subset must represent real data.** During calibration, observers record the range (min/max or a histogram) of the activations at every layer, and
the scale and zero-point of each activation are computed from these ranges. If the calibration data is unrepresentative (a few classes, a different brightness
or contrast distribution, too few samples), the recorded ranges are wrong. Too narrow a range means real inputs at inference time are clipped (saturated);
too wide a range means the 256 int8 levels are spread coarsely and resolution is wasted. Either way accuracy drops. A random sample of
500 training images covers all ten classes and the real input distribution, which is why random sampling was used.

## 4. ONNX export and ONNX Runtime (Task 4)

Export: `torch.onnx.export`, opset 17, input `input`, output `logits`, dynamic batch axis. The fp32 baseline was exported.

| Check | Result |
|---|---|
| Max abs difference PyTorch vs ONNX Runtime (256 test images) | 7.63e-06 (< 1e-4, **OK**) |
| ONNX Runtime latency (1 thread, batch 1) | 0.624 ms |
| PyTorch latency (1 thread, batch 1) | 1.472 ms |
| ONNX file size | 4.142 MB |

- Outputs agree within the required 1e-4 tolerance.
- ONNX Runtime was ~2.4x faster than PyTorch in this measurement. This is a single 300-run measurement without a statistical protocol, so it is indicative only; a controlled comparison is done in Lab 9.

## 5. Variant comparison (Task 5)

Pruned and distilled models from Lab 7 combined with static int8 quantization (backend fbgemm).

| Variant | Accuracy, % | Size, MB | Latency, ms |
|---|---|---|---|
| baseline | 92.02 | 4.1438 | 1.0238 |
| pruned unstructured (global_0.5) | 93.06 | 4.1438 | 1.7788 |
| pruned structured (structured_0.25) | 92.37 | 3.0413 | 0.8517 |
| distilled (student_kd) | 90.71 | 0.3986 | 0.5357 |
| dynamic quant | 91.99 | 1.3184 | 2.3187 |
| static quant | 91.99 | 1.0518 | 0.7660 |
| pruned unstructured + static | 92.99 | 1.0518 | 1.1046 |
| pruned structured + static | 92.36 | 0.7752 | 0.6572 |
| distilled + static | 90.63 | 0.1111 | 0.6364 |

![Accuracy vs latency and size](results/t5_tradeoff.png)

**Findings**
- Static quantization costs about 0.03 pp of accuracy and reduces size ~3.9x for every model it was applied to
  (4.14 -> 1.05 MB for the baseline, 3.04 -> 0.78 MB for structured pruning, 0.40 -> 0.11 MB for the distilled model).
- Unstructured pruning does not reduce size or latency in dense format: size is unchanged (4.1438 MB) because zeros are still stored
  as floats, and dense kernels do not skip them. Its accuracy (93.06%) is higher than the baseline (92.02%), but the pruned model also received 3 extra
  fine-tuning epochs, so the gain should not be attributed to pruning itself.
- Structured pruning really shrinks the network: 3.04 MB, 92.37%, lower latency than the baseline.
- Distillation gives the smallest and fastest fp32 model (0.40 MB, 0.54 ms) at a cost of ~1.3 pp accuracy. Adding static quantization to it gives the
  smallest variant (0.11 MB, 90.63%). Its latency (0.64 ms) was slightly higher than the fp32 student (0.54 ms), possibly because
  quantize/dequantize overhead matters on a very small model (not tested).
- Best accuracy/latency/size trade-off in this table: pruned structured + static (92.36%, 0.78 MB, 0.66 ms).

### Deployment choice

| Platform | Chosen variant | Reason |
|---|---|---|
| Cloud | baseline fp32 (served with ONNX Runtime) | Accuracy matters most, memory and compute are plentiful; ONNX Runtime was faster than PyTorch in Task 4 |
| Edge | pruned structured + static int8 | 92.36% accuracy, 0.78 MB, 0.66 ms: lowest accuracy loss among the compact variants |
| Mobile | pruned structured + static int8 (qnnpack backend on ARM) | Small size and int8 kernels; must be re-measured on the target phone because this table uses fbgemm on x86 |
| TinyML | distilled + static int8 | Smallest model, 0.11 MB (~111 KB of weights); the ~1.4 pp accuracy loss versus baseline is the price. Needs conversion to a microcontroller runtime, and activation memory was not measured |

## 6. Individual project milestone (Task 6)

Project: recognising Naruto hand signs (13 classes) from webcam images.

- Data pipeline: `lab06/src/prepare_data.py` (splits saved in `lab06/data/processed/splits.csv`, SHA-256 `4a993315470df9b98db297b9431bb3528f0fe381e5e3fdf551ea28d7fd55cc77`).
- Trained baseline model: `lab06/results/baseline_v2_best.pt` (training script `lab06/src/train_baseline.py`).
- `metrics.json`: `lab06/metrics.json`, generated by `lab06/src/make_metrics.py`. Test accuracy 0.7791, macro F1 0.7324, validation accuracy 0.8519, model size 8.775 MB, CPU latency 17.77 ms (batch 1).
- Constraints from the proposal: latency <= 50 ms (met) and size <= 5 MB (not met: 8.775 MB), so the model has to be compressed in later labs.
- Commit: `13fd572`

## 7. Limitations

- **Latency noise.** The same fp32 baseline gave 1.34, 1.35, 1.47 and 1.02 ms in different scripts (a spread of ~40%), and dynamic quantization measured 1.21 ms in one script and 2.32 ms in another.
  Each measurement is one 300-run average in a single process on a shared laptop CPU without a controlled protocol, so latency differences smaller than ~40% should not
  be considered significant. Only the table in section 5 (one script, one run) is compared internally. Controlled latency measurement is done in Lab 9.
- Accuracy and size are deterministic and reliable; latency is indicative only.
- Backend: all quantized models were produced and tested with fbgemm on x86; results for qnnpack/ARM or microcontrollers were not measured.
- Pruned models received additional fine-tuning relative to the baseline, so their accuracy is not a pure effect of pruning.
- Single run per variant, no confidence intervals for accuracy.