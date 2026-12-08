# Lab 7 Report: Compression: Pruning and Distillation

## 1. Baseline model

I trained a big CNN on Fashion-MNIST (file `src/models.py`). It has 3 conv layers (32, 64, 128 filters, 3x3) and 2 linear layers (hidden size 150). It has about 1M parameters, so it is bigger than needed. Training: Adam, learning rate 1e-3, batch size 128, 10 epochs, seed 42.

| Metric | Value |
|---|---|
| Test accuracy | 92.02 % |
| Parameters | 1,035,132 |
| Size on disk (dense) | 4,046 KB |
| MACs per image | 8.39 M |
| Latency, batch 1 (CPU, median) | 0.752 ms |
| Latency, batch 128 (CPU, median) | 79.3 ms |

How I measure things:
- Latency: CPU, 1 thread, 30 warm-up runs, then the median of 300 runs.
- MACs: counted with forward hooks. "Effective MACs" count only the weights that are not zero.
- Size: size of the saved `state_dict`. For the sparse format I used CSR (float32 values + int32 indices).

## 2. Magnitude pruning

I always started from the same trained baseline. I pruned at sparsity 0, 0.25, 0.5, 0.75, 0.9 and 0.95, and then fine-tuned for 3 epochs (Adam, learning rate 5e-4) with the mask fixed. After every optimizer step I multiply the weights by the mask again, so the pruned weights stay zero.

Three kinds of pruning (file `src/pruning.py`):
- **Global:** all weights of the network are ranked together by absolute value. One threshold for everything.
- **Layer-wise:** the same sparsity inside every layer, one threshold per layer.
- **Structured:** I remove whole filters with the smallest L2 norm (10 %, 25 %, 50 %). I also remove the matching input channels of the next layer, so the result is a really smaller network.

Biases are not pruned.

**Accuracy (%), before and after fine-tuning (FT):**

| Sparsity | Global, no FT | Global, FT | Layer-wise, no FT | Layer-wise, FT |
|---|---|---|---|---|
| 0 % | 92.02 | 92.58 | 92.02 | 92.79 |
| 25 % | 91.99 | 92.87 | 91.51 | 92.85 |
| 50 % | 92.20 | 93.06 | 79.63 | 93.08 |
| 75 % | 91.72 | 92.68 | 41.39 | 92.13 |
| 90 % | 84.12 | 92.98 | 22.06 | 88.88 |
| 95 % | 59.78 | 92.70 | 9.19 | 85.10 |

| Filters removed | Filters (conv1/2/3) | Parameters removed | No FT | FT |
|---|---|---|---|---|
| 10 % | 29 / 58 / 115 | 10.9 % | 91.54 | 92.75 |
| 25 % | 24 / 48 / 96 | 26.6 % | 88.78 | 92.37 |
| 50 % | 16 / 32 / 64 | 52.1 % | 75.09 | 92.29 |

![Accuracy vs sparsity](results/sparsity_curve.png)

What I see:
- The right reference for the pruned models is the 0 % row (92.58 % and 92.79 %), not the baseline (92.02 %). The 0 % row also got 3 extra epochs, so the small gain at low sparsity comes from the extra training, not from pruning.
- **Global pruning is very stable.** Even at 95 % sparsity the accuracy after FT is 92.70 %. Without FT it falls down (59.78 %), so fine-tuning is important.
- **Layer-wise pruning is much worse at high sparsity:** 88.88 % at 90 % and 85.10 % at 95 %. Small layers get the same sparsity as big layers. For example `conv1` has only 288 weights, so at 95 % only about 14 are left.
- **Structured pruning** keeps 92.29 % with half of the filters removed. It drops more before FT (75.09 %), because a removed filter is a whole feature map that the next layer used.
- I ran each setting once (one seed), so differences of 0.3 points or less are not reliable.

## 3. Latency and on-disk size

### Size: dense vs sparse (CSR)

| Global sparsity | Non-zero params | Dense, KB | CSR, KB | Dense + gzip, KB |
|---|---|---|---|---|
| 0 % | 1,035,132 | 4,046 | 8,087 | 3,758 |
| 25 % | 776,445 | 4,046 | 6,066 | 3,057 |
| 50 % | 517,758 | 4,046 | 4,045 | 2,179 |
| 75 % | 259,071 | 4,046 | 2,024 | 1,286 |
| 90 % | 103,859 | 4,046 | 811 | 687 |
| 95 % | 52,122 | 4,046 | 407 | 458 |

![Latency and size](results/latency_size.png)

The dense file never gets smaller, because zeros are saved like all other numbers. CSR needs 8 bytes per non-zero value (4 for the value and 4 for the index), and the dense file needs 4 bytes per weight. So CSR is 2 times bigger at 0 %, equal at 50 % (4,045 KB vs 4,046 KB), and 5 times smaller at 90 %.

### Latency

| Model | Batch 1, ms | Batch 128, ms |
|---|---|---|
| Baseline | 0.752 | 79.3 |
| Global 25 % | 0.886 | 105.6 |
| Global 50 % | 0.978 | 93.1 |
| Global 75 % | 0.819 | 78.3 |
| Global 90 % | 0.817 | 75.3 |
| Global 95 % | 0.809 | 76.5 |
| Layer-wise 90 % | 0.766 | 76.4 |
| Layer-wise 95 % | 0.743 | 74.8 |
| Structured 10 % | 0.754 | 82.4 |
| Structured 25 % | 1.061 | 59.5 |
| Structured 50 % | 0.454 | 36.1 |

My latency numbers are noisy: the PC was a normal desktop with other programs running. For example layer-wise 50 % gave 2.73 ms, but it runs the same dense code as layer-wise 75 % (0.76 ms). That is an outlier. I trust the batch-128 numbers more than the batch-1 numbers.

What I see:
- **Unstructured pruning gives no real speed-up.** Latency stays about the same as the baseline (0.75 to 0.98 ms at batch 1, 75 to 105 ms at batch 128), with no trend with sparsity.
- **Structured pruning gives a real speed-up.** At batch 128: 79.3 ms -> 59.5 ms (25 %) -> 36.1 ms (50 %). That is about 2.2 times faster, and it matches the drop of MACs (8.39 M -> 2.39 M). At 10 % there is no gain (82.4 ms), because only 17 % of the MACs are removed. The 25 % model looks slower at batch 1 (1.06 ms), which I think is noise, but I did not repeat it.

### Why unstructured sparsity rarely speeds up dense CPU kernels

1. A dense kernel (like MKL or oneDNN) does the same multiply-adds for every weight. It does not check if the weight is zero. A zero costs the same as any other number, so the pruned model does the same work as before. The "effective MACs" are only a theoretical number.
2. To skip zeros we need a sparse format. It has index lookups and irregular memory access, so every non-zero value costs more. Sparse kernels win only when the matrix is very sparse.
3. I tested this on the `fc1` layer (batch 1, global pruning):

| Sparsity | `fc1` dense, ms | `fc1` CSR, ms |
|---|---|---|
| 0 % | 0.161 | 1.979 |
| 50 % | 0.071 | 0.640 |
| 75 % | 0.074 | 0.289 |
| 90 % | 0.081 | 0.116 |
| 95 % | 0.079 | 0.064 |

   CSR is slower than dense until 90 % sparsity, and only at 95 % it becomes a bit faster. This is one layer and one measurement, so the exact point should not be trusted too much.
4. Structured pruning has no such problem. The result is just a smaller dense network, so the dense kernels have less work.

So smaller file and faster model are two different things. Unstructured pruning can make the file smaller (with a sparse format), but for speed it needs special sparse kernels or hardware.

## 4. Knowledge distillation

Teacher: the baseline (92.02 %). Student: a small CNN with 16, 32, 64 filters and hidden size 24 (98,834 parameters). The student is 10.5 times smaller than the teacher and has 4.2 times fewer MACs.

Loss for the distilled student (file `src/distill.py`):

`loss = alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(teacher_T || student_T)`, with T = 4 and alpha = 0.5.

In the code I used the standard way (`F.kl_div` with the student log-softmax and the teacher softmax at temperature T), which is KL(teacher || student). The formula in the lab writes the two arguments in the other order. I followed the usual Hinton et al. version.

The plain student uses only cross-entropy. Both were trained 10 epochs with Adam (learning rate 1e-3), for 3 seeds (0, 1, 2). For each seed the plain and the distilled student start from the same initial weights.

| Model | Seed 0 | Seed 1 | Seed 2 | Mean +- std |
|---|---|---|---|---|
| Student, plain | 91.33 | 91.21 | 91.42 | **91.32 +- 0.09** |
| Student, distilled | 90.71 | 90.41 | 91.36 | **90.83 +- 0.40** |

| | Teacher | Student (plain) | Student (KD) |
|---|---|---|---|
| Parameters | 1,035,132 | 98,834 | 98,834 |
| Size on disk (dense), KB | 4,046 | 389 | 389 |
| MACs | 8.39 M | 1.99 M | 1.99 M |
| Latency batch 128, ms | 79.3 | 31.2 | 32.1 |
| Latency batch 1, ms | 0.752 | 0.533 | 0.335 |

What I see:
- **Distillation did not help in my test.** The distilled student is 0.5 points worse on average and changes more between seeds (std 0.40 vs 0.09). Only in seed 2 they are close. I cannot say that KD is better here.
- Both students have the same architecture, so their real speed is the same. At batch 128 they are the same (31.2 and 32.1 ms). The difference at batch 1 (0.533 vs 0.335 ms) is noise.
- Both students are about 2.5 times faster than the teacher at batch 128 (about 31 ms vs 79 ms).
- Possible reasons why KD did not help (I did not test them):
  - The teacher is overfitted (train loss 0.07, test accuracy 92 %), so its soft labels are close to hard labels and give little new information.
  - The distilled loss was still going down at epoch 10, so the distilled student may need more epochs.
  - I used T = 4 and alpha = 0.5 as the task says and did not tune them.

## 5. Summary by the Chapter 9 pillars

| Model | Acc, % | **Data**: epochs | **Model**: non-zero / params | **Model**: dense / CSR, KB | **Compute**: MMAC dense / effective | **Compute**: latency bs1, ms | **Energy**: proxy, uJ dense / ideal-sparse | **Energy**: latency x P, mJ |
|---|---|---|---|---|---|---|---|---|
| Baseline | 92.02 | 10 | 1,035,132 / 1,035,132 | 4046 / 8087 | 8.39 / 8.39 | 0.752 | 701 / 701 | 11.285 |
| Global 90% | 92.98 | 10 + 3 FT | 103,859 / 1,035,132 | 4046 / 811 | 8.39 / 2.26 | 0.817 | 701 / 77 | 12.248 |
| Layer-wise 90% | 88.88 | 10 + 3 FT | 103,860 / 1,035,132 | 4046 / 811 | 8.39 / 0.84 | 0.766 | 701 / 70 | 11.488 |
| Structured 50% | 92.29 | 10 + 3 FT | 495,356 / 495,356 | 1938 / 3870 | 2.39 / 2.39 | 0.454 | 328 / 328 | 6.805 |
| Student (plain) | 91.32 | 10 | 98,834 / 98,834 | 389 / 772 | 1.99 / 1.99 | 0.533 | 72 / 72 | 7.996 |
| Student (KD) | 90.83 | 10 + teacher soft labels | 98,834 / 98,834 | 389 / 772 | 1.99 / 1.99 | 0.335 | 72 / 72 | 5.027 |

Notes:
- The accuracy of the students is the mean of 3 seeds. The other rows are one run.
- "Effective" MACs count only non-zero weights. A dense CPU does not use this saving.
- The energy numbers are **not measured**. First column: a proxy from the literature (4.6 pJ per float32 MAC + 640 pJ per 32-bit DRAM read), for batch 1. "Ideal-sparse" assumes hardware that skips all zeros. Second column: median latency x an assumed CPU power of 15 W. It has the same noise as the latency (the two students are the same network but have different values).

What each pillar shows:
- **Data:** the data is the same everywhere (60,000 training images). Pruned models got 3 more epochs. The distilled student uses the teacher's soft labels as an extra signal. Neither method needed less data.
- **Model:** all methods make the model smaller. Unstructured pruning leaves 10 times fewer non-zero weights at 90 %, but the file is smaller only in CSR (811 KB vs 4,046 KB). Structured pruning and distillation make the real model smaller (0.50 M and 0.099 M parameters).
- **Compute:** real savings come only from methods that make the network physically smaller: structured 50 % (8.39 M -> 2.39 M MACs, about 2.2 times faster at batch 128) and the small student (1.99 M MACs, about 2.5 times faster).
- **Energy:** only an estimate. The proxy says unstructured pruning saves a lot (701 -> 77 uJ), but only on hardware that can skip zeros. On a normal CPU the real savings come from the smaller models.

## 6. Conclusion

- Unstructured pruning is good for **storage** and weak for **speed**. Global pruning kept the accuracy up to 95 % sparsity after fine-tuning (92.70 to 93.06 %), and CSR makes the file 5 to 10 times smaller. But the latency on a dense CPU did not change in a clear way.
- Layer-wise pruning with the same sparsity everywhere is worse at high sparsity (88.88 % at 90 %).
- **Structured pruning** is the only pruning method that gave a real speed-up: with half of the filters removed, accuracy is 92.29 % and the latency is about 2.2 times lower at batch 128.
- **Distillation** gave a 10 times smaller and about 2.5 times faster model with about 91 % accuracy. But the distilled student (90.83 +- 0.40 %) was not better than the plain student (91.32 +- 0.09 %), so I cannot say that distillation helped here.
- For a CPU I would use structured pruning or a smaller architecture, not unstructured pruning, unless a sparse runtime or sparse hardware is available.

Limits of my work:
- I used the test set to print accuracy after every epoch. There is no separate validation set. I did not select models with it (I always take the last epoch).
- Pruning was run with one seed.
- Latency is noisy (desktop PC, 1 thread, I did not repeat the runs). Batch-128 numbers are more reliable than batch-1.
- Energy is an estimate, not a measurement.
- T and alpha are fixed by the task. The students were trained only 10 epochs.

## 7. How to run

From the lab folder, with the virtual environment on:
```
cd lab07
pip install -r requirements.txt
python run_all.py
```
The scripts run in this order: `run_01_baseline.py`, `run_02_pruning.py`, `run_03_latency.py`, `run_04_distillation.py`, `run_05_summary.py`. Results (json files, plots, `summary.md`) are saved in `lab07/results/`. All settings are in `lab07/src/config.py` (seed 42).