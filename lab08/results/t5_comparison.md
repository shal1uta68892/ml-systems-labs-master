| name                                |   acc |   size_mb |   latency_ms |
|:------------------------------------|------:|----------:|-------------:|
| baseline                            | 92.02 |    4.1438 |       1.0238 |
| pruned unstructured (global_0.5)    | 93.06 |    4.1438 |       1.7788 |
| pruned structured (structured_0.25) | 92.37 |    3.0413 |       0.8517 |
| distilled (student_kd)              | 90.71 |    0.3986 |       0.5357 |
| dynamic quant                       | 91.99 |    1.3184 |       2.3187 |
| static quant                        | 91.99 |    1.0518 |       0.766  |
| pruned unstr + static               | 92.99 |    1.0518 |       1.1046 |
| pruned struct + static              | 92.36 |    0.7752 |       0.6572 |
| distilled + static                  | 90.63 |    0.1111 |       0.6364 |