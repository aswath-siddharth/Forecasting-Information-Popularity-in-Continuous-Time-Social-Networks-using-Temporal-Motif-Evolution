# CasMotif (OptA + GlobalPulse) Multi-Dataset Benchmark Summary

Seeds: `[42, 43, 44]` · Metric: `MSLE_log2` ↓ (`mean ± pop. std`, `ddof=0`)

| Dataset | Window | Done | OptA+GP (`MSLE_log2`) | OptA Ref | Base Ref | CTCP Ref | `PCC` | `R²` | `Bias²` | `p_gate` | `g_gate` | Mean Time | Params | Splits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| weibo | 900 | 3/3 | **2.3962 ± 0.0418** | — | 2.4494 | 2.5870 | 0.7651 | 0.5836 | 0.0064 | 0.0363 | 0.1469 | 78.7s | 50,004 | 16509/3538/3538 (exp (16519, 3539, 3541)) |
| weibo | 3600 | 3/3 | **1.9937 ± 0.0050** | 1.9503 | 1.9446 | 2.2150 | 0.7913 | 0.6225 | 0.0138 | 0.0375 | 0.1475 | 117.7s | 50,004 | 29530/6328/6328 (exp (29531, 6328, 6329)) |
