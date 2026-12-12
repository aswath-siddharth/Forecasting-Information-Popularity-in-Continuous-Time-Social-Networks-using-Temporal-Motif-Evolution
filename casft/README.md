# CasFT Benchmark Suite (`casft-all-benchmarks`)

Pure-PyTorch 2.5 port of **CasFT** (*Spatio-Temporal Diffusion & Neural ODEs for Information Cascade Popularity Prediction*, Jing et al., AAAI 2025) engineered for cross-platform execution (Windows/Linux GPU & CPU, zero `torchdiffeq`/`einops`/`cogdl` dependencies) under strict **chronological 70% / 15% / 15% zero-leakage splits**.

## Supported Datasets & Windows

| Dataset | Observation Windows ($T_{\text{obs}}$) | Horizon ($T_{\text{pred}}$) | Data Source |
|---|---:|---:|---|
| **Sina Weibo** | `900s` (15m), `3600s` (1h), `7200s` (2h) | `86400s` (24h) | `weibo_data/dataset_weibo.txt` / `cascades.zip` |
| **APS Citations** | `1095d` (3y), `1825d` (5y) | `7300d` (20y) | `cascades.zip` (`aps.parquet`) / `aps_data/` |
| **Twitter** | `86400s` (1d), `172800s` (2d) | `1296000s` (15d) | `twitter_data/twitter.parquet` / `cascades.zip` |
| **Reddit** | `3600s` (1h), `7200s` (2h) (+ optional `900s`) | `86400s` (24h) | `reddit_data/reddit.parquet` |

## Single Command to Run Everything (Local Branch Commits, Push Later)

```bash
python run_all_casft.py
```

By default, every completed `(dataset, window, seed)` run is automatically committed locally to `casft-all-benchmarks` and updates its per-dataset local branch (`casft-weibo`, `casft-aps`, `casft-twitter`, `casft-reddit`) **without pushing to GitHub**. You can push everything later whenever you want:

```bash
git push -u origin casft-all-benchmarks casft-weibo casft-aps casft-twitter casft-reddit
```

### Useful Options
- Skip already finished `(dataset, window, seed)` runs automatically (resume-safe).
- Include Reddit 15m (`900s`) window as well:
  `python run_all_casft.py --include-reddit-900`
- Also auto-push all updated local branches when everything finishes:
  `python run_all_casft.py --push`
- Run without creating local git commits:
  `python run_all_casft.py --no-local-commit`
- Run a single dataset/window/seed:
  `python -m casft.train --dataset twitter --window 86400 --seed 42`

## Outputs
- Per-run checkpoints & metrics: `casft/runs_<dataset>/<dataset>_<window>/seed_<seed>/casft_evaluation_report.json`
- Aggregated 3-seed summary: `casft/CASFT_BENCHMARK_RESULTS.md` & `casft/casft_all_summary.json`
