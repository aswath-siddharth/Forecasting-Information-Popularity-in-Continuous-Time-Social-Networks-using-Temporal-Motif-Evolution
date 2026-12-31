# CTCP benchmark report

CTCP (Continuous-Time Graph Learning for Cascade Popularity Prediction, IJCAI 2023), evaluated on Sina Weibo, APS and Twitter with seeds 42, 43 and 44. The main metric is test MSLE_log2, the mean squared error of log2(new events + 1). Lower is better. Values are the mean ± sample standard deviation over the three seeds.

## Summary

- **CTCP has the lowest error of the trained models on three of seven windows:** APS 3y, Twitter 1d and Twitter 2d.
- **CasMotif beats CTCP on the other four:** all three Weibo windows and APS 5y. CasSubTS is marginally ahead of CasMotif on APS 5y.
- **The APS 3y win is not conclusive.** CTCP leads CasFT by 0.016, which is smaller than CTCP's own spread between seeds (0.021).
- **Twitter 2d is hard for every model.** CTCP has the lowest error of the trained models, but its R² is about zero (-0.018), so its errors are as large as those of a constant set to the test average.
- **Reddit was not run.** The raw data is not on this machine.

## Results against the existing baselines

Bold marks the lowest error in each column. A dash means no existing result was found for that window.

| Model | Weibo 15m | Weibo 1h | Weibo 2h | APS 3y | APS 5y | Twitter 1d | Twitter 2d |
|---|---|---|---|---|---|---|---|
| CTCP | 2.587 ± 0.028 | 2.215 ± 0.008 | 2.235 ± 0.019 | **1.224 ± 0.021** | 1.294 ± 0.024 | **1.892 ± 0.074** | 1.946 ± 0.122 |
| CasMotif | **2.449 ± 0.033** | **1.945 ± 0.007** | **1.809 ± 0.026** | 1.277 ± 0.026 | 1.196 ± 0.002 | 3.045 ± 0.071 | 2.615 ± 0.201 |
| CasSubTS | – | 1.986 ± 0.021 | 1.861 ± 0.020 | 1.277 ± 0.037 | **1.190 ± 0.011** | 3.308 ± 0.157 | 2.887 ± 0.124 |
| CasFlow | – | 2.305 ± 0.059 | 2.250 ± 0.031 | 1.253 ± 0.017 | 1.212 ± 0.009 | 3.227 ± 0.340 | 2.983 ± 0.091 |
| CasFT | 3.157 ± 0.286 | 2.594 ± 0.085 | 2.332 ± 0.105 | 1.240 ± 0.012 | 1.232 ± 0.033 | 3.214 ± 0.241 | 3.527 ± 0.451 |
| CasCN | – | 2.568 ± 0.074 | 2.477 ± 0.060 | 1.446 ± 0.055 | 1.320 ± 0.015 | 3.691 ± 0.175 | 3.230 ± 0.461 |
| DeepHawkes | 4.274 ± 0.212 | 2.617 ± 0.078 | 2.271 ± 0.049 | 2.028 ± 0.018 | 1.465 ± 0.010 | 4.519 ± 0.067 | 3.655 ± 0.055 |
| DeepCas | – | 2.978 ± 0.046 | 2.729 ± 0.042 | 1.873 ± 0.248 | 1.632 ± 0.308 | 6.869 ± 0.396 | 7.695 ± 0.316 |
| Mean Baseline | 5.756 | 5.282 | 5.005 | 2.425 | 2.448 | 2.361 | **1.912** |

The published Twitter mean baseline uses test-set information, so it is not a fair competitor; see "The mean baseline on Twitter" below.

| Window | Rank | Order |
|---|---|---|
| Weibo 15m | 2 of 5 | CasMotif < CTCP < CasFT < DeepHawkes < Mean Baseline |
| Weibo 1h | 3 of 9 | CasMotif < CasSubTS < CTCP < CasFlow < CasCN < CasFT < DeepHawkes < DeepCas < Mean Baseline |
| Weibo 2h | 3 of 9 | CasMotif < CasSubTS < CTCP < CasFlow < DeepHawkes < CasFT < CasCN < DeepCas < Mean Baseline |
| APS 3y | 1 of 9 | CTCP < CasFT < CasFlow < CasSubTS < CasMotif < CasCN < DeepCas < DeepHawkes < Mean Baseline |
| APS 5y | 5 of 9 | CasSubTS < CasMotif < CasFlow < CasFT < CTCP < CasCN < DeepHawkes < DeepCas < Mean Baseline |
| Twitter 1d | 1 of 9 | CTCP < Mean Baseline < CasMotif < CasFT < CasFlow < CasSubTS < CasCN < DeepHawkes < DeepCas |
| Twitter 2d | 2 of 9 | Mean Baseline < CTCP < CasMotif < CasSubTS < CasFlow < CasCN < CasFT < DeepHawkes < DeepCas |

Ranks include the mean baseline.

## CTCP in detail

| Window | Seeds 42 / 43 / 44 | MSLE_log2 | MSLE_ln | R2_log2 | PCC_log2 | MAE | Best epochs | Epochs run | Hours |
|---|---|---|---|---|---|---|---|---|---|
| Weibo 15m | 2.588 / 2.616 / 2.559 | 2.587 ± 0.028 | 1.243 ± 0.014 | 0.550 ± 0.005 | 0.746 ± 0.005 | 216.76 ± 0.96 | 6 / 42 / 7 | 21 / 50 / 22 | 2.4 |
| Weibo 1h | 2.223 / 2.214 / 2.208 | 2.215 ± 0.008 | 1.064 ± 0.004 | 0.581 ± 0.001 | 0.763 ± 0.001 | 83.13 ± 0.54 | 6 / 7 / 6 | 21 / 22 / 21 | 1.7 |
| Weibo 2h | 2.215 / 2.252 / 2.240 | 2.235 ± 0.019 | 1.074 ± 0.009 | 0.553 ± 0.004 | 0.758 ± 0.001 | 56.24 ± 0.57 | 8 / 6 / 8 | 23 / 21 / 23 | 2.3 |
| APS 3y | 1.247 / 1.205 / 1.219 | 1.224 ± 0.021 | 0.588 ± 0.010 | 0.346 ± 0.011 | 0.600 ± 0.001 | 28.19 ± 0.07 | 4 / 4 / 3 | 19 / 19 / 18 | 0.4 |
| APS 5y | 1.310 / 1.306 / 1.266 | 1.294 ± 0.024 | 0.622 ± 0.012 | 0.376 ± 0.012 | 0.625 ± 0.010 | 17.73 ± 0.10 | 19 / 9 / 48 | 34 / 24 / 50 | 2.2 |
| Twitter 1d | 1.976 / 1.834 / 1.868 | 1.892 ± 0.074 | 0.909 ± 0.036 | 0.198 ± 0.031 | 0.535 ± 0.011 | 4.95 ± 0.07 | 3 / 4 / 5 | 18 / 19 / 20 | 0.7 |
| Twitter 2d | 2.082 / 1.847 / 1.909 | 1.946 ± 0.122 | 0.935 ± 0.058 | -0.018 ± 0.064 | 0.536 ± 0.013 | 4.93 ± 0.18 | 5 / 7 / 6 | 20 / 22 / 21 | 1.0 |

MSLE_ln is the same error in natural logs. MAE is in events. "Hours" is wall time for all three seeds trained together. Some windows shared the GPU with another run, so these times are only indicative and should not be compared with the runtimes in the earlier report, which came from different hardware.

## Reading the results

**Weibo.** CasMotif leads CTCP by 0.14 at 15 minutes, 0.27 at 1 hour and 0.43 at 2 hours. CTCP does not improve from 1 hour (2.215) to 2 hours (2.235), while CasMotif does. On Weibo 2h, CTCP's lead over CasFlow (2.250) is within seed noise.

**APS.** The top five models on APS 3y lie within 0.054 of each other. On APS 5y, CTCP is fifth, 0.10 behind CasSubTS and CasMotif.

**Twitter.** CTCP is well ahead of the other trained models: 1.892 against 3.045 for CasMotif on 1d, and 1.946 against 2.615 on 2d. The Twitter data shifts sharply over time (last column of the next table): average log2 popularity falls from 3.54 in training to 0.86 in test on 1d. Models that carry the training level forward are penalised heavily. CTCP copes better, but the cause was not tested.

### The mean baseline on Twitter

| Window | Predict train mean | Predict test mean | Published mean baseline | Mean log2 label train / val / test |
|---|---|---|---|---|
| Weibo 15m | 5.756 | 5.753 | 5.756 | 6.17 / 6.29 / 6.22 |
| Weibo 1h | 5.283 | 5.281 | 5.282 | 4.78 / 4.87 / 4.82 |
| Weibo 2h | 5.005 | 5.005 | 5.005 | 4.06 / 4.15 / 4.07 |
| APS 3y | 2.425 | 1.872 | 2.425 | 4.05 / 4.66 / 4.79 |
| APS 5y | 2.448 | 2.073 | 2.448 | 3.36 / 3.88 / 3.97 |
| Twitter 1d | 9.515 | 2.360 | 2.361 | 3.54 / 1.23 / 0.86 |
| Twitter 2d | 12.191 | 1.912 | 1.912 | 3.85 / 1.08 / 0.64 |

The published mean baseline matches predicting the *training* mean on Weibo and APS, but predicting the *test* mean on both Twitter windows. A real forecaster cannot know the test mean. With the training mean, as on the other datasets, the Twitter baselines would be 9.515 (1d) and 12.191 (2d), and every trained model would beat them.

### Correction needed in the earlier report

`all_datasets_benchmark_report.md` ranks CasMotif first on both Twitter windows. By its own numbers, the mean baseline it lists has lower error on both. With CTCP added, CasMotif is second among the trained models on each. That file has not been changed.

## Setup

| Setting | Value |
|---|---|
| Split | Chronological 70/15/15 |
| Cascade filter | 10 to 1,000 observed events |
| Weibo | Observe 15m / 1h / 2h, predict to 24h, posts from 08:00 to 18:59 Beijing time |
| APS | Observe 3y / 5y, predict to 20y, published before 1997 |
| Twitter | Observe 1d / 2d, predict to 15d |
| Dimensions | Node, state and embedding 64; time 16 |
| Time slots | n_t 20, global_time_num 20 |
| Dropout | 0.6 (tree aggregator 0.1) |
| Lambda | 0.1 (0.1 static + 0.9 dynamic) |
| Sequence cap | 100 |
| Optimiser | Adam, learning rate 1e-4, no weight decay, batch size 50 |
| Epochs / patience | 50 / 15 |
| Model selection | Best validation MSLE_log2 |

The train, validation and test counts match the benchmark specification exactly on all seven windows. Epochs and patience are our choice rather than the paper's.

## How the implementation was checked

The code is a new PyTorch port without DGL that trains the three seeds side by side on the same batches.

- **Against the authors' code:** predictions agreed to within 1.3e-4 on Twitter 1d, APS 3y and Weibo 15m. This check covered 30 to 60 training steps with dropout off and used stand-ins for the DGL operations. It was not run on the other four windows.
- **Optimiser shortcut:** updates to the user table are applied lazily and closely approximate standard Adam. Over 3,000 steps the largest difference was 2.6e-4. Entries with near-zero gradients differed by up to 1.2e-2 in the comparison with the authors' code, without a visible effect on predictions.
- **Early stopping:** any improvement in validation error counts. The authors' code uses a relative tolerance of 1e-3.
- **Scores:** every CTCP score above was recomputed from the saved predictions.

## Limitations

- **Epoch limit:** two of the 21 runs used all 50 epochs. APS 5y seed 44 was best at epoch 48 and Weibo 15m seed 43 at epoch 42, so longer training might help slightly.
- **Publication-time slots:** CTCP learns a parameter per publication-time slot. With a chronological split, slots that occur only in the test period are never trained.
- **Weibo 15m data:** the CasMotif and DeepHawkes results use a slightly different copy of the data, with 3,538 test posts instead of 3,541.
- **Three seeds:** small gaps should not be read as real differences. No significance tests were run.
- **Baselines:** existing scores were taken from the repository and not retrained.

## Reddit

The 1h and 2h windows need either the original `data/` folder of about 4,050 subreddit JSON files or a `reddit.parquet` in `cascades/`. No copy or download link was found. The parquet file can be used directly; the JSON version needs a loader to be written first.

## Reproducing

```
python -m ctcp.run_all --only weibo_3600    # train; skips finished windows, resumes partial ones
python -m ctcp.build_report_tables          # rebuild the tables above
```

Per-seed reports and predictions are in `ctcp/runs_<dataset>/`. The table script also needs the data caches in `ctcp/cache/`, which are not committed, and the `casft-all-benchmarks` and `deephawkes-all-benchmarks` branches on `origin`.
