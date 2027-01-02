"""Print the report's tables from the saved runs and the existing baseline files.

    python -m ctcp.build_report_tables --reddit-cache <folder with reddit_3600.npz>

Every CTCP score is recomputed from predictions.npz and must agree with the
stored evaluation report. Baselines are read from the repo, not typed in.
"""
import argparse
import json
import re
import subprocess

import numpy as np

WINDOWS = [("weibo", 900, "Weibo 15m"), ("weibo", 3600, "Weibo 1h"), ("weibo", 7200, "Weibo 2h"),
           ("aps", 1095, "APS 3y"), ("aps", 1825, "APS 5y"),
           ("twitter", 86400, "Twitter 1d"), ("twitter", 172800, "Twitter 2d"),
           ("reddit", 3600, "Reddit 1h")]
KEYS = {"Weibo 1h": "Sina Weibo 1h (3600s)", "Weibo 2h": "Sina Weibo 2h (7200s)",
        "APS 3y": "APS 3y (1095d)", "APS 5y": "APS 5y (1825d)",
        "Twitter 1d": "Twitter 1d (86400s)", "Twitter 2d": "Twitter 2d (172800s)",
        "Reddit 1h": "Reddit 1h (3600s)"}


def show(ref):
    return subprocess.run(["git", "show", ref], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


def hours(reps):
    """Wall time for all seeds; seeds trained in lock-step share one clock."""
    clocks = {}
    for x in reps:  # a seed's report is written when it stops, so the longest clock covers the group
        k = tuple(x["lockstep_seeds"])
        clocks[k] = max(clocks.get(k, 0), x["lockstep_wall_seconds"])
    return sum(clocks.values()) / 3600


def load_ctcp(reddit_cache):
    out = {}
    for ds, w, name in WINDOWS:
        reps, scores = [], []
        for s in (42, 43, 44):
            d = f"ctcp/runs_{ds}/{ds}_{w}/seed_{s}"
            rep = json.load(open(f"{d}/ctcp_evaluation_report.json"))
            z = np.load(f"{d}/predictions.npz")
            y, p = np.log2(z["y_true"].astype(float) + 1), np.log2(z["y_pred"].astype(float) + 1)
            mse = ((y - p) ** 2).mean()
            assert abs(mse - rep["test_metrics"]["MSLE_log2"]) < 1e-3, (name, s, mse)
            assert rep["meta"]["split"] == rep["meta"]["expected"]
            reps.append(rep)
            scores.append(mse)
        c = np.load(f"{reddit_cache if ds == 'reddit' else 'ctcp/cache'}/{ds}_{w}.npz", allow_pickle=True)
        lab, split = c["label"].astype(float), c["split"]  # split codes: 1 train, 2 val, 3 test
        assert set(np.unique(split)) == {1, 2, 3}
        raw = np.allclose(np.sort(lab[split == 3]), np.sort(z["y_true"].astype(float)), rtol=1e-3)
        ylab = np.log2(lab + 1) if raw else lab
        assert np.allclose(np.sort(ylab[split == 3]), np.sort(y), atol=1e-3), name
        tr = ylab[split == 1].mean()
        out[name] = dict(reps=reps, scores=scores, test_mean=y.var(), train_mean=((y - tr) ** 2).mean(),
                         means=[ylab[split == k].mean() for k in (1, 2, 3)])
    return out


def load_baselines():
    table = {n: {} for _, _, n in WINDOWS}
    res = json.load(open("cross_dataset_benchmark_summary.json", encoding="utf-8"))["results"]
    for model, row in res.items():
        for name, key in KEYS.items():
            v = [float(x) for x in re.findall(r"[\d.]+", row[key])]
            table[name][model] = (v[0], v[1] if len(v) > 1 else None)
    for line in show("origin/casft-all-benchmarks:casft/CASFT_BENCHMARK_RESULTS.md").splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        for ds, w, name in WINDOWS:
            if c[:2] == [ds, str(w)]:
                table[name]["CasFT"] = tuple(float(x) for x in c[3].split("+/-"))
    d = json.loads(show("origin/deephawkes-all-benchmarks:deephawkes/runs_900/comparison_report.json"))
    table["Weibo 15m"]["Mean Baseline"] = (d["mean_baseline"]["MSLE_log2"], None)
    for k, m in (("casmotif", "CasMotif"), ("deephawkes", "DeepHawkes")):
        s = d[k]["summary"]["MSLE_log2"]
        table["Weibo 15m"][m] = (s["mean"], s["std"])
    return table


def fmt(v):
    return "–" if v is None else f"{v[0]:.3f}" + (f" ± {v[1]:.3f}" if v[1] is not None else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reddit-cache", default="ctcp/cache")
    ctcp, table = load_ctcp(ap.parse_args().reddit_cache), load_baselines()
    names = [n for _, _, n in WINDOWS]
    for n in names:
        s = ctcp[n]["scores"]
        table[n]["CTCP"] = (np.mean(s), np.std(s, ddof=1))
    models = ["CTCP", "CasMotif", "CasSubTS", "CasFlow", "CasFT", "CasCN", "DeepHawkes", "DeepCas", "Mean Baseline"]
    print("| Model | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for m in models:
        cells = []
        for n in names:
            v = table[n].get(m)
            best = min(x[0] for x in table[n].values())
            cells.append(f"**{fmt(v)}**" if v and v[0] == best else fmt(v))
        print(f"| {m} | " + " | ".join(cells) + " |")
    print("\n| Window | Rank | Order |\n|---|---|---|")
    for n in names:
        o = sorted(table[n], key=lambda m: table[n][m][0])
        print(f"| {n} | {o.index('CTCP') + 1} of {len(o)} | {' < '.join(o)} |")
    print("\n| Window | Seeds 42 / 43 / 44 | MSLE_log2 | MSLE_ln | R2_log2 | PCC_log2 | MAE | Best epochs | Epochs run | Hours |\n|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        r = ctcp[n]["reps"]
        g = lambda k, p: "{:.{p}f} ± {:.{p}f}".format(np.mean([x["test_metrics"][k] for x in r]), np.std([x["test_metrics"][k] for x in r], ddof=1), p=p)
        print(f"| {n} | {' / '.join(f'{x:.3f}' for x in ctcp[n]['scores'])} | {g('MSLE_log2', 3)} | {g('MSLE_ln', 3)} | {g('R2_log2', 3)} | {g('PCC_log2', 3)} | {g('MAE_count', 2)} | "
              f"{' / '.join(str(x['best_epoch']) for x in r)} | {' / '.join(str(x['epochs_run']) for x in r)} | {hours(r):.1f} |")
    print("\n| Window | Predict train mean | Predict test mean | Published mean baseline | Mean log2 label train / val / test |\n|---|---|---|---|---|")
    for n in names:
        c = ctcp[n]
        print(f"| {n} | {c['train_mean']:.3f} | {c['test_mean']:.3f} | {table[n]['Mean Baseline'][0]:.3f} | {' / '.join(f'{x:.2f}' for x in c['means'])} |")


if __name__ == "__main__":
    main()
