"""Run every CTCP benchmark window whose data is present. Finished windows are skipped, partial ones resume.

    python -m ctcp.run_all                       # all windows, 3 seeds in lock-step
    python -m ctcp.run_all --only twitter_86400  # a subset
"""

import argparse
import subprocess
import sys
from pathlib import Path

from .data import CONFIGS

ROOT = Path(__file__).resolve().parent.parent
JOBS = [(d, w) for d in ("twitter", "aps", "weibo", "reddit") for w in CONFIGS[d]["windows"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", help="e.g. twitter_86400 aps_1095")
    p.add_argument("--seeds", nargs="+", default=["42", "43", "44"])
    a = p.parse_args()
    failed = []
    for d, w in JOBS:
        name = f"{d}_{w}"
        if a.only and name not in a.only:
            continue
        if not (ROOT / "cascades" / f"{d}.parquet").exists():
            print(f"[missing data] {name}: cascades/{d}.parquet not found, not run", flush=True)
            continue
        cmd = [sys.executable, "-u", "-m", "ctcp.train", "--dataset", d, "--window", str(w), "--seeds"]
        rc = subprocess.run(cmd + a.seeds, cwd=ROOT).returncode
        if rc:
            failed.append(name)
            print(f"[failed] {name} exit code {rc}", flush=True)
    sys.exit(f"failed: {failed}" if failed else 0)


if __name__ == "__main__":
    main()
