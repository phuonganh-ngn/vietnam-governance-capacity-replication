"""Run the replication stages in isolated Python processes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
STAGES = {
    "check": ("src.data_checks",),
    "baseline": ("src.baseline",),
    "constructs": ("src.constructs",),
    "validation": ("src.validation",),
    "structure": ("src.structure",),
    "pca": ("src.pca",),
    "revision": ("src.revision", str(ROOT), str(OUTPUT / "revision")),
    "revision-extra": ("src.revision_extra", str(ROOT), str(OUTPUT / "revision")),
    "revision-infrastructure": (
        "src.revision_infrastructure",
        str(ROOT),
        str(OUTPUT / "revision"),
        str(ROOT / "data/context/pii_table19_infrastructure_components.csv"),
    ),
    "figures": ("src.figures",),
    "verify": ("src.data_checks", "--verify"),
    "tables": ("src.export_tables",),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", *STAGES],
        default="all",
        help="Default: all stages, using the full published resampling counts.",
    )
    args = parser.parse_args()
    logs = OUTPUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"PYTHONUTF8": "1", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"})
    # Tiny matrices run faster and more predictably without BLAS oversubscription.
    for variable in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        env[variable] = "1"
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    records = []
    record_path = logs / (
        "run_all.json" if args.stage == "all" else f"run_{args.stage}.json"
    )
    for stage in stages:
        command = [sys.executable, "-m", *STAGES[stage]]
        start = time.monotonic()
        log_path = logs / f"{stage}.log"
        print(f"Running {stage}; log: {log_path.relative_to(ROOT)}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        records.append(
            {
                "stage": stage,
                "returncode": result.returncode,
                "seconds": round(time.monotonic() - start, 2),
            }
        )
        record_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        if result.returncode:
            print(log_path.read_text(encoding="utf-8")[-6000:], file=sys.stderr)
            raise SystemExit(result.returncode)
        print(f"Completed {stage} ({records[-1]['seconds']} s)", flush=True)
    print("Results saved in outputs/.", flush=True)


if __name__ == "__main__":
    main()
