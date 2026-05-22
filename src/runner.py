"""Run V0/V1/V2 N times each, evaluate every clip, write results.csv.

Usage:
  uv run python -m src.runner                       # all 3 versions x 5 runs
  uv run python -m src.runner --versions v0 v2     # only V0 and V2
  uv run python -m src.runner --runs 3              # 3 runs per version
  uv run python -m src.runner --resume              # skip clips already on disk
  uv run python -m src.runner --eval-only           # don't generate; re-eval existing

Each generation failure is logged but does NOT stop the batch. Generation +
eval rows are appended to outputs/results.csv as they complete so partial
progress survives Ctrl-C.
"""
from __future__ import annotations

import argparse
import csv
import time
import traceback
from pathlib import Path
from typing import Callable

from src.config import (
    OUT_V0,
    OUT_V1,
    OUT_V2,
    RESULTS_CSV,
    RUNS_PER_VERSION,
)
from src.evaluate import evaluate
from src.v0_naive import run as run_v0
from src.v1_conditioned import run as run_v1
from src.v2_composite import run as run_v2

VERSIONS: dict[str, tuple[Path, Callable[[Path], Path]]] = {
    "v0": (OUT_V0, run_v0),
    "v1": (OUT_V1, run_v1),
    "v2": (OUT_V2, run_v2),
}

CSV_COLUMNS = [
    "version",
    "run_id",
    "mp4_path",
    "gen_seconds",
    "logo_match_pct",
    "logo_correlation_avg",
    "walking_action",
    "vhs_aesthetic",
    "logo_visible_and_clear",
    "temporal_coherence",
    "rubric_sum",
    "rubric_notes",
    "placement_ok_pct",
    "pass",
    "pass_with_placement",
    "error",
]


def _append_row(row: dict) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    is_new = not RESULTS_CSV.exists()
    full = {col: row.get(col, "") for col in CSV_COLUMNS}
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if is_new:
            w.writeheader()
        w.writerow(full)


def _process_one(
    version: str,
    run_idx: int,
    out_dir: Path,
    gen_fn: Callable[[Path], Path],
    eval_only: bool,
    resume: bool,
) -> dict:
    mp4 = out_dir / f"run_{run_idx:02d}.mp4"
    row: dict = {"version": version, "run_id": run_idx, "mp4_path": str(mp4)}

    try:
        if not eval_only:
            if resume and mp4.exists():
                print(f"  [{version} run_{run_idx:02d}] resume: skipping generation")
                row["gen_seconds"] = ""
            else:
                t0 = time.time()
                print(f"  [{version} run_{run_idx:02d}] generating...")
                gen_fn(mp4)
                row["gen_seconds"] = round(time.time() - t0, 1)
                print(f"  [{version} run_{run_idx:02d}] generated in {row['gen_seconds']}s")

        if not mp4.exists():
            raise FileNotFoundError(f"{mp4} missing (generation may have failed silently)")

        print(f"  [{version} run_{run_idx:02d}] evaluating...")
        eval_result = evaluate(mp4)
        row.update(eval_result)
        verdict = "PASS" if eval_result["pass"] else "FAIL"
        v_place = "PASS" if eval_result.get("pass_with_placement") else "FAIL"
        print(
            f"  [{version} run_{run_idx:02d}] metric:{verdict}  +placement:{v_place}  "
            f"logo_pct={eval_result['logo_match_pct']:.0f}%  "
            f"corr={eval_result['logo_correlation_avg']:.2f}  "
            f"rubric={eval_result['rubric_sum']}/8  "
            f"placement_ok={eval_result['placement_ok_pct']:.0f}%"
        )

    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        print(f"  [{version} run_{run_idx:02d}] ERROR: {row['error']}")
        traceback.print_exc()

    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--versions",
        nargs="+",
        choices=list(VERSIONS.keys()),
        default=list(VERSIONS.keys()),
    )
    parser.add_argument("--runs", type=int, default=RUNS_PER_VERSION)
    parser.add_argument("--resume", action="store_true", help="Skip generation if MP4 already exists")
    parser.add_argument("--eval-only", action="store_true", help="Skip generation entirely; re-eval existing files")
    parser.add_argument("--reset-csv", action="store_true", help="Delete results.csv before starting")
    args = parser.parse_args()

    if args.reset_csv and RESULTS_CSV.exists():
        RESULTS_CSV.unlink()
        print(f"Deleted {RESULTS_CSV}")

    overall_t0 = time.time()
    results: list[dict] = []
    for version in args.versions:
        out_dir, gen_fn = VERSIONS[version]
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {version.upper()} ({args.runs} runs) ===")
        for i in range(1, args.runs + 1):
            row = _process_one(version, i, out_dir, gen_fn, args.eval_only, args.resume)
            _append_row(row)
            results.append(row)

    # Summary
    print(f"\n=== SUMMARY (total {time.time() - overall_t0:.0f}s) ===")
    for version in args.versions:
        rows = [r for r in results if r["version"] == version and "error" not in r]
        if not rows:
            print(f"  {version}: no successful runs")
            continue
        passes = sum(1 for r in rows if r.get("pass"))
        passes_p = sum(1 for r in rows if r.get("pass_with_placement"))
        avg_corr = sum(r.get("logo_correlation_avg", 0) for r in rows) / len(rows)
        avg_place = sum(r.get("placement_ok_pct", 0) for r in rows) / len(rows)
        avg_pct = sum(r.get("logo_match_pct", 0) for r in rows) / len(rows)
        avg_rubric = sum(r.get("rubric_sum", 0) for r in rows) / len(rows)
        print(
            f"  {version}: metric_pass {passes}/{len(rows)}  "
            f"+placement_pass {passes_p}/{len(rows)}  "
            f"avg_logo_pct={avg_pct:.1f}%  "
            f"avg_corr={avg_corr:.2f}  "
            f"avg_rubric={avg_rubric:.1f}/8  "
            f"avg_placement={avg_place:.1f}%"
        )

    print(f"\nResults written to {RESULTS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
