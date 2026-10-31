"""Learn the P0/LLM arbiter (resources/arbiter.json) from a train llm_first run.

Only a train run qualifies: held-out answers never teach the arbiter.

    python demo_lab/scripts/learn_arbiter.py                 # newest pipeline-train-llm_first run
    python demo_lab/scripts/learn_arbiter.py --run <run folder>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.guard.arbiter import ARBITER_PATH, MIN_DISAGREEMENTS, Arbiter  # noqa: E402
from demo_lab.paths import RUNS_DIR  # noqa: E402


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--run", type=Path, default=None)
    options = args.parse_args()
    runs = sorted(RUNS_DIR.glob("pipeline-train-llm_first-*/trace.jsonl"), key=lambda p: p.stat().st_mtime)
    run = options.run or (runs[-1].parent if runs else None)
    if run is None:
        raise SystemExit("no train llm_first run found; run run_pipeline.py --split train --policy llm_first first")
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    if report.get("split") != "train" or report.get("policy") != "llm_first":
        raise SystemExit(f"{run.name} is not a train llm_first run")
    rows = [json.loads(line) for line in (run / "trace.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    arbiter = Arbiter.learn(rows)
    arbiter.save(ARBITER_PATH)
    kept = [k for k, (p0, llm, neither) in arbiter.table.items() if p0 + llm + neither >= MIN_DISAGREEMENTS and p0 > llm]
    print(f"{sum(map(sum, arbiter.table.values()))} disagreements, P0 kept for {len(kept)} signatures "
          f"({run.name}) -> {ARBITER_PATH}")
    for key in kept:
        print("  ", key, arbiter.table[key])


if __name__ == "__main__":
    main()
