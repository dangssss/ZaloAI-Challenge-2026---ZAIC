"""Keep the verified specs of a train run as parser examples (resources/spec_examples.jsonl).

Only a train run qualifies: held-out answers never become examples.

    python training_code/data_generation/spec_examples.py                 # newest pipeline-train-llm_first run
    python training_code/data_generation/spec_examples.py --run <run folder>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from demo_lab.llm.examples import EXAMPLES_PATH, ExampleStore, verified_examples  # noqa: E402
from demo_lab.paths import RUNS_DIR  # noqa: E402
from demo_lab.runlog import logged_run  # noqa: E402


@logged_run("spec_examples")
def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--run", type=Path, default=None)
    options = args.parse_args()
    runs = sorted(RUNS_DIR.glob("pipeline-train-llm_first-*/trace.jsonl"), key=lambda p: p.stat().st_mtime)
    run = options.run or (runs[-1].parent if runs else None)
    if run is None:
        raise SystemExit("no train llm_first run found; run run_pipeline.py --split train --policy llm_first first")
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    if report.get("split") != "train":
        raise SystemExit(f"{run.name} is a {report.get('split')} run; examples come from train only")
    rows = [json.loads(line) for line in (run / "trace.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    store = ExampleStore(verified_examples(rows))
    store.save(EXAMPLES_PATH)
    shops = len({e["business_id"] for e in store.examples})
    print(f"{len(store.examples)} examples from {shops} shops ({run.name}) -> {EXAMPLES_PATH}")


if __name__ == "__main__":
    main()
