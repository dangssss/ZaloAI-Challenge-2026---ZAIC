"""Run P0 (lab planner) on a split and keep its per-question records.

On the train split it writes the records and learns the router's trust table
(resources/p0_trust.json) from them. On held-out splits only the aggregate
metrics are written.

    python demo_lab/scripts/p0_records.py --split train
    python demo_lab/scripts/p0_records.py --split train --keep-known   # add new solvers only

--keep-known keeps every signature the current table has and adds only the new ones
(e.g. solvers from a merge): relearning the known signatures has lowered held-out scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.evaluation.runs import SPLITS, LabConfig, evaluate_planner, load_split, split_by_shop, write_json  # noqa: E402
from demo_lab.guard.router import TRUST_PATH, TrustTable  # noqa: E402
from demo_lab.runlog import current, logged_run  # noqa: E402

OUT_DIR = ROOT / ".cache/datamate_lab/p0"


@logged_run("p0_records")
def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--split", default="train", choices=["train", *SPLITS])
    args.add_argument("--keep-known", action="store_true", help="add new signatures, keep the known ones")
    options = args.parse_args()
    config = LabConfig(root=ROOT, run_dir=OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not config.split_dir.exists():  # the same seed always gives the same split; reuse it
        split_by_shop(config)
    questions, truths = load_split(config, options.split)
    result = evaluate_planner(config, questions, truths, use_view_solvers=True, normalize_questions=True)
    print(options.split, result["metrics"]["PA"], result["metrics"]["Correct"], result["metrics"]["Incorrect"])
    current().metric(split=options.split, **{k: result["metrics"][k] for k in ("PA", "Correct", "Incorrect")})
    if options.split in SPLITS:
        write_json(OUT_DIR / f"{options.split}_metrics.json", {k: v for k, v in result.items() if k != "records"})
        return
    with (OUT_DIR / f"{options.split}_records.jsonl").open("w", encoding="utf-8") as stream:
        for record in result["records"]:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    table = TrustTable.learn(result["records"])
    if options.keep_known and TRUST_PATH.exists():
        known = TrustTable.load(TRUST_PATH)
        added = {k: v for k, v in table.table.items() if k not in known.table}
        for key, trust in sorted(added.items()):
            print(f"   + {key} {trust.correct}/{trust.answered}")
        table = TrustTable({**known.table, **added}, known.prior)
    table.save(TRUST_PATH)
    print("trust table ->", TRUST_PATH)


if __name__ == "__main__":
    main()
