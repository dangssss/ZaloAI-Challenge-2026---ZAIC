"""Run P0 (lab planner) on a split and keep its per-question records.

On the train split it writes the records and learns the router's trust table
(resources/p0_trust.json) from them. On held-out splits only the aggregate
metrics are written.

    python training_code/data_generation/p0_records.py --split train
    python training_code/data_generation/p0_records.py --split train --keep-known   # add new solvers only

--keep-known keeps every signature the current table trusts on enough answers
(MIN_SUPPORT) and relearns the rest: new signatures (solvers from a merge) and the
thin ones, which the router never trusted. Relearning the known signatures has
lowered held-out scores.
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

from demo_lab.evaluation.runs import SPLITS, LabConfig, evaluate_planner, load_split, split_by_shop, write_json  # noqa: E402
from demo_lab.guard.router import MIN_SUPPORT, TRUST_PATH, TrustTable  # noqa: E402
from demo_lab.runlog import current, logged_run  # noqa: E402

OUT_DIR = ROOT / ".cache/datamate_lab/p0"


@logged_run("p0_records")
def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--split", default="train", choices=["train", *SPLITS])
    args.add_argument("--keep-known", action="store_true",
                      help="keep the signatures known on enough answers, relearn the others")
    args.add_argument("--with-synth", action="store_true",
                      help="also learn from P0 records of the synthetic train questions (synth_questions.py --eval-p0 train)")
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
    records = list(result["records"])
    if options.with_synth:
        # rulebook families the train questions lack, on the same train shops (scripts/synth_questions.py)
        from data_generation.synth_questions import UNCERTAIN_FAMILIES
        folder = ROOT / ".cache/datamate_lab/synth/train"
        families = {r["id"]: r["family"] for r in map(json.loads, (folder / "families.jsonl").open(encoding="utf-8"))}
        records += [r for r in map(json.loads, (folder / "p0_records.jsonl").open(encoding="utf-8"))
                    if families.get(r["id"]) not in UNCERTAIN_FAMILIES]
        print("with synthetic train records:", len(records) - len(result["records"]))
    table = TrustTable.learn(records)
    if options.keep_known and options.with_synth and TRUST_PATH.exists():
        # The new evidence leads; a signature the known table holds on enough answers keeps
        # them only where the new records hold it on too few and show no wrong answer
        # (earlier solver versions answered it; the synthetic questions found nothing against it).
        known = TrustTable.load(TRUST_PATH)
        merged = dict(table.table)
        for key, trust in known.table.items():
            fresh = table.table.get(key)
            if trust.answered >= MIN_SUPPORT and (fresh is None or (fresh.answered < MIN_SUPPORT and fresh.correct == fresh.answered)):
                merged[key] = trust
                print(f"   = {key} keeps {trust.correct}/{trust.answered}" + (f" (new {fresh.correct}/{fresh.answered})" if fresh else ""))
        table = TrustTable(merged, table.prior)
    elif options.keep_known and TRUST_PATH.exists():
        known = TrustTable.load(TRUST_PATH)
        kept = {k: v for k, v in known.table.items() if v.answered >= MIN_SUPPORT}
        added = {k: v for k, v in table.table.items() if k not in kept}
        for key, trust in sorted(added.items()):
            before = known.table.get(key)
            was = f" (was {before.correct}/{before.answered})" if before else ""
            print(f"   + {key} {trust.correct}/{trust.answered}{was}")
        thin = {k: v for k, v in known.table.items() if k not in kept and k not in added}
        table = TrustTable({**thin, **kept, **added}, known.prior)
    table.save(TRUST_PATH)
    print("trust table ->", TRUST_PATH)


if __name__ == "__main__":
    main()
