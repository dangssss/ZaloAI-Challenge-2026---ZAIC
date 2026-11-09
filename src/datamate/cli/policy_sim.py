"""Compare routing policies offline on a train trace (see evaluation/policy_sim.py).

    python src/demo_lab/scripts/policy_sim.py .cache/datamate_lab/<run>/trace.jsonl
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo_lab.evaluation.policy_sim import branch_table, load_trace, simulate  # noqa: E402
from demo_lab.guard.router import TrustTable  # noqa: E402
from demo_lab.runlog import logged_run  # noqa: E402


@logged_run("policy_sim")
def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    rows = load_trace(Path(sys.argv[1]))
    print(f"{len(rows)} questions")
    for name, result in simulate(rows, TrustTable.load()).items():
        print(f"{name:10} {result}")
    for key, counts in branch_table(rows).items():
        print(key, dict(counts))


if __name__ == "__main__":
    main()
