"""How well ingestion survives shop files written differently, measured on train shops only.

Each train shop is copied with one perturbation at a time, the kind of variation an
unseen shop brings (the private test, or any new shop):

    renamed      attribute columns get unusual names; the README still describes them
    undescribed  the same renames with their README descriptions removed
    reworded     attribute columns get opaque names ("Cột 1") and the README describes them in
                 words the rules do not read ("Khách trả tiền bằng cách nào")
    duplicated   some sales lines repeated inside their order (export error, §8)
    first_row    order fields written on the first line of each order only (§8)
    dates        sale dates mixed: dd/mm/yyyy, "d thg m yyyy", Excel serial numbers
    money        line amounts mixed: "25.000đ", "25k", "1tr250"
    amount_first an order-total column ("Tổng tiền đơn") inserted before every other column
    ids_renamed  order id and status columns renamed ("Bill", "Tiến độ"); the README still describes them
    status_notes no status column: cancelled and returned orders are written in a notes column only
    fee_rows     lines that are no item ("Phí ship") added after some orders, as the README says

The copy is loaded like any shop and compared with the original: revenue and order
counts per month, cancelled orders, and revenue per channel, payment method,
customer group, product group and staff. A perturbation passes when every figure is
unchanged. Columns are found through the README descriptions, so no shop is special.
Only train shops are read; copies go under .cache/ and are never committed.

    python src/datamate/cli/robustness.py                       # train-split shops, every perturbation
    python src/datamate/cli/robustness.py --shops biz_105 biz_118 --perturb renamed first_row
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from datamate.engine_core.ingestion import parse_numeric  # noqa: E402

from datamate.engine.plan_context import build_sales_context  # noqa: E402
from datamate.ingest.shop_readme import load_shop_readme  # noqa: E402
from datamate.ingest.workspace import load_lab_workspace  # noqa: E402
from datamate.paths import RUNS_DIR, TRAIN_DIR  # noqa: E402
from datamate.question.normalizer import fold  # noqa: E402
from datamate.runlog import current, logged_run  # noqa: E402

PERTURBATIONS = ("renamed", "undescribed", "reworded", "duplicated", "first_row", "dates", "money",
                 "amount_first", "ids_renamed", "status_notes", "fee_rows")
OUT_DIR = RUNS_DIR / "robustness"
# README description -> the unusual header a renamed copy uses.
RENAMES = {
    r"\bkênh\b": "Đặt qua",
    r"hình thức thanh toán|phương thức thanh toán": "Trả kiểu",
    r"nhóm khách|loại khách": "Hạng KH",
    r"nhân viên|người bán|thu ngân": "Người phụ trách",
    r"nhóm hàng|loại hàng": "Phân nhóm",
}
# README description -> words no rule reads (ingest/attributes.DESCRIBED, canonical_views.role_for).
REWORDS = {
    r"\bkênh\b": "Khách tìm tới và đặt qua đâu",
    r"hình thức thanh toán|phương thức thanh toán": "Khách trả tiền bằng cách nào",
    r"nhóm khách|loại khách": "Khách thuộc diện nào",
    r"nhân viên|người bán|thu ngân": "Ai đứng quầy ghi đơn này",
    r"nhóm hàng|loại hàng": "Món này thuộc dòng gì",
}
ORDER_FIELDS = r"^ngày bán|trạng thái|tên khách|mã khách|\bkênh\b|hình thức thanh toán|nhóm khách|nhân viên"
SALE_DATE = r"^ngày bán"
LINE_AMOUNT = r"^thành tiền"
ORDER_ID = r"^mã đơn"
STATUS = r"^trạng thái đơn"
ITEM_NAME = r"^tên hàng"
TOTAL_HEADER, NOTES_HEADER, FEE = "Tổng tiền đơn", "Ghi chú đơn", "Phí ship"
ATTRIBUTES = ("channel", "payment", "customer_group", "category", "staff")


def _sections(shop_dir: Path):
    readme = load_shop_readme(shop_dir)
    return (readme.sections if readme else []), (shop_dir / "README.md").read_text(encoding="utf-8")


def _opaque(section) -> dict[str, str]:
    """Header -> "Cột <k>" for the attribute columns REWORDS rewrites."""
    headers = [h for h, d in section.columns.items() if any(re.search(p, d.strip().lower()) for p in REWORDS)]
    return {h: f"Cột {k}" for k, h in enumerate(headers, 1)}


def _headers(section, pattern: str) -> list[str]:
    return [h for h, d in section.columns.items() if re.search(pattern, d.strip().lower())]


def _read(path: Path) -> dict[str, pd.DataFrame]:
    if path.suffix == ".csv":
        return {"": pd.read_csv(path, header=None, dtype=object)}
    return pd.read_excel(path, sheet_name=None, header=None, dtype=object)


def _write(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    if path.suffix == ".csv":
        sheets[""].to_csv(path, header=False, index=False)
        return
    with pd.ExcelWriter(path) as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, header=False, index=False)


def _header_row(frame: pd.DataFrame, headers: list[str]) -> int | None:
    """The row (among the first ten) that holds most of the section's headers."""
    best, hits = None, 1
    for row in range(min(10, len(frame))):
        found = sum(str(v).strip() in headers for v in frame.iloc[row])
        if found > hits:
            best, hits = row, found
    return best


def _perturb_frame(frame: pd.DataFrame, section, kind: str, rng: random.Random) -> pd.DataFrame:
    headers = list(section.columns)
    row = _header_row(frame, headers)
    if row is None:
        return frame
    names = [str(v).strip() for v in frame.iloc[row]]
    col = lambda pattern: [i for i, n in enumerate(names) if n in _headers(section, pattern)]
    body = frame.iloc[row + 1:].copy()
    data = body.notna().sum(axis=1) >= max(2, len([n for n in names if n and n != "nan"]) // 2)
    if kind in ("renamed", "undescribed"):
        for pattern, new in RENAMES.items():
            for i in col(pattern):
                frame.iat[row, i] = new
        return frame
    if kind == "reworded":
        for header, new in _opaque(section).items():
            for i in [i for i, n in enumerate(names) if n == header]:
                frame.iat[row, i] = new
        return frame
    if kind == "dates":
        for i in col(SALE_DATE):
            for r in body.index[data]:
                day = pd.to_datetime(str(frame.at[r, i])[:10], dayfirst=not re.match(r"\d{4}-", str(frame.at[r, i])), errors="coerce")
                if pd.notna(day):
                    frame.at[r, i] = rng.choice([day.strftime("%d/%m/%Y"), f"{day.day} thg {day.month} {day.year}",
                                                 (day - pd.Timestamp("1899-12-30")).days])
        return frame
    if kind == "money":
        for i in col(LINE_AMOUNT):
            for r in body.index[data]:
                value = pd.to_numeric(str(frame.at[r, i]).replace(",", ""), errors="coerce")
                if pd.notna(value) and value == int(value) and value % 1000 == 0 and value > 0:
                    v = int(value)
                    styles = [f"{v:,}đ".replace(",", "."), f"{v // 1000}k"]
                    if v >= 1_000_000 and (v % 1_000_000) % 1000 == 0:
                        styles.append(f"{v // 1_000_000}tr{(v % 1_000_000) // 1000:03d}")
                    frame.at[r, i] = rng.choice(styles)
        return frame
    ids = col(ORDER_ID)
    if not ids:
        return frame
    order = frame.loc[body.index[data], ids[0]]
    if kind == "ids_renamed":
        frame.iat[row, ids[0]] = "Bill"
        for i in col(STATUS):
            frame.iat[row, i] = "Tiến độ"
        return frame
    if kind == "status_notes":
        for i in col(STATUS):
            text = frame.loc[body.index[data], i].map(lambda v: fold(str(v)) if pd.notna(v) else "")
            event = text.str.contains(r"huy|cancel|khong giao|tra|hoan hang|hoan tra|return|refund") & ~text.str.contains(r"hoan thanh")
            frame.loc[body.index[data][~event.values], i] = None
            frame.iat[row, i] = NOTES_HEADER
        return frame
    if kind == "amount_first":
        amounts = col(LINE_AMOUNT)
        if not amounts:
            return frame
        value = frame.loc[body.index[data], amounts[0]].map(parse_numeric)
        total = value.groupby(order.values).transform("sum")
        column = pd.Series(None, index=frame.index, dtype=object)
        column.iloc[row] = TOTAL_HEADER
        # an order whose amount cells do not read as numbers gets no total, as a shop would leave it
        column.loc[total.index] = total.map(lambda v: int(round(v)) if pd.notna(v) else None).astype(object)
        out = pd.concat([column.rename("__total"), frame], axis=1)
        out.columns = range(out.shape[1])
        return out
    if kind == "fee_rows":
        names, amounts = col(ITEM_NAME), col(LINE_AMOUNT)
        if not names or not amounts:
            return frame
        last = order.index[order.ne(order.shift(-1)) & order.notna()]
        picks = [r for r in last if rng.random() < 0.1]
        rows = []
        for r in picks:
            fee = pd.Series(None, index=frame.columns, dtype=object)
            fee[ids[0]], fee[names[0]], fee[amounts[0]] = frame.at[r, ids[0]], FEE, 15000
            rows.append(fee.rename(r + 0.5))
        out = pd.concat([frame, pd.DataFrame(rows)]).sort_index(kind="stable")
        return out.reset_index(drop=True)
    if kind == "first_row":
        later = order.index[order.eq(order.shift()) & order.notna()]
        for i in col(ORDER_FIELDS):
            frame.loc[later, i] = None
        return frame
    if kind == "duplicated":
        picks = [r for r in order.index if rng.random() < 0.02]
        top, rest = frame.loc[:row], frame.loc[row + 1:]
        extra = rest.loc[picks]
        merged = pd.concat([rest, extra]).sort_index(kind="stable")
        return pd.concat([top, merged], ignore_index=True)
    return frame


def build_copy(shop: str, kind: str, seed: int = 20261102) -> Path:
    """A perturbed copy of a train shop; returns its data folder."""
    source = TRAIN_DIR / "data" / shop
    target_root = OUT_DIR / kind / "data"
    target = target_root / shop
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    sections, readme_text = _sections(source)
    rng = random.Random(seed)
    for section in sections:
        path = target / section.file_name
        if not path.exists() or path.suffix not in (".csv", ".xlsx"):
            continue
        sheets = _read(path)
        for name in sheets:
            if section.sheet is None or name == section.sheet:
                sheets[name] = _perturb_frame(sheets[name], section, kind, rng)
        _write(path, sheets)
        if kind == "undescribed":
            for header, description in section.columns.items():
                if any(re.search(p, description.lower()) for p in RENAMES):
                    readme_text = readme_text.replace(f"- **{header}**: {description}\n", "")
        elif kind == "ids_renamed":
            for header, description in section.columns.items():
                if re.search(ORDER_ID, description.lower()):
                    readme_text = readme_text.replace(f"- **{header}**:", "- **Bill**:")
                elif re.search(STATUS, description.lower()):
                    readme_text = readme_text.replace(f"- **{header}**:", "- **Tiến độ**:")
        elif kind == "status_notes":
            for header, description in section.columns.items():
                if re.search(STATUS, description.lower()):
                    readme_text = readme_text.replace(f"- **{header}**: {description}",
                                                      f"- **{NOTES_HEADER}**: ghi chú của đơn; đơn huỷ hoặc trả hàng ghi ở đây, không có cột trạng thái riêng")
        elif kind == "amount_first" and _headers(section, LINE_AMOUNT) and _headers(section, ORDER_ID):
            head = f"## Cột trong `{section.file_name}`" + (f", sheet `{section.sheet}`" if section.sheet else "")
            readme_text = readme_text.replace(head + "\n", head + f"\n- **{TOTAL_HEADER}**: tổng tiền của cả đơn\n", 1)
        elif kind == "fee_rows":
            for header, description in section.columns.items():
                if re.search(ITEM_NAME, description.lower()):
                    readme_text = readme_text.replace(f"- **{header}**: {description}",
                                                      f"- **{header}**: {description}; dòng không phải hàng ghi {FEE} (phí giao hàng của đơn)")
        elif kind == "reworded":
            opaque = _opaque(section)
            for header, description in section.columns.items():
                if header in opaque:
                    words = next(w for p, w in REWORDS.items() if re.search(p, description.lower()))
                    readme_text = readme_text.replace(f"- **{header}**: {description}", f"- **{opaque[header]}**: {words}", 1)
        elif kind == "renamed":
            for header, description in section.columns.items():
                for pattern, new in RENAMES.items():
                    if re.search(pattern, description.lower()):
                        readme_text = readme_text.replace(f"- **{header}**:", f"- **{new}**:")
    (target / "README.md").write_text(readme_text, encoding="utf-8")
    return target_root


def figures(shop: str, data_dir: Path) -> dict[str, float]:
    """Revenue and counts the rulebook engine would compute from the shop's sales lines."""
    lines = build_sales_context(load_lab_workspace(shop, data_dir)).lines
    valid = lines[lines["order_valid"]]
    out = {f"revenue {m}": round(v) for m, v in valid.groupby("month")["amount"].sum().items()}
    out.update({f"orders {m}": v for m, v in valid.groupby("month")["order_id"].nunique().items()})
    out["cancelled"] = lines.loc[lines["order_cancelled"], "order_id"].nunique()
    for attribute in ATTRIBUTES:
        labels = valid[attribute].fillna("").astype(str).map(fold)
        if (labels != "").any():
            for label, value in valid.groupby(labels)["amount"].sum().items():
                out[f"{attribute} {label or '-'}"] = round(value)
    return out


@logged_run("robustness")
def main() -> None:
    warnings.filterwarnings("ignore")
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--shops", nargs="*", default=None, help="train shops (default: the train split)")
    args.add_argument("--perturb", nargs="*", default=list(PERTURBATIONS), choices=PERTURBATIONS)
    options = args.parse_args()
    manifest = json.loads((RUNS_DIR / "p0" / "labeled_split" / "manifest.json").read_text(encoding="utf-8"))
    shops = options.shops or manifest["train_businesses"]
    report = {}
    for shop in shops:
        if not any((TRAIN_DIR / "data" / shop).glob("*.xls*")) and not any((TRAIN_DIR / "data" / shop).glob("*.csv")):
            continue  # a POS database: nothing to rewrite
        base = figures(shop, TRAIN_DIR / "data")
        for kind in options.perturb:
            try:
                got = figures(shop, build_copy(shop, kind))
            except Exception as exc:  # a copy that does not load is a failure, not a crash
                report[f"{shop} {kind}"] = {"error": repr(exc)[:200]}
                print(f"{shop:8} {kind:12} ERROR {exc!r}"[:160], flush=True)
                continue
            diff = {k: (base.get(k), got.get(k)) for k in set(base) | set(got) if base.get(k) != got.get(k)}
            report[f"{shop} {kind}"] = {"changed": len(diff), "of": len(base), "examples": dict(list(sorted(diff.items()))[:6])}
            print(f"{shop:8} {kind:12} {'ok' if not diff else f'{len(diff)}/{len(base)} figures changed'}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    failed = [k for k, v in report.items() if v.get("changed") or v.get("error")]
    run = current()
    if run is not None:
        for pair, result in report.items():
            run.event("perturbation", pair=pair, **result)
        run.metric(pairs=len(report), unchanged=len(report) - len(failed), failed=failed)
    print(f"{len(report) - len(failed)}/{len(report)} shop x perturbation pairs unchanged -> {OUT_DIR / 'report.json'}")


if __name__ == "__main__":
    main()
