"""Tables and report views for the optional R0 price-impact diagnostic."""

from __future__ import annotations

from collections import Counter
import json

import pandas as pd


PRICE_IMPACT_TABLES = ("price_impact_windows", "weak_price_impact_windows", "price_impact_summary")
GROUP_FIELDS = ("batch", "dataset", "dataset_identity", "backend", "model_id",
                "diurnal_blend_alpha", "validation_bias", "validation_days", "forecast_origin", "zone_id", "forecaster_id")
STATUSES = ("original_medium", "entered_medium", "crossed_medium", "weak_price_impact", "unknown")
SUMMARY_FIELDS = (*GROUP_FIELDS, "window_count", *(f"{status}_count" for status in STATUSES),
                  "determined_non_medium_count", "weak_price_impact_pct")
WINDOW_FIELDS = (*GROUP_FIELDS, "forecaster_dir", "price_unit", "window_start", "window_end",
                 "original_hourly_prices", "historical_max_energy_price", "historical_price_source",
                 "historical_price_error", "original_load_kwh", "original_stress",
                 "medium_lower_kwh", "medium_upper_kwh", "original_gap_kwh", "status", "reason")
CANDIDATE_FIELDS = ("tier", "price", "status", "reason", "forecast_load_kwh", "load_change_kwh", "stress", "gap_kwh",
                    "reused_tier")


def build_price_impact_tables(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[tuple, Counter] = {}
    for row in rows:
        key = tuple(row.get(field) for field in GROUP_FIELDS)
        groups.setdefault(key, Counter())[row["status"]] += 1
    summary = []
    for key, counts in groups.items():
        determined = counts["entered_medium"] + counts["crossed_medium"] + counts["weak_price_impact"]
        summary.append({
            **dict(zip(GROUP_FIELDS, key)), "window_count": sum(counts.values()),
            **{f"{status}_count": counts[status] for status in STATUSES},
            "determined_non_medium_count": determined,
            "weak_price_impact_pct": 100 * counts["weak_price_impact"] / determined if determined else None,
        })
    return {"price_impact_windows": rows,
            "weak_price_impact_windows": [row for row in rows if row["status"] == "weak_price_impact"],
            "price_impact_summary": summary}


def price_impact_csv_frame(name: str, rows: list[dict]) -> pd.DataFrame:
    if name == "price_impact_summary":
        return pd.DataFrame(rows, columns=SUMMARY_FIELDS)
    # One window per row. Expose both quotes as ordinary sortable CSV columns.
    quote_columns = [f"quote_{i}_{field}" for i in (1, 2) for field in CANDIDATE_FIELDS]
    records = []
    for row in rows:
        record = {key: value for key, value in row.items() if key != "candidates"}
        for i, quote in enumerate(row["candidates"], start=1):
            record.update({f"quote_{i}_{field}": quote.get(field) for field in CANDIDATE_FIELDS})
        records.append({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                        if isinstance(value, (dict, list)) else value for key, value in record.items()})
    frame = pd.DataFrame(records)
    columns = list(dict.fromkeys([*WINDOW_FIELDS, *quote_columns, *frame.columns]))
    return frame.reindex(columns=columns)


def render_price_impact_section(tables: dict, markdown_table) -> list[str]:
    view = []
    for row in tables["price_impact_summary"]:
        pct = row["weak_price_impact_pct"]
        view.append({"批次": row["batch"], "数据集": row["dataset"], "模型": row["backend"],
                     "模型 ID": row["model_id"], "预测产物": (row["forecaster_id"] or "")[:12] or None,
                     "混合权重": row["diurnal_blend_alpha"],
                     "偏差校正": row["validation_bias"], "校正天数": row["validation_days"],
                     "起点": row["forecast_origin"], "区域": row["zone_id"], "窗口数": row["window_count"],
                     "原本 Medium": row["original_medium_count"], "进入": row["entered_medium_count"],
                     "跨过": row["crossed_medium_count"], "价格影响微弱": row["weak_price_impact_count"],
                     "无法判定": row["unknown_count"], "已判定非 Medium": row["determined_non_medium_count"],
                     "微弱窗口占比": f"{pct:.2f}%" if pct is not None else None})
    return ["## R0 逐窗口极端电价测试",
            "H 为本区域预测起点前的最高有效小时电价。低负荷窗口试 0 和 0.01H，高负荷窗口试 H 和 2H。"
            "每次只替换目标窗口的三小时电价，按冻结预测模型给出的窗口总 kWh 判级。",
            markdown_table(view),
            "价格影响微弱表示已完成的适用报价均未使预测负荷进入或跨过 Medium。"
            "占比分母为进入、跨过与微弱三类窗口之和。原本 Medium 和无法判定的窗口分别计数。"
            "两档负荷变化量与未判定原因见 price_impact_windows.csv，微弱窗口见 weak_price_impact_windows.csv。"]
