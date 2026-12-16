from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.results.price_range import PRICE_RANGE_TABLES

EXPERIMENT_TABLES = (
    "forecast_metrics", "price_comparison_summary", "rationale_trace",
    "explainability_review_packet", "agent_attempt_usage", "agent_step_token_usage",
    "control_attempt_trace",
)
GROUP_COLUMNS = ["backend", "agent_mode", "diurnal_blend_alpha", "validation_bias", "validation_days"]
STAT_COLUMNS = ["metric", "n", "mean", "std", "sem", "min", "max"]
SUMMARY_COLUMNS = [*GROUP_COLUMNS, *STAT_COLUMNS]
SUMMARY_METRICS = {
    "forecast_metrics": ("forecast", [
        "MAE", "RMSE", "MAPE_pct", "RAE", "WAPE_pct", "stress_accuracy", "miss_stress_rate",
    ]),
    "price_comparison_summary": ("price", [
        "price_accuracy", "avg_predicted_minus_baseline_energy_price", "avg_predicted_vs_baseline_pct",
    ]),
    "rationale_trace": ("rationale", ["stress_accuracy", "miss_stress_rate", "final_price_shift_pct"]),
}


class ExperimentTables:
    """Collect one complete run at a time and write dataset-level reports."""

    def __init__(self, directory: Path, *, include_price_ranges: bool):
        self.directory = directory
        names = EXPERIMENT_TABLES + (PRICE_RANGE_TABLES if include_price_ranges else ())
        self.frames: dict[str, list[pd.DataFrame]] = {name: [] for name in names}

    def collect(self, outputs: dict[str, Path], metadata: dict[str, Any]) -> None:
        # A broken CSV must not leave a failed run in just some of the summaries.
        pending = {}
        for name in self.frames:
            path = outputs.get(f"{name}_csv")
            if path is not None and path.exists():
                pending[name] = _read_run_table(path, metadata)
        for name, frame in pending.items():
            self.frames[name].append(frame)

    def write(self) -> dict[str, Path]:
        paths = {}
        summaries = {}
        for name, frames in self.frames.items():
            path = self.directory / f"experiment_{name}.csv"
            paths[f"experiment_{name}_csv"] = path
            frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            frames.clear()
            frame.to_csv(path, index=False)
            if name in SUMMARY_METRICS:
                label, metrics = SUMMARY_METRICS[name]
                summaries[label] = _numeric_summary(frame, metrics)

        summaries["decision_quality"] = _decision_summary(summaries["price"], summaries["rationale"])
        for label, summary in summaries.items():
            path = self.directory / f"experiment_{label}_summary.csv"
            paths[f"experiment_{label}_summary_csv"] = path
            summary.to_csv(path, index=False)
        return paths


def _read_run_table(path: Path, metadata: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"zone_id": str})
    insert_at = 0
    for column, value in metadata.items():
        if column in frame.columns:
            frame[column] = value
        else:
            frame.insert(insert_at, column, value)
            insert_at += 1
    return frame


def _numeric_summary(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    groups = [column for column in GROUP_COLUMNS if column in frame.columns]
    rows = []
    grouped = frame.groupby(groups, dropna=False) if groups else [((), frame)]
    for key, group in grouped:
        key_values = key if isinstance(key, tuple) else (key,)
        group_meta = dict(zip(groups, key_values))
        for metric in metrics:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            rows.append(
                {
                    **group_meta,
                    "metric": metric,
                    "n": int(len(values)),
                    "mean": round(float(values.mean()), 6),
                    "std": round(std, 6),
                    "sem": round(std / (len(values) ** 0.5), 6) if len(values) > 1 else 0.0,
                    "min": round(float(values.min()), 6),
                    "max": round(float(values.max()), 6),
                }
            )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=SUMMARY_COLUMNS)


def _decision_summary(prices: pd.DataFrame, rationales: pd.DataFrame) -> pd.DataFrame:
    # Both families already have one row per group and metric.
    parts = []
    for frame, family in ((prices, "price_decision"), (rationales, "stress_and_price_trace")):
        if not frame.empty:
            part = frame.copy()
            part.insert(part.columns.get_loc("metric"), "metric_family", family)
            parts.append(part)
    if not parts:
        return pd.DataFrame(columns=[*GROUP_COLUMNS, "metric_family", *STAT_COLUMNS])
    result = pd.concat(parts, ignore_index=True)
    keys = [key for key in GROUP_COLUMNS if key in result.columns]
    return result.sort_values([*keys, "metric_family", "metric"])
