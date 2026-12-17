"""Historical occupancy estimates shared by training, forecasting and control."""

import numpy as np
import pandas as pd


OCCUPANCY_POLICY = "historical_weekday_hour_mean_then_hour_mean_v1"


def occupancy_windows(frame: pd.DataFrame, starts: np.ndarray, history_hours: int, horizon: int) -> np.ndarray:
    """For consecutive hourly windows, look only at [start - history_hours, start)."""
    starts = np.asarray(starts, dtype=np.int64)
    if np.any(starts < history_hours) or np.any(starts > len(frame)):
        raise ValueError("Occupancy estimates require a complete historical window")
    result = np.full((len(starts), horizon), np.nan)
    if "occupancy" not in frame:
        return result
    values = pd.to_numeric(frame["occupancy"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).any():
        return result
    for period in (168, 24):
        # Reduce only the slots still missing. Modulo keeps multi-day horizons
        # anchored at the original start, even beyond the first week.
        rows, steps = np.where(np.isnan(result))
        if not len(rows):
            break
        offsets = steps % period
        totals = np.zeros(len(rows))
        counts = np.zeros(len(rows), dtype=int)
        for lag in range(period, history_hours + period, period):
            relative = offsets - lag
            samples = values[starts[rows] + np.maximum(relative, -history_hours)]
            valid = (relative >= -history_hours) & np.isfinite(samples)
            totals[valid] += samples[valid]
            counts += valid
        valid = counts > 0
        result[rows[valid], steps[valid]] = totals[valid] / counts[valid]
    return result


def historical_occupancy(history: pd.DataFrame, horizon: int) -> np.ndarray:
    return occupancy_windows(history, np.array([len(history)]), len(history), horizon)[0]


def occupancy_columns(columns: list[str], history: pd.DataFrame, enabled: bool) -> list[str]:
    """Optional covariate. Absent sites retain their original feature list and weights."""
    selected = [name for name in columns if name != "occupancy"]
    # An explicit [] remains the univariate model requested by the caller.
    if enabled and columns and "occupancy" in history:
        values = pd.to_numeric(history["occupancy"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if np.isfinite(values).any():
            selected.append("occupancy")
    return selected
