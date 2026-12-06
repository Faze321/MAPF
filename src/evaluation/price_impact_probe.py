"""Test absolute electricity prices in one R0 window at a time with a frozen forecaster."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.control.numbers import optional_float
from src.control.policy import MEDIUM_STRESS, STRESS_LEVELS, medium_gap_kwh, medium_load_bounds
from src.control.windows import classify_load_stress


def unavailable_windows(context: dict, reason: str) -> list[dict]:
    """Keep identifiable saved R0 windows visible even when their bundle cannot be replayed."""
    prices = {}
    for hour in context.get("hourly_forecast") or []:
        if isinstance(hour, dict):
            time = pd.to_datetime(hour.get("time"), errors="coerce")
            if isinstance(time, pd.Timestamp) and pd.notna(time):
                prices[time] = None if time in prices else optional_float(hour.get("e_price"))
    rows = []
    for window in context.get("pricing_windows_3h") or []:
        if not isinstance(window, dict):
            continue
        start, end = window.get("window_start"), window.get("window_end")
        hourly_prices = None
        first, last = pd.to_datetime(start, errors="coerce"), pd.to_datetime(end, errors="coerce")
        if prices and isinstance(first, pd.Timestamp) and isinstance(last, pd.Timestamp) and last == first + pd.Timedelta(hours=2):
            values = [prices.get(t) for t in pd.date_range(first, periods=3, freq="h")]
            mean_price = optional_float(window.get("mean_energy_price"))
            if all(p is not None and p >= 0 for p in values) and (
                mean_price is None or np.isclose(np.mean(values), mean_price, atol=1e-4, rtol=1e-6)
            ):
                hourly_prices = values
        bounds = []
        for key in ("load_3h_low_medium_threshold_kwh", "load_3h_medium_high_threshold_kwh"):
            saved = optional_float(window.get(key))
            zone_bound = optional_float(context.get(key))
            if saved is not None and zone_bound is not None and not np.isclose(saved, zone_bound, atol=1e-4, rtol=1e-6):
                break
            bounds.append(saved if saved is not None else zone_bound)
        lower, upper = bounds if len(bounds) == 2 else (None, None)
        if lower is None or upper is None or not 0 <= lower <= upper:
            lower = upper = None
        load = optional_float(window.get("sum_predicted_kwh"))
        if load is not None and load < 0:
            load = None
        rows.append({"window_start": start, "window_end": end, "original_load_kwh": load,
                     "original_stress": window.get("load_stress_level"), "original_hourly_prices": hourly_prices,
                     "historical_max_energy_price": None, "medium_lower_kwh": lower, "medium_upper_kwh": upper,
                     "original_gap_kwh": medium_gap_kwh(load, lower, upper) if load is not None and lower is not None else None,
                     "status": "unknown", "reason": reason, "candidates": []})
    return rows


def _thresholds(context: dict) -> tuple[dict[str, float], tuple[float, float]]:
    minimum = optional_float(context.get("historical_min_load_3h_kwh"))
    maximum = optional_float(context.get("historical_max_load_3h_kwh"))
    if (minimum is None or maximum is None or not 0 <= minimum <= maximum
            or context.get("grid_stress_historical_windows") == 0):
        raise ValueError("missing or invalid historical 3h load range")
    bounds = medium_load_bounds(minimum, maximum)
    # Some saved kWh thresholds have four decimals. Classify with the same range
    # position as the controller so rounding cannot change a label at an edge.
    for key, bound in zip(("load_3h_low_medium_threshold_kwh", "load_3h_medium_high_threshold_kwh"), bounds):
        if key in context:
            saved = optional_float(context[key])
            if saved is None or not np.isclose(saved, bound, atol=1e-4, rtol=1e-6):
                raise ValueError(f"saved threshold disagrees with original load policy: {key}")
    return {"historical_min_load_kwh": minimum, "historical_max_load_kwh": maximum}, bounds


def _hourly_prediction(artifact, schedule: pd.DataFrame) -> pd.Series:
    forecast = artifact.predict(schedule).hourly
    expected = pd.DatetimeIndex(schedule["time"])
    loads = pd.Series(pd.to_numeric(forecast["predicted_load"], errors="raise").to_numpy(dtype=float),
                      index=pd.DatetimeIndex(pd.to_datetime(forecast["timestamp"]))).sort_index()
    if not loads.index.equals(expected) or not np.isfinite(loads).all() or (loads < 0).any():
        raise ValueError("missing, duplicated, or invalid hourly forecast")
    return loads


def _window_probes(artifact, original, times, row, thresholds, bounds):
    prices = np.asarray(row["original_hourly_prices"])
    low = row["original_stress"] in STRESS_LEVELS[:2]
    maximum = row["historical_max_energy_price"]
    if low:
        tiers = (("zero", 0.0), ("near_zero", maximum * 0.01 if maximum is not None else None))
    else:
        tiers = (("historical_max", maximum),
                 ("double_historical_max", optional_float(maximum * 2) if maximum is not None else None))
    tested = {}
    for name, price in tiers:
        if price is not None and price in tested:
            row["candidates"].append({**tested[price], "tier": name, "reused_tier": tested[price]["tier"]})
            continue
        candidate = {"tier": name, "price": price, "status": "inapplicable", "reason": None,
                     "forecast_load_kwh": None, "load_change_kwh": None, "stress": None, "gap_kwh": None}
        if price is None:
            candidate.update(status="unavailable", reason="historical_max_unavailable")
        elif np.all(prices == price):
            candidate["reason"] = "unchanged_price"
        elif (low and np.any(prices < price)) or (not low and np.any(prices > price)):
            candidate["reason"] = "wrong_direction"
        else:
            schedule = original.copy()
            schedule.loc[schedule["time"].isin(times), str(artifact.zone)] = price
            try:
                total = float(_hourly_prediction(artifact, schedule).loc[times].sum())
                if not np.isfinite(total):
                    raise ValueError("nonfinite window forecast")
                candidate.update(status="tested", forecast_load_kwh=total, load_change_kwh=total - row["original_load_kwh"],
                                 stress=classify_load_stress(total, thresholds),
                                 gap_kwh=medium_gap_kwh(total, *bounds))
            except Exception as exc:
                # A failing backend on one price must not suppress another possible witness.
                candidate.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        tested[price] = candidate
        row["candidates"].append(candidate)

    outcomes = [candidate["stress"] for candidate in tested.values() if candidate["status"] == "tested"]
    if MEDIUM_STRESS in outcomes:
        row.update(status="entered_medium", reason=None)
    elif any(stress in (STRESS_LEVELS[3:] if low else STRESS_LEVELS[:2]) for stress in outcomes):
        row.update(status="crossed_medium", reason=None)
    elif any(candidate["status"] in {"unavailable", "failed"} for candidate in tested.values()):
        row["reason"] = "incomplete_probes"
    elif outcomes:
        row.update(status="weak_price_impact", reason=None)
    else:
        row["reason"] = "no_applicable_price"


def probe_windows(artifact: Any, context: dict, historical_max_price: float | None) -> list[dict]:
    rows = unavailable_windows(context, "baseline_unavailable")
    if not rows:
        return rows
    maximum = optional_float(historical_max_price)
    if maximum is not None and maximum < 0:
        maximum = None
    for row in rows:
        row["historical_max_energy_price"] = maximum
    try:
        thresholds, bounds = _thresholds(context)
        zone = str(artifact.zone)
        original = pd.DataFrame(artifact.known_future)[["time", "e_price"]].rename(columns={"e_price": zone})
        original["time"] = pd.to_datetime(original["time"])
        original = original.sort_values("time").reset_index(drop=True)
        original[zone] = pd.to_numeric(original[zone], errors="raise").astype(float)
        hours = pd.DatetimeIndex(original["time"])
        if (hours.empty or hours.hasnans or not hours.equals(pd.date_range(hours[0], periods=len(hours), freq="h"))
                or not np.isfinite(original[zone]).all() or (original[zone] < 0).any()):
            raise ValueError("invalid or incomplete R0 hourly prices")
        baseline = _hourly_prediction(artifact, original)
        saved_hourly = pd.DataFrame(context.get("hourly_forecast") or [])
        if not saved_hourly.empty:
            saved_hourly = saved_hourly.set_index(pd.to_datetime(saved_hourly["time"])).sort_index()
            if not saved_hourly.index.equals(hours) or not np.allclose(
                saved_hourly["predicted_kwh"].to_numpy(dtype=float), baseline, atol=1e-4, rtol=1e-6
            ):
                raise ValueError("frozen forecast did not reproduce saved R0 hourly loads")
            if "e_price" in saved_hourly and not np.allclose(
                saved_hourly["e_price"].to_numpy(dtype=float), original[zone], atol=1e-4, rtol=1e-6
            ):
                raise ValueError("frozen forecast has different R0 hourly prices")
        windows = []
        if len(rows) != (len(hours) + 2) // 3:
            raise ValueError("saved R0 window count differs from forecast horizon")
        for i, row in enumerate(rows):
            window_slice = slice(3 * i, 3 * i + 3)
            times = hours[window_slice]
            if times[0] != pd.Timestamp(row["window_start"]) or times[-1] != pd.Timestamp(row["window_end"]):
                raise ValueError(f"saved R0 timestamps differ at {row['window_start']}")
            total = float(baseline.loc[times].sum())
            saved_load = row["original_load_kwh"]
            if (saved_load is None or not np.isclose(total, saved_load, atol=1e-4, rtol=1e-6)
                    or classify_load_stress(total, thresholds) != row["original_stress"]):
                raise ValueError(f"frozen forecast did not reproduce saved R0 at {row['window_start']}")
            row.update(original_hourly_prices=original[zone].iloc[window_slice].tolist(),
                       medium_lower_kwh=bounds[0], medium_upper_kwh=bounds[1],
                       original_gap_kwh=medium_gap_kwh(saved_load, *bounds))
            windows.append(times)
    except Exception as exc:
        for row in rows:
            row["reason"] = f"baseline_unavailable: {type(exc).__name__}: {exc}"
        return rows

    for times, row in zip(windows, rows, strict=True):
        if len(times) != 3:
            row["reason"] = "incomplete_3h_window"
        elif row["original_stress"] == MEDIUM_STRESS:
            row.update(status="original_medium", reason=None)
        else:
            _window_probes(artifact, original, times, row, thresholds, bounds)
    return rows
