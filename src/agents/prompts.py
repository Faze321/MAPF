from __future__ import annotations

import json
from textwrap import dedent
from typing import Any

from src.control.numbers import optional_float
from src.control.policy import MEDIUM_STRESS, STRESS_GUIDE, STRESS_LEVELS, medium_gap_kwh


SYSTEM_MESSAGE = (
    "You are a concise load-management analyst. Use only the provided forecast context. "
    "Return valid JSON only, with no markdown. Provide structured reasoning summaries, not hidden chain-of-thought."
)

# Shared fields must precede role-specific detail for prefix reuse. Only move
# zone constants out of a window when the top-level value is identical.
ZONE_CONSTANTS = (
    "historical_min_load_3h_kwh",
    "historical_max_load_3h_kwh",
    "historical_load_range_3h_kwh",
    "extremely_low_low_threshold_pct",
    "low_medium_threshold_pct",
    "medium_high_threshold_pct",
    "high_extremely_high_threshold_pct",
    "load_3h_extremely_low_low_threshold_kwh",
    "load_3h_low_medium_threshold_kwh",
    "load_3h_medium_high_threshold_kwh",
    "load_3h_high_extremely_high_threshold_kwh",
    "zone_mean_energy_price",
)
SHARED_KEYS = (
    *ZONE_CONSTANTS,
    "forecast_horizon_days", "forecast_horizon_hours", "forecast_origin", "forecast_end",
    "zone_id", "category", "capacity_kw_proxy",
    "pricing_windows_3h", "forecast_total_kwh", "forecast_peak_kwh", "predicted_change_pct",
    "grid_stress_level", "grid_stress_load_range_position_pct", "hourly_averages",
)
ANALYST_KEYS = (
    "selection_reason",
    "history_start",
    "history_end",
    "validation_start",
    "validation_end",
    "backend",
    "peak_capacity_ratio",
    "grid_stress_basis",
    "grid_stress_load_kwh",
    "grid_stress_window_hours",
    "price",
    "weather",
    "occupancy",
    "profile",
    "daily_history_kwh",
    "daily_forecast_kwh",
    "hourly_shape",
    "hourly_forecast",
)


def prompt_json(value: Any) -> str:
    """Canonical object keys across workers, retaining array order and every value."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def context_json(context: dict[str, Any]) -> str:
    """Order shared data first, analyst-only data next and trial feedback last."""
    keys = [key for key in SHARED_KEYS if key in context]
    keys.extend(sorted(context.keys() - SHARED_KEYS - {"retry_feedback"}))
    if "retry_feedback" in context:
        keys.append("retry_feedback")
    return "{" + ",".join(prompt_json(key) + ":" + prompt_json(context[key]) for key in keys) + "}"


def _json_section(label: str, value: Any) -> str:
    return f"\n\n{label}:\n{prompt_json(value)}"


COMMON_TASK = dedent(f"""\
    Objective for the whole price schedule, in strict priority order:
    1. Maximize the number of 3-hour windows in Medium. Only Medium succeeds.
    2. On a tie, minimize the sum of remaining gaps to Medium in kWh.
    3. On a further tie, minimize the sum of absolute hourly price shifts in percent.
    An exact tie keeps the accepted schedule. Revenue is not an objective.

    Use each window's load_stress_level, not the zone peak. {STRESS_GUIDE}
    sum_predicted_kwh is the current forecast for that window. Do not predict it again.
    required_load_change_kwh and required_load_change_pct are signed LOAD changes to the nearest band edge, NOT price shifts.
    Positive means raise demand; negative means lower it. The lower edge qualifies, the upper edge does not.
    At the upper edge even a zero gap requires a decrease. Aim just inside the band.
    Zone thresholds apply to every window unless overridden. Null means unavailable, not zero.
    Occupancy is estimated from history. "User-selected" is a selection method, NOT a location or user type.
    Use only supplied evidence. No future actuals, evaluation labels, invented events or assumed site identities.
    Context is authoritative; reports are advice. Follow the final Task and return only its JSON fields.
""").strip()


def _context_prompt(
    instructions: str,
    context: dict[str, Any],
    *reports: tuple[str, Any],
) -> str:
    return (
        COMMON_TASK + "\n\nContext:\n" + context_json(context)
        + "".join(_json_section(label, value) for label, value in reports
                  if value or label not in {"Grid report", "Behaviour report"})
        + "\n\nTask:\n" + instructions
    )


QUOTE_POLICY = dedent("""\
    Price only energy. Service price is fixed. Each shift is a finite number >= -100 relative
    to ORIGINAL hourly energy prices, never compounded. Zero restores the original curve.
    Quote percentages only, never absolute prices. A negative shift is a discount.
    For Low / Extremely Low reduce price to attract demand;
    for High / Extremely High raise price to reduce demand. Size each move using its gap,
    price sensitivity and service-price share. Larger gaps may need larger moves.
    Prioritize feasible entries into Medium. Justify any hold outside Medium or contrary move.
""").strip()

RETRY_POLICY = dedent("""\
    Start from accepted_shift_pct, not the last discarded trial. In pricing_windows_3h,
    mean_energy_price is original; accepted_mean_energy_price is current.
    Change only windows in retry_feedback. Keep every non-failed window's previous price unchanged:
    copy accepted_shift_pct exactly, even when nonzero.
    trial_history contains model forecasts under whole schedules, not causal elasticities.
    accepted_attempt identifies the active schedule. A rejected schedule may have helped one window.
    Trust tested responses over generic assumptions. Check last_response:
    - toward_medium: use remaining gap and observed progress; avoid overshooting.
    - crossed_band: try an intermediate shift between the two tested quotes.
    - away_from_medium or lost_medium: reconsider direction or back off; do not extrapolate.
    - flat or same_shift: test a different quote, not a repeat of the failed schedule.
    - entered_medium: consider retaining that useful quote while fixing losses elsewhere.
    - unavailable: do not infer a response from invalid or missing data.
    Only consider a more aggressive step when allow_larger_step is true (same non-Medium
    level on consecutive trials: R0/R1 for R2, R1/R2 for R3). This is permission, not a command.
    Protect existing Medium windows. Never repeat an entire rejected schedule. Briefly justify each revision.
""").strip()

PRICE_OUTPUT = dedent("""\
    price_change_windows_3h: one item per pricing_windows_3h in original order.
    Each item: window_start, window_end, suggested_price_shift_pct (JSON number), price_rationale.
    Copy BOTH timestamps exactly, including window_end. Give one short reason per window.
""").strip()

GRID_OUTPUT = (
    "window_assessments: in window order copy window_start, window_end, predicted_load_kwh "
    "(sum_predicted_kwh), load_range_position_pct, grid_stress_level (load_stress_level); "
    "add adjustment_needed (boolean) and a short reasoning_summary."
)
BEHAVIOR_OUTPUT = (
    "demand_drivers: short strings. elasticity_factor: positive sensitivity estimate; higher means "
    "a stronger expected response. window_elasticities: one item per window in order with exact "
    "window_start, window_end and positive numeric elasticity_factor."
)

GRID_INSTRUCTIONS = f"""Phase A / Grid Analyst.
Identify the most reachable Medium entries and the Medium windows at risk from nearby changes.
Use each signed gap to explain direction, priority or overshoot risk. Do not quote prices or change forecasts.
Return JSON: reasoning_summary, adjustment_needed (any window outside Medium), confidence, window_assessments.
{GRID_OUTPUT}"""

BEHAVIOR_INSTRUCTIONS = f"""Phase B / Behavioural Agent.
Assess which windows can shift demand. Use available POI mix, charging patterns, weather,
occupancy and time. Rain, congestion and site type are hypotheses, not fixed elasticity rules.
Explain only supported differences; lower confidence when evidence is weak.
Prefer observed trial responses over assumptions. Do not quote prices.
Return JSON: reasoning_summary, demand_drivers, elasticity_factor, window_elasticities, confidence.
{BEHAVIOR_OUTPUT}"""

ECONOMIST_ROLE = (
    "Phase C / Market Economist. Choose a complete schedule from Context. Use only the "
    "advisory reports supplied, if any. Do not invent missing reports or elasticity estimates."
)
SINGLE_AGENT_ROLE = (
    "Single pricing agent. Identify reachable Medium entries and protect current Medium windows. "
    "Estimate sensitivity from available POIs, weather, occupancy and demand patterns, not category alone."
)
PRICE_KEYS = "Return JSON: reasoning_summary, price_rationale, price_change_windows_3h."
SINGLE_KEYS = (
    "Return JSON: reasoning_summary, window_assessments, demand_drivers, elasticity_factor, "
    "window_elasticities, confidence, price_rationale, price_change_windows_3h."
)


def _pricing_task(role: str, context: dict[str, Any], *, include_analysis: bool = False) -> str:
    strategy = RETRY_POLICY if context.get("retry_feedback") else (
        "First proposal: prefer 0 for Medium. For each non-Medium window choose a corrective "
        "step based on its own load goal. Check every window before returning the schedule."
    )
    fields = (SINGLE_KEYS, GRID_OUTPUT, BEHAVIOR_OUTPUT) if include_analysis else (PRICE_KEYS,)
    return "\n".join((role, QUOTE_POLICY, strategy, *fields, PRICE_OUTPUT))


REPAIR_INSTRUCTIONS = f"""Repair the previous pricing JSON, not a new pricing round.
Correct the listed validation errors. Preserve already valid quotes and reasons.
Return exactly as many items as context.pricing_windows_3h in the same order.
Use the Expected window count and the exact context timestamps. On retries copy accepted_shift_pct
for every window outside retry_feedback.
Shifts are finite percentages >= -100 relative to original hourly energy prices.
{PRICE_KEYS}
{PRICE_OUTPUT}"""

DISCUSSION_TASKS = {
    1: "Form an independent view from Context. Treat other agents' conclusions as hypotheses.",
    2: "Challenge weak evidence, unexplained holds outside Medium and risks to existing Medium windows.",
    3: "Resolve remaining disagreements using the objective. Do not change a good decision just to agree.",
}


def grid_prompt(context: dict[str, Any]) -> str:
    return _context_prompt(GRID_INSTRUCTIONS, agent_safe_context(context))


def behavior_prompt(context: dict[str, Any], grid_report: dict[str, Any]) -> str:
    return _context_prompt(BEHAVIOR_INSTRUCTIONS, agent_safe_context(context), ("Grid report", grid_report))


def economist_prompt(
    context: dict[str, Any],
    grid_report: dict[str, Any],
    behavior_report: dict[str, Any],
) -> str:
    return _context_prompt(
        _pricing_task(ECONOMIST_ROLE, context), compact_economist_context(context),
        ("Grid report", grid_report), ("Behaviour report", behavior_report),
    )


def _discussion_prompt(
    instructions: str,
    task: str,
    context: dict[str, Any],
    *reports: tuple[str, Any],
    discussion_round: int,
    previous_exchange: dict[str, Any] | None,
) -> str:
    # The round number must not interrupt the reusable instructions/context prefix.
    collaboration = dedent(f"""\
        Discussion is not a price trial. No new load forecast is produced between discussion turns.
        {DISCUSSION_TASKS[discussion_round]}
        If present, the previous handoff contains conclusion_summary, disagreements and key_decisions.
        Also return agreements, disagreements, revisions_from_prior_round (arrays of short strings)
        and message_to_other_agents (one short string). Identify affected windows, not generic consensus.
    """).strip()
    previous = previous_exchange or {"status": "No previous exchange; establish the round-1 position."}
    return _context_prompt(
        instructions + "\n\n" + collaboration + "\n" + task, context, *reports,
        ("Discussion round", discussion_round), ("Previous round compact handoff", previous),
    )


def discussion_grid_prompt(
    context: dict[str, Any],
    *,
    discussion_round: int,
    previous_exchange: dict[str, Any] | None,
) -> str:
    return _discussion_prompt(
        GRID_INSTRUCTIONS,
        "Check any proposed shift against the window's load goal and the risk of losing Medium.",
        agent_safe_context(context), discussion_round=discussion_round, previous_exchange=previous_exchange,
    )


def discussion_behavior_prompt(
    context: dict[str, Any],
    grid_report: dict[str, Any],
    *,
    discussion_round: int,
    previous_exchange: dict[str, Any] | None,
) -> str:
    return _discussion_prompt(
        BEHAVIOR_INSTRUCTIONS,
        "Identify where behavioural assumptions support or contradict the proposed changes.",
        agent_safe_context(context), ("Grid report", grid_report),
        discussion_round=discussion_round, previous_exchange=previous_exchange,
    )


def discussion_economist_prompt(
    context: dict[str, Any],
    grid_report: dict[str, Any],
    behavior_report: dict[str, Any],
    *,
    discussion_round: int,
    previous_exchange: dict[str, Any] | None,
) -> str:
    return _discussion_prompt(
        _pricing_task(ECONOMIST_ROLE, context),
        "Return a complete, executable schedule on every turn. Address material objections window by window.",
        compact_economist_context(context), ("Grid report", grid_report), ("Behaviour report", behavior_report),
        discussion_round=discussion_round, previous_exchange=previous_exchange,
    )


def single_agent_prompt(context: dict[str, Any]) -> str:
    inputs = compact_economist_context(context)
    inputs.update({key: context[key] for key in ("profile", "hourly_shape") if key in context})
    return _context_prompt(_pricing_task(SINGLE_AGENT_ROLE, context, include_analysis=True), inputs)


def repair_economist_prompt(
    context: dict[str, Any],
    grid_report: dict[str, Any],
    behavior_report: dict[str, Any],
    previous_report: dict[str, Any],
    validation_errors: list[str],
) -> str:
    economist_context = compact_economist_context(context)
    expected_count = len(economist_context.get("pricing_windows_3h", []))
    return _context_prompt(
        REPAIR_INSTRUCTIONS, economist_context,
        ("Grid report", grid_report), ("Behaviour report", behavior_report),
        ("Expected window count", expected_count),
        ("Previous invalid response", previous_report), ("Validation errors", validation_errors),
    )


def price_retry_prompt(
    context: dict[str, Any],
    grid_report: dict[str, Any],
    behavior_report: dict[str, Any],
    previous_report: dict[str, Any],
    *,
    single_agent: bool = False,
) -> str:
    role = "Single pricing agent" if single_agent else "Market Economist"
    return _context_prompt(
        _pricing_task(f"{role} retry. Final energy prices must be non-negative.", context),
        agent_safe_context(context),
        ("Grid report", grid_report), ("Behaviour report", behavior_report), ("Previous report", previous_report),
    )


def compact_economist_context(context: dict[str, Any]) -> dict[str, Any]:
    compact = {key: context[key] for key in SHARED_KEYS if key in context}
    if "hourly_averages" in context:
        compact["hourly_averages"] = forecast_only_hourly_averages(context["hourly_averages"])
    if "pricing_windows_3h" in context:
        compact["pricing_windows_3h"] = forecast_only_pricing_windows(context["pricing_windows_3h"], context)
    if "retry_feedback" in context:
        compact["retry_feedback"] = forecast_only_retry_feedback(context["retry_feedback"])
    return compact


def agent_safe_context(context: dict[str, Any]) -> dict[str, Any]:
    """Allowlist forecast inputs. The role prompt, not legacy context instructions, defines the task."""
    safe = compact_economist_context(context)
    safe.update({key: context[key] for key in ANALYST_KEYS if key in context})
    if "hourly_forecast" in safe:
        safe["hourly_forecast"] = forecast_only_hourly_rows(safe["hourly_forecast"])
    return safe


def forecast_only_hourly_rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    allowed = {
        "time",
        "predicted_kwh",
        "q10_kwh",
        "q50_kwh",
        "q90_kwh",
        "s_price",
        "e_price",
        "occupancy",
        "T",
        "U",
        "nRAIN",
        "hour",
        "is_weekend",
    }
    return [
        {key: item.get(key) for key in allowed if key in item}
        for item in value
        if isinstance(item, dict)
    ]


def forecast_only_retry_feedback(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    allowed = {
        "attempt",
        "next_attempt", "prior_trial_level", "last_trial_level",
        "prior_trial_shift_pct", "last_trial_shift_pct", "allow_larger_step",
        "window_start",
        "window_end",
        "accepted_attempt", "rejected_attempt", "rejected_mean_energy_price", "rejected_shift_pct", "rejected_load_kwh", "rejected_stress",
        "rejection_reason", "rejected_lost_medium_count", "rejected_gained_medium_count",
        "previous_price_shift_pct",
        "previous_energy_price",
        "reforecast_load_kwh",
        "load_range_position_pct",
        "load_stress_level",
        "failure_reason",
        "last_response",
    }
    trial_fields = {"round", "shift_pct", "load_kwh", "level", "gap_kwh", "schedule_accepted"}
    feedback = []
    for item in value:
        if not isinstance(item, dict):
            continue
        row = {key: item[key] for key in allowed if key in item}
        if isinstance(item.get("trial_history"), list):
            row["trial_history"] = [
                {key: trial[key] for key in trial_fields if key in trial}
                for trial in item["trial_history"] if isinstance(trial, dict)
            ]
        feedback.append(row)
    return feedback


def forecast_only_hourly_averages(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    blocked = {
        "mean_actual_kwh",
        "mean_abs_pct_error",
    }
    return {key: item for key, item in value.items() if key not in blocked}


def _load_goal(window: dict[str, Any], zone: dict[str, Any]) -> dict[str, Any]:
    """Signed distance to the scoring boundary; the label resolves the exclusive upper edge."""
    load = optional_float(window.get("sum_predicted_kwh"))
    level = window.get("load_stress_level")
    lower_key = "load_3h_low_medium_threshold_kwh"
    upper_key = "load_3h_medium_high_threshold_kwh"
    lower = optional_float(window.get(lower_key, zone.get(lower_key)))
    upper = optional_float(window.get(upper_key, zone.get(upper_key)))
    if load is None or lower is None or upper is None or level not in STRESS_LEVELS:
        return {}
    gap = medium_gap_kwh(load, lower, upper)
    if level == MEDIUM_STRESS:
        goal, change = "hold", 0.0
    elif level in STRESS_LEVELS[:2]:
        goal, change = "increase_to_lower_edge", gap
    else:
        goal, change = "decrease_below_upper_edge", -gap
    return {
        "load_goal": goal,
        "required_load_change_kwh": round(change, 6) if change else 0.0,
        "required_load_change_pct": round(100 * change / load, 4) if load > 0 else None,
    }


def forecast_only_pricing_windows(value: Any, zone: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    allowed = {
        "window_start",
        "window_end",
        "hours",
        "mean_predicted_kwh",
        "sum_predicted_kwh",
        "peak_predicted_kwh",
        "mean_service_price",
        "mean_energy_price",
        "accepted_shift_pct",
        "accepted_mean_energy_price",
        "rejected_attempt", "rejected_shift_pct", "rejected_mean_energy_price", "rejected_load_kwh", "rejected_stress",
        "mean_occupancy",
        "mean_temp_c",
        "mean_humidity",
        "total_rain",
        "load_stress_level",
        "grid_stress_level",
        "stress_load_3h_kwh",
        "stress_source_file",
        "stress_window_hours",
        "load_range_position_pct",
    }
    sanitized: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        row = {key: item[key] for key in allowed if key in item}
        for key in ZONE_CONSTANTS:
            if key in item and (key not in zone or item[key] != zone[key]):
                row[key] = item[key]
        row.update(_load_goal(item, zone))
        sanitized.append(row)
    return sanitized
