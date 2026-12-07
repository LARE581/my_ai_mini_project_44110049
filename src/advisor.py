"""Groq-powered explanations and what-if parsing around deterministic analytics."""

from __future__ import annotations

import json
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.analytics import simulate_what_if_bill


_PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
_ROW_COLUMNS = ("date", "house_id", "kwh_used", "ac_hours", "occupants", "avg_temp_c")
_MAX_SAMPLE_ROWS = 8
_MAX_EXTRA_DAILY_REDUCTION_KWH = 1000.0
_DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def _load_api_key() -> str | None:
    """Prefer Streamlit secrets, but permit ordinary environment-based execution."""
    secret_key = None
    try:
        import streamlit as st
        from streamlit.errors import StreamlitSecretNotFoundError
    except ImportError:
        st = None
        StreamlitSecretNotFoundError = None

    if st is not None:
        try:
            secret_key = st.secrets.get("GROQ_API_KEY")
        except StreamlitSecretNotFoundError:
            pass

    key = secret_key or os.environ.get("GROQ_API_KEY")
    return key.strip() if isinstance(key, str) and key.strip() else None


def _model_name(model: str | None) -> str:
    selected = model or os.environ.get("GROQ_MODEL") or _DEFAULT_MODEL
    return selected.strip() or _DEFAULT_MODEL


def _read_prompt(filename: str) -> str:
    try:
        return (_PROMPT_DIR / filename).read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Unable to load prompt template '{filename}': {exc}") from exc


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _compact_summary(summary_dict: dict[str, Any]) -> dict[str, Any]:
    """Whitelist compact computed metrics; never serialize the full summary tables."""
    compact: dict[str, Any] = {}
    overall = summary_dict.get("overall")
    if isinstance(overall, dict):
        overall_keys = (
            "total_kwh",
            "average_daily_kwh",
            "average_ac_hours",
            "average_temp_c",
            "peak_kwh",
            "days",
        )
        compact["overall"] = {
            key: _json_safe(overall[key]) for key in overall_keys if key in overall
        }
        peak_days = overall.get("peak_usage_days")
        if isinstance(peak_days, list):
            compact["overall"]["peak_usage_days"] = _json_safe(peak_days[:5])

    patterns = summary_dict.get("patterns")
    if isinstance(patterns, dict):
        pattern_keys = (
            "hot_day_temperature_threshold_c",
            "cool_day_temperature_threshold_c",
            "average_kwh_on_hot_days",
            "average_kwh_on_cool_days",
            "high_ac_hours_threshold",
            "low_ac_hours_threshold",
            "average_kwh_on_high_ac_days",
            "average_kwh_on_low_ac_days",
        )
        compact["patterns"] = {
            key: _json_safe(patterns[key]) for key in pattern_keys if key in patterns
        }

    monthly = summary_dict.get("monthly")
    if isinstance(monthly, pd.DataFrame):
        monthly = monthly.head(6).to_dict(orient="records")
    if isinstance(monthly, list):
        compact["monthly"] = _json_safe(monthly[:6])
    return compact


def _compact_rows(rows_df: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [column for column in _ROW_COLUMNS if column in rows_df.columns]
    return _json_safe(rows_df.loc[:, columns].head(_MAX_SAMPLE_ROWS).to_dict(orient="records"))


def _request_json(
    system_prompt: str,
    user_payload: dict[str, Any],
    model: str | None,
    max_tokens: int,
) -> tuple[dict[str, Any] | None, str | None]:
    api_key = _load_api_key()
    if not api_key:
        return None, "Groq API key is missing. Set GROQ_API_KEY in Streamlit secrets or the environment."

    try:
        from groq import Groq
    except ImportError:
        return None, "Groq SDK is unavailable. Install the project dependencies from requirements.txt."

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=_model_name(model),
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=True, allow_nan=False),
                },
            ],
            temperature=0.2,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        status_code = getattr(exc, "status_code", None)
        exception_name = type(exc).__name__.lower()
        if status_code == 429 or "ratelimit" in exception_name:
            return None, "Groq rate limit reached. Please wait and try again."
        return None, f"Groq request failed ({type(exc).__name__}): {exc}"

    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return None, "Groq returned an empty or malformed response."
    if not isinstance(content, str) or not content.strip():
        return None, "Groq returned an empty response."

    try:
        return _decode_json_object(content), None
    except ValueError as exc:
        return None, f"Groq returned malformed JSON: {exc}"


def _decode_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    decoder = json.JSONDecoder()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object was found")
    try:
        value, _ = decoder.raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(exc.msg) from exc
    if not isinstance(value, dict):
        raise ValueError("the response must be a JSON object")
    return value


def _failure(error: str) -> dict[str, Any]:
    return {"ok": False, "error": error}


def generate_patterns_and_tips(
    summary_dict: dict[str, Any],
    compact_rows_df: pd.DataFrame,
    model: str | None = None,
) -> dict[str, Any]:
    """Ask Groq for a compact plain-language explanation and exactly five tips."""
    if not isinstance(compact_rows_df, pd.DataFrame) or compact_rows_df.empty:
        return {
            "ok": False,
            "pattern_explanation": None,
            "tips": [],
            "error": "No usage rows are available for pattern analysis.",
        }
    if not isinstance(summary_dict, dict) or not summary_dict:
        return {
            "ok": False,
            "pattern_explanation": None,
            "tips": [],
            "error": "Computed summary metrics are required for pattern analysis.",
        }

    try:
        prompt = _read_prompt("pattern_and_tips.txt")
        sample_rows = _compact_rows(compact_rows_df)
        payload = {
            "computed_summary": _compact_summary(summary_dict),
            "sample_rows": sample_rows,
        }
    except (RuntimeError, TypeError, ValueError) as exc:
        return {
            "ok": False,
            "pattern_explanation": None,
            "tips": [],
            "error": str(exc),
        }

    response, error = _request_json(prompt, payload, model, max_tokens=1200)
    if error:
        return {"ok": False, "pattern_explanation": None, "tips": [], "error": error}

    explanation = response.get("pattern_explanation")
    tips = response.get("tips")
    if not isinstance(explanation, str) or not explanation.strip():
        return {
            "ok": False,
            "pattern_explanation": None,
            "tips": [],
            "error": "Groq response is missing a plain-language pattern explanation.",
        }
    if not isinstance(tips, list) or len(tips) < 5:
        return {
            "ok": False,
            "pattern_explanation": explanation.strip(),
            "tips": [],
            "error": "Groq response must include at least five actionable tips.",
        }
    if any(not isinstance(tip, str) or not tip.strip() for tip in tips[:5]):
        return {
            "ok": False,
            "pattern_explanation": explanation.strip(),
            "tips": [],
            "error": "Groq response contains an invalid energy-saving tip.",
        }
    return {
        "ok": True,
        "pattern_explanation": explanation.strip(),
        "tips": [tip.strip() for tip in tips[:5]],
        "error": None,
    }


def _validated_what_if_parameters(
    response: dict[str, Any],
    summary_dict: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    expected_keys = {
        "ac_hours_reduction_pct",
        "max_ac_hours_per_day",
        "extra_kwh_reduction_per_day",
        "rationale",
    }
    if set(response) != expected_keys:
        return None, "What-if JSON must contain exactly the four documented keys."

    parameters: dict[str, Any] = {}
    for key, minimum, maximum in (
        ("ac_hours_reduction_pct", 0.0, 100.0),
        ("max_ac_hours_per_day", 0.0, 24.0),
        ("extra_kwh_reduction_per_day", 0.0, _MAX_EXTRA_DAILY_REDUCTION_KWH),
    ):
        value = response[key]
        if value is None:
            parameters[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"'{key}' must be a JSON number or null."
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or not minimum <= numeric_value <= maximum:
            return None, f"'{key}' must be between {minimum:g} and {maximum:g}."
        parameters[key] = numeric_value

    rationale = response["rationale"]
    if not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 500:
        return None, "'rationale' must be a non-empty string of at most 500 characters."
    if all(parameters[key] is None for key in expected_keys - {"rationale"}):
        return None, "The question did not produce an actionable numeric adjustment."
    parameters["rationale"] = rationale.strip()

    overall = summary_dict.get("overall")
    peak_kwh = overall.get("peak_kwh") if isinstance(overall, dict) else None
    reduction = parameters["extra_kwh_reduction_per_day"]
    if reduction is not None and isinstance(peak_kwh, (int, float)) and peak_kwh >= 0:
        if reduction > peak_kwh:
            return None, "'extra_kwh_reduction_per_day' cannot exceed the observed peak daily kWh."
    return parameters, None


def parse_what_if_to_json(
    user_query: str,
    summary_dict: dict[str, Any],
    usage_df: pd.DataFrame | None = None,
    slabs: Any = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Parse bounded what-if controls; run all bill math in the Python simulator.

    Pass ``usage_df`` to also run ``simulate_what_if_bill``. Without it, this
    function returns validated parameters and leaves simulation as ``None``.
    """
    if not isinstance(user_query, str) or not user_query.strip():
        return {"ok": False, "parameters": None, "simulation": None, "error": "Enter a what-if question."}
    if not isinstance(summary_dict, dict) or not summary_dict:
        return {
            "ok": False,
            "parameters": None,
            "simulation": None,
            "error": "Computed summary metrics are required to parse a what-if question.",
        }
    if usage_df is not None and (not isinstance(usage_df, pd.DataFrame) or usage_df.empty):
        return {
            "ok": False,
            "parameters": None,
            "simulation": None,
            "error": "No usage rows are available for deterministic bill simulation.",
        }

    try:
        prompt = _read_prompt("what_if_parser.txt")
        payload = {
            "question": user_query.strip(),
            "computed_summary": _compact_summary(summary_dict),
        }
    except (RuntimeError, TypeError, ValueError) as exc:
        return {"ok": False, "parameters": None, "simulation": None, "error": str(exc)}

    response, error = _request_json(prompt, payload, model, max_tokens=500)
    if error:
        return {"ok": False, "parameters": None, "simulation": None, "error": error}

    parameters, error = _validated_what_if_parameters(response, summary_dict)
    if error:
        return {
            "ok": False,
            "parameters": None,
            "simulation": None,
            "error": error,
            "model_response": response,
        }

    result: dict[str, Any] = {
        "ok": True,
        "parameters": parameters,
        "simulation": None,
        "error": None,
    }
    if usage_df is not None:
        simulator_kwargs: dict[str, Any] = {}
        if parameters["ac_hours_reduction_pct"] is not None:
            simulator_kwargs["reduction_pct"] = parameters["ac_hours_reduction_pct"]
        if parameters["max_ac_hours_per_day"] is not None:
            simulator_kwargs["target_ac_hours"] = parameters["max_ac_hours_per_day"]
        if parameters["extra_kwh_reduction_per_day"] is not None:
            simulator_kwargs["daily_kwh_delta"] = -parameters["extra_kwh_reduction_per_day"]
        try:
            result["simulation"] = simulate_what_if_bill(
                usage_df,
                slabs=slabs,
                **simulator_kwargs,
            )
        except (TypeError, ValueError, KeyError) as exc:
            result["ok"] = False
            result["error"] = f"Deterministic bill simulation failed: {exc}"
    return result
