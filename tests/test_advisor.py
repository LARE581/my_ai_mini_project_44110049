"""Regression tests for the energy advisor analytics and Groq integration."""

from __future__ import annotations

import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.advisor as advisor
from src.analytics import (
    calculate_slab_bill,
    compute_usage_summaries,
    filter_usage_df,
    validate_and_load_csv,
)


SAMPLE_CSV = ROOT_DIR / "data" / "energy_usage.csv"


class AdvisorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = validate_and_load_csv(SAMPLE_CSV)
        cls.summary = compute_usage_summaries(cls.df)

    def test_valid_sample_upload_and_required_columns(self) -> None:
        loaded = validate_and_load_csv(io.BytesIO(SAMPLE_CSV.read_bytes()))
        self.assertGreaterEqual(len(loaded), 110)
        self.assertEqual(
            list(loaded.columns[:6]),
            ["date", "house_id", "kwh_used", "ac_hours", "occupants", "avg_temp_c"],
        )

    def test_empty_csv_returns_actionable_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty CSV|no data rows"):
            validate_and_load_csv(io.StringIO(""))

    def test_missing_columns_are_named_in_validation_error(self) -> None:
        csv_text = "date,house_id,kwh_used\n2025-01-01,house-001,12\n"
        with self.assertRaisesRegex(ValueError, "ac_hours.*occupants.*avg_temp_c"):
            validate_and_load_csv(io.StringIO(csv_text))

    def test_zero_usage_day_is_retained_and_bills_zero(self) -> None:
        zero_days = self.df.loc[self.df["kwh_used"] == 0]
        self.assertFalse(zero_days.empty)
        self.assertTrue((zero_days["ac_hours"] == 0).all())
        bill = calculate_slab_bill(0.0)
        self.assertEqual(bill["total_bill"], 0.0)
        self.assertTrue(all(slab["units"] == 0 for slab in bill["breakdown"]))

    def test_monthly_usage_crosses_slabs_with_exact_python_math(self) -> None:
        february = self.summary["monthly"].loc[
            self.summary["monthly"]["month"] == "2025-02", "total_kwh"
        ].iloc[0]
        self.assertAlmostEqual(float(february), 803.98, places=2)
        bill = calculate_slab_bill(float(february))
        self.assertEqual([row["units"] for row in bill["breakdown"][:3]], [100.0] * 3)
        self.assertAlmostEqual(bill["breakdown"][3]["units"], 503.98, places=2)
        self.assertAlmostEqual(bill["total_bill"], 6035.82, places=2)

    def test_daily_peak_maps_into_weekly_and_monthly_rollups(self) -> None:
        daily = self.summary["daily"]
        peak = daily.loc[daily["total_kwh"].idxmax()]
        peak_date = pd.Timestamp(peak["date"])
        week_start = peak_date - pd.Timedelta(days=peak_date.weekday())
        weekly_row = self.summary["weekly"].loc[
            pd.to_datetime(self.summary["weekly"]["week_start"]) == week_start
        ]
        monthly_label = peak_date.strftime("%Y-%m")
        monthly_row = self.summary["monthly"].loc[
            self.summary["monthly"]["month"] == monthly_label
        ]

        self.assertTrue(weekly_row["total_kwh"].iloc[0] >= peak["total_kwh"])
        self.assertTrue(monthly_row["total_kwh"].iloc[0] >= peak["total_kwh"])
        self.assertEqual(
            self.summary["overall"]["peak_usage_days"][0]["date"],
            peak_date,
        )

    def test_house_and_date_filters_include_no_match_edge_cases(self) -> None:
        february = filter_usage_df(
            self.df,
            house_id="house-001",
            start_date="2025-02-01",
            end_date="2025-02-28",
        )
        self.assertEqual(len(february), 28)
        self.assertTrue((february["house_id"] == "house-001").all())
        no_house = filter_usage_df(self.df, house_id="missing-house")
        no_dates = filter_usage_df(
            self.df,
            start_date="2030-01-01",
            end_date="2030-01-31",
        )
        self.assertTrue(no_house.empty)
        self.assertTrue(no_dates.empty)

    def test_ai_pattern_result_has_exactly_five_tips_and_bounded_payload(self) -> None:
        captured: dict[str, object] = {}
        mock_response = {
            "pattern_explanation": (
                "The highest-usage observations coincide with warmer days and more AC use."
            ),
            "tips": [
                "On warmer, higher-AC days, set a moderate thermostat target.",
                "Use a fan before extending AC runtime on warm days.",
                "Close sun-facing curtains when temperatures rise.",
                "Clean AC filters to help manage usage on high-AC days.",
                "Review peak days before scheduling flexible appliance use.",
            ],
        }

        def fake_request(prompt, payload, model, max_tokens):
            captured["payload"] = payload
            captured["prompt"] = prompt
            return mock_response, None

        with patch.object(advisor, "_request_json", side_effect=fake_request):
            result = advisor.generate_patterns_and_tips(
                self.summary,
                self.df.assign(private_column="must not be sent"),
            )

        self.assertTrue(result["ok"])
        self.assertEqual(len(result["tips"]), 5)
        self.assertTrue(all(isinstance(tip, str) and tip for tip in result["tips"]))
        payload = captured["payload"]
        self.assertLessEqual(len(payload["sample_rows"]), 8)
        self.assertNotIn("private_column", str(payload))
        self.assertNotIn("daily", payload["computed_summary"])

    def test_pattern_prompt_requires_threshold_evidence(self) -> None:
        prompt = (ROOT_DIR / "prompts" / "pattern_and_tips.txt").read_text(encoding="utf-8")
        self.assertIn("cite the supplied threshold and the compared averages", prompt)

    def test_valid_what_if_json_runs_accurate_deterministic_bill(self) -> None:
        one_day = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2025-02-01"),
                    "house_id": "house-001",
                    "kwh_used": 20.0,
                    "ac_hours": 2.0,
                    "occupants": 2,
                    "avg_temp_c": 24.0,
                }
            ]
        )
        one_day_summary = compute_usage_summaries(one_day)
        parsed_response = {
            "ac_hours_reduction_pct": None,
            "max_ac_hours_per_day": None,
            "extra_kwh_reduction_per_day": 2,
            "rationale": "Apply the requested two-kWh daily reduction.",
        }
        with patch.object(advisor, "_request_json", return_value=(parsed_response, None)):
            result = advisor.parse_what_if_to_json(
                "What if I save 2 kWh per day?",
                one_day_summary,
                usage_df=one_day,
                slabs=[(10, 1), (None, 2)],
            )

        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(result["parameters"]["extra_kwh_reduction_per_day"], 2.0)
        self.assertAlmostEqual(result["simulation"]["baseline_kwh"], 20.0)
        self.assertAlmostEqual(result["simulation"]["simulated_kwh"], 18.0)
        self.assertAlmostEqual(result["simulation"]["baseline_bill"], 30.0)
        self.assertAlmostEqual(result["simulation"]["new_bill"], 26.0)

    def test_invalid_ai_json_parameters_return_error_without_crashing(self) -> None:
        invalid_response = {
            "ac_hours_reduction_pct": 101,
            "max_ac_hours_per_day": None,
            "extra_kwh_reduction_per_day": None,
            "rationale": "Out of range.",
        }
        with patch.object(advisor, "_request_json", return_value=(invalid_response, None)):
            result = advisor.parse_what_if_to_json("Reduce usage.", self.summary)
        self.assertFalse(result["ok"])
        self.assertIn("between 0 and 100", result["error"])

        with self.assertRaises(ValueError):
            advisor._decode_json_object("This is not JSON")

    def test_missing_groq_api_key_returns_clear_advisor_error(self) -> None:
        with patch.object(advisor, "_load_api_key", return_value=None):
            response, error = advisor._request_json("system", {}, None, 100)
        self.assertIsNone(response)
        self.assertIn("GROQ_API_KEY", error)

    def test_invalid_groq_api_key_returns_clear_api_error(self) -> None:
        class FakeAuthenticationError(Exception):
            status_code = 401

        class FakeGroq:
            def __init__(self, api_key):
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs):
                raise FakeAuthenticationError("Invalid API key")

        fake_module = types.ModuleType("groq")
        fake_module.Groq = FakeGroq
        with (
            patch.dict(sys.modules, {"groq": fake_module}),
            patch.object(advisor, "_load_api_key", return_value="invalid-key"),
        ):
            response, error = advisor._request_json("system", {}, None, 100)
        self.assertIsNone(response)
        self.assertIn("FakeAuthenticationError", error)
        self.assertIn("Invalid API key", error)

    def test_missing_api_key_is_visible_as_a_streamlit_error(self) -> None:
        from streamlit.testing.v1 import AppTest

        with patch.object(advisor, "_load_api_key", return_value=None):
            app = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=20).run()
            app.button[0].click().run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertGreaterEqual(len(app.get("plotly_chart")), 3)
        self.assertTrue(any("API key is missing" in item.value for item in app.error))


if __name__ == "__main__":
    unittest.main()
