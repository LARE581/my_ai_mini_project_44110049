# Household Energy Usage Advisor — Test Log

**Verification date:** 2026-12-07  
**Test command:** `python tests\test_advisor.py`  
**Final result:** 14 tests run, all 14 passed. The advisor and Streamlit UI checks use mocked Groq responses; no live Groq request was made.

| Test ID | Scenario | Input Summary | Expected Result | Actual Result | Status |
|---|---|---|---|---|---|
| T01 | Validate bundled CSV upload | Loaded `data/energy_usage.csv` through a file-like upload object. | At least 110 rows load and the six required columns are present in order. | 120 rows loaded; all six required columns matched. | PASS |
| T02 | Empty CSV handling | Passed an empty text stream to `validate_and_load_csv`. | Raise a clear `ValueError` explaining the CSV must be non-empty or has no rows. | Validation raised the expected non-empty/no-data `ValueError`. | PASS |
| T03 | Missing required columns | Supplied a CSV with only `date`, `house_id`, and `kwh_used`. | Error names the missing `ac_hours`, `occupants`, and `avg_temp_c` columns. | Error listed the missing required columns. | PASS |
| T04 | Zero-usage day and bill | Checked rows with `kwh_used == 0.0` and billed exactly zero units. | Preserve the row, verify `ac_hours == 0.0`, and return a zero bill with zero units in every slab. | Zero-usage row was present with zero AC hours; slab total and per-slab units were zero. | PASS |
| T05 | Monthly bill crossing multiple slabs | Used February's computed 803.98 kWh and the configured progressive tariff. | Slab units are 100, 100, 100, and 503.98; total is 6035.82 sample tariff units. | Python slab calculation returned those units and a 6035.82 total. | PASS |
| T06 | Peak day in daily/weekly/monthly views | Located the maximum daily total, then checked its containing weekly and monthly rollups. | The peak day is listed in overall metrics and its weekly/monthly totals include at least that daily usage. | Peak date matched `peak_usage_days`; matching week and month rollups contained the peak usage. | PASS |
| T07 | AI pattern explanation and five tips | Mocked a valid Groq JSON response and supplied the computed summary plus rows containing an extra private column. | Return a plain-language explanation and exactly five tips; send no more than eight allow-listed sample rows or the full daily summary. | Returned five tips; payload had at most eight rows, omitted the private column, and omitted full daily data. | PASS |
| T08 | Natural-language what-if and deterministic rebilling | Mocked parsed parameters for “save 2 kWh per day”; simulated a 20 kWh day using slabs `(10, 1)` and `(None, 2)`. | Return validated JSON parameters; Python recomputes 18 kWh, baseline bill 30, and scenario bill 26. | Parameters validated; simulator returned 20 → 18 kWh and bills 30 → 26. | PASS |
| T09 | Malformed/out-of-range AI output | Supplied a JSON object with `ac_hours_reduction_pct = 101`; also tried to decode non-JSON text. | Return a clear validation error and reject malformed JSON without crashing. | Parser returned the 0–100 range error; JSON decoder raised the expected `ValueError`. | PASS |
| T10 | Missing Groq API key | Mocked the key loader to return no key and called the advisor request helper. | Return a clear message directing configuration of `GROQ_API_KEY`. | No request was attempted; error named `GROQ_API_KEY`. | PASS |
| T11 | Invalid Groq API key | Replaced the Groq client with a fake that raises an authentication error (HTTP 401). | Surface a clear API/authentication error instead of crashing. | Helper returned the authentication exception and message. No real key was used. | PASS |
| T12 | Household/date filtering and no matches | Filtered for `house-001` in February, then tried a nonexistent house and a future date range. | February filter returns 28 matching rows; unmatched filters return empty frames. | Returned 28 matching rows; both no-match filters returned empty frames. | PASS |
| T13 | Prompt evidence requirement | Checked the pattern prompt for its threshold-and-average citation instruction. | Prompt explicitly requires citing supplied thresholds and compared averages when available. | The added instruction was present; the regression assertion passed after the prompt edit. | PASS |
| T14 | Streamlit UI, charts, and missing-key alert | Rendered the sample dashboard with Streamlit `AppTest`, then clicked the AI generation button with no key. | Render without app exceptions, include all three trend charts, and show a user-facing missing-key error. | Dashboard rendered its charts without exceptions; the UI displayed the missing-key error. | PASS |

## Prompt improvement and re-test

**File changed:** `prompts/pattern_and_tips.txt`  
**Exact change:** one instruction line added; no other prompt file was changed.

```diff
 Explain the observed usage patterns in clear, plain language. Where supported by the supplied metrics, describe how average temperature, AC hours, and occupants relate to kWh usage and peak days. Distinguish observed comparisons from causation, mention relevant thresholds or periods, and do not invent facts or calculations that are not present in the input.
+For every hot/cool or high/low AC comparison, cite the supplied threshold and the compared averages when available; if a metric is missing, qualify the observation without inventing a value.
```

**Before:** The pre-edit run had 13 tests: 12 passed and the prompt-evidence test failed because the instruction was absent. The functional pattern-response test passed against a mocked Groq response.  
**After:** The prompt-evidence test passed, and the final run completed 14 tests with 14 passing. The additional UI smoke test was added after the initial pre-edit run; all previously run cases passed in the final suite.

**Verdict:** The edit improves the prompt's instruction coverage and the regression check confirms the requested evidence rule is present. Whether it improves actual generated explanations is **unverified**: no live Groq call was made, so model-output quality is not claimed.
