# Household Energy Usage Advisor (AI-28)

A Streamlit application for exploring household electricity usage, estimating a sample slab bill, and asking for pattern-linked energy-saving suggestions. Pandas performs the data processing and all bill calculations; Groq is used only for bounded-language tasks.

## Problem & Dataset Source

Households often have daily meter readings but no simple way to see when usage peaks, how it changes with temperature or air-conditioning (AC) use, or how a progressive tariff affects the estimated bill. This project provides a small interactive dashboard for those questions.

`data/energy_usage.csv` is a **locally generated synthetic demonstration dataset**, not a utility-company export or a public real-household dataset. It has **120 daily rows**, from 2025-01-01 through 2025-04-30, for `house-001`. Its deterministic seasonal pattern combines a smooth warm-season temperature curve with small daily variations; AC hours increase on warmer days, and kWh usage responds to temperature, AC hours, and a daily variation. The sample has three occupants. It deliberately includes a zero-usage/zero-AC day on 2025-01-15 and high-use months that cross multiple billing slabs.

| Column | Meaning |
|---|---|
| `date` | Daily usage date |
| `house_id` | Household identifier |
| `kwh_used` | Electricity used that day, in kWh |
| `ac_hours` | AC operating hours that day |
| `occupants` | Number of household occupants |
| `avg_temp_c` | Average daily temperature in Celsius |

Monthly sample usage is approximately 554.92 kWh in January, 803.98 kWh in February, 894.47 kWh in March, and 552.92 kWh in April. These totals make the higher slabs straightforward to exercise.

## AI Workflow, Prompts & Model

The workflow keeps calculations deterministic:

1. `src/analytics.py` validates and loads CSV data, filters households and dates, and uses pandas to calculate daily, weekly, and monthly usage summaries, averages, peak days, and temperature/AC comparisons.
2. The same module calculates slab bills and what-if bill comparisons in Python. The model never calculates kWh totals, detects peaks, filters data, or computes bill amounts.
3. `src/advisor.py` can send compact computed metrics and at most eight allow-listed sample rows to Groq for a plain-language pattern explanation and **exactly five** pattern-linked tips. It does not send the full CSV.
4. For a what-if question, Groq returns validated JSON parameters only. Python passes those parameters to `simulate_what_if_bill(...)` to recompute usage and the slab bill. No AI-generated bill estimate is used.

The Groq default model is **`llama-3.3-70b-versatile`**. It can be overridden with the `GROQ_MODEL` environment variable or the advisor function's `model` parameter.

Prompt templates:

| File | Purpose |
|---|---|
| `prompts/pattern_and_tips.txt` | Restricts the model to compact computed metrics and sample rows; requests a plain-language explanation and five actionable tips. It requires citing supplied thresholds and averages for hot/cool and high/low AC comparisons when available. |
| `prompts/what_if_parser.txt` | Defines a strict JSON-only schema for usage-reduction percentage, daily AC-hours cap, additional daily kWh reduction, and rationale. It explicitly prohibits bill calculations and explains whole-period simulation limits. |

The default sample tariff is progressive: first 100 kWh at 3 units per kWh, next 100 at 5, next 100 at 7, and all usage above 300 at 9. These are illustrative sample rates, not a local currency guarantee or utility tariff. For example, the sample February total of 803.98 kWh is calculated as `100×3 + 100×5 + 100×7 + 503.98×9 = 6035.82` sample tariff units.

## Test Results, Single Improvement & Re-Test

Run the standard-library `unittest` suite with:

```powershell
python tests\test_advisor.py
```

Final result: **14 tests run, 14 passed**.

| Area | Passed | Failed | Coverage |
|---|---:|---:|---|
| CSV validation and filtering | 4 | 0 | Upload-like file input, empty CSV, missing columns, household/date filters and no-match cases |
| Deterministic analytics and bills | 3 | 0 | Zero usage, exact multi-slab monthly math, and daily peak consistency with weekly/monthly rollups |
| AI/advisor contracts | 3 | 0 | Five-tip response shape with bounded payload, deterministic what-if recomputation, and malformed/out-of-range response handling |
| Key handling and UI | 3 | 0 | Missing key, simulated invalid-key response, and Streamlit render/error path with three trend charts |
| Prompt contract | 1 | 0 | Pattern prompt requires supplied threshold/average evidence |
| **Total after prompt edit** | **14** | **0** | Full details are in [`test-log.md`](./test-log.md). |

One targeted prompt improvement was made in `prompts/pattern_and_tips.txt`: the instructions now require citing supplied thresholds and comparison averages when available, and qualifying comparisons when a metric is missing. Before the edit, the 13-test run had 12 passes and one expected failure: the prompt-evidence assertion. After the edit, that assertion passed and the full suite passed. The UI smoke test was added after the initial baseline run, so the final suite contains 14 cases.

The advisor tests use mocked Groq responses; no live Groq request was made. The prompt change improves instruction coverage, but whether it improves actual live model output is **unverified**. See [`test-log.md`](./test-log.md) for per-test inputs and outcomes.

## Responsible AI Checks

- **Sample tariff only:** The slab rates are demonstration values, not an official utility tariff. Confirm applicable rates with your utility before making financial decisions.
- **Pattern-linked tips:** Suggestions are based on the observed dataset summaries and a bounded sample. They describe associations, not proof of causation, and may not apply to other households.
- **Protect household data:** Do not upload real personal or confidential household data. Use synthetic or appropriately anonymized data. Pattern requests send only compact summary metrics and up to eight selected rows; what-if requests use the question and compact summary.
- **Deterministic math:** Totals, averages, peaks, filtering, slab charges, and scenario savings are computed in Python, not by the language model.

## Live App & Deployment

**Streamlit Community Cloud URL:** `https://myaiminiproject44110049-bgssepffdrcvzlwcmsqhdd.streamlit.app/` *(placeholder — add the deployed URL here)*.

### Run locally

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:GROQ_API_KEY = "<your Groq API key>"
streamlit run app.py
```

Alternatively, add a local `.streamlit/secrets.toml` file:

```toml
GROQ_API_KEY = "<your Groq API key>"
```

The local secrets file is ignored by Git. Never put a real key in `README.md`, source code, `.env.example`, a screenshot, or a commit.

### Deploy to Streamlit Community Cloud

1. Push the repository to GitHub after following the Git hygiene checklist below.
2. In Streamlit Community Cloud, create a new app and select this repository, the deployment branch, and `app.py` as the main file.
3. Open the app's **Settings** (or **App settings**) and choose **Secrets**.
4. Add the key as a TOML string:

   ```toml
   GROQ_API_KEY = "<your Groq API key>"
   ```

5. Save the settings and deploy/reboot the app. Confirm that the bundled sample loads; then test AI features without exposing the secret in logs or screenshots.

The API key is read from `st.secrets` or the process environment. It must not be hardcoded or committed. `.env.example` contains only a placeholder and is not a secrets file.

## Deployment & Git Hygiene Checklist

- [ ] Confirm the app starts locally with `streamlit run app.py`.
- [ ] Run `python tests\test_advisor.py` and review `test-log.md`.
- [ ] Configure `GROQ_API_KEY` in Streamlit Cloud **Settings → Secrets**; do not add a real value to the repository.
- [ ] Confirm `.env` and `.streamlit/secrets.toml` are ignored and not tracked.
- [ ] Stage only the intended source, synthetic data, configuration, test, and documentation files.
- [ ] Review the staged file list and diff before committing.
- [ ] Enable repository secret scanning where available; rotate any key that was ever committed or exposed.

### Suggested Git staging and commit sequence

Run these commands from the repository root. If this folder is not already a Git repository, initialize it first with `git init -b main`.

```powershell
# Confirm local secret files are ignored.
git check-ignore -v .env .streamlit/secrets.toml

# These should produce no tracked paths. Stop if either file is listed.
git ls-files -- .env .streamlit/secrets.toml

# Stage only the intended project files. Do not stage .env or secrets.toml.
git add -- .gitignore app.py src/ prompts/ data/energy_usage.csv requirements.txt .env.example tests/ test-log.md README.md

# Review staged paths, whitespace, and patch contents before committing.
git diff --cached --check
git diff --cached --stat
git status --short
git diff --cached
```

On PowerShell, a filename-only check for the common Groq key prefix can help catch accidental additions without printing a token:

```powershell
$keyMatchFiles = git grep -Il -E 'gsk_[A-Za-z0-9]{20,}' -- .
if ($LASTEXITCODE -eq 0) {
    Write-Error "Possible Groq key pattern found in: $keyMatchFiles"
} elseif ($LASTEXITCODE -eq 1) {
    Write-Output "No common Groq key pattern found in tracked files."
} else {
    throw "Secret-pattern scan could not complete."
}
```

This pattern check is only a heuristic; it is not a replacement for a secret scanner or careful review. If the staged paths and contents are clean:

```powershell
git commit -m "Add Household Energy Usage Advisor"
git status --short
git log -1 --oneline
```

If a real credential was ever committed, revoke/rotate it immediately. Removing it in a later commit does not remove it from Git history.

## Project Layout

```text
.
├── app.py
├── data/
│   └── energy_usage.csv
├── prompts/
│   ├── pattern_and_tips.txt
│   └── what_if_parser.txt
├── src/
│   ├── advisor.py
│   └── analytics.py
├── tests/
│   └── test_advisor.py
├── .env.example
├── .gitignore
├── requirements.txt
├── test-log.md
└── README.md
```
