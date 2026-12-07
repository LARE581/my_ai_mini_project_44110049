"""Streamlit interface for the Household Energy Usage Advisor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.advisor import generate_patterns_and_tips, parse_what_if_to_json
from src.analytics import (
    REQUIRED_COLUMNS,
    SAMPLE_TARIFF_NOTE,
    calculate_slab_bill,
    compute_usage_summaries,
    filter_usage_df,
    validate_and_load_csv,
)


ROOT_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = ROOT_DIR / "data" / "energy_usage.csv"


def _format_peak_days(peak_days: list[dict[str, Any]]) -> str:
    return ", ".join(
        pd.to_datetime(item["date"]).strftime("%b %d, %Y")
        for item in peak_days[:3]
    )


def _set_question(question: str) -> None:
    st.session_state["what_if_query"] = question


def _render_trend_charts(summary: dict[str, Any]) -> None:
    daily_tab, weekly_tab, monthly_tab = st.tabs(["Daily", "Weekly", "Monthly"])

    daily = summary["daily"]
    peak_value = daily["total_kwh"].max()
    peak_days = daily.loc[daily["total_kwh"] == peak_value]
    with daily_tab:
        fig = px.line(
            daily,
            x="date",
            y="total_kwh",
            markers=True,
            title="Daily household energy usage",
            labels={"date": "Date", "total_kwh": "Usage (kWh)"},
            template="plotly_white",
        )
        fig.add_scatter(
            x=peak_days["date"],
            y=peak_days["total_kwh"],
            mode="markers",
            marker={"color": "#d62728", "size": 12, "symbol": "star"},
            name="Peak usage day",
        )
        st.plotly_chart(fig, width="stretch")

    with weekly_tab:
        fig = px.bar(
            summary["weekly"],
            x="week_start",
            y="total_kwh",
            title="Weekly energy usage",
            labels={"week_start": "Week starting", "total_kwh": "Usage (kWh)"},
            template="plotly_white",
        )
        st.plotly_chart(fig, width="stretch")

    with monthly_tab:
        fig = px.bar(
            summary["monthly"],
            x="month",
            y="total_kwh",
            title="Monthly energy usage",
            labels={"month": "Month", "total_kwh": "Usage (kWh)"},
            template="plotly_white",
        )
        st.plotly_chart(fig, width="stretch")


def _render_bill_estimate(total_kwh: float) -> None:
    bill = calculate_slab_bill(total_kwh)
    st.subheader("Estimated bill")
    st.caption(SAMPLE_TARIFF_NOTE)
    st.metric("Estimated total (sample tariff units)", f"{bill['total_bill']:,.2f}")

    rows = []
    for slab in bill["breakdown"]:
        upper = "No limit" if slab["upper_limit"] is None else f"{slab['upper_limit']:g}"
        rows.append(
            {
                "Usage range (kWh)": f"{slab['lower_limit']:g}–{upper}",
                "Units in slab": slab["units"],
                "Rate / unit": slab["rate_per_unit"],
                "Slab cost": slab["cost"],
            }
        )
    st.dataframe(
        pd.DataFrame(rows).style.format(
            {
                "Units in slab": "{:,.2f}",
                "Rate / unit": "{:,.2f}",
                "Slab cost": "{:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def _render_scenario_comparison(simulation: dict[str, Any]) -> None:
    st.markdown("#### Baseline vs. scenario")
    kwh_col, bill_col = st.columns(2)
    with kwh_col:
        st.metric(
            "Scenario usage",
            f"{simulation['simulated_kwh']:,.2f} kWh",
            delta=f"{simulation['kwh_saved']:,.2f} kWh saved",
        )
        kwh_fig = px.bar(
            x=["Baseline", "Scenario"],
            y=[simulation["baseline_kwh"], simulation["simulated_kwh"]],
            labels={"x": "", "y": "Usage (kWh)"},
            title="Energy usage",
            template="plotly_white",
            color=["Baseline", "Scenario"],
            color_discrete_map={"Baseline": "#8aa1b1", "Scenario": "#2a9d8f"},
        )
        st.plotly_chart(kwh_fig, width="stretch")

    with bill_col:
        st.metric(
            "Scenario bill (sample tariff units)",
            f"{simulation['new_bill']:,.2f}",
            delta=f"{simulation['bill_savings']:,.2f} saved",
        )
        bill_fig = px.bar(
            x=["Baseline", "Scenario"],
            y=[simulation["baseline_bill"], simulation["new_bill"]],
            labels={"x": "", "y": "Sample tariff units"},
            title="Slab bill",
            template="plotly_white",
            color=["Baseline", "Scenario"],
            color_discrete_map={"Baseline": "#8aa1b1", "Scenario": "#e9a23b"},
        )
        st.plotly_chart(bill_fig, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Household Energy Usage Advisor",
        page_icon="⚡",
        layout="wide",
    )
    st.title("Household Energy Usage Advisor")
    st.caption("Explore your usage with deterministic analytics and optional AI explanations.")
    st.warning(
        "**Responsible AI & data notice**  \n"
        f"- The tariff is a sample rate for demonstration, not an official utility tariff. "
        f"{SAMPLE_TARIFF_NOTE}  \n"
        "- AI tips are linked to patterns observed in the selected dataset; they are suggestions, not guarantees.  \n"
        "- Do not upload real personal or confidential household data. Use anonymized or synthetic data."
    )

    with st.sidebar:
        st.header("Data")
        use_sample = st.checkbox("Use bundled sample dataset", value=True)
        st.caption("Uncheck this option to analyze an uploaded CSV instead.")
        uploaded_file = st.file_uploader(
            "Upload an energy usage CSV",
            type=["csv"],
            help="Required columns: date, house_id, kwh_used, ac_hours, occupants, avg_temp_c.",
        )

    if use_sample:
        data_source: Any = SAMPLE_CSV
        source_label = "bundled sample"
    elif uploaded_file is not None:
        data_source = uploaded_file
        source_label = uploaded_file.name
    else:
        st.info("Choose the bundled sample dataset or upload a CSV to get started.")
        st.stop()

    try:
        if uploaded_file is not None and not use_sample:
            uploaded_file.seek(0)
        raw_df = validate_and_load_csv(data_source)
    except (OSError, ValueError) as exc:
        st.error(f"Could not load this dataset: {exc}")
        st.info(
            "Upload a non-empty CSV with these columns: "
            "`date`, `house_id`, `kwh_used`, `ac_hours`, `occupants`, `avg_temp_c`."
        )
        st.stop()

    with st.sidebar:
        st.caption(f"Loaded **{len(raw_df):,}** rows from {source_label}.")
        house_ids = sorted(raw_df["house_id"].astype(str).unique().tolist())
        house_options = ["All households", *house_ids]
        selected_house = st.selectbox("Household", house_options)

        min_date = pd.to_datetime(raw_df["date"]).min().date()
        max_date = pd.to_datetime(raw_df["date"]).max().date()
        selected_dates = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    if isinstance(selected_dates, (list, tuple)):
        if not selected_dates:
            start_date, end_date = min_date, max_date
        elif len(selected_dates) == 1:
            start_date = end_date = selected_dates[0]
        else:
            start_date, end_date = selected_dates[0], selected_dates[-1]
    elif selected_dates is None:
        start_date, end_date = min_date, max_date
    else:
        start_date = end_date = selected_dates
    house_filter = None if selected_house == "All households" else selected_house
    filtered_df = filter_usage_df(
        raw_df,
        house_id=house_filter,
        start_date=start_date,
        end_date=end_date,
    )
    if filtered_df.empty:
        st.warning("No usage rows match these filters. Choose a different household or date range.")
        st.stop()

    try:
        summary = compute_usage_summaries(filtered_df)
        total_kwh = summary["overall"]["total_kwh"]
        estimated_bill = calculate_slab_bill(total_kwh)
    except (TypeError, ValueError, KeyError) as exc:
        st.error(f"Unable to calculate summaries or the estimated bill: {exc}")
        st.info("Check that usage values are valid, non-negative numbers.")
        st.stop()

    peak_days = summary["overall"]["peak_usage_days"]
    peak_day_label = _format_peak_days(peak_days)
    peak_metric = f"{peak_day_label} · {summary['overall']['peak_kwh']:,.2f} kWh"
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Total usage", f"{total_kwh:,.2f} kWh")
    kpi_cols[1].metric(
        "Average daily usage",
        f"{summary['overall']['average_daily_kwh']:,.2f} kWh",
    )
    kpi_cols[2].metric("Peak usage day(s)", peak_metric)
    kpi_cols[3].metric(
        "Estimated bill",
        f"{estimated_bill['total_bill']:,.2f} sample units",
    )

    st.subheader("Usage trends")
    _render_trend_charts(summary)

    with st.expander("Bill estimate and slab breakdown", expanded=True):
        _render_bill_estimate(total_kwh)

    st.subheader("Filtered data preview")
    st.caption(
        f"Showing the first 100 of {len(filtered_df):,} rows after household and date filters."
    )
    st.dataframe(filtered_df.head(100), width="stretch", hide_index=True)

    pattern_fingerprint = (
        source_label,
        selected_house,
        str(start_date),
        str(end_date),
        len(filtered_df),
        round(total_kwh, 6),
    )
    if st.session_state.get("_pattern_fingerprint") != pattern_fingerprint:
        st.session_state.pop("pattern_result", None)
        st.session_state["_pattern_fingerprint"] = pattern_fingerprint

    st.subheader("AI pattern explanation and saving tips")
    st.caption("Only compact computed metrics and up to eight selected rows are sent for this explanation.")
    if st.button("Generate pattern explanation and 5 tips", type="primary"):
        compact_rows = filtered_df.loc[:, list(REQUIRED_COLUMNS)].head(8)
        with st.spinner("Generating pattern explanation and practical tips..."):
            st.session_state["pattern_result"] = generate_patterns_and_tips(
                summary,
                compact_rows,
            )

    pattern_result = st.session_state.get("pattern_result")
    if pattern_result:
        if pattern_result["ok"]:
            st.markdown("**Observed pattern**")
            st.write(pattern_result["pattern_explanation"])
            st.markdown("**Five actionable tips**")
            for index, tip in enumerate(pattern_result["tips"], start=1):
                st.markdown(f"{index}. {tip}")
        else:
            st.error(pattern_result["error"])
            if "API key is missing" in pattern_result["error"]:
                st.info("Add `GROQ_API_KEY` to Streamlit secrets or your environment and retry.")

    st.subheader("What-if scenario")
    st.write("Ask for a usage change. The model extracts controls; Python calculates all kWh and bill results.")
    example_cols = st.columns(3)
    examples = (
        "What if I reduce household usage by 10%?",
        "What if AC runs max 4 hours a day?",
        "What if I save 2 kWh per day?",
    )
    for index, (column, example) in enumerate(zip(example_cols, examples)):
        with column:
            st.button(
                example,
                key=f"what_if_example_{index}",
                on_click=_set_question,
                args=(example,),
                width="stretch",
            )

    with st.form("what_if_form"):
        question = st.text_input(
            "Describe the scenario",
            key="what_if_query",
            placeholder="e.g. What if AC runs max 4 hours a day?",
        )
        submitted = st.form_submit_button("Parse and simulate")

    if submitted:
        with st.spinner("Parsing the scenario and calculating its bill..."):
            st.session_state["scenario_result"] = parse_what_if_to_json(
                question,
                summary,
                usage_df=filtered_df,
            )

    scenario_fingerprint = (
        *pattern_fingerprint,
        st.session_state.get("what_if_query", ""),
    )
    if st.session_state.get("_scenario_fingerprint") != scenario_fingerprint:
        st.session_state.pop("scenario_result", None)
        st.session_state["_scenario_fingerprint"] = scenario_fingerprint

    scenario_result = st.session_state.get("scenario_result")
    if scenario_result:
        if not scenario_result["ok"]:
            st.error(scenario_result["error"])
            if "API key is missing" in scenario_result["error"]:
                st.info("Add `GROQ_API_KEY` to Streamlit secrets or your environment and retry.")
        else:
            params = scenario_result["parameters"]
            st.caption(f"Scenario interpretation: {params['rationale']}")
            st.json(params)
            simulation = scenario_result.get("simulation")
            if simulation is not None:
                _render_scenario_comparison(simulation)


if __name__ == "__main__":
    main()
