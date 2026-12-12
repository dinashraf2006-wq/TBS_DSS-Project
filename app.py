"""TBS (The Bakery Shop) — Site Selection Decision Support System (Part 1: Person 5)."""

import numpy as np
import pandas as pd
import streamlit as st

from ahp import calculate_ahp, enforce_reciprocity
from data import (
    ALTERNATIVES_INFO,
    COMPANY_INFO,
    CRITERIA_CODES,
    DEFAULT_AHP_MATRIX,
    get_default_decision_df,
)

st.set_page_config(page_title="TBS Site Selection DSS", page_icon="🥐", layout="wide")


def init_session_state() -> None:
    if "company_name" not in st.session_state:
        st.session_state.company_name = COMPANY_INFO["name"]
    if "problem_title" not in st.session_state:
        st.session_state.problem_title = COMPANY_INFO["problem_title"]
    if "decision_df" not in st.session_state:
        st.session_state.decision_df = get_default_decision_df()
    if "ahp_matrix" not in st.session_state:
        st.session_state.ahp_matrix = DEFAULT_AHP_MATRIX.copy()
    if "ahp_results" not in st.session_state:
        st.session_state.ahp_results = calculate_ahp(st.session_state.ahp_matrix)


init_session_state()

st.title("🥐 TBS (The Bakery Shop) — Site Selection DSS")
st.caption(
    "Decision Support System for Selecting the Best Flagship Bakery-Café & Dark Kitchen Hub in Greater Cairo"
)

with st.sidebar:
    st.header("📌 Project Navigation")
    st.markdown(
        """
        **Team Workflow:**
        - ✅ **Part 1:** Company & Problem Analysis
        - ✅ **Part 2:** Criteria & Decision Matrix Data
        - ✅ **Part 3:** AHP Weights & Consistency
        - 🔧 **Part 5 (Current):** DSS Interface & AHP Integration
        - ⏳ **Part 4 & 6:** Decision Matrix & Final Results
        """
    )
    st.divider()
    st.subheader("Active Weight Source")
    weight_source = st.radio(
        "Select weights to pass downstream:",
        options=["AHP Derived Weights", "Preliminary (Manual) Weights"],
        index=0,
    )
    st.session_state.weight_source = weight_source

    if st.button("🔄 Reset All Data to Defaults", use_container_width=True):
        st.session_state.company_name = COMPANY_INFO["name"]
        st.session_state.problem_title = COMPANY_INFO["problem_title"]
        st.session_state.decision_df = get_default_decision_df()
        st.session_state.ahp_matrix = DEFAULT_AHP_MATRIX.copy()
        st.session_state.ahp_results = calculate_ahp(DEFAULT_AHP_MATRIX)
        st.rerun()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1️⃣ Company & Problem Overview",
        "2️⃣ Sites & Criteria Data Input",
        "3️⃣ AHP Weights & Consistency",
        "4️⃣ Decision Matrix & Results (Part 2)",
    ]
)

with tab1:
    st.subheader("🏢 Company & Business Problem Overview")
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.session_state.company_name = st.text_input(
            "Company / Organization Name", value=st.session_state.company_name
        )
        st.session_state.problem_title = st.text_input(
            "Decision Problem Title", value=st.session_state.problem_title
        )
        st.info(f"**Founded:** {COMPANY_INFO['founded']}\n\n{COMPANY_INFO['overview']}")

    with col_b:
        st.markdown("#### 🎯 Proposed Expansion Concept")
        st.write(COMPANY_INFO["problem_description"])
        st.markdown(
            """
            - **Flagship Bakery-Café:** Walk-in dining, freshly baked goods, sandwiches, & coffee.
            - **Dark Kitchen Hub:** Dedicated kitchen for online delivery orders across nearby zones.
            """
        )

    st.divider()
    st.markdown("### 📍 Candidate Alternatives (Greater Cairo)")
    alt_cols = st.columns(3)
    for idx, alt in enumerate(ALTERNATIVES_INFO):
        with alt_cols[idx]:
            with st.container(border=True):
                st.markdown(f"#### {alt['code']}: {alt['name']}")
                st.markdown(f"**Opportunity:** {alt['opportunity']}")
                st.markdown(f"**Challenge:** {alt['challenge']}")

with tab2:
    st.subheader("📊 Decision Criteria, Site Values & Preliminary Weights")
    st.write(
        "Edit any site value, criterion type (**Benefit** / **Cost**), or preliminary weight below. "
        "Changes are saved automatically for downstream Decision Matrix calculations."
    )

    edited_df = st.data_editor(
        st.session_state.decision_df,
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "Criterion": st.column_config.TextColumn("Criterion", disabled=True),
            "Unit": st.column_config.TextColumn("Unit"),
            "Type": st.column_config.SelectboxColumn("Type", options=["Benefit", "Cost"], required=True),
            "Preliminary Weight (%)": st.column_config.NumberColumn(
                "Preliminary Weight (%)", min_value=0.0, max_value=100.0, step=1.0, format="%.2f"
            ),
            "Site A (New Cairo)": st.column_config.NumberColumn("Site A (New Cairo)", min_value=0.0),
            "Site B (Sheikh Zayed)": st.column_config.NumberColumn("Site B (Sheikh Zayed)", min_value=0.0),
            "Site C (Zamalek)": st.column_config.NumberColumn("Site C (Zamalek)", min_value=0.0),
        },
        key="decision_matrix_editor",
    )
    st.session_state.decision_df = edited_df

    total_prelim = float(edited_df["Preliminary Weight (%)"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Criteria", len(edited_df))
    c2.metric(
        "Benefit / Cost Split",
        f"{(edited_df['Type'] == 'Benefit').sum()} Benefit / {(edited_df['Type'] == 'Cost').sum()} Cost",
    )
    c3.metric(
        "Preliminary Weight Sum",
        f"{total_prelim:.2f}%",
        delta="Valid (100%)" if abs(total_prelim - 100.0) < 1e-6 else f"{total_prelim - 100.0:+.2f}% from 100%",
        delta_color="normal" if abs(total_prelim - 100.0) < 1e-6 else "inverse",
    )

    if abs(total_prelim - 100.0) >= 1e-6:
        st.warning("Preliminary weights do not sum to 100%. Click below to normalize them automatically.")
        if st.button("⚖️ Normalize Preliminary Weights to 100%"):
            if total_prelim > 0:
                normalized_df = edited_df.copy()
                normalized_df["Preliminary Weight (%)"] = (
                    normalized_df["Preliminary Weight (%)"] / total_prelim * 100.0
                ).round(2)
                st.session_state.decision_df = normalized_df
                st.rerun()

with tab3:
    st.subheader("🧮 Analytic Hierarchy Process (AHP) — Pairwise Comparison & Weights")
    st.write(
        "Edit the upper-triangular pairwise comparisons (Saaty scale `1/9` to `9`). "
        "Reciprocal values ($a_{ji} = 1 / a_{ij}$) and the diagonal ($a_{ii} = 1$) are enforced automatically."
    )

    ahp_df = pd.DataFrame(st.session_state.ahp_matrix, index=CRITERIA_CODES, columns=CRITERIA_CODES)

    col_btns1, col_btns2, _ = st.columns([1.2, 1.4, 2.4])
    with col_btns1:
        calc_clicked = st.button("🚀 Calculate AHP", type="primary", use_container_width=True)
    with col_btns2:
        if st.button("↩️ Reset AHP Matrix (Person 3)", use_container_width=True):
            st.session_state.ahp_matrix = DEFAULT_AHP_MATRIX.copy()
            st.session_state.ahp_results = calculate_ahp(DEFAULT_AHP_MATRIX)
            st.rerun()

    edited_ahp_df = st.data_editor(
        ahp_df,
        use_container_width=True,
        column_config={
            code: st.column_config.NumberColumn(code, min_value=0.1111, max_value=9.0, step=0.1, format="%.4f")
            for code in CRITERIA_CODES
        },
        key="ahp_matrix_editor",
    )

    if calc_clicked:
        try:
            enforced = enforce_reciprocity(edited_ahp_df.to_numpy(dtype=float))
            st.session_state.ahp_matrix = enforced
            st.session_state.ahp_results = calculate_ahp(enforced)
            st.success("AHP weights and consistency ratio recalculated!")
        except ValueError as err:
            st.error(f"Invalid pairwise comparison value: {err}")

    res = st.session_state.ahp_results

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Principal Eigenvalue (λ_max)", f"{res['lambda_max']:.4f}")
    m2.metric("Consistency Index (CI)", f"{res['ci']:.5f}")
    m3.metric("Random Index (RI, n=7)", f"{res['ri']:.2f}")
    m4.metric(
        "Consistency Ratio (CR)",
        f"{res['cr'] * 100:.2f}%",
        delta="Consistent (< 10%)" if res["is_consistent"] else "Inconsistent (≥ 10%)",
        delta_color="normal" if res["is_consistent"] else "inverse",
    )

    if res["is_consistent"]:
        st.success(f"✅ Pairwise judgments are **mathematically consistent** (CR = {res['cr']:.4f} < 0.10).")
    else:
        st.error(
            f"⚠️ Pairwise judgments are **inconsistent** (CR = {res['cr']:.4f} ≥ 0.10). "
            "Please revise the upper-triangular comparisons."
        )

    st.markdown("### 📈 Derived AHP Weights vs. Preliminary Weights")
    prelim_pct = st.session_state.decision_df["Preliminary Weight (%)"].to_numpy(dtype=float)
    ahp_pct = res["weights"] * 100.0

    weights_summary_df = pd.DataFrame(
        {
            "Criterion": st.session_state.decision_df["Criterion"],
            "Type": st.session_state.decision_df["Type"],
            "AHP Weight (w_i)": np.round(res["weights"], 4),
            "AHP Weight (%)": np.round(ahp_pct, 2),
            "Preliminary Weight (%)": np.round(prelim_pct, 2),
            "Difference (%)": np.round(ahp_pct - prelim_pct, 2),
        }
    )

    col_tbl, col_cht = st.columns([1.2, 1])
    with col_tbl:
        st.dataframe(weights_summary_df, use_container_width=True, hide_index=True)
    with col_cht:
        chart_df = weights_summary_df.set_index("Criterion")[["AHP Weight (%)", "Preliminary Weight (%)"]]
        st.bar_chart(chart_df)

    with st.expander("🔍 View Step-by-Step AHP Matrices (Normalized Matrix & Consistency Vector)"):
        st.markdown("**1. Enforced Reciprocal Pairwise Matrix ($A$) & Column Sums ($S_j$)**")
        a_df = pd.DataFrame(res["pairwise_matrix"], index=CRITERIA_CODES, columns=CRITERIA_CODES)
        a_df.loc["Column Sum"] = res["col_sums"]
        st.dataframe(a_df.style.format("{:.4f}"), use_container_width=True)

        st.markdown("**2. Column-Normalized Matrix ($\\tilde{n}_{ij}$) & Priority Vector ($w_i$)**")
        norm_df = pd.DataFrame(res["normalized_matrix"], index=CRITERIA_CODES, columns=CRITERIA_CODES)
        norm_df["Weight (w_i)"] = res["weights"]
        st.dataframe(norm_df.style.format("{:.4f}"), use_container_width=True)

        st.markdown("**3. Weighted Sum ($A \\times w$) & Consistency Vector ($\\lambda_i$)**")
        cons_df = pd.DataFrame(
            {
                "Criterion": CRITERIA_CODES,
                "Weight (w_i)": res["weights"],
                "Weighted Sum (A×w)_i": res["weighted_sum"],
                "Consistency Vector (λ_i)": res["consistency_vector"],
            }
        )
        st.dataframe(cons_df, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("🏁 Decision Matrix Evaluation & Final Results (Person 6 Integration)")
    st.info(
        "This section is ready for **Person 6** to plug in **Person 4's Decision Matrix** calculations "
        "(Benefit/Cost normalization, weighted scoring, alternative ranking, comparison charts, and "
        "final recommendation)."
    )

    active_weights = (
        res["weights"]
        if st.session_state.weight_source == "AHP Derived Weights"
        else st.session_state.decision_df["Preliminary Weight (%)"].to_numpy(dtype=float) / 100.0
    )

    st.markdown("#### 📦 Data Ready in `st.session_state` for Person 6:")
    st.write(f"- **Active Weight Source:** `{st.session_state.weight_source}`")
    st.write("- **Criteria & Site Values (`st.session_state.decision_df`):**")
    st.dataframe(st.session_state.decision_df, use_container_width=True, hide_index=True)
    st.write("- **Active Weight Vector (`w`):**", np.round(active_weights, 4).tolist())