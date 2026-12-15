"""TBS (The Bakery Shop) — Dynamic Site Selection Decision Support System."""

import numpy as np
import pandas as pd
import streamlit as st

from ahp import calculate_ahp, enforce_reciprocity
from data import (
    ALTERNATIVES_INFO,
    COMPANY_INFO,
    DEFAULT_AHP_MATRIX,
    get_default_decision_df,
)

st.set_page_config(page_title="TBS Site Selection DSS", page_icon="🥐", layout="wide")

META_COLS = ["Criterion", "Unit", "Type", "Preliminary Weight (%)"]


def init_session_state() -> None:
    if "company_name" not in st.session_state:
        st.session_state.company_name = COMPANY_INFO["name"]
    if "problem_title" not in st.session_state:
        st.session_state.problem_title = COMPANY_INFO["problem_title"]
    if "problem_desc" not in st.session_state:
        st.session_state.problem_desc = COMPANY_INFO["problem_description"]
    if "decision_df" not in st.session_state:
        st.session_state.decision_df = get_default_decision_df()
    if "alternatives" not in st.session_state:
        st.session_state.alternatives = [
            col for col in st.session_state.decision_df.columns if col not in META_COLS
        ]
    if "ahp_matrix" not in st.session_state:
        st.session_state.ahp_matrix = DEFAULT_AHP_MATRIX.copy()
    if "ahp_results" not in st.session_state:
        st.session_state.ahp_results = calculate_ahp(st.session_state.ahp_matrix)


def compute_decision_matrix(df: pd.DataFrame, alt_cols: list[str], weights: np.ndarray):
    """Normalize Benefit/Cost criteria and compute weighted Decision Matrix scores."""
    raw = df[alt_cols].to_numpy(dtype=float)
    norm = np.zeros_like(raw, dtype=float)

    for i, c_type in enumerate(df["Type"]):
        row = raw[i]
        if c_type == "Benefit":
            max_val = np.max(row)
            norm[i] = row / max_val if max_val > 0 else 0.0
        else:  # Cost criterion (lower is better)
            positive_vals = row[row > 0]
            min_val = np.min(positive_vals) if len(positive_vals) > 0 else 0.0
            norm[i] = np.where(row > 0, min_val / row, 1.0) if min_val > 0 else 0.0

    weighted = norm * weights[:, np.newaxis]
    scores = np.sum(weighted, axis=0)
    return norm, weighted, scores


init_session_state()

st.title(f"🥐 {st.session_state.company_name} — Decision Support System")
st.caption(st.session_state.problem_title)

with st.sidebar:
    st.header("📌 Project Navigation")
    st.markdown(
        """
        **DSS Workflow:**
- ✅ **Step 1:** Problem & Alternatives Setup
- ✅ **Step 2:** Criteria & Data Matrix
- ✅ **Step 3:** AHP Weights & Consistency
- ✅ **Step 4:** Decision Matrix & Ranking
        """
    )
    st.divider()
    st.subheader("Active Weight Source")
    weight_source = st.radio(
        "Select primary weights for recommendation:",
        options=["AHP Derived Weights", "Preliminary (Manual) Weights"],
        index=0,
    )
    st.session_state.weight_source = weight_source

    if st.button("🔄 Reset All Data to TBS Defaults", use_container_width=True):
        default_df = get_default_decision_df()
        st.session_state.company_name = COMPANY_INFO["name"]
        st.session_state.problem_title = COMPANY_INFO["problem_title"]
        st.session_state.problem_desc = COMPANY_INFO["problem_description"]
        st.session_state.decision_df = default_df
        st.session_state.alternatives = [c for c in default_df.columns if c not in META_COLS]
        st.session_state.ahp_matrix = DEFAULT_AHP_MATRIX.copy()
        st.session_state.ahp_results = calculate_ahp(DEFAULT_AHP_MATRIX)
        st.rerun()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1️⃣ Problem & Alternatives Setup",
        "2️⃣ Criteria & Data Input",
        "3️⃣ AHP Weights & Consistency",
        "4️⃣ Decision Matrix & Final Results",
    ]
)

# ==================== TAB 1: DYNAMIC PROBLEM & ALTERNATIVES ====================
with tab1:
    st.subheader("🏢 Company & Business Problem Definition")
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.session_state.company_name = st.text_input(
            "Company / Organization Name", value=st.session_state.company_name
        )
        st.session_state.problem_title = st.text_input(
            "Decision Problem Title", value=st.session_state.problem_title
        )
        st.session_state.problem_desc = st.text_area(
            "Problem Description & Objective", value=st.session_state.problem_desc, height=110
        )

    with col_b:
        st.markdown("#### ⚙️ Manage Alternatives Dynamically")
        st.caption("Rename existing alternatives, add new ones, or remove options for any case study.")

        updated_alts = []
        for idx, alt_name in enumerate(st.session_state.alternatives):
            c_in, c_del = st.columns([4, 1])
            with c_in:
                new_name = st.text_input(
                    f"Alternative {idx + 1}",
                    value=alt_name,
                    key=f"alt_name_input_{idx}",
                    label_visibility="collapsed",
                )
                updated_alts.append(new_name.strip() if new_name.strip() else alt_name)
            with c_del:
                if len(st.session_state.alternatives) > 2:
                    if st.button("🗑️", key=f"del_alt_{idx}", help="Remove alternative"):
                        df_copy = st.session_state.decision_df.drop(columns=[alt_name])
                        st.session_state.decision_df = df_copy
                        st.session_state.alternatives.pop(idx)
                        st.rerun()

        # Apply renamed alternative columns to decision_df
        if updated_alts != st.session_state.alternatives and len(set(updated_alts)) == len(updated_alts):
            rename_map = dict(zip(st.session_state.alternatives, updated_alts))
            st.session_state.decision_df = st.session_state.decision_df.rename(columns=rename_map)
            st.session_state.alternatives = updated_alts
            st.rerun()

        c_new, c_add = st.columns([3, 1.3])
        with c_new:
            new_alt_label = st.text_input(
                "New Alternative Name",
                placeholder="e.g., Site D (Maadi)",
                label_visibility="collapsed",
            )
        with c_add:
            if st.button("➕ Add Alternative", use_container_width=True):
                candidate = (
                    new_alt_label.strip()
                    if new_alt_label.strip()
                    else f"Option {len(st.session_state.alternatives) + 1}"
                )
                if candidate not in st.session_state.alternatives:
                    st.session_state.alternatives.append(candidate)
                    st.session_state.decision_df[candidate] = 5.0
                    st.rerun()
                else:
                    st.warning("Alternative name already exists.")

    if st.session_state.company_name == COMPANY_INFO["name"]:
        st.divider()
        st.markdown("### 📍 TBS Default Candidate Profiles (Greater Cairo)")
        alt_cols = st.columns(len(ALTERNATIVES_INFO))
        for idx, alt in enumerate(ALTERNATIVES_INFO):
            with alt_cols[idx]:
                with st.container(border=True):
                    st.markdown(f"#### {alt['code']}: {alt['name']}")
                    st.markdown(f"**Opportunity:** {alt['opportunity']}")
                    st.markdown(f"**Challenge:** {alt['challenge']}")

# ==================== TAB 2: DYNAMIC CRITERIA & DATA INPUT ====================
with tab2:
    st.subheader("📊 Decision Criteria, Alternative Values & Preliminary Weights")
    st.write(
        "Add/remove rows to customize criteria, edit names, units, **Benefit/Cost** types, weights, "
        "and scores. Changes propagate automatically to AHP and Decision Matrix tabs."
    )

    dynamic_col_config = {
        "Criterion": st.column_config.TextColumn("Criterion", required=True),
        "Unit": st.column_config.TextColumn("Unit"),
        "Type": st.column_config.SelectboxColumn("Type", options=["Benefit", "Cost"], required=True),
        "Preliminary Weight (%)": st.column_config.NumberColumn(
            "Preliminary Weight (%)", min_value=0.0, max_value=100.0, step=1.0, format="%.2f"
        ),
    }
    for alt in st.session_state.alternatives:
        dynamic_col_config[alt] = st.column_config.NumberColumn(alt, min_value=0.0, step=0.5)

    edited_df = st.data_editor(
        st.session_state.decision_df,
        use_container_width=True,
        num_rows="dynamic",
        column_config=dynamic_col_config,
        key="decision_matrix_editor",
    )

    # Clean empty/new rows added via UI
    edited_df = edited_df.dropna(subset=["Criterion"]).copy()
    edited_df["Criterion"] = edited_df["Criterion"].astype(str)
    edited_df["Unit"] = edited_df["Unit"].fillna("Score (1-10)")
    edited_df["Type"] = edited_df["Type"].fillna("Benefit")
    edited_df["Preliminary Weight (%)"] = edited_df["Preliminary Weight (%)"].fillna(0.0)
    for alt in st.session_state.alternatives:
        edited_df[alt] = edited_df[alt].fillna(1.0)

    st.session_state.decision_df = edited_df

    # Sync AHP matrix dimension if number of criteria changed
    n_criteria = len(edited_df)
    if n_criteria >= 2 and st.session_state.ahp_matrix.shape[0] != n_criteria:
        st.session_state.ahp_matrix = np.eye(n_criteria, dtype=float)
        st.session_state.ahp_results = calculate_ahp(st.session_state.ahp_matrix)

    total_prelim = float(edited_df["Preliminary Weight (%)"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Criteria", n_criteria)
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

# ==================== TAB 3: DYNAMIC AHP ====================
with tab3:
    st.subheader("🧮 Analytic Hierarchy Process (AHP) — Pairwise Comparison & Weights")
    n_crit = len(st.session_state.decision_df)
    if n_crit < 2:
        st.warning("Please add at least 2 criteria in Tab 2 to run AHP.")
    else:
        crit_codes = [f"C{i+1}" for i in range(n_crit)]
        crit_labels = [
            f"C{i+1}: {name}" for i, name in enumerate(st.session_state.decision_df["Criterion"])
        ]
        st.caption(" **Criteria Legend:** " + " | ".join(crit_labels))

        ahp_df = pd.DataFrame(st.session_state.ahp_matrix, index=crit_codes, columns=crit_codes)

        col_btns1, col_btns2, _ = st.columns([1.2, 1.4, 2.4])
        with col_btns1:
            calc_clicked = st.button("🚀 Calculate AHP", type="primary", use_container_width=True)
        with col_btns2:
            if st.button("↩️ Reset AHP Matrix", use_container_width=True):
                if n_crit == DEFAULT_AHP_MATRIX.shape[0]:
                    st.session_state.ahp_matrix = DEFAULT_AHP_MATRIX.copy()
                else:
                    st.session_state.ahp_matrix = np.eye(n_crit, dtype=float)
                st.session_state.ahp_results = calculate_ahp(st.session_state.ahp_matrix)
                st.rerun()

        edited_ahp_df = st.data_editor(
            ahp_df,
            use_container_width=True,
            column_config={
                code: st.column_config.NumberColumn(code, min_value=0.1111, max_value=9.0, step=0.1, format="%.4f")
                for code in crit_codes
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
        m3.metric(f"Random Index (RI, n={n_crit})", f"{res['ri']:.2f}")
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
            a_df = pd.DataFrame(res["pairwise_matrix"], index=crit_codes, columns=crit_codes)
            a_df.loc["Column Sum"] = res["col_sums"]
            st.dataframe(a_df.style.format("{:.4f}"), use_container_width=True)

            st.markdown("**2. Column-Normalized Matrix ($\\tilde{n}_{ij}$) & Priority Vector ($w_i$)**")
            norm_df = pd.DataFrame(res["normalized_matrix"], index=crit_codes, columns=crit_codes)
            norm_df["Weight (w_i)"] = res["weights"]
            st.dataframe(norm_df.style.format("{:.4f}"), use_container_width=True)

            st.markdown("**3. Weighted Sum ($A \\times w$) & Consistency Vector ($\\lambda_i$)**")
            cons_df = pd.DataFrame(
                {
                    "Criterion": crit_codes,
                    "Weight (w_i)": res["weights"],
                    "Weighted Sum (A×w)_i": res["weighted_sum"],
                    "Consistency Vector (λ_i)": res["consistency_vector"],
                }
            )
            st.dataframe(cons_df, use_container_width=True, hide_index=True)

# ==================== TAB 4: DECISION MATRIX & COMPARISON ====================
with tab4:
    st.subheader("🏁 Decision Matrix Evaluation, Technique Comparison & Final Recommendation")

    df = st.session_state.decision_df
    alts = st.session_state.alternatives
    ahp_w = st.session_state.ahp_results["weights"]
    prelim_raw = df["Preliminary Weight (%)"].to_numpy(dtype=float)
    prelim_w = prelim_raw / np.sum(prelim_raw) if np.sum(prelim_raw) > 0 else np.ones(len(df)) / len(df)

    norm_mat, weighted_ahp_mat, scores_ahp = compute_decision_matrix(df, alts, ahp_w)
    _, weighted_prelim_mat, scores_prelim = compute_decision_matrix(df, alts, prelim_w)

    active_is_ahp = st.session_state.weight_source == "AHP Derived Weights"
    active_scores = scores_ahp if active_is_ahp else scores_prelim
    active_weighted_mat = weighted_ahp_mat if active_is_ahp else weighted_prelim_mat

    ranking_df = pd.DataFrame(
        {
            "Alternative": alts,
            "AHP + Decision Matrix Score": np.round(scores_ahp, 4),
            "AHP Rank": pd.Series(scores_ahp).rank(ascending=False, method="min").astype(int),
            "Preliminary + Decision Matrix Score": np.round(scores_prelim, 4),
            "Preliminary Rank": pd.Series(scores_prelim).rank(ascending=False, method="min").astype(int),
        }
    ).sort_values(
        by="AHP + Decision Matrix Score" if active_is_ahp else "Preliminary + Decision Matrix Score",
        ascending=False,
    )

    best_alt = ranking_df.iloc[0]["Alternative"]
    best_score = ranking_df.iloc[0][
        "AHP + Decision Matrix Score" if active_is_ahp else "Preliminary + Decision Matrix Score"
    ]

    st.success(
        f"🏆 **Recommended Decision ({st.session_state.weight_source}):** **{best_alt}** "
        f"with an overall weighted score of **{best_score:.4f}**."
    )

    col_r1, col_r2 = st.columns([1.2, 1])
    with col_r1:
        st.markdown("### 🥇 Final Ranking & Method Comparison")
        st.dataframe(ranking_df, use_container_width=True, hide_index=True)
    with col_r2:
        st.markdown("### 📊 Score Comparison Chart")
        comp_chart_df = ranking_df.set_index("Alternative")[
            ["AHP + Decision Matrix Score", "Preliminary + Decision Matrix Score"]
        ]
        st.bar_chart(comp_chart_df)

    # Automatic comparison insight between the two weighting approaches
    top_ahp = alts[int(np.argmax(scores_ahp))]
    top_prelim = alts[int(np.argmax(scores_prelim))]
    st.markdown("### ⚖️ Cross-Method Comparison Insight")
    if top_ahp == top_prelim:
        st.info(
            f"**Consistent Outcome:** Both **AHP-Weighted Decision Matrix** and **Preliminary-Weighted Decision Matrix** "
            f"select **{top_ahp}** as the #1 alternative, confirming decision robustness."
        )
    else:
        st.warning(
            f"**Divergent Outcome:** AHP-Weighted Decision Matrix ranks **{top_ahp}** first, whereas "
            f"Preliminary-Weighted Decision Matrix ranks **{top_prelim}** first. This difference occurs because "
            f"AHP pairwise comparisons assign higher relative priority to top-ranked criteria compared to direct manual estimates."
        )

    with st.expander("📐 View Step-by-Step Decision Matrix Calculations"):
        st.markdown("**1. Normalized Decision Matrix ($r_{ij}$) — Benefit ($x/\\max$) & Cost ($\\min/x$)**")
        norm_table = pd.DataFrame(norm_mat, index=df["Criterion"], columns=alts)
        st.dataframe(norm_table.style.format("{:.4f}"), use_container_width=True)

        st.markdown(f"**2. Weighted Normalized Matrix ($w_j \\cdot r_{{ij}}$) using {st.session_state.weight_source}**")
        weighted_table = pd.DataFrame(active_weighted_mat, index=df["Criterion"], columns=alts)
        weighted_table.loc["Total Score"] = active_scores
        st.dataframe(weighted_table.style.format("{:.4f}"), use_container_width=True)
