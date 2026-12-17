"""TBS Dynamic Site Selection DSS — AHP + Weighted Decision Matrix."""
import numpy as np
import pandas as pd
import streamlit as st

from data import (
    COMPANY_INFO, DEFAULT_ALTERNATIVES, DEFAULT_AHP_MATRIX,
    META_COLS, SAATY_RI, get_default_decision_df,
)
from ahp import calculate_ahp, enforce_reciprocity

st.set_page_config(page_title="TBS Site Selection DSS", page_icon="🥐", layout="wide")

def resize_matrix(old, n):
    """Resize pairwise matrix while preserving existing comparisons."""
    new = np.eye(n, dtype=float)
    old = np.asarray(old, dtype=float)
    keep = min(old.shape[0], n)
    if keep:
        new[:keep, :keep] = old[:keep, :keep]
    return new

def init_state():
    defaults = {
        "company_name": COMPANY_INFO["name"],
        "problem_title": COMPANY_INFO["problem_title"],
        "problem_desc": COMPANY_INFO["problem_description"],
        "decision_df": get_default_decision_df(),
        "alternatives": [x["name"] for x in DEFAULT_ALTERNATIVES],
        "alternative_profiles": {x["name"]: {k:x[k] for k in ("description","opportunity","challenge")} for x in DEFAULT_ALTERNATIVES},
        "ahp_matrix": DEFAULT_AHP_MATRIX.copy(),
        "ahp_results": calculate_ahp(DEFAULT_AHP_MATRIX),
        "weight_source": "AHP Derived Weights",
        "calculated_results": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def normalize_preliminary(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Preliminary weights must be finite and non-negative.")
    total = values.sum()
    if total <= 0:
        raise ValueError("At least one preliminary weight must be greater than zero.")
    return values / total

def compute_decision_matrix(df, alternatives, weights):
    if df.empty or not alternatives:
        raise ValueError("Add at least one criterion and one alternative.")
    raw = df[alternatives].to_numpy(dtype=float)
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Alternative values must be finite and non-negative.")
    if len(weights) != len(df):
        raise ValueError("The number of weights must match the number of criteria.")
    norm = np.zeros_like(raw, dtype=float)
    for i, kind in enumerate(df["Type"]):
        row = raw[i]
        if kind == "Benefit":
            maximum = row.max()
            norm[i] = row / maximum if maximum > 0 else 0.0
        else:
            # For cost criteria, zero is treated as the best possible (zero cost).
            positive = row[row > 0]
            minimum = positive.min() if len(positive) else 0.0
            if (row == 0).any():
                norm[i] = np.where(row == 0, 1.0, minimum / np.where(row == 0, 1.0, row)) if minimum > 0 else (row == 0).astype(float)
            else:
                norm[i] = minimum / row if minimum > 0 else 0.0
    weighted = norm * np.asarray(weights)[:, None]
    return norm, weighted, weighted.sum(axis=0)

def manual_independent_scores(df, alternatives, weights):
    """Independent scalar-loop calculation used to validate DSS output."""
    results = []
    for j, alt in enumerate(alternatives):
        total = 0.0
        for i in range(len(df)):
            vals = [float(df.iloc[i][a]) for a in alternatives]
            current = float(df.iloc[i][alt])
            if df.iloc[i]["Type"] == "Benefit":
                best = max(vals)
                normalized = current / best if best else 0.0
            else:
                positives = [v for v in vals if v > 0]
                best_cost = min(positives) if positives else 0.0
                normalized = (1.0 if current == 0 else (best_cost/current if best_cost else 0.0))
            total += normalized * float(weights[i])
        results.append(total)
    return np.asarray(results)

def reset_all():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_state()

init_state()

st.title(f"🥐 {st.session_state.company_name} — Decision Support System")
st.caption(st.session_state.problem_title)

with st.sidebar:
    st.header("Project Navigation")
    st.write("1. Problem & Alternatives")
    st.write("2. Criteria & Data")
    st.write("3. AHP & Consistency")
    st.write("4. Decision Matrix & Results")
    st.divider()
    st.session_state.weight_source = st.radio(
        "Weight source",
        ["AHP Derived Weights", "Preliminary (Manual) Weights"],
        index=0 if st.session_state.weight_source == "AHP Derived Weights" else 1,
    )
    if st.button("Reset all data to defaults", use_container_width=True):
        reset_all()
        st.rerun()

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Problem & Alternatives",
    "2️⃣ Criteria & Data",
    "3️⃣ AHP & Consistency",
    "4️⃣ Decision Matrix & Results",
])

with tab1:
    st.subheader("Company and decision problem")
    st.session_state.company_name = st.text_input("Company name", st.session_state.company_name, key="company_name_input")
    st.session_state.problem_title = st.text_input("Decision problem title", st.session_state.problem_title, key="problem_title_input")
    st.session_state.problem_desc = st.text_area("Problem description", st.session_state.problem_desc, height=110, key="problem_desc_input")

    st.divider()
    st.subheader("Manage alternatives")
    st.caption("Alternative descriptions and other profile details remain attached when you rename an alternative.")
    for index, old_name in enumerate(list(st.session_state.alternatives)):
        profile = st.session_state.alternative_profiles.setdefault(old_name, {"description":"","opportunity":"","challenge":""})
        with st.container(border=True):
            cols = st.columns([3, 1])
            with cols[0]:
                new_name = st.text_input("Alternative name", old_name, key=f"rename_{index}_{old_name}")
            with cols[1]:
                st.write("")
                st.write("")
                if len(st.session_state.alternatives) > 2 and st.button("Delete", key=f"delete_{index}_{old_name}"):
                    st.session_state.decision_df = st.session_state.decision_df.drop(columns=[old_name])
                    st.session_state.alternatives.remove(old_name)
                    st.session_state.alternative_profiles.pop(old_name, None)
                    st.session_state.calculated_results = None
                    st.rerun()
            if new_name.strip() and new_name.strip() != old_name:
                if new_name.strip() in st.session_state.alternatives:
                    st.warning("That alternative name already exists.")
                elif st.button("Save rename", key=f"save_rename_{index}_{old_name}"):
                    new = new_name.strip()
                    st.session_state.decision_df = st.session_state.decision_df.rename(columns={old_name:new})
                    st.session_state.alternatives[index] = new
                    st.session_state.alternative_profiles[new] = st.session_state.alternative_profiles.pop(old_name)
                    st.session_state.calculated_results = None
                    st.rerun()
            profile["description"] = st.text_area("Description", profile.get("description",""), key=f"desc_{index}_{old_name}")
            profile["opportunity"] = st.text_area("Opportunity", profile.get("opportunity",""), key=f"opp_{index}_{old_name}")
            profile["challenge"] = st.text_area("Challenge", profile.get("challenge",""), key=f"challenge_{index}_{old_name}")
            st.session_state.alternative_profiles[old_name] = profile

    st.markdown("#### Add a new alternative")
    with st.form("add_alternative_form", clear_on_submit=True):
        new_alt_name = st.text_input("New alternative name", placeholder="e.g. Site D (Maadi)")
        new_alt_desc = st.text_area("Description")
        new_alt_opp = st.text_input("Opportunity")
        new_alt_challenge = st.text_input("Challenge")
        add_alt = st.form_submit_button("Add alternative")
    if add_alt:
        candidate = new_alt_name.strip()
        if not candidate:
            st.error("Enter an alternative name.")
        elif candidate in st.session_state.alternatives:
            st.error("An alternative with that name already exists.")
        else:
            st.session_state.alternatives.append(candidate)
            st.session_state.decision_df[candidate] = 5.0
            st.session_state.alternative_profiles[candidate] = {
                "description":new_alt_desc.strip(), "opportunity":new_alt_opp.strip(),
                "challenge":new_alt_challenge.strip()
            }
            st.session_state.calculated_results = None
            st.success(f"{candidate} was added.")
            st.rerun()

with tab2:
    st.subheader("Criteria and alternative values")
    st.write("Edit criteria, units, Benefit/Cost type, preliminary weights, and alternative values.")
    df = st.session_state.decision_df.copy()
    config = {
        "Criterion": st.column_config.TextColumn("Criterion", required=True),
        "Unit": st.column_config.TextColumn("Unit"),
        "Type": st.column_config.SelectboxColumn("Type", options=["Benefit","Cost"], required=True),
        "Preliminary Weight (%)": st.column_config.NumberColumn("Preliminary Weight (%)", min_value=0.0, max_value=100.0, step=1.0),
    }
    for alt in st.session_state.alternatives:
        config[alt] = st.column_config.NumberColumn(alt, min_value=0.0, step=0.5)
    edited = st.data_editor(df, num_rows="dynamic", column_config=config, use_container_width=True, key="criteria_editor")
    edited = edited.dropna(subset=["Criterion"]).copy()
    if not edited.empty:
        edited["Criterion"] = edited["Criterion"].astype(str)
        edited["Unit"] = edited["Unit"].fillna("")
        edited["Type"] = edited["Type"].fillna("Benefit")
        edited["Preliminary Weight (%)"] = pd.to_numeric(edited["Preliminary Weight (%)"], errors="coerce").fillna(0.0)
        for alt in st.session_state.alternatives:
            edited[alt] = pd.to_numeric(edited[alt], errors="coerce").fillna(0.0)
    previous_n = st.session_state.ahp_matrix.shape[0]
    st.session_state.decision_df = edited
    n_criteria = len(edited)
    if n_criteria != previous_n:
        st.session_state.ahp_matrix = resize_matrix(st.session_state.ahp_matrix, n_criteria)
        if 1 <= n_criteria <= 10:
            st.session_state.ahp_results = calculate_ahp(st.session_state.ahp_matrix)
        st.session_state.calculated_results = None
        st.info(f"AHP matrix resized to {n_criteria} × {n_criteria}.")
    ri = SAATY_RI.get(n_criteria)
    c1,c2,c3 = st.columns(3)
    c1.metric("Number of criteria", n_criteria)
    c2.metric("Random Index (RI)", f"{ri:.2f}" if ri is not None else "Not available")
    c3.metric("Preliminary weight total", f"{edited['Preliminary Weight (%)'].sum():.2f}%" if n_criteria else "—")
    if n_criteria > 10:
        st.error("AHP supports up to 10 criteria because Saaty's RI table is available for n = 1 to 10.")
    if n_criteria and abs(float(edited["Preliminary Weight (%)"].sum()) - 100.0) > 0.01:
        if st.button("Normalize preliminary weights to 100%"):
            total = float(edited["Preliminary Weight (%)"].sum())
            if total > 0:
                edited["Preliminary Weight (%)"] = (edited["Preliminary Weight (%)"] / total * 100).round(2)
                st.session_state.decision_df = edited
                st.rerun()
            else:
                st.error("At least one preliminary weight must be greater than zero.")

with tab3:
    st.subheader("AHP pairwise comparisons")
    n = len(st.session_state.decision_df)
    if n < 2:
        st.warning("Add at least two criteria to calculate AHP.")
    elif n > 10:
        st.error("AHP is unavailable for more than 10 criteria.")
    else:
        labels = [f"C{i+1}: {name}" for i,name in enumerate(st.session_state.decision_df["Criterion"])]
        st.caption("Criteria: " + " | ".join(labels))
        codes = [f"C{i+1}" for i in range(n)]
        matrix_df = pd.DataFrame(st.session_state.ahp_matrix, index=codes, columns=codes)
        edited_matrix = st.data_editor(
            matrix_df, use_container_width=True,
            column_config={c:st.column_config.NumberColumn(c, min_value=1/9, max_value=9.0, step=0.1, format="%.4f") for c in codes},
            key=f"ahp_editor_{n}",
        )
        b1,b2 = st.columns(2)
        with b1:
            calculate_clicked = st.button("Calculate AHP", type="primary")
        with b2:
            if st.button("Reset pairwise matrix"):
                st.session_state.ahp_matrix = np.eye(n) if n != DEFAULT_AHP_MATRIX.shape[0] else DEFAULT_AHP_MATRIX.copy()
                st.session_state.ahp_results = calculate_ahp(st.session_state.ahp_matrix)
                st.session_state.calculated_results = None
                st.rerun()
        if calculate_clicked:
            try:
                result = calculate_ahp(edited_matrix.to_numpy(dtype=float))
                st.session_state.ahp_matrix = result["pairwise_matrix"]
                st.session_state.ahp_results = result
                st.session_state.calculated_results = None
            except (ValueError, ZeroDivisionError) as exc:
                st.error(f"AHP could not be calculated: {exc}")
        result = st.session_state.ahp_results
        if len(result["weights"]) == n:
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("λ max", f"{result['lambda_max']:.4f}")
            m2.metric("CI", f"{result['ci']:.5f}")
            m3.metric(f"RI (n={n})", f"{result['ri']:.2f}")
            m4.metric("CR", f"{result['cr']*100:.2f}%")
            if result["is_consistent"]:
                st.success("Pairwise comparisons are consistent (CR < 0.10).")
            else:
                st.error("Pairwise comparisons are inconsistent (CR ≥ 0.10). AHP weights are blocked from recommendation.")
            weight_table = pd.DataFrame({
                "Criterion": st.session_state.decision_df["Criterion"],
                "AHP weight": result["weights"],
                "AHP weight (%)": result["weights"]*100,
                "Preliminary weight (%)": st.session_state.decision_df["Preliminary Weight (%)"],
            })
            st.dataframe(weight_table, use_container_width=True, hide_index=True)
        else:
            st.warning("AHP results are out of date. Click Calculate AHP.")

with tab4:
    st.subheader("Decision Matrix and recommendation")
    df = st.session_state.decision_df.copy()
    alts = list(st.session_state.alternatives)
    if df.empty or not alts:
        st.warning("You need at least one criterion and one alternative.")
    else:
        st.markdown("#### Calculation formulas")
        with st.expander("View formulas used by the DSS", expanded=False):
            st.markdown(r"""
**Benefit criterion normalization**

\[
r_{ij}=\frac{x_{ij}}{\max_i(x_{ij})}
\]

**Cost criterion normalization**

\[
r_{ij}=\frac{\min_i(x_{ij})}{x_{ij}}
\]

A zero cost is treated as the best possible value and receives a normalized score of 1.

**AHP weighted score**

\[
S_j=\sum_{i=1}^{m} w_i r_{ij}
\]

**Preliminary weighted score**

\[
S_j^{(P)}=\sum_{i=1}^{m} p_i r_{ij},\quad \sum_i p_i=1
\]

**AHP consistency**

\[
CI=\frac{\lambda_{\max}-n}{n-1},\qquad CR=\frac{CI}{RI}
\]

AHP weights are accepted only when \(CR<0.10\).
""")
        source = st.session_state.weight_source
        if source == "AHP Derived Weights" and not st.session_state.ahp_results["is_consistent"]:
            st.error("Cannot calculate the recommendation with AHP weights because the pairwise comparisons are inconsistent. Correct the comparisons or select Preliminary (Manual) Weights.")
        else:
            try:
                if source == "AHP Derived Weights":
                    weights = st.session_state.ahp_results["weights"]
                else:
                    weights = normalize_preliminary(df["Preliminary Weight (%)"].to_numpy(dtype=float))
                if st.button("Calculate Results", type="primary"):
                    norm, weighted, scores = compute_decision_matrix(df, alts, weights)
                    manual_scores = manual_independent_scores(df, alts, weights)
                    st.session_state.calculated_results = {
                        "source":source, "weights":weights, "norm":norm,
                        "weighted":weighted, "scores":scores,
                        "manual_scores":manual_scores,
                    }
                result = st.session_state.calculated_results
                if result is not None and result["source"] == source:
                    ranking = pd.DataFrame({
                        "Alternative":alts,
                        "Weighted score":result["scores"],
                    }).sort_values("Weighted score", ascending=False).reset_index(drop=True)
                    ranking["Rank"] = np.arange(1, len(ranking)+1)
                    st.success(f"Recommended alternative: **{ranking.iloc[0]['Alternative']}** (score: {ranking.iloc[0]['Weighted score']:.4f})")
                    st.dataframe(ranking[["Rank","Alternative","Weighted score"]], use_container_width=True, hide_index=True)

                    winner = ranking.iloc[0]["Alternative"]
                    winner_index = alts.index(winner)
                    contributions = result["weighted"][:, winner_index]
                    explanation = pd.DataFrame({
                        "Criterion":df["Criterion"],
                        "Weight":result["weights"],
                        "Normalized performance":result["norm"][:,winner_index],
                        "Weighted contribution":contributions,
                    }).sort_values("Weighted contribution", ascending=False)
                    st.markdown(f"#### Why did {winner} rank first?")
                    st.write("The winner achieved the highest total weighted score. The table below shows which criteria contributed most to its result. A larger weighted contribution means that the alternative performed well on a criterion that also had a meaningful weight.")
                    st.dataframe(explanation, use_container_width=True, hide_index=True)
                    st.bar_chart(explanation.set_index("Criterion")[["Weighted contribution"]])

                    with st.expander("Normalized and weighted decision matrices"):
                        st.dataframe(pd.DataFrame(result["norm"], index=df["Criterion"], columns=alts), use_container_width=True)
                        st.dataframe(pd.DataFrame(result["weighted"], index=df["Criterion"], columns=alts), use_container_width=True)

                    st.markdown("#### Manual Calculation vs. DSS Validation")
                    diff = np.abs(result["scores"] - result["manual_scores"])
                    max_diff = float(diff.max()) if len(diff) else 0.0
                    validation = pd.DataFrame({
                        "Alternative":alts,
                        "DSS score":result["scores"],
                        "Independent manual score":result["manual_scores"],
                        "Absolute difference":diff,
                        "Status":["PASS" if x < 1e-9 else "FAIL" for x in diff],
                    })
                    st.dataframe(validation, use_container_width=True, hide_index=True)
                    if max_diff < 1e-9:
                        st.success(f"Validation PASSED. Maximum difference = {max_diff:.12f}.")
                    else:
                        st.error(f"Validation FAILED. Maximum difference = {max_diff:.12f}.")
            except ValueError as exc:
                st.error(str(exc))
