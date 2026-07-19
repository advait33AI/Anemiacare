"""
AnemiaCare AI - agentic anemia decision-support for food-fortification programmes.

Three areas: Clinical (individual), Public Health (population), Model & Validation.
All computation in Python; the LLM only explains. Decision-support, not a
diagnostic device.
"""
import pandas as pd
import streamlit as st

from anemiacare import engine as eng
from anemiacare import clinical, quality, population as pop
from anemiacare import statistics as stt, simulation as sim, economics as eco
from anemiacare import visualization as viz, reports, validation as val
from anemiacare.agent import ClinicalAgent, AgentConfig, population_narrative, _groq_call

st.set_page_config(page_title="AnemiaCare AI", page_icon="🩸", layout="wide")
MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]

PROBLEM = (
    "In large-scale food-fortification programmes, adding iron or folic acid to staple "
    "foods, the operational question is not whether people are anemic (a lab confirms that). "
    "It is **which micronutrient deficiency dominates a population**, because iron-deficiency "
    "and folate-deficiency anemia need different fortificants. Working that out from raw blood "
    "data across many patients normally takes an analyst and a nutritionist together. "
    "AnemiaCare AI supports that decision: it types the anemia from a complete blood count, "
    "quantifies population burden with confidence intervals, flags uncertain cases for human "
    "review, and estimates the cost and impact of a fortification scenario, so a programme "
    "manager can decide which fortificant to prioritise, and where, with evidence."
)

FLOW_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#eef2fa", fontname="Helvetica", fontsize=11];
  A [label="CBC data\\n(patient or population)"];
  B [label="Validate +\\ndata-quality check"];
  C [label="ML model:\\nanemia type"];
  D [label="Clinical rule\\ncross-check"];
  E [label="Confidence +\\nreview flag"];
  F [label="Intervention +\\nfortificant priority"];
  G [label="Human sign-off", fillcolor="#fdf0d5"];
  A -> B -> C -> D -> E -> F -> G;
}
"""


@st.cache_resource(show_spinner="Loading real CBC data and training the model...")
def get_engine():
    return eng.build_engine()


E = get_engine()


@st.cache_resource(show_spinner="Benchmarking models and computing validation metrics...")
def get_validation():
    return {"compare": val.compare_models(E), "calib": val.calibration_check(E),
            "full": val.full_validation(E), "rules": val.rule_agreement(E)}


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("AnemiaCare AI")
    st.caption("Agentic decision-support. Not a diagnostic device.")
    st.subheader("AI settings")
    api_key = st.text_input("Groq API key", type="password",
                            help="From console.groq.com/keys. Stored only in this session.")
    model = st.selectbox("Model", MODELS, index=0)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    reasoning = st.toggle("Reasoning mode", value=True)
    reflection = st.toggle("Reflection mode", value=False)
    developer = st.toggle("Developer mode", value=False)
    st.divider()
    st.metric("Model CV macro-F1", f"{E.cv_mean:.3f}", f"± {E.cv_std:.3f}")
    st.metric("Patients (cleaned)", E.n)
    if not api_key:
        st.info("No key: ML, analytics and validation work fully; AI text uses a fallback.")

cfg = AgentConfig(api_key=api_key, model=model, temperature=temperature,
                  reasoning_mode=reasoning, reflection_mode=reflection, developer_mode=developer)
agent = ClinicalAgent(E, cfg)


def render_trace(trace):
    if not developer:
        return
    with st.expander("Developer mode: agent trace", expanded=False):
        toks = sum((t.get("meta", {}) or {}).get("total_tokens") or 0 for t in trace)
        lat = sum(t.get("ms", 0) for t in trace)
        c1, c2, c3 = st.columns(3)
        c1.metric("Nodes executed", len(trace))
        c2.metric("Python node time", f"{lat} ms")
        c3.metric("LLM tokens", toks or "n/a")
        st.code(agent.mermaid(), language="text")
        st.json(trace)


# --------------------------------------------------------------------------- #
# Header + problem statement
# --------------------------------------------------------------------------- #
st.title("AnemiaCare AI")
st.markdown(PROBLEM)
with st.expander("How it supports decision-making (data to recommendation, with a human gate)"):
    st.graphviz_chart(FLOW_DOT)
    st.caption("Python computes every number. The language model only explains the structured "
               "result. A human signs off before any programme action.")

tab_clin, tab_pop, tab_val = st.tabs(
    ["Clinical (individual)", "Public health (population)", "Model & validation"])

# =========================================================================== #
# CLINICAL
# =========================================================================== #
with tab_clin:
    st.subheader("Clinical workspace")
    st.write("Enter a patient's CBC values. The agent predicts the anemia type, cross-checks "
             "it with clinical rules, and routes to an intervention.")
    with st.form("cbc"):
        group = st.selectbox("Patient group (WHO haemoglobin cut-off)",
                             ["female", "male", "pregnant"])
        st.markdown("**Primary CBC values**")
        cols = st.columns(4)
        primary = ["HGB", "RBC", "HCT", "MCV", "MCH", "MCHC", "WBC", "PLT"]
        vals = {}
        for i, code in enumerate(primary):
            name, unit, (nlo, nhi) = eng.PARAM_INFO[code]
            lo, hi = E.ranges[code]
            vals[code] = cols[i % 4].number_input(
                f"{code} ({unit})", float(lo), float(hi), float(E.defaults[code]), 0.1,
                help=f"{name}. Normal {nlo}-{nhi} {unit}.")
        with st.expander("Advanced CBC fields (optional; default to dataset medians)"):
            acols = st.columns(3)
            for i, code in enumerate([c for c in E.features if c not in primary]):
                name, unit, (nlo, nhi) = eng.PARAM_INFO[code]
                lo, hi = E.ranges[code]
                vals[code] = acols[i % 3].number_input(
                    f"{code} ({unit})", float(lo), float(hi), float(E.defaults[code]), 0.1,
                    help=f"{name}. Normal {nlo}-{nhi}.")
        submitted = st.form_submit_button("Run analysis", type="primary")

    if submitted:
        with st.spinner("Agent running: predict, cross-check, route, interpret..."):
            res = agent.run(vals, group=group)
        pred, morph, plan = res["prediction"], res["morphology"], res["route"]["plan"]
        st.success(f"Predicted type: {pred['predicted_type']}  ({pred['confidence']:.0%} confidence)")
        left, right = st.columns(2)
        with left:
            st.plotly_chart(viz.type_bar({d["type"]: d["prob"] for d in pred["top3"]}),
                            use_container_width=True)
            st.caption("Top-3 candidate types by model probability.")
            hypo = "hypochromic" if morph["hypochromic"] else "normochromic"
            st.info(f"Independent rule cross-check: {morph['morphology']}, {hypo}. "
                    f"WHO Hb cut-off {res['hb']['who_threshold']} g/dL; "
                    f"{'below (anemic)' if res['hb']['anemic_by_hb'] else 'at or above'}.")
        with right:
            st.markdown(f"### {plan['headline']}")
            st.write("**Fortification:** " + plan["fortification"])
            st.write("**Diet:** " + plan["diet"])
            st.write("**Intake target:** " + plan["target"])
            st.write("**Clinical:** " + plan["clinical"])
        st.markdown("#### AI interpretation")
        st.write(res["interpretation"])
        if res.get("reflection"):
            st.caption("Reflection: " + res["reflection"])
        render_trace(res["trace"])
        rows = [("Predicted type", pred["predicted_type"]),
                ("Confidence", f"{pred['confidence']:.0%}"),
                ("Morphology", f"{morph['morphology']} ({hypo})"),
                ("Intervention category", res["route"]["category"]),
                ("WHO Hb threshold", res["hb"]["who_threshold"])]
        d1, d2 = st.columns(2)
        d1.download_button("Download clinical report (PDF)",
            reports.pdf_report("AnemiaCare Clinical Report", f"Patient group: {group}",
                res["interpretation"], rows,
                [plan["fortification"], plan["diet"], plan["clinical"]],
                ["Screening decision-support, not a diagnosis.",
                 "Confirm with laboratory workup."]),
            file_name="clinical_report.pdf", mime="application/pdf")
        d2.download_button("Download data (Excel)",
            reports.excel_report("AnemiaCare Clinical Report", {"Result": rows}),
            file_name="clinical_result.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.session_state["clinical_ctx"] = {"prediction": pred, "morphology": morph,
                                            "plan": plan, "interpretation": res["interpretation"]}

    if "clinical_ctx" in st.session_state:
        st.markdown("#### AI copilot")
        q = st.text_input("Ask about this patient (grounded in the result above)")
        if q:
            sys = ("You are AnemiaCare copilot. Answer using only the provided context. Never "
                   "invent numbers. If asked to diagnose, remind this is decision-support. No em-dashes.")
            ans, _ = _groq_call(cfg, sys, f"Context: {st.session_state['clinical_ctx']}\nQuestion: {q}")
            st.write(ans or "Add a Groq API key in the sidebar to enable the copilot.")

# =========================================================================== #
# PUBLIC HEALTH
# =========================================================================== #
with tab_pop:
    st.subheader("Public health workspace")
    src = st.radio("Data source", ["Synthetic generator", "Upload population CSV"],
                   horizontal=True)
    data = None
    if src == "Synthetic generator":
        c = st.columns(4)
        n = c[0].slider("Population size", 100, 3000, 600, 100)
        iron_b = c[1].slider("Iron-burden factor", 0.5, 2.0, 1.2, 0.1)
        preg = c[2].slider("Pregnant share", 0.0, 0.4, 0.15, 0.05)
        child = c[3].slider("Children under 5 share", 0.0, 0.4, 0.20, 0.05)
        data = pop.generate_synthetic(E, n=n, iron_burden=iron_b, pregnant_pct=preg, child_pct=child)
        st.caption("Synthetic CBC values are sampled from the real per-diagnosis distributions.")
    else:
        with st.expander("Required columns"):
            st.write(", ".join(E.features))
        up = st.file_uploader("Upload CSV", type=["csv"])
        if up is not None:
            data, issues = quality.validate_population(pd.read_csv(up), E.features)
            for m in issues:
                st.warning(m)

    if data is not None and len(data):
        st.markdown("##### Filters")
        f = st.columns(4)
        has_demo = "District" in data.columns
        district = f[0].selectbox("District", ["All"] + pop.DISTRICTS) if has_demo else "All"
        gender = f[1].selectbox("Gender", ["All", "Male", "Female"]) if has_demo else "All"
        grp = f[2].selectbox("Target group", ["All"] + pop.TARGET_GROUPS) if has_demo else "All"
        preg_only = f[3].checkbox("Pregnant only") if has_demo else False
        view = pop.apply_filters(data, district, gender, grp, preg_only)
        if not len(view):
            st.warning("No patients match these filters.")
            st.stop()

        preds, maxp = E.predict_frame(view)
        view = view.assign(Predicted=preds)
        b = stt.burden(list(preds))
        conf = quality.confidence_report(E, view)
        qual = quality.data_quality_score(view, E.features)
        priority = stt.priority_fortificant(b["counts"])

        k = st.columns(5)
        k[0].metric("Population", b["total"])
        k[1].metric("Anemia prevalence", f"{b['prevalence_pct']}%",
                    f"CI {b['prevalence_ci95'][0]}-{b['prevalence_ci95'][1]}")
        k[2].metric("Priority fortificant", priority)
        k[3].metric("Need referral", f"{b['referral_pct']}%")
        k[4].metric("Flag for review", f"{conf['review_rate_pct']}%")

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(viz.type_bar(pd.Series(preds).value_counts().to_dict()),
                            use_container_width=True)
            st.caption("Which anemia types are present.")
        with g2:
            st.plotly_chart(viz.category_pie(b["counts"]), use_container_width=True)
            st.caption("Share needing iron vs folate/B12 vs medical referral.")
        if has_demo:
            g3, g4 = st.columns(2)
            with g3:
                st.plotly_chart(viz.district_stack(view), use_container_width=True)
                st.caption("Where the burden concentrates. Supports geographic targeting.")
            with g4:
                st.plotly_chart(viz.prevalence_by_group(view), use_container_width=True)
                st.caption("Which priority group to reach first.")
        with st.expander("How trustworthy is this on your data?"):
            st.plotly_chart(viz.confidence_hist(maxp), use_container_width=True)
            st.write(f"Expected quality: cross-validated macro-F1 {E.cv_mean:.3f}. On this file "
                     f"mean confidence is {conf['mean_confidence']:.2f}; "
                     f"{conf['review_rate_pct']}% flagged for human review. Data-quality score "
                     f"{qual['quality_score']}.")

        st.markdown("#### Scenario builder (fortification planning)")
        s = st.columns(4)
        target_pop = s[0].number_input("Target population", 10000, 50_000_000, 500_000, 10000)
        coverage = s[1].slider("Coverage", 0.0, 1.0, 0.7, 0.05)
        compliance = s[2].slider("Compliance", 0.0, 1.0, 0.8, 0.05)
        fort = s[3].selectbox("Fortificant", ["iron", "folate_b12"],
                              index=0 if priority == "Iron" else 1)
        s2 = st.columns(3)
        per_cap = s2[0].number_input("Per-capita cost (USD/yr)", 0.05, 5.0, 0.25, 0.05)
        budget = s2[1].number_input("Annual budget (USD)", 0, 50_000_000, 200_000, 10000)
        eff = s2[2].slider("Efficacy (relative)", 0.1, 0.6, sim.DEFAULT_EFFICACY.get(fort, 0.3), 0.02)

        addressable_pct = 100 * b["addressable"] / b["total"] if b["total"] else 0
        scen = sim.simulate(b["prevalence_pct"], addressable_pct, coverage, compliance, fort, eff)
        ca = sim.cases_averted(target_pop, scen["absolute_reduction_pts"])
        econ = eco.economics(target_pop, coverage, ca, per_cap, float(budget) if budget else None)

        m = st.columns(4)
        m[0].metric("Projected prevalence", f"{scen['projected_prevalence_pct']}%",
                    f"-{scen['absolute_reduction_pts']} pts")
        m[1].metric("Cases averted / yr", f"{ca:,}")
        m[2].metric("Cost per case averted",
                    f"${econ['cost_per_case_averted_usd']}" if econ["cost_per_case_averted_usd"] else "n/a")
        m[3].metric("Within budget", "Yes" if econ.get("within_budget") else "No")
        st.plotly_chart(viz.scenario_waterfall(b["prevalence_pct"], scen["absolute_reduction_pts"]),
                        use_container_width=True)
        st.caption("Projected prevalence change under this scenario. " + scen["assumption_note"])

        st.markdown("#### AI programme brief")
        narrative, meta = population_narrative(cfg, b, scen, priority)
        st.write(narrative)
        render_trace([{"node": "population_narrative", "meta": meta or {}}])

        rows = [("Population analysed", b["total"]),
                ("Prevalence", f"{b['prevalence_pct']}% (CI {b['prevalence_ci95'][0]}-{b['prevalence_ci95'][1]})"),
                ("Priority fortificant", priority),
                ("Projected prevalence", f"{scen['projected_prevalence_pct']}%"),
                ("Cases averted / yr", f"{ca:,}"),
                ("Cost per case averted", f"${econ['cost_per_case_averted_usd']}"),
                ("Referral share", f"{b['referral_pct']}%"),
                ("Data quality score", qual["quality_score"])]
        d1, d2 = st.columns(2)
        d1.download_button("Download public-health report (PDF)",
            reports.pdf_report("AnemiaCare Public Health Report", f"Priority fortificant: {priority}",
                narrative, rows,
                [f"Prioritise {priority} fortification for the addressable burden.",
                 f"Target coverage {int(coverage*100)}% with compliance support.",
                 f"Refer the {b['referral_pct']}% flagged as non-nutritional."],
                ["Scenario figures are planning estimates, not forecasts.",
                 "Efficacy and cost defaults are illustrative; replace with local evidence.",
                 "Predictions on unlabelled data carry the stated review rate."]),
            file_name="public_health_report.pdf", mime="application/pdf")
        d2.download_button("Download data (Excel)",
            reports.excel_report("AnemiaCare Public Health Report",
                {"Summary": rows, "Scenario": scen, "Economics": econ}),
            file_name="public_health.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# =========================================================================== #
# MODEL & VALIDATION
# =========================================================================== #
with tab_val:
    st.subheader("Model and validation")
    st.write("How the model was selected and how well it performs. This is the evidence "
             "behind every prediction in the other tabs.")
    V = get_validation()
    full, comp, calib, rules = V["full"], V["compare"], V["calib"], V["rules"]

    st.markdown("##### Data and split")
    c = st.columns(4)
    c[0].metric("Total patients", full["total"])
    c[1].metric("Training set", full["train_size"])
    c[2].metric("Held-out test", full["test_size"])
    c[3].metric("Anemia types", len(full["classes"]))
    st.caption("Stratified 80/20 split; 5-fold stratified cross-validation for model selection.")

    st.markdown("##### Model comparison (we tried seven)")
    g1, g2 = st.columns([1.1, 1])
    with g1:
        st.dataframe(comp, use_container_width=True, hide_index=True)
    with g2:
        st.plotly_chart(viz.model_comparison_bar(comp), use_container_width=True)
    st.info(
        "A single Decision Tree scores highest on cross-validation, which is itself a finding: "
        "the labels are close to rule-separable from the CBC indices (consistent with "
        "threshold-assigned diagnoses). But it is a poor production choice, because it outputs a "
        f"probability of 1.0 on {int(calib['Decision Tree']['share_ge_099_pct'])}% of cases with "
        f"{calib['Decision Tree']['distinct_prob_levels']} distinct probability level. XGBoost and "
        "Gradient Boosting match the top accuracy too, but XGBoost's probabilities are also "
        f"overconfident ({calib['XGBoost']['distinct_prob_levels']} levels). Random Forest gives "
        f"the best-calibrated spread (mean {calib['Random Forest']['mean_max_prob']}, "
        f"{calib['Random Forest']['distinct_prob_levels']} levels), which the confidence and "
        "human-review features depend on. We chose the model that fits the decision workflow, "
        "not just the leaderboard.")

    st.markdown("##### Chosen model: Random Forest")
    m = st.columns(5)
    m[0].metric("Test accuracy", full["test_accuracy"])
    m[1].metric("Test macro-F1", full["test_macro_f1"])
    m[2].metric("Weighted F1", full["test_weighted_f1"])
    m[3].metric("CV macro-F1", f"{full['cv_macro_f1_mean']}", f"± {full['cv_macro_f1_std']}")
    m[4].metric("ROC-AUC (macro OvR)", full["roc_auc_macro_ovr"])

    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(viz.confusion_heatmap(full["confusion"], full["classes"]),
                        use_container_width=True)
        st.caption("Where the model confuses types. Diagonal = correct.")
    with v2:
        st.plotly_chart(viz.perclass_f1_bar(full["per_class_f1"]), use_container_width=True)
        st.caption("Performance per anemia type; the rarer types are hardest.")
        st.plotly_chart(viz.importance_bar(E.importance), use_container_width=True)
        st.caption("Which blood indices drive predictions.")

    st.markdown("##### Clinical-rule validation (approach check, not just the model)")
    st.success(f"The interpretable MCV/MCH morphology rules agree with real diagnoses "
               f"{rules['overall_pct']}% of the time across {rules['n']} patients. This confirms "
               f"the auditable clinical logic used as a cross-check is sound.")
    with st.expander("Full per-class report"):
        st.code(full["report_text"], language="text")
