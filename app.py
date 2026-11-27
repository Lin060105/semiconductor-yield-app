from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils import load_feature_config, load_model_cached, make_batch_prediction, prepare_features

try:
    import shap
except Exception:  # pragma: no cover - optional runtime dependency
    shap = None


st.set_page_config(
    page_title="Semiconductor Yield Prediction",
    page_icon="Y",
    layout="wide",
    initial_sidebar_state="collapsed",
)

REPO_ROOT = Path(__file__).resolve().parent
model_path = REPO_ROOT / "output" / "final_yield_prediction_model"
feature_columns = load_feature_config()

st.sidebar.header("Configuration")
threshold = st.sidebar.slider(
    "Fail decision threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.01,
    help="Lower values catch more potential failures; higher values reduce overkill.",
)

with st.spinner("Loading model and resources..."):
    pipeline = load_model_cached(model_path)

if pipeline is None:
    st.error("Model artifact is unavailable. Run the training pipeline before using the app.")
    st.stop()

if not feature_columns:
    st.error("Feature configuration is unavailable. Run training to generate required_features.pkl.")
    st.stop()

st.sidebar.success("Model loaded successfully")
st.sidebar.caption(f"{len(feature_columns)} required features")
st.sidebar.info(
    "Demo model: PyCaret artifact in output/. Research v2 results use a separate raw-data, leakage-safe experiment pipeline."
)
model = getattr(pipeline, "_final_estimator", pipeline)

st.title("Semiconductor Yield Prediction System")

col_desc, col_status = st.columns([3, 1])
with col_desc:
    st.markdown("""
    **Overview**: This demo predicts wafer yield outcomes and shows model interpretability signals using SHAP values.
    Upload batch data to rank high-risk wafers for engineering review.
    """)
with col_status:
    st.success(f"System status: Online\n\nFail threshold: {threshold:.2f}")

st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Batch Prediction",
    "Statistics",
    "Fail Ranking",
    "Interpretability (SHAP)",
    "Model Performance",
])

if "predictions" not in st.session_state:
    st.session_state["predictions"] = None
if "data" not in st.session_state:
    st.session_state["data"] = None
if "model_input" not in st.session_state:
    st.session_state["model_input"] = None

with tab1:
    st.subheader("Data Upload & Execution")

    col_input, col_action = st.columns([2, 1])

    with col_input:
        use_sample = st.checkbox("Use Sample Data (secom_processed.csv)")
        uploaded_file = st.file_uploader("Or Upload CSV File", type=["csv"])

    df = None
    if use_sample:
        sample_path = REPO_ROOT / "data" / "secom_processed.csv"
        if sample_path.exists():
            df = pd.read_csv(sample_path).head(100)
            st.info("Loaded sample data (first 100 rows).")
    elif uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("File uploaded successfully.")

    if df is not None:
        st.session_state["data"] = df
        try:
            model_input = prepare_features(df, feature_columns)
            st.session_state["model_input"] = model_input
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        with col_action:
            st.write("###")
            if st.button("Run Prediction", type="primary", use_container_width=True):
                with st.spinner("Processing wafers..."):
                    predictions = make_batch_prediction(pipeline, data=model_input, threshold=threshold)
                    predictions.insert(0, "wafer_index", df.index.to_list())
                    if "label" in df.columns:
                        predictions.insert(1, "actual_label", df["label"].to_list())
                    st.session_state["predictions"] = predictions
                    st.success("Analysis Complete!")

        with st.expander("Preview Input Data"):
            st.dataframe(df.head())

        if st.session_state["predictions"] is not None:
            st.divider()
            st.subheader("Downloads")
            csv_all = st.session_state["predictions"].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Download Full Results (CSV)",
                data=csv_all,
                file_name="full_predictions_result.csv",
                mime="text/csv",
            )
    else:
        st.info("Please upload a file or use sample data to start.")

with tab2:
    st.subheader("Yield Overview")
    if st.session_state["predictions"] is not None:
        preds = st.session_state["predictions"]
        total = len(preds)
        fail_count = preds[preds["prediction_label_thresholded"] == 1].shape[0]
        pass_count = total - fail_count
        yield_rate = (pass_count / total) * 100

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Wafers", f"{total}")
        c2.metric("Yield Rate", f"{yield_rate:.2f}%")
        c3.metric("Defect Count", f"{fail_count}", delta_color="inverse")
        st.caption(f"Decision threshold: {threshold:.2f}")

        col_fig, _ = st.columns([1, 1])
        with col_fig:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.pie([pass_count, fail_count], labels=["Pass", "Fail"], autopct="%1.1f%%", colors=["#66b3ff", "#ff9999"])
            st.pyplot(fig)
    else:
        st.warning("Please run prediction in the 'Batch Prediction' tab first.")

with tab3:
    st.subheader("High-Risk Wafer Ranking")
    if st.session_state["predictions"] is not None:
        preds = st.session_state["predictions"]
        fails = preds[preds["prediction_label_thresholded"] == 1].copy()

        if not fails.empty:
            st.markdown("**Top 20 Wafers with Highest Failure Probability:**")
            top_fails = fails.sort_values(by="fail_probability", ascending=False).head(20)
            st.dataframe(top_fails.style.background_gradient(subset=["fail_probability"], cmap="Reds"))

            csv_fails = top_fails.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Download Top 20 High-Risk List (CSV)",
                data=csv_fails,
                file_name="high_risk_wafers.csv",
                mime="text/csv",
                type="primary",
            )
        else:
            st.success("No failures predicted in this batch.")
            st.divider()
            st.markdown("**Highest Fail Probability Among Predicted Pass Wafers:**")
            risky_pass = preds[preds["prediction_label_thresholded"] == 0].sort_values(
                by="fail_probability", ascending=False
            ).head(10)
            st.dataframe(risky_pass)

            csv_risky = risky_pass.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Download Watch List (CSV)",
                data=csv_risky,
                file_name="risky_pass_wafers.csv",
                mime="text/csv",
            )
    else:
        st.warning("Please run prediction first.")

with tab4:
    st.subheader("Model Interpretability")

    st.markdown("### 1. Global Feature Importance")
    st.caption("Shows sensor dimensions most associated with the model's risk estimates. SHAP is not causal proof.")

    shap_img_path = REPO_ROOT / "reports" / "SHAP Summary.png"
    if shap_img_path.exists():
        # The demo pins streamlit==1.31.1, whose st.image has use_column_width,
        # not use_container_width (passing the latter raises TypeError).
        st.image(str(shap_img_path), caption="SHAP Summary Plot", use_column_width=True)
    else:
        st.info(f"SHAP Summary image not found at `{shap_img_path}`.")

    st.divider()
    st.markdown("### 2. Local Waterfall Analysis")
    st.caption("Shows diagnostic candidate signals for one wafer-level prediction.")

    if shap is None:
        st.warning("SHAP is not installed in this environment.")
    elif st.session_state["model_input"] is not None:
        shap_data = st.session_state["model_input"].head(500)
        col_sel, col_viz = st.columns([1, 3])

        with col_sel:
            sample_idx = st.selectbox("Select Wafer Index:", shap_data.index)

        with col_viz:
            try:
                transformer = pipeline[:-1]
                X_transformed = transformer.transform(shap_data)
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_transformed)

                if isinstance(shap_values, list):
                    sv = shap_values[1]
                    bv = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
                elif len(np.array(shap_values).shape) == 3:
                    sv = np.array(shap_values)[:, :, 1]
                    bv = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
                else:
                    sv = shap_values
                    bv = explainer.expected_value
                    if isinstance(bv, (list, np.ndarray)) and len(bv) == 1:
                        bv = bv[0]

                loc_idx = shap_data.index.get_loc(sample_idx)
                row_data = X_transformed.iloc[loc_idx] if isinstance(X_transformed, pd.DataFrame) else X_transformed[loc_idx]

                explanation = shap.Explanation(
                    values=sv[loc_idx],
                    base_values=bv,
                    data=row_data,
                    feature_names=X_transformed.columns if hasattr(X_transformed, "columns") else None,
                )

                st.markdown(f"**Impact Factors for Wafer {sample_idx}:**")
                fig_water, _ = plt.subplots()
                shap.plots.waterfall(explanation, show=False)
                st.pyplot(fig_water)
            except Exception as e:
                st.error(f"Error generating SHAP plot: {e}")
    else:
        st.warning("Please load data first in the 'Batch Prediction' tab.")

with tab5:
    st.subheader("Validation Metrics")
    st.markdown(
        "Legacy demo-model artifacts are shown below. The research v2 pipeline and manuscript results are generated separately from raw SECOM data."
    )

    report_imgs = {
        "Confusion Matrix": REPO_ROOT / "reports" / "Confusion Matrix.png",
        "AUC-ROC Curve": REPO_ROOT / "reports" / "AUC.png",
        "Precision-Recall Curve": REPO_ROOT / "reports" / "Precision Recall.png",
        "Feature Importance": REPO_ROOT / "reports" / "Feature Importance.png",
        "Learning Curve": REPO_ROOT / "reports" / "Learning Curve.png",
        "Model Comparison": REPO_ROOT / "reports" / "model_comparison_final.png",
    }

    col1, col2 = st.columns(2)

    for i, (title, path) in enumerate(report_imgs.items()):
        with (col1 if i % 2 == 0 else col2):
            st.markdown(f"#### {title}")
            if path.exists():
                st.image(str(path), use_column_width=True)
            else:
                st.info(f"Image not found: {path}")

    st.divider()
    st.markdown("### Overfitting & Validation Analysis")
    analysis_path = REPO_ROOT / "reports" / "overfitting_analysis.txt"
    if analysis_path.exists():
        with analysis_path.open("r", encoding="utf-8") as f:
            report_text = f.read()
        st.text_area("Analysis Report", report_text, height=150)
    else:
        st.info("No analysis report found.")
