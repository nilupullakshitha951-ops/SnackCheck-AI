import os
import json
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, PageBreak
)

st.set_page_config(page_title="SnackCheck AI", page_icon="🍟", layout="wide")

st.title("🍟 SnackCheck AI")
st.subheader("Snack Food Chemical Assessment and Machine Learning Prediction System")
st.info(
    "Research demonstration system. The machine-learning models were trained using "
    "simulated data. Entered laboratory measurements are treated separately."
)

MODEL_FOLDER = "Models"
MODEL_FILES = {
    "Linear Regression": "linear_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "Support Vector Regression": "support_vector_regression.pkl",
    "K-Nearest Neighbors (KNN)": "knn.pkl",
}
available_models = {
    name: filename for name, filename in MODEL_FILES.items()
    if os.path.exists(os.path.join(MODEL_FOLDER, filename))
}

# Evaluation metrics must come from predictions on an independent test dataset.
# Expected file: Models/model_evaluation.json
METRICS_FILE = os.path.join(MODEL_FOLDER, "model_evaluation.json")
try:
    with open(METRICS_FILE, "r", encoding="utf-8") as metrics_file:
        model_metrics = json.load(metrics_file)
    if not isinstance(model_metrics, dict):
        model_metrics = {}
except (OSError, json.JSONDecodeError):
    model_metrics = {}


def performance_label(r2_value):
    """Simple indicative bands based on test-set R-squared; not food-quality limits."""
    if r2_value is None:
        return "Not evaluated"
    try:
        score = float(r2_value)
    except (TypeError, ValueError):
        return "Not evaluated"
    if not np.isfinite(score):
        return "Not evaluated"
    if score >= 0.80:
        return "GOOD"
    if score >= 0.60:
        return "MODERATE"
    return "POOR"


def get_metrics_for_model(model_name):
    metrics = model_metrics.get(model_name, {})
    if not isinstance(metrics, dict):
        return None
    required = ("r2", "mae", "rmse")
    if any(metrics.get(key) is None for key in required):
        return None
    try:
        values = {key: float(metrics[key]) for key in required}
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(value) for value in values.values()):
        return None
    return values

st.sidebar.header("Product Information")
category = st.sidebar.selectbox(
    "Snack Category",
    ["Potato Chips", "Corn Snacks", "Cassava Chips", "Banana Chips"]
)
brand = st.sidebar.selectbox("Brand", ["Brand A", "Brand B", "Brand C", "Brand D"])
storage_day = st.sidebar.slider("Storage Day", 0, 42, 28, 7)

if available_models:
    selected_model = st.sidebar.selectbox("Machine Learning Model", list(available_models))
else:
    selected_model = None
    st.sidebar.error("No trained models found in the Models folder.")

st.header("1. Actual Laboratory Measurements")
st.write("Enter values measured in the laboratory. Check and use the correct units.")

c1, c2 = st.columns(2)
with c1:
    moisture = st.number_input("Moisture (%)", min_value=0.0, value=5.0, step=0.1)
    oil = st.number_input("Oil (%)", min_value=0.0, value=30.0, step=0.1)
with c2:
    salt = st.number_input("Salt (%)", min_value=0.0, value=1.5, step=0.1)
    peroxide = st.number_input(
        "Peroxide Value (enter the unit used by your laboratory)",
        min_value=0.0, value=5.0, step=0.1
    )

actual_values = {
    "Moisture (%)": moisture,
    "Oil (%)": oil,
    "Salt (%)": salt,
    "Peroxide Value": peroxide,
}

st.header("2. Verified Reference Limits (Optional)")
st.caption(
    "Only enter limits from a reliable standard or scientific source that applies "
    "to this snack category and measurement method. No default limits are assumed."
)
use_limits = st.checkbox("I have verified applicable reference limits and their source.")
reference_limits = {}
reference_source = ""

if use_limits:
    reference_source = st.text_input(
        "Reference source (standard / publication / year / link or document)"
    )
    st.caption("Enter a minimum and maximum only when both are genuinely specified by your source.")
    for parameter in actual_values:
        with st.expander(parameter):
            a, b = st.columns(2)
            minimum = a.number_input(
                f"{parameter} minimum", min_value=0.0, value=None,
                step=0.1, key=f"min_{parameter}",
                placeholder="Enter sourced minimum"
            )
            maximum = b.number_input(
                f"{parameter} maximum", min_value=0.0, value=None,
                step=0.1, key=f"max_{parameter}",
                placeholder="Enter sourced maximum"
            )
            reference_limits[parameter] = (minimum, maximum)

st.divider()
analyse = st.button("Analyse Snack Product", type="primary", use_container_width=True)

if analyse:
    st.session_state["analysis_requested"] = True
    st.session_state["analysis_inputs"] = {
        "category": category, "brand": brand, "storage_day": storage_day,
        "model": selected_model, "actual_values": actual_values,
        "use_limits": use_limits, "reference_limits": reference_limits,
        "reference_source": reference_source,
    }

if st.session_state.get("analysis_requested", False):
    data = st.session_state["analysis_inputs"]
    actual_values = data["actual_values"]
    category, brand = data["category"], data["brand"]
    storage_day, selected_model = data["storage_day"], data["model"]

    actual_df = pd.DataFrame({
        "Chemical Parameter": list(actual_values),
        "Measured Value": list(actual_values.values())
    })

    assessment_df = None
    if data["use_limits"]:
        rows = []
        for parameter, measured in actual_values.items():
            minimum, maximum = data["reference_limits"].get(parameter, (None, None))
            if minimum is None or maximum is None:
                status = "Not assessed - limits incomplete"
            elif minimum >= maximum:
                status = "Invalid entered limits"
            elif minimum <= measured <= maximum:
                status = "Within entered reference range"
            else:
                status = "Outside entered reference range"
            rows.append({
                "Parameter": parameter, "Measured Value": measured,
                "Minimum": minimum if minimum is not None else "Not entered",
                "Maximum": maximum if maximum is not None else "Not entered",
                "Assessment": status
            })
        assessment_df = pd.DataFrame(rows)

    st.header("3. Actual Laboratory Results")
    st.dataframe(actual_df, use_container_width=True, hide_index=True)

    st.subheader("Reference Limit Comparison")
    if assessment_df is not None:
        st.dataframe(assessment_df, use_container_width=True, hide_index=True)
        if assessment_df["Assessment"].isin(
            ["Invalid entered limits", "Not assessed - limits incomplete"]
        ).any():
            st.warning("Some parameters could not be assessed. Check the entered limits.")
        elif assessment_df["Assessment"].str.startswith("Outside").any():
            st.warning(
                "One or more measurements are outside the entered ranges. "
                "Further laboratory examination is recommended."
            )
        else:
            st.info(
                "Results are within the entered ranges. This does not independently "
                "establish food safety or regulatory compliance."
            )
        st.caption(f"Reference source entered: {data['reference_source'] or 'Not provided'}")
    else:
        st.warning(
            "No verified reference limits were entered. No Good/Bad or safety classification is made."
        )

    st.header("4. Machine Learning Model Performance")
    st.caption(
        "Performance is assessed using R², MAE and RMSE calculated on an independent "
        "test dataset. The GOOD / MODERATE / POOR label is an indicative R² band, "
        "not a food-safety or regulatory classification."
    )
    selected_metrics = get_metrics_for_model(selected_model) if selected_model else None
    if selected_metrics:
        label = performance_label(selected_metrics["r2"])
        if label == "GOOD":
            st.success(f"{selected_model}: GOOD performance")
        elif label == "MODERATE":
            st.warning(f"{selected_model}: MODERATE performance")
        else:
            st.error(f"{selected_model}: POOR performance")
        m1, m2, m3 = st.columns(3)
        m1.metric("R² Score", f"{selected_metrics['r2']:.3f}")
        m2.metric("MAE", f"{selected_metrics['mae']:.3f}")
        m3.metric("RMSE", f"{selected_metrics['rmse']:.3f}")
        if selected_metrics["r2"] < 0:
            st.info("The negative R² indicates performance worse than predicting the test-set mean.")
    else:
        st.warning(
            "KNN/model performance has not been evaluated yet. Add genuine test-set "
            "metrics to Models/model_evaluation.json. The app will not guess whether "
            "a model is good or poor."
        )

    metric_rows = []
    for model_name in MODEL_FILES:
        model_result = get_metrics_for_model(model_name)
        if model_result:
            metric_rows.append({
                "Model": model_name,
                "R² Score": model_result["r2"],
                "MAE": model_result["mae"],
                "RMSE": model_result["rmse"],
                "Assessment": performance_label(model_result["r2"]),
            })
    if metric_rows:
        st.subheader("Model Comparison – Test Dataset")
        st.dataframe(
            pd.DataFrame(metric_rows).style.format(
                {"R² Score": "{:.3f}", "MAE": "{:.3f}", "RMSE": "{:.3f}"}
            ),
            use_container_width=True, hide_index=True
        )

    st.header("5. Machine Learning Prediction")
    prediction_df = None
    comparison_df = None
    chart_png = None
    prediction_error = None

    if not available_models or selected_model is None:
        prediction_error = "Trained model files are missing."
    else:
        try:
            model_path = os.path.join(MODEL_FOLDER, available_models[selected_model])
            model = joblib.load(model_path)
            input_data = pd.DataFrame({
                "Category": [category],
                "Brand": [brand],
                "Storage_Day": [storage_day]
            })
            prediction = np.asarray(model.predict(input_data)).reshape(-1, 4)[0]
            prediction_df = pd.DataFrame({
                "Chemical Parameter": list(actual_values),
                "Predicted Value": prediction
            })
            comparison_df = pd.DataFrame({
                "Parameter": list(actual_values),
                "Actual Value": list(actual_values.values()),
                "Predicted Value": prediction
            })
            comparison_df["Difference"] = (
                comparison_df["Actual Value"] - comparison_df["Predicted Value"]
            )
            comparison_df["Absolute Difference"] = comparison_df["Difference"].abs()

            st.write("Selected model:", selected_model)
            st.dataframe(
                prediction_df.style.format({"Predicted Value": "{:.2f}"}),
                use_container_width=True, hide_index=True
            )
            st.header("6. Actual vs Predicted Comparison")
            st.dataframe(
                comparison_df.style.format({
                    "Actual Value": "{:.2f}", "Predicted Value": "{:.2f}",
                    "Difference": "{:.2f}", "Absolute Difference": "{:.2f}"
                }),
                use_container_width=True, hide_index=True
            )

            fig, ax = plt.subplots(figsize=(9, 4.5))
            x = np.arange(len(comparison_df))
            width = 0.36
            ax.bar(x - width / 2, comparison_df["Actual Value"], width, label="Actual")
            ax.bar(x + width / 2, comparison_df["Predicted Value"], width, label="Predicted")
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_df["Parameter"], rotation=15, ha="right")
            ax.set_ylabel("Value")
            ax.set_title("Actual vs Predicted Chemical Measurements")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            img_buffer = BytesIO()
            fig.savefig(img_buffer, format="png", dpi=180, bbox_inches="tight")
            chart_png = img_buffer.getvalue()
            plt.close(fig)
        except Exception as exc:
            prediction_error = str(exc)

    if prediction_error:
        st.error("Machine-learning prediction could not be completed.")
        st.code(prediction_error)

    st.header("7. Download Complete PDF Report")
    st.write(
        "The PDF includes product information, entered laboratory measurements, "
        "reference-limit assessment (if entered), model predictions, comparison table, "
        "and the comparison chart (if prediction succeeds)."
    )

    def make_pdf():
        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm,
            topMargin=16*mm, bottomMargin=16*mm
        )
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(
            name="ReportTitle", parent=styles["Title"],
            alignment=TA_CENTER, textColor=colors.HexColor("#17365D"),
            fontSize=18, leading=22, spaceAfter=8
        ))
        styles.add(ParagraphStyle(
            name="SmallNote", parent=styles["BodyText"],
            fontSize=8, leading=11, textColor=colors.HexColor("#444444")
        ))
        story = [
            Paragraph("SnackCheck AI", styles["ReportTitle"]),
            Paragraph(
                "Snack Food Chemical Assessment and Machine Learning Report",
                styles["Heading2"]
            ),
            Spacer(1, 8),
            Paragraph(
                f"<b>Category:</b> {category}<br/>"
                f"<b>Brand:</b> {brand}<br/>"
                f"<b>Storage day:</b> {storage_day}<br/>"
                f"<b>Selected model:</b> {selected_model or 'Not available'}",
                styles["BodyText"]
            ),
            Spacer(1, 12),
            Paragraph("1. Actual Laboratory Measurements", styles["Heading2"]),
        ]

        def add_table(df, widths=None):
            values = [list(map(str, df.columns))]
            for row in df.itertuples(index=False, name=None):
                values.append([f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
                               for v in row])
            tbl = Table(values, repeatRows=1, colWidths=widths)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEADING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#F4F7FA")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            return tbl

        story.append(add_table(actual_df))
        story.append(Spacer(1, 12))
        story.append(Paragraph("2. Reference Limit Assessment", styles["Heading2"]))
        if assessment_df is not None:
            story.append(add_table(assessment_df))
            story.append(Spacer(1, 5))
            story.append(Paragraph(
                f"<b>Reference source supplied:</b> {data['reference_source'] or 'Not provided'}",
                styles["SmallNote"]
            ))
        else:
            story.append(Paragraph(
                "No verified reference limits were entered. No Good/Bad or food-safety "
                "classification was made.", styles["BodyText"]
            ))

        story.append(Spacer(1, 12))
        story.append(Paragraph("3. Machine Learning Model Performance", styles["Heading2"]))
        if selected_metrics:
            evaluation_df = pd.DataFrame([{
                "Model": selected_model,
                "R2 Score": selected_metrics["r2"],
                "MAE": selected_metrics["mae"],
                "RMSE": selected_metrics["rmse"],
                "Assessment": performance_label(selected_metrics["r2"]),
            }])
            story.append(add_table(evaluation_df))
            story.append(Paragraph(
                "Assessment bands are indicative: R2 >= 0.80 GOOD; 0.60 to below 0.80 "
                "MODERATE; below 0.60 POOR. They are not food-safety limits.",
                styles["SmallNote"]
            ))
        else:
            story.append(Paragraph(
                "No verified independent test-set performance metrics were supplied "
                "for the selected model. Performance was not classified.",
                styles["BodyText"]
            ))

        story.append(Spacer(1, 12))
        story.append(Paragraph("4. Machine Learning Predictions", styles["Heading2"]))
        if prediction_df is not None:
            story.append(add_table(prediction_df))
            story.append(Spacer(1, 12))
            story.append(Paragraph("5. Actual vs Predicted Comparison", styles["Heading2"]))
            story.append(add_table(comparison_df))
            if chart_png:
                story.append(Spacer(1, 10))
                story.append(Paragraph("6. Comparison Chart", styles["Heading2"]))
                story.append(RLImage(BytesIO(chart_png), width=165*mm, height=82*mm))
        else:
            story.append(Paragraph(
                f"Prediction unavailable: {prediction_error or 'Unknown error'}",
                styles["BodyText"]
            ))

        story.extend([
            Spacer(1, 14),
            Paragraph("Research and Interpretation Notice", styles["Heading2"]),
            Paragraph(
                "The machine-learning models used in this demonstration were trained "
                "using simulated data. Predictions are not validated experimental results. "
                "Model performance metrics must be calculated using an independent test "
                "dataset and supplied in Models/model_evaluation.json. The GOOD / MODERATE / "
                "POOR label is an indicative R-squared band only. Actual laboratory measurements "
                "and model predictions are reported "
                "separately. Reference comparisons are meaningful only when the limits, "
                "units, analytical methods and product category are supported by a "
                "reliable source. Being within an entered reference range does not by "
                "itself prove food safety or regulatory compliance.",
                styles["SmallNote"]
            ),
            Spacer(1, 8),
            Paragraph("SnackCheck AI | Undergraduate Research Demonstration", styles["SmallNote"])
        ])
        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()

    pdf_bytes = make_pdf()
    st.download_button(
        "📄 Download Complete Results as PDF",
        data=pdf_bytes,
        file_name="SnackCheck_AI_Complete_Analysis_Report.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True
    )

st.divider()
st.caption("SnackCheck AI | Undergraduate Research Demonstration")
