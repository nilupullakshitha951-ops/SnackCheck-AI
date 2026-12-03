
import os
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, Image
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SnackCheck AI",
    page_icon="🍟",
    layout="wide"
)

st.title("🍟 SnackCheck AI")

st.subheader(
    "Snack Food Chemical Assessment and "
    "Machine Learning Prediction System"
)

st.info(
    "Research demonstration system. "
    "Machine learning models were trained using simulated data."
)

# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_FOLDER = "Models"

MODEL_FILES = {
    "Linear Regression": "linear_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "Support Vector Regression": "support_vector_regression.pkl"
}

available_models = {
    name: filename
    for name, filename in MODEL_FILES.items()
    if os.path.exists(os.path.join(MODEL_FOLDER, filename))
}

# --------------------------------------------------
# PRODUCT INFORMATION
# --------------------------------------------------

st.sidebar.header("Product Information")

product_name = st.sidebar.text_input(
    "Product Name",
    value="Product 01"
)

category = st.sidebar.selectbox(
    "Snack Category",
    [
        "Potato Chips",
        "Corn Snacks",
        "Cassava Chips",
        "Banana Chips"
    ]
)

storage_day = st.sidebar.slider(
    "Storage Day",
    min_value=0,
    max_value=42,
    value=28,
    step=7
)

if available_models:

    selected_model = st.sidebar.selectbox(
        "Machine Learning Model",
        list(available_models.keys())
    )

else:

    selected_model = None
    st.sidebar.error("Trained models not found.")

# --------------------------------------------------
# LABORATORY MEASUREMENTS
# --------------------------------------------------

st.header("1. Actual Laboratory Measurements")

st.write(
    "Enter the chemical measurements obtained "
    "from laboratory analysis."
)

col1, col2 = st.columns(2)

with col1:

    moisture = st.number_input(
        "Moisture (%)",
        min_value=0.0,
        value=5.0,
        step=0.1
    )

    oil = st.number_input(
        "Oil (%)",
        min_value=0.0,
        value=30.0,
        step=0.1
    )

with col2:

    salt = st.number_input(
        "Salt (%)",
        min_value=0.0,
        value=1.5,
        step=0.1
    )

    peroxide = st.number_input(
        "Peroxide Value",
        min_value=0.0,
        value=5.0,
        step=0.1
    )

actual_values = {
    "Moisture (%)": moisture,
    "Oil (%)": oil,
    "Salt (%)": salt,
    "Peroxide Value": peroxide
}

# --------------------------------------------------
# REFERENCE LIMITS
# --------------------------------------------------

st.header("2. Reference Limit Assessment")

st.warning(
    "Only enter reference limits verified using "
    "reliable standards or scientific sources."
)

use_limits = st.checkbox(
    "I have verified the reference limits."
)

reference_limits = {}
reference_source = ""

if use_limits:

    reference_source = st.text_input(
        "Reference Source / Standard / Publication"
    )

    for parameter in actual_values:

        with st.expander(parameter):

            c1, c2 = st.columns(2)

            minimum = c1.number_input(
                "Minimum Value",
                min_value=0.0,
                value=None,
                key=f"min_{parameter}",
                placeholder="Verified minimum"
            )

            maximum = c2.number_input(
                "Maximum Value",
                min_value=0.0,
                value=None,
                key=f"max_{parameter}",
                placeholder="Verified maximum"
            )

            reference_limits[parameter] = (
                minimum,
                maximum
            )

# --------------------------------------------------
# ANALYSIS
# --------------------------------------------------

st.divider()

if st.button(
    "Analyse Snack Product",
    type="primary",
    use_container_width=True
):

    if not product_name.strip():

        st.error("Please enter a Product Name.")

    else:

        st.session_state["analysis_requested"] = True

        st.session_state["analysis_inputs"] = {
            "product_name": product_name.strip(),
            "category": category,
            "storage_day": storage_day,
            "model": selected_model,
            "actual_values": actual_values,
            "use_limits": use_limits,
            "reference_limits": reference_limits,
            "reference_source": reference_source
        }

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if st.session_state.get("analysis_requested", False):

    data = st.session_state["analysis_inputs"]

    product_name = data["product_name"]
    category = data["category"]
    storage_day = data["storage_day"]
    selected_model = data["model"]
    actual_values = data["actual_values"]

    st.success("Product Analysis Generated")

    st.subheader("Product Information")

    info1, info2, info3 = st.columns(3)

    info1.metric("Product", product_name)
    info2.metric("Category", category)
    info3.metric("Storage Day", f"{storage_day} Days")

    # --------------------------------------------------
    # ACTUAL LAB RESULTS
    # --------------------------------------------------

    actual_df = pd.DataFrame({
        "Chemical Parameter": list(actual_values.keys()),
        "Measured Value": list(actual_values.values())
    })

    st.header("3. Actual Laboratory Results")

    st.dataframe(
        actual_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # REFERENCE ASSESSMENT
    # --------------------------------------------------

    st.header("4. Reference Limit Comparison")

    assessment_df = None

    if data["use_limits"]:

        rows = []

        for parameter, value in actual_values.items():

            minimum, maximum = data["reference_limits"].get(
                parameter,
                (None, None)
            )

            if minimum is None or maximum is None:

                status = "Insufficient Data"

            elif minimum >= maximum:

                status = "Invalid Reference Limits"

            elif minimum <= value <= maximum:

                status = "Within Reference Range"

            else:

                status = "Outside Reference Range"

            rows.append({
                "Parameter": parameter,
                "Measured Value": value,
                "Minimum": (
                    minimum if minimum is not None
                    else "Not entered"
                ),
                "Maximum": (
                    maximum if maximum is not None
                    else "Not entered"
                ),
                "Assessment": status
            })

        assessment_df = pd.DataFrame(rows)

        st.dataframe(
            assessment_df,
            use_container_width=True,
            hide_index=True
        )

        if assessment_df["Assessment"].isin(
            ["Insufficient Data", "Invalid Reference Limits"]
        ).any():

            st.warning("Insufficient or invalid reference information.")

        elif assessment_df["Assessment"].str.startswith(
            "Outside"
        ).any():

            st.warning(
                "Further Laboratory Examination Recommended"
            )

        else:

            st.success(
                "Measurements are within entered reference limits. "
                "This does not prove food safety."
            )

        st.caption(
            "Reference source: "
            + (data["reference_source"] or "Not provided")
        )

    else:

        st.warning(
            "Insufficient Data: verified reference limits "
            "have not been entered."
        )

    # --------------------------------------------------
    # MACHINE LEARNING
    # --------------------------------------------------

    st.header("5. Machine Learning Prediction")

    prediction_df = None
    comparison_df = None
    chart_image = None
    prediction_error = None

    if not available_models or selected_model is None:

        prediction_error = "Trained model files are missing."

    else:

        try:

            model_path = os.path.join(
                MODEL_FOLDER,
                available_models[selected_model]
            )

            model = joblib.load(model_path)

            # Compatibility input for existing trained models.
            # This is not displayed as a real product brand.

            input_data = pd.DataFrame({
                "Category": [category],
                "Brand": ["Brand A"],
                "Storage_Day": [storage_day]
            })

            prediction = np.asarray(
                model.predict(input_data)
            ).reshape(-1, 4)[0]

            prediction_df = pd.DataFrame({
                "Chemical Parameter": list(actual_values.keys()),
                "Predicted Value": prediction
            })

            st.write("Selected Model:", selected_model)

            st.dataframe(
                prediction_df.style.format({
                    "Predicted Value": "{:.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------------------
            # ACTUAL VS PREDICTED
            # --------------------------------------------------

            comparison_df = pd.DataFrame({
                "Parameter": list(actual_values.keys()),
                "Actual Value": list(actual_values.values()),
                "Predicted Value": prediction
            })

            comparison_df["Difference"] = (
                comparison_df["Actual Value"]
                - comparison_df["Predicted Value"]
            )

            comparison_df["Absolute Difference"] = (
                comparison_df["Difference"].abs()
            )

            st.header("6. Actual vs Predicted Comparison")

            st.dataframe(
                comparison_df.style.format({
                    "Actual Value": "{:.2f}",
                    "Predicted Value": "{:.2f}",
                    "Difference": "{:.2f}",
                    "Absolute Difference": "{:.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            # GRAPH

            fig, ax = plt.subplots(figsize=(9, 4.5))

            x = np.arange(len(comparison_df))
            width = 0.36

            ax.bar(
                x - width / 2,
                comparison_df["Actual Value"],
                width,
                label="Actual"
            )

            ax.bar(
                x + width / 2,
                comparison_df["Predicted Value"],
                width,
                label="Predicted"
            )

            ax.set_xticks(x)

            ax.set_xticklabels(
                comparison_df["Parameter"],
                rotation=15,
                ha="right"
            )

            ax.set_ylabel("Value")
            ax.set_title("Actual vs Predicted Measurements")
            ax.legend()

            fig.tight_layout()

            st.pyplot(fig)

            image_buffer = BytesIO()

            fig.savefig(
                image_buffer,
                format="png",
                dpi=180,
                bbox_inches="tight"
            )

            chart_image = image_buffer.getvalue()

            plt.close(fig)

        except Exception as error:

            prediction_error = str(error)

    if prediction_error:

        st.error("Prediction could not be completed.")
        st.code(prediction_error)

    # --------------------------------------------------
    # PDF REPORT
    # --------------------------------------------------

    st.header("7. Download Complete PDF Report")

    def create_pdf():

        buffer = BytesIO()

        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=17 * mm,
            leftMargin=17 * mm,
            topMargin=16 * mm,
            bottomMargin=16 * mm
        )

        styles = getSampleStyleSheet()

        styles.add(ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=1,
            textColor=colors.HexColor("#17365D"),
            fontSize=18
        ))

        story = [

            Paragraph(
                "SnackCheck AI",
                styles["ReportTitle"]
            ),

            Paragraph(
                "Snack Food Chemical Assessment "
                "and Machine Learning Report",
                styles["Heading2"]
            ),

            Spacer(1, 10),

            Paragraph(
                f"<b>Product Name:</b> {product_name}<br/>"
                f"<b>Category:</b> {category}<br/>"
                f"<b>Storage Day:</b> {storage_day} Days<br/>"
                f"<b>Selected Model:</b> "
                f"{selected_model or 'Unavailable'}",
                styles["BodyText"]
            ),

            Spacer(1, 12),

            Paragraph(
                "1. Actual Laboratory Measurements",
                styles["Heading2"]
            )
        ]

        def make_table(df):

            values = [
                list(map(str, df.columns))
            ]

            for row in df.itertuples(index=False, name=None):

                values.append([
                    f"{v:.3f}"
                    if isinstance(v, (float, np.floating))
                    else str(v)
                    for v in row
                ])

            table = Table(
                values,
                repeatRows=1
            )

            table.setStyle(TableStyle([

                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#D9EAF7")),

                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),

                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

                ("FONTSIZE", (0, 0), (-1, -1), 8),

                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#F4F7FA")])

            ]))

            return table

        story.append(make_table(actual_df))

        story.append(Spacer(1, 12))

        story.append(
            Paragraph(
                "2. Reference Limit Assessment",
                styles["Heading2"]
            )
        )

        if assessment_df is not None:

            story.append(make_table(assessment_df))

            story.append(
                Paragraph(
                    "Reference source: "
                    + (data["reference_source"] or "Not provided"),
                    styles["BodyText"]
                )
            )

        else:

            story.append(
                Paragraph(
                    "No verified reference limits were entered. "
                    "No food safety classification was made.",
                    styles["BodyText"]
                )
            )

        story.append(Spacer(1, 12))

        story.append(
            Paragraph(
                "3. Machine Learning Predictions",
                styles["Heading2"]
            )
        )

        if prediction_df is not None:

            story.append(make_table(prediction_df))

            story.append(Spacer(1, 12))

            story.append(
                Paragraph(
                    "4. Actual vs Predicted Comparison",
                    styles["Heading2"]
                )
            )

            story.append(make_table(comparison_df))

            if chart_image:

                story.append(Spacer(1, 10))

                story.append(
                    Paragraph(
                        "5. Comparison Graph",
                        styles["Heading2"]
                    )
                )

                story.append(
                    Image(
                        BytesIO(chart_image),
                        width=165 * mm,
                        height=82 * mm
                    )
                )

        else:

            story.append(
                Paragraph(
                    "Prediction unavailable: "
                    + str(prediction_error),
                    styles["BodyText"]
                )
            )

        story.append(Spacer(1, 15))

        story.append(
            Paragraph(
                "Research Notice",
                styles["Heading2"]
            )
        )

        story.append(
            Paragraph(
                "The machine learning models used in this demonstration "
                "were trained using simulated data. Their predictions "
                "are not validated experimental results. Actual "
                "laboratory measurements and model predictions are "
                "reported separately. Reference comparisons depend "
                "on verified limits, units and suitable analytical "
                "methods. Being within an entered reference range "
                "does not independently prove food safety.",
                styles["BodyText"]
            )
        )

        document.build(story)

        buffer.seek(0)

        return buffer.getvalue()

    pdf_data = create_pdf()

    st.download_button(
        "📄 Download Complete Results as PDF",
        data=pdf_data,
        file_name="SnackCheck_AI_Complete_Report.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True
    )

st.divider()

st.caption(
    "SnackCheck AI | Undergraduate Research Demonstration"
)
