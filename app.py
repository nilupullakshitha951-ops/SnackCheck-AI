
import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

st.set_page_config(
    page_title="SnackCheck AI",
    page_icon="🍟",
    layout="wide"
)

st.title("🍟 SnackCheck AI")
st.subheader(
    "Snack Food Chemical Assessment and Machine Learning Prediction System"
)

st.info(
    "Research demonstration system using simulated training data. "
    "Enter laboratory measurements for a separate chemical assessment."
)

# MODEL CONFIGURATION

MODEL_FOLDER = "Models"

MODEL_FILES = {
    "Linear Regression": "linear_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "Support Vector Regression": "support_vector_regression.pkl"
}

available_models = {
    name: path
    for name, path in MODEL_FILES.items()
    if os.path.exists(os.path.join(MODEL_FOLDER, path))
}

# SIDEBAR

st.sidebar.header("Product Information")

category = st.sidebar.selectbox(
    "Snack Category",
    ["Potato Chips", "Corn Snacks", "Cassava Chips", "Banana Chips"]
)

brand = st.sidebar.selectbox(
    "Brand",
    ["Brand A", "Brand B", "Brand C", "Brand D"]
)

storage_day = st.sidebar.slider(
    "Storage Day", 0, 42, 28, 7
)

if available_models:
    selected_model = st.sidebar.selectbox(
        "Machine Learning Model",
        list(available_models.keys())
    )
else:
    selected_model = None
    st.sidebar.error("No trained models found.")

# LAB MEASUREMENTS

st.header("1. Actual Laboratory Measurements")

st.write(
    "Enter the chemical measurements obtained from laboratory analysis."
)

col1, col2 = st.columns(2)

with col1:
    moisture = st.number_input(
        "Moisture (%)", min_value=0.0,
        value=5.0, step=0.1
    )

    oil = st.number_input(
        "Oil (%)", min_value=0.0,
        value=30.0, step=0.1
    )

with col2:
    salt = st.number_input(
        "Salt (%)", min_value=0.0,
        value=1.5, step=0.1
    )

    peroxide = st.number_input(
        "Peroxide Value", min_value=0.0,
        value=5.0, step=0.1
    )

actual_values = {
    "Moisture (%)": moisture,
    "Oil (%)": oil,
    "Salt (%)": salt,
    "Peroxide Value": peroxide
}

# REFERENCE LIMITS

st.header("2. Reference Limit Assessment")

st.warning(
    "Only use reference limits supported by reliable standards "
    "or scientific sources. Do not enter assumed limits."
)

use_limits = st.checkbox(
    "I have verified the reference limits for this product category."
)

reference_limits = {}

if use_limits:

    st.subheader("Enter Verified Reference Limits")

    for parameter in actual_values:

        with st.expander(parameter):

            c1, c2 = st.columns(2)

            minimum = c1.number_input(
                "Minimum Value",
                min_value=0.0,
                value=0.0,
                key=f"min_{parameter}"
            )

            maximum = c2.number_input(
                "Maximum Value",
                min_value=0.0,
                value=10.0,
                key=f"max_{parameter}"
            )

            reference_limits[parameter] = (minimum, maximum)

# ANALYSIS

st.divider()

if st.button(
    "Analyse Snack Product",
    type="primary",
    use_container_width=True
):

    st.header("3. Actual Laboratory Results")

    actual_df = pd.DataFrame({
        "Chemical Parameter": list(actual_values.keys()),
        "Measured Value": list(actual_values.values())
    })

    st.dataframe(
        actual_df,
        use_container_width=True,
        hide_index=True
    )

    # REFERENCE COMPARISON

    st.subheader("Reference Limit Comparison")

    if use_limits:

        assessment_results = []

        for parameter, value in actual_values.items():

            minimum, maximum = reference_limits[parameter]

            if minimum >= maximum:
                status = "Invalid Reference Limits"

            elif minimum <= value <= maximum:
                status = "Within Reference Range"

            else:
                status = "Outside Reference Range"

            assessment_results.append({
                "Parameter": parameter,
                "Measured Value": value,
                "Minimum": minimum,
                "Maximum": maximum,
                "Assessment": status
            })

        assessment_df = pd.DataFrame(assessment_results)

        st.dataframe(
            assessment_df,
            use_container_width=True,
            hide_index=True
        )

        if any(
            item["Assessment"] == "Invalid Reference Limits"
            for item in assessment_results
        ):
            st.error("Please correct the reference limits.")

        elif any(
            item["Assessment"] == "Outside Reference Range"
            for item in assessment_results
        ):
            st.warning(
                "Some measurements are outside the entered reference ranges. "
                "Further laboratory examination is recommended."
            )

        else:
            st.success(
                "All measurements are within the entered reference ranges. "
                "This does not independently establish food safety."
            )

    else:

        st.warning(
            "Reference limits have not been verified. "
            "A Good/Bad classification cannot be provided."
        )

    # MACHINE LEARNING

    st.header("4. Machine Learning Prediction")

    if not available_models:

        st.error("Trained model files are missing.")

    else:

        model_path = os.path.join(
            MODEL_FOLDER,
            available_models[selected_model]
        )

        try:

            model = joblib.load(model_path)

            input_data = pd.DataFrame({
                "Category": [category],
                "Brand": [brand],
                "Storage_Day": [storage_day]
            })

            prediction = model.predict(input_data)

            predicted_values = np.asarray(
                prediction
            ).reshape(-1, 4)[0]

            predicted_df = pd.DataFrame({
                "Chemical Parameter": list(actual_values.keys()),
                "Predicted Value": predicted_values
            })

            st.write("Selected Model:", selected_model)

            st.dataframe(
                predicted_df.style.format({
                    "Predicted Value": "{:.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            # ACTUAL VS PREDICTED

            st.header("5. Actual vs Predicted Comparison")

            comparison_df = pd.DataFrame({
                "Parameter": list(actual_values.keys()),
                "Actual Value": list(actual_values.values()),
                "Predicted Value": predicted_values
            })

            comparison_df["Difference"] = (
                comparison_df["Actual Value"]
                - comparison_df["Predicted Value"]
            )

            comparison_df["Absolute Difference"] = (
                comparison_df["Difference"].abs()
            )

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

            st.subheader("Measurement Comparison Chart")

            chart_df = comparison_df.set_index("Parameter")[
                ["Actual Value", "Predicted Value"]
            ]

            st.bar_chart(chart_df)

            # DOWNLOAD REPORT

            st.header("6. Download Analysis Report")

            report_df = comparison_df.copy()

            report_df.insert(0, "Category", category)
            report_df.insert(1, "Brand", brand)
            report_df.insert(2, "Storage Day", storage_day)
            report_df.insert(3, "Model", selected_model)

            csv_data = report_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download CSV Report",
                data=csv_data,
                file_name="SnackCheck_AI_Report.csv",
                mime="text/csv",
                use_container_width=True
            )

        except Exception as error:

            st.error("Model prediction failed.")

            st.code(str(error))

    # RESEARCH NOTICE

    st.divider()

    st.info(
        "Research Notice: Machine learning models were trained "
        "using simulated data. Their predictions are not validated "
        "experimental results. Actual measurements and model "
        "predictions are shown separately. Reference comparisons "
        "depend on verified limits. Being within a reference range "
        "does not independently prove food safety."
    )

else:

    st.write(
        "Enter product information and laboratory measurements, "
        "then click Analyse Snack Product."
    )

st.divider()

st.caption(
    "SnackCheck AI | Undergraduate Research Demonstration"
)
