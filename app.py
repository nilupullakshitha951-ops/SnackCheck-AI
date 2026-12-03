
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="SnackCheck AI",
    page_icon="🍟",
    layout="wide"
)

st.title("🍟 SnackCheck AI")
st.subheader(
    "Snack Food Quality Assessment and Prediction System"
)

st.info(
    "Demonstration system using simulated research data. "
    "Predictions are not validated laboratory results."
)

model_folder = "Models"

model_files = {
    "Linear Regression": "linear_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "Support Vector Regression": "support_vector_regression.pkl"
}

available_models = {
    name: path
    for name, path in model_files.items()
    if os.path.exists(os.path.join(model_folder, path))
}

if not available_models:
    st.error("No trained models found. Check the Models folder.")
    st.stop()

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

selected_model = st.sidebar.selectbox(
    "Machine Learning Model",
    list(available_models.keys())
)

if st.sidebar.button("Predict Chemical Parameters"):

    model_path = os.path.join(
        model_folder,
        available_models[selected_model]
    )

    model = joblib.load(model_path)

    input_data = pd.DataFrame({
        "Category": [category],
        "Brand": [brand],
        "Storage_Day": [storage_day]
    })

    prediction = model.predict(input_data)

    result = pd.DataFrame(
        prediction,
        columns=[
            "Moisture (%)",
            "Oil (%)",
            "Salt (%)",
            "Peroxide Value"
        ]
    )

    st.header("Prediction Results")

    st.write("Category:", category)
    st.write("Brand:", brand)
    st.write("Storage Day:", storage_day)
    st.write("Model:", selected_model)

    st.dataframe(
        result.style.format("{:.2f}"),
        use_container_width=True
    )

    st.subheader("Predicted Chemical Measurements")

    chart_data = result.T
    chart_data.columns = ["Predicted Value"]

    st.bar_chart(chart_data)

    st.warning(
        "These estimates are generated using simulated research data. "
        "They do not establish food safety or a Good/Bad quality classification. "
        "Laboratory measurements and validated reference limits are required."
    )

else:
    st.write(
        "Select product information from the sidebar "
        "and click Predict Chemical Parameters."
    )

st.divider()

st.caption(
    "SnackCheck AI | Undergraduate Research Demonstration"
)
