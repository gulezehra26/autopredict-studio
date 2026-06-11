import streamlit as st
import pandas as pd
from src.model_training import train_regression_models, predict_from_input
from src.data_processing import clean_data

from src.charts import (
    show_value_distribution,
    show_scatter_plot,
    show_box_plot,
    show_correlation_bar_chart
)

# Page settings
st.set_page_config(
    page_title="AutoPredict Studio",
    layout="wide"
)

# App title
st.title("AutoPredict Studio")
st.subheader("Automated Machine Learning & Predictive Analytics Platform")

st.write(
    "Upload your dataset, clean it automatically, train machine learning models, "
    "and generate intelligent predictions using the best-performing model."
)
st.info(
    "Best suited for regression datasets with a numeric target column. "
    "Examples include House Prices, Sales, Revenue, Insurance Costs, and Energy Consumption."
)
st.divider()

# Dataset Upload Section

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV or Excel file",
    type=["csv","xlsx"]
)

if uploaded_file is not None:

    try:
        # Read CSV or Excel file
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        # Check dataset size to avoid slow app performance
        MAX_ROWS = 20000
        MAX_COLUMNS = 30
        WARNING_ROWS = 5000

        rows, columns = df.shape

        if rows > MAX_ROWS or columns > MAX_COLUMNS:
            st.error(
                f"Dataset is too large: {rows} rows and {columns} columns. "
                "Please upload a smaller dataset for smooth performance."
            )
            st.stop()

        elif rows > WARNING_ROWS:
            st.warning(
                f"Large dataset detected: {rows} rows and {columns} columns. "
                "For better performance, only the first 5,000 rows will be used."
            )

            df = df.head(WARNING_ROWS)

        # Save dataset in session memory
        st.session_state["df"] = df

        st.success("Dataset uploaded successfully!")

        # Dataset preview
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        # Dataset basic information
        st.subheader("Dataset Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Rows", df.shape[0])

        with col2:
            st.metric("Columns", df.shape[1])

        with col3:
            st.metric("Missing Values", int(df.isnull().sum().sum()))

        # Column information
        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(column_info, use_container_width=True)
     # Show error if file cannot be read
    except Exception as e:
        st.error("Something went wrong while reading the file.")
        st.write(e)
# Ask if no file is selected
else:
    st.info("Please upload a CSV or Excel dataset to continue.")


# Automatic Data Cleaning Section

if "df" in st.session_state:

    st.divider()
    st.header("2. Automatic Data Cleaning")

    if st.button("Clean Dataset"):

        cleaned_df, cleaning_report = clean_data(st.session_state["df"])

        # Save cleaned data for later ML steps
        st.session_state["cleaned_df"] = cleaned_df

        st.success("Dataset cleaned successfully!")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Missing Before", cleaning_report["missing_before"])

        with col2:
            st.metric("Missing After", cleaning_report["missing_after"])

        with col3:
            st.metric("Duplicates Before", cleaning_report["duplicates_before"])

        with col4:
            st.metric("Duplicates After", cleaning_report["duplicates_after"])

        st.subheader("Cleaned Dataset Preview")
        st.dataframe(cleaned_df.head(10), use_container_width=True)


# Visualization Dashboard

if "cleaned_df" in st.session_state:

    st.divider()
    st.header("3. Visualization Dashboard")

    cleaned_df = st.session_state["cleaned_df"]

    numeric_columns = cleaned_df.select_dtypes(include=["number"]).columns.tolist()

    if len(numeric_columns) > 0:

        # Histogram
        st.subheader("Value Distribution")

        distribution_column = st.selectbox(
            "Select column for value distribution",
            cleaned_df.columns.tolist()
        )

        show_value_distribution(cleaned_df, distribution_column)
        # Scatter plot
        st.subheader("Scatter Plot")

        col1, col2 = st.columns(2)

        with col1:
            scatter_x = st.selectbox(
                "Select X-axis",
                numeric_columns,
                key="scatter_x"
            )

        with col2:
            scatter_y = st.selectbox(
                "Select Y-axis",
                numeric_columns,
                key="scatter_y"
            )

        show_scatter_plot(cleaned_df, scatter_x, scatter_y)

        # Box plot
        st.subheader("Box Plot")

        box_column = st.selectbox(
            "Select column for box plot",
            numeric_columns,
            key="box_plot"
        )

        show_box_plot(cleaned_df, box_column)


        # Correlation chart
        st.subheader("Feature Correlation")

        target_column = st.selectbox(
            "Select target column for correlation analysis",
            numeric_columns,
            key="correlation_target"
        )

        show_correlation_bar_chart(cleaned_df, target_column)
    else: 
        st.warning("No numeric columns found for visualization.") 

# Machine Learning Training and Prediction

if "cleaned_df" in st.session_state:

    st.divider()
    st.header("4. Machine Learning Training and Prediction")

    cleaned_df = st.session_state["cleaned_df"]

    numeric_columns = cleaned_df.select_dtypes(include=["number"]).columns.tolist()

    target_column = st.selectbox(
        "Select target column to predict",
        numeric_columns,
        key="ml_target_column"
    )

    available_features = [col for col in cleaned_df.columns if col != target_column]

    feature_columns = st.multiselect(
        "Select columns to use for training",
        available_features,
        default=available_features
    )

    if st.button("Train Models and Prepare Prediction"):

        if len(feature_columns) == 0:
            st.error("Please select at least one feature column.")

        else:
            try:
                with st.spinner("Training models. Please wait..."):

                    results_df, best_model_name, best_score, feature_names, dropped_columns = train_regression_models(
                        cleaned_df,
                        target_column,
                        feature_columns
                    )

                st.session_state["model_trained"] = True
                st.session_state["target_column"] = target_column
                st.session_state["feature_columns"] = feature_columns
                st.session_state["best_model_name"] = best_model_name
                st.session_state["best_score"] = best_score

                st.success("Models trained successfully!")

                if len(dropped_columns) > 0:
                    st.warning(
                        "Some high-cardinality text columns were removed automatically: "
                        + ", ".join(dropped_columns)
                    )

                st.subheader("Model Performance Comparison")
                st.dataframe(results_df, use_container_width=True)

                st.subheader("Model Used for Prediction")

                col1, col2 = st.columns(2)

                with col1:
                    st.success(best_model_name)

                with col2:
                    st.metric("Best R² Score", round(best_score, 4))

                st.subheader("R² Score Comparison")

                comparison_df = results_df.sort_values("R2 Score", ascending=False)

                st.bar_chart(
                    comparison_df.set_index("Model")["R2 Score"]
                )

                st.info(
                    "The best model is selected automatically and will be used for prediction."
                )

                csv_results = results_df.to_csv(index=False)

                st.download_button(
                    label="Download Model Results",
                    data=csv_results,
                    file_name="model_results.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error("Model training failed. Please check your selected columns or dataset.")
                st.write(e)


# Prediction Section

if st.session_state.get("model_trained"):

    st.divider()
    st.header("5. Prediction Output")

    st.write("Enter new values below to generate prediction.")

    prediction_data = {}

    for column in st.session_state["feature_columns"]:

        if column in cleaned_df.select_dtypes(include=["number"]).columns:
            prediction_data[column] = st.number_input(
                f"Enter {column}",
                value=float(cleaned_df[column].median())
            )

        else:
            unique_values = cleaned_df[column].dropna().unique().tolist()

            if len(unique_values) > 20:
                continue

            prediction_data[column] = st.selectbox(
                f"Select {column}",
                unique_values
            )

    if st.button("Generate Prediction"):

        input_df = pd.DataFrame([prediction_data])

        predicted_value = predict_from_input(input_df)

        st.success(
            f"Predicted {st.session_state['target_column']}: {predicted_value:,.2f}"
        )

        st.info(
            f"Model used for prediction: {st.session_state['best_model_name']} "
            f"(R² Score: {round(st.session_state['best_score'], 4)})"
        )