
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ML Score Prediction Dashboard",
    page_icon="📊",
    layout="wide"
)

API_URL = "https://ml-score-app.onrender.com"


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        background-color: #1c2333;
        border: 1px solid #303849;
        padding: 18px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #b8c3d9;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff;
    }

    .section-heading {
        font-size: 25px;
        font-weight: 700;
        margin-top: 25px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_api_data(endpoint):
    try:
        response = requests.get(f"{API_URL}/{endpoint}", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Could not connect to the backend: {e}")
        st.info("Make sure your FastAPI server is running.")
        st.stop()


def make_comparison_chart(df, x_col, y_col, title):

    min_val = df[y_col].min()
    max_val = df[y_col].max()

    difference = max_val - min_val

    padding = max(
        difference * 0.35,
        abs(max_val) * 0.04,
        0.05
    )

    lower = min_val - padding
    upper = max_val + padding

    # Include zero if the values cross zero.
    if min_val < 0 < max_val:
        lower = min(lower, 0)
        upper = max(upper, 0)

    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        title=title,
        text_auto=".3f"
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=420,
        template="plotly_dark",
        showlegend=False,
        xaxis_title="Model",
        yaxis_title=y_col,
        yaxis=dict(
            range=[lower, upper]
        ),
        title_x=0.02,
        margin=dict(t=70, b=50)
    )

    return fig


def show_regression_chart(df, metric):

    fig = make_comparison_chart(
        df,
        "Model",
        metric,
        f"{metric} Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.title("📊 ML Score Prediction Dashboard")

st.markdown(
    "### Predicting Future Performance Using Machine Learning"
)

st.markdown(
    "This dashboard uses regression and classification algorithms "
    "to predict future round scores and performance categories."
)

st.divider()


# --------------------------------------------------
# FETCH DATA FROM FASTAPI
# --------------------------------------------------

profile = get_api_data("profile")
metrics_data = get_api_data("metrics")

round1 = profile["round1"]
round2 = profile["round2"]
current_average = profile["current_average"]
user_name = profile["name"]


# --------------------------------------------------
# STUDENT PROFILE
# --------------------------------------------------

st.header("👤 Student Profile")

st.subheader(user_name)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Round 1 Score", round1)

with col2:
    st.metric("Round 2 Score", round2)

with col3:
    st.metric("Current Average", current_average)

st.divider()


# --------------------------------------------------
# ACTUAL SCORE VISUALIZATION
# --------------------------------------------------

st.header("📈 Actual Performance")

actual_df = pd.DataFrame({
    "Round": ["Round 1", "Round 2"],
    "Score": [round1, round2]
})

fig = px.bar(
    actual_df,
    x="Round",
    y="Score",
    text="Score",
    title="Actual Scores"
)

fig.update_traces(
    textposition="outside",
    cliponaxis=False
)

fig.update_layout(
    template="plotly_dark",
    height=400,
    yaxis=dict(range=[-60, 115]),
    yaxis_title="Score",
    xaxis_title="Round"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()


# --------------------------------------------------
# MACHINE LEARNING PREDICTIONS
# --------------------------------------------------

st.header("🤖 Machine Learning Predictions")

try:
    response = requests.post(
        f"{API_URL}/predict",
        json={
            "round1": round1,
            "round2": round2
        },
        timeout=15
    )

    response.raise_for_status()
    prediction_data = response.json()

except requests.exceptions.RequestException as e:
    st.error(f"Prediction request failed: {e}")
    st.stop()


# --------------------------------------------------
# REGRESSION PREDICTIONS
# --------------------------------------------------

st.subheader("1. Regression Predictions")

st.write(
    "Regression models predict the numerical scores for "
    "Round 3, Round 4, Round 5 and the final average."
)

regression_predictions = prediction_data["regression_predictions"]

regression_rows = []

for model_name, predictions in regression_predictions.items():

    regression_rows.append({
        "Model": model_name,
        "Round 3": predictions["Round3"],
        "Round 4": predictions["Round4"],
        "Round 5": predictions["Round5"],
        "Final Average": predictions["FinalAverage"]
    })

regression_prediction_df = pd.DataFrame(regression_rows)

st.dataframe(
    regression_prediction_df,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# REGRESSION PREDICTION CHART
# --------------------------------------------------

st.subheader("Predicted Scores Across Future Rounds")

prediction_chart_df = regression_prediction_df.melt(
    id_vars="Model",
    value_vars=["Round 3", "Round 4", "Round 5"],
    var_name="Round",
    value_name="Predicted Score"
)

fig = px.line(
    prediction_chart_df,
    x="Round",
    y="Predicted Score",
    color="Model",
    markers=True,
    text="Predicted Score",
    title="Future Score Predictions"
)

fig.update_traces(
    textposition="top center"
)

fig.update_layout(
    template="plotly_dark",
    height=450,
    yaxis_title="Predicted Score",
    xaxis_title="Round"
)

st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# BEST REGRESSION MODEL
# --------------------------------------------------

regression_df = pd.DataFrame(metrics_data["regression"])

st.divider()

st.header("📊 Regression Model Evaluation")

st.write("Comparison of regression algorithms using evaluation metrics.")

st.dataframe(
    regression_df,
    use_container_width=True,
    hide_index=True
)

if "MAE" in regression_df.columns:

    best_regression_index = regression_df["MAE"].idxmin()

    best_regression_model = regression_df.loc[
        best_regression_index, "Model"
    ]

    best_mae = regression_df.loc[
        best_regression_index, "MAE"
    ]

    st.success(
        f"Best Regression Model based on lowest MAE: "
        f"{best_regression_model} (MAE: {best_mae:.3f})"
    )


# --------------------------------------------------
# REGRESSION METRIC CHARTS
# --------------------------------------------------

st.subheader("Regression Metrics Visualization")

metric_columns = ["MAE", "MSE", "RMSE", "R2"]

available_metrics = [
    metric for metric in metric_columns
    if metric in regression_df.columns
]

for i in range(0, len(available_metrics), 2):

    col1, col2 = st.columns(2)

    with col1:
        show_regression_chart(
            regression_df,
            available_metrics[i]
        )

    if i + 1 < len(available_metrics):
        with col2:
            show_regression_chart(
                regression_df,
                available_metrics[i + 1]
            )


# --------------------------------------------------
# CLASSIFICATION PREDICTIONS
# --------------------------------------------------

st.divider()

st.header("🏷️ Classification Predictions")

st.write(
    "Classification models predict whether the performance "
    "category will be High, Average or Low."
)

classification_predictions = prediction_data[
    "classification_predictions"
]

classification_prediction_df = pd.DataFrame(
    list(classification_predictions.items()),
    columns=["Model", "Predicted Category"]
)

st.dataframe(
    classification_prediction_df,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# CLASSIFICATION MODEL EVALUATION
# --------------------------------------------------

st.divider()

st.header("📊 Classification Model Evaluation")

classification_df = pd.DataFrame(
    metrics_data["classification"]
)

st.dataframe(
    classification_df,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# BEST CLASSIFICATION MODEL
# --------------------------------------------------

if "F1 Score" in classification_df.columns:

    best_classification_index = classification_df[
        "F1 Score"
    ].idxmax()

    best_classification_model = classification_df.loc[
        best_classification_index, "Model"
    ]

    best_f1 = classification_df.loc[
        best_classification_index, "F1 Score"
    ]

    st.success(
        f"Best Classification Model based on F1 Score: "
        f"{best_classification_model} (F1 Score: {best_f1:.3f})"
    )


# --------------------------------------------------
# CLASSIFICATION METRIC CHART
# --------------------------------------------------

st.subheader("Classification Metrics Comparison")

classification_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

available_classification_metrics = [
    metric for metric in classification_metrics
    if metric in classification_df.columns
]

classification_chart_df = classification_df.melt(
    id_vars="Model",
    value_vars=available_classification_metrics,
    var_name="Metric",
    value_name="Score"
)

# Separate charts make differences between models
# easier to identify than putting all metrics together.

for metric in available_classification_metrics:

    metric_df = classification_chart_df[
        classification_chart_df["Metric"] == metric
    ]

    fig = make_comparison_chart(
        metric_df,
        "Model",
        "Score",
        f"{metric} Comparison"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# --------------------------------------------------
# INDEPENDENT WHAT-IF SIMULATOR
# --------------------------------------------------

st.divider()

st.header("🎯 What-If Score Simulator")

st.write(
    "Experiment with possible future scores and see how they "
    "would affect your final average and performance category."
)

st.info(
    "This simulator uses direct mathematical calculations. "
    "It does not use machine learning models or call the backend API."
)

possible_scores = [-50] + list(range(0, 101, 10))

col1, col2, col3 = st.columns(3)

with col1:
    future_round3 = st.selectbox(
        "Possible Round 3 Score",
        possible_scores,
        index=possible_scores.index(70)
    )

with col2:
    future_round4 = st.selectbox(
        "Possible Round 4 Score",
        possible_scores,
        index=possible_scores.index(70)
    )

with col3:
    future_round5 = st.selectbox(
        "Possible Round 5 Score",
        possible_scores,
        index=possible_scores.index(70)
    )


# Direct calculation: NO ML involved.

simulated_average = (
    round1 +
    round2 +
    future_round3 +
    future_round4 +
    future_round5
) / 5


# Determine category.

if simulated_average >= 80:
    simulated_category = "High"
elif simulated_average >= 60:
    simulated_category = "Average"
else:
    simulated_category = "Low"


st.subheader("Your Simulated Result")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Simulated Final Average",
        f"{simulated_average:.2f}"
    )

with col2:
    st.metric(
        "Predicted Performance Category",
        simulated_category
    )


# Show all five scores.

simulated_scores_df = pd.DataFrame({
    "Round": [
        "Round 1",
        "Round 2",
        "Round 3",
        "Round 4",
        "Round 5"
    ],
    "Score": [
        round1,
        round2,
        future_round3,
        future_round4,
        future_round5
    ]
})

fig = px.bar(
    simulated_scores_df,
    x="Round",
    y="Score",
    text="Score",
    title="Your Simulated Five-Round Performance"
)

fig.update_traces(
    textposition="outside",
    cliponaxis=False
)

fig.update_layout(
    template="plotly_dark",
    height=400,
    yaxis=dict(range=[-60, 115]),
    yaxis_title="Score",
    xaxis_title="Round"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# --------------------------------------------------
# CATEGORY EXPLANATION
# --------------------------------------------------

st.subheader("Performance Category Criteria")

category_df = pd.DataFrame({
    "Category": ["Low", "Average", "High"],
    "Final Average": [
        "Below 60",
        "60 to below 80",
        "80 or above"
    ]
})

st.dataframe(
    category_df,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    "Disclaimer: The machine learning models were trained using "
    "synthetic data. Their predictions are experimental and do not "
    "guarantee actual future performance. The what-if simulator "
    "uses direct mathematical calculations."
)

st.caption("ML Score Prediction Dashboard | Built by Shivin Arora")
