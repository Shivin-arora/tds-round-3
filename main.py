from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pickle
import pandas as pd
from pathlib import Path



app = FastAPI(
    title="ML Score Prediction API",
    description="Backend for the ML Score Prediction Challenge",
    version="1.0"
)



app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


def load_model(filename):

    file_path = MODEL_DIR / filename

    with open(file_path, "rb") as file:
        return pickle.load(file)


lr = load_model("linear_regression.pkl")
dt = load_model("decision_tree_regressor.pkl")
rf = load_model("random_forest_regressor.pkl")


lr_classifier = load_model("logistic_regression.pkl")
rf_classifier = load_model("random_forest_classifier.pkl")
knn_classifier = load_model("knn_classifier.pkl")



scaler = load_model("knn_scaler.pkl")



USER_NAME = "Shivin Arora"

ROUND1_SCORE = 90
ROUND2_SCORE = 50

CURRENT_AVERAGE = (ROUND1_SCORE + ROUND2_SCORE) / 2


class ScoreInput(BaseModel):

    round1: float = Field(ge=-50, le=100)
    round2: float = Field(ge=-50, le=100)




@app.get("/")
def home():

    return {
        "message": "ML Score Prediction API is running!"
    }


@app.get("/profile")
def get_profile():

    return {
        "name": USER_NAME,
        "round1": ROUND1_SCORE,
        "round2": ROUND2_SCORE,
        "current_average": CURRENT_AVERAGE
    }


@app.post("/predict")
def predict_scores(data: ScoreInput):

    try:

        input_data = pd.DataFrame(
            [[data.round1, data.round2]],
            columns=["Round1", "Round2"]
        )


   
        lr_prediction = lr.predict(input_data)[0]
        dt_prediction = dt.predict(input_data)[0]
        rf_prediction = rf.predict(input_data)[0]


        lr_results = {
            "Round3": round(float(lr_prediction[0]), 2),
            "Round4": round(float(lr_prediction[1]), 2),
            "Round5": round(float(lr_prediction[2]), 2),
            "FinalAverage": round(float(lr_prediction[3]), 2)
        }


        dt_results = {
            "Round3": round(float(dt_prediction[0]), 2),
            "Round4": round(float(dt_prediction[1]), 2),
            "Round5": round(float(dt_prediction[2]), 2),
            "FinalAverage": round(float(dt_prediction[3]), 2)
        }


        rf_results = {
            "Round3": round(float(rf_prediction[0]), 2),
            "Round4": round(float(rf_prediction[1]), 2),
            "Round5": round(float(rf_prediction[2]), 2),
            "FinalAverage": round(float(rf_prediction[3]), 2)
        }


   

        lr_category = lr_classifier.predict(input_data)[0]

        rf_category = rf_classifier.predict(input_data)[0]


       
        scaled_input = scaler.transform(input_data)

        knn_category = knn_classifier.predict(scaled_input)[0]

        return {

            "regression_predictions": {

                "Linear Regression": lr_results,

                "Decision Tree": dt_results,

                "Random Forest": rf_results

            },

            "classification_predictions": {

                "Logistic Regression": str(lr_category),

                "Random Forest": str(rf_category),

                "KNN": str(knn_category)

            }

        }


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )




@app.get("/metrics")
def get_metrics():

    regression_file = MODEL_DIR / "regression_comparison.csv"

    classification_file = MODEL_DIR / "classification_comparison.csv"


    if not regression_file.exists() or not classification_file.exists():

        raise HTTPException(
            status_code=404,
            detail="Model comparison CSV files not found."
        )


    regression_metrics = pd.read_csv(regression_file)

    classification_metrics = pd.read_csv(classification_file)


    return {

        "regression": regression_metrics.to_dict(orient="records"),

        "classification": classification_metrics.to_dict(orient="records")

    }
