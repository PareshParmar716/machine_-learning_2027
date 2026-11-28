
from flask import Flask, request, render_template

import sys

import numpy as np
import pandas as pd


from src.pipline.prediced_pipline import CustomData, PredictPipeline  # pyright: ignore[reportMissingImports]


application = Flask(__name__)
app = application


# Home Page
@app.route('/')
def index():
    return render_template("home.html", results=None)


# Student Performance Prediction
@app.route('/predictdata', methods=["GET", "POST"])
def predict_datapoint():

    if request.method == "GET":
        return render_template("home.html", results=None)

    else:
        try:
            # Get Student Data from HTML Form
            data = CustomData(
                gender=request.form.get('gender'),
                race_ethnicity=request.form.get('race_ethnicity'),
                parental_level_of_education=request.form.get(
                    'parental_level_of_education'
                ),
                lunch=request.form.get('lunch'),
                test_preparation_course=request.form.get(
                    'test_preparation_course'
                ),
                reading_score=float(request.form.get('reading_score')),
                writing_score=float(request.form.get('writing_score'))
            )

            # Convert Input Data into DataFrame
            pred_df = data.get_data_as_data_frame()

            print("Student Input Data:")
            print(pred_df)

            # Load Prediction Pipeline
            prediction_pipeline = PredictPipeline()

            # Make Prediction
            results = prediction_pipeline.predict(pred_df)

            prediction_result = round(float(results[0]), 2)

            print("Prediction:", prediction_result)

            # Return Prediction Result
            return render_template(
                "home.html",
                results=prediction_result
            )

        except Exception as e:
            return render_template(
                "home.html",
                results=None,
                error=str(e)
            )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
