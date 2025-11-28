from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)

# ---- Load model safely ----
MODEL_PATH = os.path.join(os.path.dirname(__file__), "house_price_model.pkl")

try:
    print("Loading model from:", MODEL_PATH)
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print("Error loading model:", e)
    model = None


@app.route("/")
def index():
    # Just show the form
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return "Model failed to load. Check server logs.", 500

    try:
        # Get input values from form
        med_inc = float(request.form["MedInc"])
        house_age = float(request.form["HouseAge"])
        ave_rooms = float(request.form["AveRooms"])
        ave_bedrms = float(request.form["AveBedrms"])
        population = float(request.form["Population"])
        ave_occup = float(request.form["AveOccup"])
        latitude = float(request.form["Latitude"])
        longitude = float(request.form["Longitude"])

        # Arrange input in correct shape
        features = np.array([[med_inc, house_age, ave_rooms, ave_bedrms,
                              population, ave_occup, latitude, longitude]])

        # Predict
        prediction = model.predict(features)[0]
        price = prediction * 100000  # Convert to dollars

        return render_template(
            "index.html",
            predicted_value=f"{prediction:.3f}",
            price_dollars=f"${price:,.0f}",
        )
    except Exception as e:
        # If something goes wrong, show the error in the browser
        return f"Error during prediction: {e}", 500


if __name__ == "__main__":
    # use_reloader=False avoids weird restart issues
    app.run(debug=True, use_reloader=False)
