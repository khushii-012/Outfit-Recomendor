from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

# ✅ MUST be here (TOP LEVEL)
outfit_map = {
    0: "T-shirt 👕",
    1: "Hoodie 🧥",
    2: "Dress 👗",
    3: "Jacket 🧥",
    4: "Kurti 👚"
}

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    temp = int(request.form['temp'])
    weather = request.form['weather']
    mood = request.form['mood']
    occasion = request.form['occasion']

    weather_map = {'sunny': 0, 'rainy': 1, 'cloudy': 2, 'cold': 3}
    mood_map = {'happy': 0, 'sad': 1, 'confident': 2, 'lazy': 3, 'romantic': 4}
    occasion_map = {'casual': 0, 'college': 1, 'party': 2, 'home': 3, 'outing': 4}

    weather = weather_map[weather]
    mood = mood_map[mood]
    occasion = occasion_map[occasion]

    data = np.array([[temp, weather, mood, occasion]])
    result = model.predict(data)

    # ✅ convert number → outfit
    outfit = outfit_map[result[0]]

    return render_template("index.html", result=outfit)

if __name__ == "__main__":
    app.run(debug=True)