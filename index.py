from flask import Flask, render_template, request
import pickle

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    title = request.form["title"]
    company = request.form["company"]
    location = request.form["location"]
    description = request.form["description"]
    requirements = request.form["requirements"]

    combined = f"{title} {company} {location} {description} {requirements}"
    vect = vectorizer.transform([combined])
    result = model.predict(vect)[0]

    label = "FAKE JOB" if result == 1 else "REAL JOB"
    return render_template("index.html", prediction=label)

if __name__ == "__main__":
    app.run(debug=True)
