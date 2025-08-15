from flask import Flask, render_template, jsonify
import json
import os

app = Flask(__name__)

DATA_FILE = "hydration_data.json"

# Initialize hydration data if not exists
if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, "w") as f:
        json.dump({"drink_count": 0, "last_drink": "N/A"}, f)

def read_data():
    with open(DATA_FILE, "r") as f:
        return json.load(f)

@app.route('/')
def index():
    data = read_data()
    return render_template("index.html", drink_count=data["drink_count"], last_drink=data["last_drink"])

@app.route('/data')
def data():
    return jsonify(read_data())

if __name__ == '__main__':
    app.run(debug=True)


