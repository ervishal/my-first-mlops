import math
from pathlib import Path

import joblib
from flask import Flask, jsonify, request

app = Flask(__name__)
MODEL_PATH = Path("artifacts/model.pkl")
IRIS_FEATURE_COUNT = 4

if not MODEL_PATH.exists():
    # convenience: train if model missing
    import train as _train
    _train.main()

model = joblib.load(MODEL_PATH)


def valid_features(features):
    if not isinstance(features, list) or len(features) != IRIS_FEATURE_COUNT:
        return False
    try:
        return all(type(value) in (int, float) and math.isfinite(value) for value in features)
    except OverflowError:
        # JSON integers can exceed the range of a model's floating-point input.
        return False


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "features" not in data:
        return jsonify({"error": "send a JSON object with a 'features' key"}), 400

    features = data["features"]
    if not valid_features(features):
        return jsonify({"error": "features must be a list of four finite numbers"}), 400

    try:
        pred = model.predict([features])
        return jsonify({"prediction": int(pred[0])})
    except Exception:
        app.logger.exception("Model prediction failed")
        return jsonify({"error": "Prediction failed"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
