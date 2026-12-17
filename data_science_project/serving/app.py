"""
If you are in the same directory as this file (app.py), you can run run the app using gunicorn:

    $ gunicorn --bind 0.0.0.0:<PORT> app:app

gunicorn can be installed via:

    $ uv add gunicorn

"""
import os
from pathlib import Path
import logging
from flask import Flask, jsonify, request, abort
import pandas as pd
import joblib
import wandb


LOG_FILE = os.environ.get("FLASK_LOG", "flask.log")


app = Flask(__name__)


# Any initialization before the first request (e.g. load model, setup logging handler, etc.)
# goes here: this code runs once, when the app starts.

# TODO: setup basic logging configuration
logging.basicConfig(filename=LOG_FILE, level=logging.INFO)

# TODO: any other initialization before the first request (e.g. load default model)
model = None


@app.route("/logs", methods=["GET"])
def logs():
    """Reads data from the log file and returns them as the response"""

    # TODO: read the log file specified and return the data
    log_file = Path(LOG_FILE)
    response = {"logs": log_file.read_text() if log_file.exists() else ""}
    return jsonify(response)  # response must be json serializable!


@app.route("/download_registry_model", methods=["POST"])
def download_registry_model():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/download_registry_model

    The Wandb API key should be retrieved from the ${WANDB_API_KEY} environment variable.

    Recommend (but not required) json with the schema:

        {
            workspace: (required),
            model: (required),
            version: (required),
            ... (other fields if needed) ...
        }

    """
    # Get POST json data
    json = request.get_json()
    app.logger.info(json)

    # TODO: implement the model swap
    global model

    try:
        workspace = json["workspace"]
        model_name = json["model"]
        version = str(json["version"]).removeprefix("v")

        if not version.isdigit() or any(
            not name or name in (".", "..") or Path(name).name != name
            for name in (workspace, model_name)
        ):
            raise ValueError("Invalid workspace, model or version")

        artifact_name = f"wandb-registry-{workspace}/{model_name}:v{version}"
        model_dir = Path("models") / workspace / model_name / f"v{version}"
        files = [p for p in model_dir.rglob("*") if p.is_file()]

        if len(files) == 1:
            model_file = files[0]
            app.logger.info(f"Using local model: {artifact_name}")
        else:
            api = wandb.Api()
            artifact = api.artifact(name=artifact_name)
            model_file = artifact.file(root=str(model_dir))

        new_model = joblib.load(model_file)
        features = new_model.feature_names_in_.tolist()
        model = new_model
        response = {"success": True, "features": features, "model_name": artifact_name}
        app.logger.info(f"Loaded model: {artifact_name}")

    except Exception as e:
        app.logger.error(f"Model swap failed: {e}")
        return jsonify({"success": False, "error": str(e)}), 400

    app.logger.info(response)
    return jsonify(response)  # response must be json serializable!


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/predict

    Returns predictions
    """
    # Get POST json data
    json = request.get_json()
    app.logger.info(json)

    # TODO:
    if model is None:
        app.logger.warning("No model loaded")
        return jsonify({"error": "No model loaded"}), 503

    X = pd.DataFrame(json)
    response = model.predict_proba(X)[:, 1].tolist()

    app.logger.info(response)
    return jsonify(response)  # response must be json serializable!


if __name__ == "__main__":
    # 0.0.0.0 : accepter les requêtes venant de l'extérieur du conteneur.
    # PORT : Cloud Run indique dans cette variable le port sur lequel écouter.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
