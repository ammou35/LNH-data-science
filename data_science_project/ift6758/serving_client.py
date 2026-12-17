import json
import requests
import pandas as pd
import logging
import os


logger = logging.getLogger(__name__)


class ServingClient:
    def __init__(self, ip: str = "localhost", port: int = 8081, features=None):
        self.base_url = os.environ.get("SERVING_URL", f"http://{ip}:{port}")
        logger.info(f"Initializing client; base URL: {self.base_url}")

        if features is None:
            features = ["distance"]
        self.features = features

        # any other potential initialization

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Formats the inputs into an appropriate payload for a POST request, and queries the
        prediction service. Retrieves the response from the server, and processes it back into a
        dataframe that corresponds index-wise to the input dataframe.

        Args:
            X (Dataframe): Input dataframe to submit to the prediction service.
        """

        # TODO: implement this function
        X = X[self.features]
        response = requests.post(
            f"{self.base_url}/predict", json=json.loads(X.to_json())
        )
        response.raise_for_status()
        return pd.DataFrame({"probability": response.json()}, index=X.index)

    def logs(self) -> dict:
        """Get server logs"""

        # TODO: implement this function
        response = requests.get(f"{self.base_url}/logs")
        response.raise_for_status()
        return response.json()

    def download_registry_model(self, workspace: str, model: str, version: str) -> dict:
        """
        Triggers a "model swap" in the service; the workspace, model, and model version are
        specified and the service looks for this model in the model registry and tries to
        download it.

        See more here:

            https://docs.coreweave.com/products/registry/download_use_artifact

        Args:
            workspace (str): The Wandb workspace
            model (str): The model in the Wandb registry to download
            version (str): The model version to download
        """

        # TODO: implement this function
        payload = {"workspace": workspace, "model": model, "version": version}
        response = requests.post(
            f"{self.base_url}/download_registry_model", json=payload
        )
        result = response.json()

        if result.get("success"):
            self.features = result["features"]

        return result
