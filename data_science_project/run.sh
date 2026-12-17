#!/bin/bash

# Adpaté de https://github.com/astral-sh/uv-docker-example/blob/main/run.sh
# Pour le frontend
docker run -d -p 8080:8080 -e SERVING_URL=http://host.docker.internal:8081 ift6758/streamlit:latest
# Pour le backend
docker run -p 8081:8081 -e WANDB_API_KEY="$WANDB_API_KEY" ift6758/serving:latest