#!/bin/bash

# Adpaté de https://github.com/astral-sh/uv-docker-example/blob/main/run.sh
# Pour le frontend
docker run -p 8080 ift6758/streamlit:latest streamlit run ift6758/data/streamlit_page.py --server.port ${PORT:-8080} --server.address 0.0.0.0

# Pour le backend
docker run -p 8081:8080 -e WANDB_API_KEY="$WANDB_API_KEY" ift6758/serving:latest uv run python serving/app.py
