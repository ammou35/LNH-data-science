#!/bin/bash

docker build --tag ift6758/streamlit:latest -f Dockerfile .
docker build --tag ift6758/serving:latest -f Dockerfile.serving .
