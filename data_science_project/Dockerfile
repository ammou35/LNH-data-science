# To build a container, you will use the docker build command
# https://docs.docker.com/reference/cli/docker/buildx/build/
#
#   docker build -t <IMAGE TAG> -f Dockerfile .
#


# https://docs.docker.com/reference/dockerfile/#from
# You shouldn't need to change this
FROM python:3.11-slim

# uv, to install your dependencies from pyproject.toml and uv.lock
# https://docs.astral.sh/uv/guides/integration/docker/
# You shouldn't need to change this
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# https://docs.docker.com/reference/dockerfile/#workdir
# Create and cd into /code as your working directory
WORKDIR /code


# The main docker commands you will find useful:
# 
# Copy a file or directory
# https://docs.docker.com/reference/dockerfile/#copy
#
#       COPY ./<SOURCE_DIR/FILE> ./<DOCKER_DIR/FILE>
#
# Run a shell command (tip: chain shell commands with && rather than multiple RUN commands)
# https://docs.docker.com/reference/dockerfile/#run
#
#       RUN <SHELL COMMAND>   
#
# Set an environment variable:
# https://docs.docker.com/reference/dockerfile/#env
#
#       ENV <ENV_VAR>=<DEFAULT>
#
# Expose a port
# https://docs.docker.com/reference/dockerfile/#expose
#
#       EXPOSE <PORT>
#
# Provide default command for executing container
# https://docs.docker.com/reference/dockerfile/#cmd
#
#       CMD <SHELL COMMAND>



# TODO: add code, optionally a default model if you want <- DONE?
# On va avoir besoin de streamlit_page.py, live_game.py, nhl.py, tidy_data.py, feat_eng_1_fast.py
# De https://docs.astral.sh/uv/guides/integration/docker/#intermediate-layers
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-install-project
COPY ift6758/data/streamlit_page.py ift6758/data/live_game.py ift6758/data/nhl.py ift6758/data/tidy_data.py ift6758/data/
COPY ift6758/features/feat_eng_1_fast.py ift6758/features/

ENV UV_NO_DEV=1

# TODO: install libs <- DONE?
# De https://docs.astral.sh/uv/guides/integration/docker/#intermediate-layers
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked

# TODO: expose ports (or do this in docker-compose)
# Dans le docker-compose

# TODO: specify default command - this is not required because you can always specify the command
# either with the docker run command or in the docker-compose file
CMD streamlit run streamlit_page.py --server.port ${PORT:-8080} --server.address 0.0.0.0
