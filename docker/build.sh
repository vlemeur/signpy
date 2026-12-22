#!/bin/sh
set -eu

DOCKER_TAG=$(cat docker/VERSION.txt)
DOCKER_REPO="signpy"

docker build -f docker/Dockerfile -t "${DOCKER_REPO}:${DOCKER_TAG}" .
printf '%s\n' "Open the app at http://localhost:7860"
docker run --rm -p 7860:7860 "${DOCKER_REPO}:${DOCKER_TAG}"
