# Ollama Assistant Project

A local Python assistant workbench with optional SearXNG search integration. Ollama and SearXNG run on your own machine; this repository contains the application and configuration, not hosted services or model weights.

## Components

- `personality_workbench_01/` contains the Python assistant, tests, and versioned project notes. Its setup and usage notes are in [`readme/README.md`](personality_workbench_01/readme/README.md).
- `searxng/` contains a Docker Compose setup and SearXNG configuration.

## Quick start

1. Install Ollama and download a model supported by your local Ollama installation.
2. Create your private assistant prompt by copying `personality_workbench_01/prompts/personality.example.md` to `personality_workbench_01/prompts/personality.md` and editing it.
3. From `personality_workbench_01/`, install dependencies from the requirements file that matches your hardware, then run `python main.py`.
4. To run SearXNG, copy `searxng/.env.example` to `searxng/.env`, set a private secret in `searxng/core-config/settings.yml`, and start the services with `docker compose up -d` from `searxng/`.

The private prompt, local environment file, saved sessions, generated evaluation data, and runtime emotion state are intentionally excluded from version control. Do not commit credentials or personal transcripts.