---
title: InferOps
order: 3
summary: A Python CLI for deploying and testing vLLM on Linux GPU servers.
description: An open-source workflow for serving models through an OpenAI-compatible API on NVIDIA GB10 and other Linux GPU servers.
---

# InferOps

**Open-source project · Python · vLLM · NVIDIA GB10**

I built [InferOps](https://github.com/puyanguvic/inferOps) to make local LLM deployment repeatable on Linux GPU servers. I designed it around NVIDIA GB10 / DGX Spark, where I wanted to verify the serving environment independently of the application calling it.

## From a GPU server to a test response

After installation, four commands isolate the main steps in bringing up a model.

| Command | What it checks or does |
| --- | --- |
| `inferops doctor` | Checks the local environment before loading a model. |
| `inferops pull` | Downloads the configured model. |
| `inferops start --wait` | Starts vLLM and waits for the service to become ready. |
| `inferops test` | Sends a request through the API to verify inference. |

A successful startup tells me the server is ready. A successful test request also verifies the path a client uses to reach the model. That distinction helps narrow down failures before an application enters the picture.

## Deployment choices

The installer reuses a project-local Python environment when one exists. The service defaults to a local endpoint with a private API key. Applications can use an OpenAI-compatible client, and remote access is configured separately.

[Source code](https://github.com/puyanguvic/inferOps) · [Deployment guide](https://github.com/puyanguvic/inferOps/blob/main/docs/deployment.md)
