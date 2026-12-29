---
title: Projects
description: Selected work by Pu Yang in security model training, edge inference, LLM serving, and network routing.
---

# Projects

## [AI security gateway](/projects/ai-agents-for-security/#ai-security-gateway)

**System design** · Prompt injection detection and streaming inference

I designed a request screening workflow and compared how blocking, rewriting, and warning policies affect agent traffic. For streaming responses, I examined the cost of waiting for a safety decision before releasing the first token.

## [AI firewall for edge devices](/projects/ai-firewall/)

**Shipped in Huawei firewall products** · Model training and inference optimization

I trained compact BERT classifiers for application traffic and optimized them for edge hardware. The models detected **99% of SQL injection attempts** in evaluation and ran with **millisecond-scale latency**.

## [Controllable text generation for AI safety](/projects/data-synthesis/)

**Research lead** · Ongoing work with four PhD researchers

Can a model vary the writing style of a training example while preserving the behavior it is meant to test? My team is studying how a separate style evaluator can guide a diffusion language model during post-training.

## [InferOps](/projects/inferops/)

**Open source** · Python, vLLM, NVIDIA GB10

I built a command-line tool that takes a Linux GPU server from environment checks to a working OpenAI-compatible endpoint. It includes a test client so developers can verify the service before connecting an application.

## [Phishing detection and agent permissions](/projects/ai-agents-for-security/#multimodal-phishing-detection)

**AI security** · Agent design and access control

I designed an agent that assesses messages using evidence from email text, attachments, and links. I also develop permission controls for agents that use tools or access resources.

## Doctoral research

### [Deadline-driven routing](/projects/network-architecture-for-6g-network/)

IEEE INFOCOM 2024 and IEEE MASS 2023

I modeled how to deliver more packets before their deadlines and evaluated adaptive routing in ns-3 across four real network topologies.
