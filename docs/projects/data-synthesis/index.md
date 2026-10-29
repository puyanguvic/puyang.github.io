---
title: "Data Synthesis"
summary: "Style control with diffusion language models for AI security data synthesis."
---

# Data Synthesis

This project studies **style control with diffusion language models** for AI security applications. We investigate how to steer generated text toward a target style and use the resulting synthetic data to support downstream model development.

## Motivation

Security applications often need task data in particular styles, which can be difficult to collect at scale. Our goal is to make the desired style an explicit target for synthetic data generation, with potential uses in post-training and the development of compact security models.

## Style control with diffusion language models

Our approach uses a GAN-inspired framework that pairs a diffusion language model generator with an encoder-only discriminator. The two models connect text generation with feedback about the target style:

- **Text generation:** The diffusion language model generates synthetic text for security-related tasks.
- **Style assessment:** The encoder-only discriminator provides a signal about how well generated text matches the target style.
- **Generation control:** We use this feedback to steer the generator toward the desired style.

The central research question is how to turn the discriminator's style signal into effective control over the generated text. The resulting data is intended to support security-related model training; its downstream use is part of the ongoing research.

## My role

I lead a team of four PhD researchers on controllable data synthesis and design the generator–discriminator framework. My work focuses on the generation method and on connecting style-controlled synthesis with the data needs of AI security applications.

This is ongoing work.
