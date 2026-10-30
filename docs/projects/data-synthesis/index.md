---
title: "Controllable Data Synthesis"
order: 1
summary: "Style-guided post-training of diffusion language models for model safety training and alignment."
description: "Leading four PhD researchers on controllable data synthesis using diffusion language models and an encoder-only style discriminator."
---

# Controllable Data Synthesis

**Role:** Senior ML Research Engineer, Huawei Canada · **Status:** Ongoing research

I lead a team of **four PhD researchers** developing controllable data synthesis for model safety training and alignment. Our work focuses on **style-guided post-training of diffusion language models**.

## Motivation

Safety training and alignment need data that reflects the target task and desired style. We study how to make style an explicit objective in post-training, so a diffusion language model can generate synthetic text suited to these downstream uses.

## Style-guided post-training

I develop a **GAN-inspired generator–discriminator framework** that pairs a diffusion language model with an encoder-only discriminator:

- **Generator:** A diffusion language model produces synthetic text.
- **Discriminator:** An encoder-only model provides feedback about how well the text matches the target style.
- **Post-training:** Style feedback guides adaptation of the generator toward the desired output style.

## Intended use

The resulting synthetic data is intended to support **safety training and alignment of downstream models**.
