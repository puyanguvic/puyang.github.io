---
title: Controllable Text Generation for AI Safety
order: 2
summary: Using a style discriminator to guide post-training of diffusion language models.
description: Ongoing research led by Pu Yang on synthetic text for safety training and alignment.
---

# Controllable text generation for AI safety

**Senior ML Research Engineer · Huawei Canada · Ongoing research**

I lead four PhD researchers developing synthetic data for model safety training and alignment. I set the research direction and design the post-training approach.

## What should change across examples?

A safety evaluation might present the same request as a formal business email and a casual chat message. If the model responds differently, we want to know whether phrasing influenced its decision. That comparison only works if the underlying request stays the same.

Our research asks how to give a generator explicit feedback on the writing style of each example.

## How the training signal works

I designed a framework inspired by generative adversarial networks. A **diffusion language model** generates text. A separate **encoder-only discriminator** evaluates how closely the text matches the target style. We use its feedback to guide updates to the generator during post-training.

Separating these roles makes it possible to examine what the evaluator rewards. For example, a generator could learn to add a formal greeting while leaving the rest of the message unchanged.

## What remains to be validated

A higher style score alone cannot establish that the examples improve safety training. The open questions are whether the generated variants preserve intent and whether training on them improves performance on unseen examples.
