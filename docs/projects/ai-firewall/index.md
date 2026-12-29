---
title: AI Firewall for Edge Devices
order: 1
summary: Compact BERT classifiers deployed in Huawei firewall products with millisecond-scale inference.
description: How Pu Yang trained security classifiers and optimized latency and memory use for Huawei firewall devices.
---

# AI firewall for edge devices

**ML Research Engineer · Huawei Canada**

I built the training pipeline and deployed compact classifiers in Huawei firewall products. The models achieved a **99% SQL injection detection rate** in evaluation and ran with **millisecond-scale inference latency** on edge devices.

## What the classifier sees

An application request can contain ordinary text alongside query parameters, quotes, and operators. In SQL injection detection, a small change in punctuation can change how a database interprets an input.

I trained domain-specific tokenizers on security data and used them with compact BERT classifiers. This gave me control over how the model represented requests and how much computation each classification required.

## Making inference fit the device

A firewall has to inspect traffic as requests arrive. Even a model that fits in memory can take too long to run. I addressed latency and runtime memory separately.

| Constraint | Engineering decision | Outcome |
| --- | --- | --- |
| Time per request | Quantize and prune the compact models | Millisecond-scale inference |
| Runtime memory | Reuse model weights | Lower memory consumption |

## Interpreting the detection rate

The 99% figure measures the share of SQL injection attempts the detector identified in evaluation. To assess how often legitimate requests would be blocked, a separate false-positive measurement is needed.
