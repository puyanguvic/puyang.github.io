---
title: Phishing Detection and Agent Permissions
order: 4
summary: Combining evidence across email, attachments, and URLs while controlling agent access to tools and resources.
description: Pu Yang’s work on multimodal phishing assessment and authorization for AI agents.
---

# Phishing detection and agent permissions

Consider an email that asks a recipient to review an invoice. The wording may look routine, while the attachment points to a website unrelated to the sender. An agent needs enough context to identify that discrepancy. It also needs clear limits on what it can do with the link.

These are two distinct problems I have worked on at Huawei Canada.

## Multimodal phishing detection

**ML Research Engineer**

I designed an agent that extracts evidence from the message, attachments, and embedded URLs. It coordinates LLM calls to assess the evidence together.

In the invoice example, the email establishes the claimed purpose, the attachment supplies the instructions, and the URL identifies the destination. Looking across all three gives the model a way to assess whether the requested action fits the message.

## Agent permission controls

**Senior ML Research Engineer**

I develop controls for tool invocation and resource access. The design distinguishes two authorization questions.

- **Tool access.** Which operations may the agent invoke at this stage of the workflow?
- **Resource access.** Which files, services, or other resources may those operations reach?

For example, permission to extract a URL from a document need not grant permission to visit the destination. This distinction lets a workflow use evidence from an untrusted message while limiting the actions available to the agent.
