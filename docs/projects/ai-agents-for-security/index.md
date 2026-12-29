---
title: AI Security Gateway and Agent Controls
order: 4
summary: Combining evidence across email, attachments, and URLs while controlling agent access to tools and resources.
description: Pu Yang’s work on multimodal phishing assessment and authorization for AI agents.
---

# AI security gateway and agent controls

I work on three decisions in an agent workflow. What can reach the model? What evidence should the model consider? What can the agent do next?

## AI security gateway

**System design · Prompt injection detection**

I explored how a gateway could call a security model before forwarding a request to an LLM. I compared three ways to handle a flagged request. Blocking stops the request, rewriting changes the content the model receives, and a warning lets the workflow continue with a risk signal.

The timing of that decision matters for streaming. Once a client has received part of a response, the gateway cannot retract those tokens. Buffering the entire response allows inspection before release but delays the first visible token. I examined that trade-off when designing where inference and policy checks belong.

## Multimodal phishing detection

**ML Research Engineer**

Consider an email that asks a recipient to review an invoice. The wording may look routine, while the attachment points to a website unrelated to the sender. An agent needs enough context to identify that discrepancy. It also needs clear limits on what it can do with the link.

I designed an agent that extracts evidence from the message, attachments, and embedded URLs. It coordinates LLM calls to assess the evidence together.

In the invoice example, the email establishes the claimed purpose, the attachment supplies the instructions, and the URL identifies the destination. Looking across all three gives the model a way to assess whether the requested action fits the message.

## Agent permission controls

**Senior ML Research Engineer**

I develop controls for tool invocation and resource access. The design distinguishes two authorization questions.

- **Tool access.** Which operations may the agent invoke at this stage of the workflow?
- **Resource access.** Which files, services, or other resources may those operations reach?

For example, permission to extract a URL from a document need not grant permission to visit the destination. This distinction lets a workflow use evidence from an untrusted message while limiting the actions available to the agent.
