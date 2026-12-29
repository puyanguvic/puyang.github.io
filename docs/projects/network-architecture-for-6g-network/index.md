---
title: Deadline-Driven Routing
order: 5
date: 2020-12-01T00:00:00Z
summary: Modeling and evaluating routing decisions for packets with strict delivery deadlines.
description: Doctoral research at the University of Victoria on deadline-driven routing, queueing delay, and adaptive forwarding.
---

# Deadline-driven routing

**University of Victoria · Doctoral research · December 2020 – July 2023**

A packet with a tight deadline can miss it on a short route if one queue is congested. A longer route with less waiting time may still deliver it on time. My research explored how routers can make that choice using the time a packet has left.

## From optimization to forwarding

I formulated deadline-constrained routing as an integer program with the objective of maximizing the number of packets delivered on time. This provides a precise way to compare routing decisions when packets compete for network capacity.

For the Deadline-Driven Routing protocol (DDR), I implemented candidate path generation from the network topology and used a Markov model to estimate queueing delay. I evaluated adaptive forwarding in **ns-3 across four real network topologies**.

## Broader research

This work was part of a 6G network architecture project exploring how protocols can adapt to different service requirements. I also designed an updatable eXpress Transport Protocol.

## Research outputs

- [DDR: A Deadline-Driven Routing Protocol for Delay Guaranteed Service](https://www.ece.uvic.ca/~cai/infocom24.pdf) — IEEE INFOCOM, 2024.
- [DGR: Delay-Guaranteed Routing Protocol](https://ieeexplore.ieee.org/document/10298472) — IEEE MASS, 2023.

See the [publication list](/publications/) for related scheduling and routing work, or visit the [project repository](https://github.com/puyanguvic/romam).
