# DrosoPath

[![CI/CD](https://github.com/NebulaStack-prog/Droso-Path/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/NebulaStack-prog/Droso-Path/actions/workflows/ci-cd.yml)

> Intelligence begins with exploration.

| Project Information | Details |
|---|---|
| Project ID | NS-024 |
| Direction | Infotech |
| Development Phase | Phase III |
| Version | v0.1.0 |
| Platform | Desktop |
| Language | Python |
| Status | Initial version completed |

## Overview

DrosoPath is a bio-inspired research simulator designed to explore autonomous navigation and machine decision-making.

Inspired by the navigation of fruit flies (Drosophila), the project models an agent searching for an odor source inside a maze. The local navigation strategies rely on neighboring odor concentrations, with optional spatial memory, rather than a complete map of the environment.

## Key Features

- Procedurally generated mazes with three sizes and reproducible seeds
- Stationary odor diffusion model with wall-aware propagation
- Four navigation strategies
- Adjustable sensor noise and memory penalty
- Real-time odor heatmap, agent trail and concentration history
- Automatic and step-by-step simulation
- Shortest-path visualization
- Automated comparative experiments
- CSV and JSON data export

## Navigation Strategies

| Strategy | Description |
|---|---|
| Random Walk | Selects a random accessible neighboring cell |
| Odor Gradient | Follows local odor concentrations with simulated sensor noise |
| Gradient + Memory | Combines odor sensing with a penalty for previously visited cells |
| BFS Oracle | Uses global map information to follow a shortest path |

BFS serves as an optimal reference, not as a local-sensing agent.

## Mathematical Model

The odor source has a fixed concentration of 1. The concentration in every other accessible cell is calculated iteratively using the mean concentration of its accessible neighbors multiplied by a retention coefficient of 0.94.

The gradient-based agent evaluates neighboring cells using their logarithmic odor concentration and Gaussian sensor noise. The memory-based strategy also subtracts a penalty proportional to the logarithm of one plus the number of previous visits.

The odor field is calculated before navigation begins and remains stationary throughout a trial.

## Interface

| Control | Function |
|---|---|
| Start / Pause | Run or pause the simulation |
| Step | Execute a single agent action |
| Reset | Start a new trial |
| Speed | Adjust simulation speed |
| Sensor noise | Adjust uncertainty in odor sensing |
| Memory penalty | Adjust the influence of previous visits |
| Maze seed | Reproduce an environment |
| Trial seed | Reproduce stochastic agent decisions |
| Generate | Create a maze |
| Space / Esc | Start or pause / pause |

## Research Mode

The comparative benchmark performs 80 trials: 20 trials for each navigation strategy on the same maze, using paired trial seeds.

Each trial ends when the source is reached or the 2,000-step limit is reached.

The simulator records success, step count, unique visited cells, repeated visits, dead-end visits, shortest-path length and navigation efficiency.

For successful trials, efficiency is the shortest-path length divided by the actual number of steps. Unsuccessful trials have zero efficiency. Mean step counts in the benchmark are calculated only for successful trials.

Experimental results can be exported as CSV or JSON for further analysis.

## Technology Stack

- Python
- Tkinter / ttk
- Python standard library (math, random, statistics, collections, csv, json)
- Depth-first search (DFS)
- Breadth-first search (BFS)

## Installation

### Run from source

Install Python 3 with Tkinter support, then run:

```bash
python DrosoPath.py
```

No third-party Python packages are required.

[Source code](DrosoPath.py)

## Testing and CI/CD

Run the simulation regression suite locally:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions checks Python syntax, runs the model tests and builds a standalone Windows executable with PyInstaller. The build and its SHA-256 checksum are available as workflow artifacts for 14 days.

A pushed version tag such as `v0.1.0` triggers release publication after all checks succeed. The tag must match the source code's VERSION constant. Existing releases are not overwritten automatically.

GUI interactions are not covered by the model regression suite.

## Scientific Scope

DrosoPath is a simplified, biologically inspired computational model, not a reconstruction of the Drosophila brain. The current version implements rule-based navigation and spatial memory; it does not yet include neural networks or reinforcement learning.

## Roadmap

- [x] Procedural maze generation
- [x] Odor diffusion model
- [x] Local sensing and spatial memory
- [x] Comparative experiments
- [x] Experimental data export
- [ ] Extended experiments across multiple environments
- [ ] Dynamic odor fields
- [ ] Reinforcement Learning agents

## Explore NESTIMS

- [HELLO-USER](https://github.com/NebulaStack-prog/HELLO-USER)
- [NESTIMS Hub](https://github.com/NebulaStack-prog/NebulaStack-Hub)
- [Infotech](https://github.com/NebulaStack-prog/NebulaStack-Infotech)

---

**NESTIMS · Est. 2025**

© NESTIMS
