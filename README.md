# BREAKTHROUGH 25: Graph Neural Network for Student Social Support Mapping

<!-- STANDARDS_BADGES_START -->
[![CI](https://github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis/actions/workflows/codeql.yml/badge.svg)](https://github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis/badge)](https://scorecard.dev/viewer/?uri=github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis)
[![fair-software.eu (2/5)](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8B%20%20%E2%97%8B%20%20%E2%97%8F%20%20%E2%97%8B-orange)](https://fair-software.eu)
[![REUSE status](https://api.reuse.software/badge/github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis)](https://api.reuse.software/info/github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis)
[![codecov](https://codecov.io/gh/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis/graph/badge.svg)](https://codecov.io/gh/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
<!-- ZENODO_DOI_BADGE -->
<!-- SWHID_BADGE -->
<!-- RRID_BADGE -->
<!-- BIOTOOLS_BADGE -->
<!-- OSF_BADGE -->
<!-- OPENSSF_BEST_PRACTICES_BADGE -->
<!-- READTHEDOCS_BADGE -->
<!-- PREPRINT_OR_JOSS_BADGE -->
<!-- STANDARDS_BADGES_END -->

[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)
![Neural](https://img.shields.io/badge/Domain-Neural-blue)

This repository implements the research pipeline for the **BREAKTHROUGH 25: Graph Neural Network for Student Social Support Mapping** project, developed by the Runtime-Slayers research group.

---

## 📊 Pipeline Architecture

The flowchart below visualizes the methodology, code modules, and logical execution sequence of the project:

```mermaid
graph TD
    subgraph "Phase 1: Environment & System Setup"
        N0["Ingest & Parse: Graph Neural Network for Student Social Support Mapping"]
        N1["The Scientific Gap"]
    end
    subgraph "Phase 2: Signal & Core Processing"
        N2["Data Collection Design"]
        N3["Anonymous Social Survey"]
        N4["Sigmoid"]
    end
    subgraph "Phase 3: Validation & Performance Evaluation"
        N5["Relu"]
        N6["Generate Student Network"]
        N7["Normalize Adjacency"]
    end
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
    N6 --> N7
```

---

## 🔍 Abstract & Research Context

--- # PART A: WHAT IS THIS AND WHY DOES IT MATTER? ## 1. The Idea in Plain English Students who become isolated, bullied, or socially disconnected are the ones who drop out, fail, or have mental health crises. But teachers and counselors can't see invisible social networks. **Graph Neural Networks (GNNs)** can model relationships between entities as nodes and edges. **Your breakthrough**: Use a GNN to map the social support network of an entire student cohort — who talks to whom, who studies with whom, who eats lunch alone — and then predict which students are most vulnerable to isolation-induced academic failure or mental health crisis. The GNN doesn't just identify isolated students (that's trivial) — it identifies students whose *position in the network* makes them vulnerable to *cascade failures* (e.g., if their one friend drops out, they lose all social support). **Nobody has applied GNN-based cascade failure analysis to student social networks with the goal of preemptive intervention.**

---

## 📊 Key Evaluation Metrics

| Approach | Method | Limitation | Your Advantage |
|----------|--------|-----------|---------------|
| Tinto's Student Integration Model (1975) | Theoretical framework | Not computational, no prediction | Full computational implementation with GNN |
| Baker & Siemens (2014) — Learning Analytics | Academic data mining | Ignores social networks entirely | Social network IS the primary signal |
| Gašević et al. (2016) — SNA in MOOCs | Classical centrality metrics | Can't capture complex dependencies | GNN learns non-linear patterns |
| Dropout prediction (ML) | Grades, attendance, demographics | Detects AFTER decline begins | Detects BEFORE via network changes |
| Community detection algorithms | Louvain, modularity | Static — doesn't predict future | Dynamic cascade prediction |
| GNNs in social media | Like/follow networks | Different domain, not education | Specifically designed for educational welfare |

---

## 📁 Repository Structure

The project directory consists of the following core structures:
  - `code/` — Pipeline execution scripts and model training modules
  - `figures/` — Plots, charts, and visualizations generated by the pipeline
  - `validation/` — Automated test metrics and results
  - `paper.pdf`
  - `BT25_GNN_Social_Support_Mapping.md`
  - `code`
  - `figures`
  - `data`
  - `paper.pdf` — Compiled research manuscript
  - `README.md` — Project documentation and setup guide

---

## 🚀 Setup and Usage

### Prerequisites
* Python 3.8 or higher
* Pip package manager

### Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/Runtime-Slayers/GNN-Student-Social-Support-Network-Analysis.git
   cd GNN-Student-Social-Support-Network-Analysis
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Analysis
To run the primary analysis pipeline and regenerate all models, figures, and metrics:
```bash
python code/*.py
```
*(Look in the `code/` directory for specific pipeline execution files)*

---

## 📄 License and Copyright

This work is licensed under a [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License](https://creativecommons.org/licenses/by-nc-nd/4.0/).

© 2026 Runtime-Slayers / Bhavanam Rajendra Reddy et al. All rights reserved.
