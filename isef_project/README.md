# Unsupervised Discovery of Topological Phases and Prediction of Superconductor Critical Temperatures in Quantum Materials

## Overview

This project aims to accelerate the discovery and design of room-temperature superconductors for lossless power grids and ultra-fast quantum computers. It leverages two major materials science databases:
- **Materials Project Database**: For comprehensive 3D atomic structures.
- **SuperCon Materials Database**: For detailed chemical compositions and critical temperatures ($T_c$).

We employ a dual Machine Learning approach using **Graph Transformers (Graphormer)**:
1. **Unsupervised Contrastive Learning**: To discover hidden geometric properties and group materials into completely new types, aiming to discover unmapped topological phases.
2. **Supervised Regression**: To predict the exact temperature at which these materials become superconductors.

## Project Structure

- `data/`: Contains raw and processed data (e.g., from Materials Project and SuperCon).
- `models/`: Stores pre-trained weights and saved models.
- `notebooks/`: Jupyter notebooks for exploratory data analysis and visualization.
- `src/`: Core Python source code.
  - `data/`: Data scraping and integration scripts.
  - `models/`: Graph Transformer and neural network architectures.
  - `utils/`: Data augmentation and general utilities.
  - `train.py`: Main training loops.
- `tests/`: Unit tests for models and data pipelines.

## Setup Instructions

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run data scraping:
   ```bash
   python src/data/mp_scraper.py
   ```
3. Train the model:
   ```bash
   python src/train.py
   ```
