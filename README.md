# DeviCare

Official implementation of **Bias-Reduced Medication Recommendation via Dosage Deviation-Aware Representation Learning**.

## Overview

DeviCare is a medication recommendation framework that explicitly models the deviation between prescribed and administered dosages in medication injection records.

Unlike existing methods that treat medication administrations as homogeneous events, DeviCare captures dosage variation as a fine-grained clinical signal and incorporates it into hierarchical patient representation learning. To further improve robustness, DeviCare employs a deviation-guided regulation mechanism to control dosage-induced representation shifts during prediction.

## Key Features

- Explicit modeling of prescribed–administered dosage deviation  
- Hierarchical representation learning over monitoring-level clinical events  
- Deviation-guided regulation for robust medication recommendation  
- Compatible with MIMIC-III and MIMIC-IV based medication recommendation benchmarks  

## Repository Structure

```text
.
├── data/               # Preprocessed datasets
├── models/             # Model architectures
├── trainer.py           # Training and evaluation pipeline
├── utils.py              # Utility functions
└── main.py             # Entry point
