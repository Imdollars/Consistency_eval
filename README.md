# Consistency Measurement

The paper is now released in https://pub.confit.atlas.jp/ja/event/deim2026/presentation/2A-02

## Overview
This project evaluates sentence similarity metrics from geometric, distributional, and topological perspectives.  
It supports benchmarking multiple similarity methods on standard semantic similarity datasets.

Supported datasets:
- STS-B (correlation evaluation)
- PAWS-X (classification evaluation)

---

## Project Structure
.
├── similarity_metrics.py   # similarity metric implementations  
├── stsb.py                 # STS-B evaluation script  
└── paws-x.py               # PAWS-X evaluation script  

---

## Installation

pip install -r requirements.txt

Optional dependencies:

pip install pot ripser

---

## Usage

### STS-B evaluation
python stsb.py

Outputs Spearman correlation between predicted similarity and human labels.

---

### PAWS-X evaluation
python paws-x.py

Change language inside script:

lang = "en"

Supported languages:
en, de, es, fr, ja, ko, zh

Outputs classification accuracy.

---

## Implemented Metrics

### Geometry-based
- SVD subspace distance
- Spectral distance

### Distribution-based
- MMD
- Wasserstein
- Gromov-Wasserstein

### Point-cloud based
- Chamfer distance

### Topology-based
- Persistent homology distance

---

## Embedding Representation

All advanced metrics operate on token embeddings:

shape:
(num_tokens, hidden_dim)

Obtained via:

model.encode(text, output_value="token_embeddings")

---

## Baseline

Cosine similarity using sentence embedding.

---

## Evaluation Criteria

STS-B:
Spearman(similarity, gold_score)

PAWS-X:
sim ≥ 0.5 → paraphrase  
sim < 0.5 → non-paraphrase  

---

## Adding New Metrics

Add function in similarity_metrics.py:

def sim_new(X1, X2):
    return score

Register in evaluation script.

---

## Design Philosophy

Sentence similarity should be measured beyond vector distance.

This framework jointly evaluates:
- geometry
- distribution
- structure
- topology

---
