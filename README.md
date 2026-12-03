
# Federated-IDS: SCAFFOLD-Based Intrusion Detection System

## Project Overview

A federated intrusion detection system based exclusively
on the SCAFFOLD algorithm, implemented using Flower,
PyTorch and a multi-agent architecture.

This research project investigates federated intrusion
detection under heterogeneous Non-IID data distributions.

## Architecture

- Central Flower server
- Three independent IDS agents
- Multilayer Perceptron (MLP)
- Custom SCAFFOLD aggregation strategy
- GPU-accelerated local training
- Federated data standardization
- Distributed model evaluation

## Technologies

- Python
- PyTorch
- Flower
- NumPy
- Pandas
- Scikit-learn
- NVIDIA CUDA

## Dataset

CSE-CIC-IDS2018

Classes:
- Benign
- FTP-BruteForce
- SSH-Bruteforce

Official source:
https://www.unb.ca/cic/datasets/ids-2018.html

Dataset used:
https://www.kaggle.com/datasets/primus11/cic-ids-2018-dataset

Raw and processed datasets are not included in this
repository.

## Experiment V1

- Training agents: 3
- Communication rounds: 20
- Local steps: 250
- Training time: 73.28 seconds
- Distributed validation accuracy: 99.9930%
- Mean client macro F1-score: 99.9826%

These preliminary results require careful interpretation
because of substantial dataset redundancy and limited
attack diversity.

## Experiment V2

An improved preprocessing pipeline is under development.

Completed:
- Dataset quality audit
- Removal of abnormal timestamps
- Removal of invalid numerical values
- Destination port exclusion
- Strict deduplication
- Removal of conflicting profiles

Cleaned dataset:
- Samples: 618,822
- Features: 77
- Classes: 3

Next steps:
- Non-IID partitioning
- Federated standardization
- Class imbalance management
- SCAFFOLD training
- Independent test evaluation

## Research Objectives

- Investigate federated intrusion detection.
- Address client drift using SCAFFOLD.
- Analyze the influence of data quality on IDS performance.
- Evaluate convergence and communication costs.

## Scientific Reference

Karimireddy et al. (2020).
SCAFFOLD: Stochastic Controlled Averaging for
Federated Learning.

https://proceedings.mlr.press/v119/karimireddy20a.html

## Project Status

Research project - Work in progress.

Master's Degree in Intelligent Pervasive Systems
Academic Year 2026-2027
