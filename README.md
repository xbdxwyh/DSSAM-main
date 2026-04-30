# DSSAM

This repository provides the implementation of DSSAM for text-based pedestrian retrieval.

## Requirements
...

## Dataset Preparation
Due to dataset license restrictions, CUHK-PEDES, ICFG-PEDES, and RSTPReid are not redistributed. Please download them from the official sources and modify the dataset paths in the configuration files.

## Training
python train_net.py --config_file configs/tbpr_model.yaml

## Evaluation
python evaluate_cuhk_checkpoints.py --config_file configs/tbpr_model.yaml --resume path/to/checkpoint.pth
