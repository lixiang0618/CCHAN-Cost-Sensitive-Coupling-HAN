# **C**ost-Sensitive **C**oupling **HAN**

## Project Overview

This repository provides the implementation of **CCHAN**, a cost-sensitive heterogeneous graph neural network for healthcare fraud detection.  

![Example](./example.png)

![Example](./20.png)


The framework constructs a heterogeneous healthcare graph with *patients*, *hospitals*, *diseases*, and **coupling nodes**, and incorporates **cost-sensitive learning** to prioritize fraudulent patients with higher potential financial losses.

## Dataset

The dataset used in this study is a real-world healthcare insurance claims dataset. Due to data sharing and storage considerations, the dataset is provided separately through Google Drive: [Download Dataset](https://drive.google.com/file/d/1vJWsvHtVamhdjKSgUZ4A0OQ3VLisayKc/view?usp=sharing) .


## Environment

The experiments were conducted using:

- Python 3.9
- PyTorch 2.9.0
- PyTorch Geometric 2.7.0
- NVIDIA A100 80GB GPU



For detailed model configurations, hyperparameters, and experimental settings, please refer to the corresponding sections and tables in the paper.

## Disclaimer

Released for academic and research purposes only.   
The authors are **NOT** responsible for any misuse or consequences arising from the use of this code.
