# BADiff: Bandwidth Adaptive Diffusion Model

<h5 align="center"> 

[![arXiv](https://img.shields.io/badge/BADiff-xxxx.xxxxx-b31b1b.svg?logo=arXiv)]()
[![GitHub](https://img.shields.io/badge/GitHub-Code-green?logo=github)]()
[![License](https://img.shields.io/badge/License-Other-blue)]()
 <br>

</h5>

Welcome to the official code repository for NeurIPS 2025 paper "[**BADiff: Bandwidth Adaptive Diffusion Model**]()".


## 🚫 Code Release Status

This repository currently hosts documentation only.  
As this work is partially funded by **Alibaba Group**, the code release is pending internal legal / compliance approval.

- Status: **Under Alibaba legal/compliance review**
- ETA: **Will be released once approval is granted**

Please **watch / star** this repo to get notified when the code becomes available.

Your star means a lot to us in developing this project! ⭐⭐⭐


## 👀 Introduction

<img src="./assets//badiff.png" alt="TokLIP" style="zoom:50%;" />

BADiff is a bandwidth-adaptive diffusion framework that learns to stop generation early based on an explicit entropy budget, eliminating the need for any post-hoc compression. Instead of always running a fixed number of diffusion steps and then compressing the output with BPG/LIC, BADiff integrates an entropy predictor and a learned stopping policy into the sampling loop, so the model generates only as many steps as needed to reach the target bitrate. This yields faster sampling, better perceptual quality under tight budgets, and precise rate control without cascading a separate codec. BADiff is fully training-compatible with existing UNet-based diffusion backbones and scales without architectural changes, making it a drop-in upgrade for rate-constrained generative applications such as mobile/photo messaging, remote rendering, or generative visual communication.


#


## 🔜 TODOs
- [x] Release training/testing codes.


## 📂 Contact
If you have further questions, please open an issue or contact <xi.zhang@ntu.edu.sg>.

Discussions and potential collaborations are also welcome.



## 📝 Citation
Please cite our work if you use our code or discuss our findings in your own research:
```bibtex
@inproceedingse{BADiff,
  title = {BADiff: Bandwidth Adaptive Diffusion Model},
  author = {Zhang, Xi and Zhu, Hanwei and Zhong, Yan and Wang, Jiamang and Lin, Weisi},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2025}
}
```