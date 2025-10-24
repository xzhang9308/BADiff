# BADiff: Bandwidth Adaptive Diffusion Model
## NeurIPS 2025 Poster

<h5 align="center"> 

[![arXiv](https://img.shields.io/badge/BADiff-xxxx.xxxxx-b31b1b.svg?logo=arXiv)]()
[![GitHub](https://img.shields.io/badge/GitHub-Code-green?logo=github)]()
[![License](https://img.shields.io/badge/License-Other-blue)]()
 <br>

</h5>

Welcome to the official code repository for NeurIPS 2025 paper "[**BADiff: Bandwidth Adaptive Diffusion Model**]()".


## 🚫 Code Availability

This repository currently contains **documentation only**.  
Since this work is partially funded by **Alibaba Group**, the source code is undergoing **internal legal & compliance review**.

---

### 📌 Current Status
| Item | State |
|------|-------|
| Legal / Compliance Review | 🟡 In progress |
| Estimated Release | ⏳ Will be open-sourced once approved |

---

### ⭐ Stay Notified
Please **Star / Watch** this repo to get notified immediately once the code is released.




## 👀 Introduction

<img src="./assets//badiff.png" alt="TokLIP" style="zoom:50%;" />

BADiff is a bandwidth-adaptive diffusion framework that learns to stop generation early based on an explicit entropy budget, eliminating the need for any post-hoc compression. Instead of always running a fixed number of diffusion steps and then compressing the output with BPG/LIC, BADiff integrates an entropy predictor and a learned stopping policy into the sampling loop, so the model generates only as many steps as needed to reach the target bitrate. This yields faster sampling, better perceptual quality under tight budgets, and precise rate control without cascading a separate codec. BADiff is fully training-compatible with existing UNet-based diffusion backbones and scales without architectural changes, making it a drop-in upgrade for rate-constrained generative applications such as mobile/photo messaging, remote rendering, or generative visual communication.


#


## 🔜 TODOs
- [ ] Release training/testing codes.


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