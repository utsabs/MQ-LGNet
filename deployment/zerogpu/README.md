---
title: PulmoVision
emoji: 🫁
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.5.1
python_version: "3.11"
app_file: app.py
pinned: false
---

# PulmoVision

Academic chest radiograph classification research prototype. Not for diagnosis or patient care. Only authorized, de-identified frontal PNG/JPEG chest radiographs. No real patient records or personal information. Four supported dataset categories; a provisional 80% score rule does not identify all unsupported diseases. Independent external validation is pending. The robustness lab is for research only and does not override the original decision.

Seven frozen classification checkpoints are verified against model_config.json on loading. Automatic segmentation uses TorchXRayVision PSPNet; upstream weights are fetched on first use (requires network access to their hosting source). Check applicable licenses and institutional permission before sharing this repository or its weights. No license for the trained weights is asserted by this package.

This release requests ZeroGPU allocation for classification, Grad-CAM, comparison and robustness callbacks. Automatic lung segmentation remains on CPU. Classification checkpoints are cached on CPU; GPU copies are created only inside allocated callbacks. Hosted compatibility, quota and numerical agreement must be confirmed with actual inference tests.
