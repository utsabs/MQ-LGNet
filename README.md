# MQ-LGNet

**Mask Quality-Aware Lung-Guided Feature Fusion for Chest X-Ray Classification**

Final Year Design Project (FYDP), Department of Computer Science and Engineering, Daffodil International University.

[PulmoVision demo](https://huggingface.co/spaces/utsabsaha/PulmoVision) · [Results](results/) · [Figures](figures/) · [Architecture](src/architecture.py)

PulmoVision compares seven classifiers on frontal chest radiographs. MQ-LGNet shares a MobileNetV3-Large backbone between the full radiograph and a lung-masked view. A learned gate combines both views using image features and four mask descriptors (coverage, asymmetry, bounding-box occupancy and validity). These descriptors capture geometry. They cannot establish clinical segmentation accuracy.

**Research use only.** The four dataset labels are COVID-19, Normal, Lung Opacity and Viral Pneumonia. An unsupported condition can receive a high score for any of these labels. The app withholds predictions below a provisional 80% threshold. Only use authorised, de-identified images. Do not use the output for patient care.

## What changed when the masks were degraded?

The study used the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database). After removing 59 exact duplicates, similarity groups were kept together across training (14,775 images), validation (3,165) and testing (3,166). The following macro F1 scores come from that internal test set.

| Fusion model | Original | Mean over 9 mask changes | Mean over 3 background changes |
| --- | ---: | ---: | ---: |
| Fixed | 95.35% | 93.67% | 65.12% |
| Feature-adaptive | 94.80% | 93.85% | 61.85% |
| MQ-LGNet | 95.66% | 94.64% | 56.71% |

MQ-LGNet classified 3,005 of 3,166 original test images correctly (94.91%). The [paired clean comparisons](results/T09_Clean_Test_Paired_Comparisons.csv) leave its advantage over several strong baselines uncertain. Under mask changes, its mean macro F1 exceeded fixed fusion by 0.97 percentage points and feature-adaptive fusion by 0.78. Both [adjusted intervals](results/T07_Primary_Robustness_Statistics.csv) exclude zero. Under background changes, MQ-LGNet performed worse than both alternatives.

![Test results across the three fusion designs](figures/fusion_comparison.png)

The evaluation used single-seed training and synthetic perturbations. Similarity groups reduce near-duplicate leakage but do not establish patient independence. Source differences may still influence predictions. Independent external validation remains outstanding.

## Run the CPU app

Use Python 3.11. The following commands work in PowerShell from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe setup_models.py --research-root "..\FYDP V3.2"
.\.venv\Scripts\python.exe app.py
```

The setup command requires the original research directory, including `final_test_evaluation/config/frozen_checkpoint_manifest.csv` and all seven referenced checkpoints. Adjust the path to your local copy. The script checks the file hashes, copies the weights into `models/` and writes `model_config.json`. **The weights and manifest are excluded from this repository.** If you already have a verified PulmoVision model folder and matching configuration, place both in the repository root and skip the setup command.

Open [localhost on port 7860](http://127.0.0.1:7860). Automatic masking uses TorchXRayVision PSPNet and requires network access for the first download. You can also provide a matching mask. The robustness lab keeps the original decision separate from the perturbed scores.

The root app runs on CPU. The [ZeroGPU variant](deployment/zerogpu/) contains the alternative files for a Hugging Face ZeroGPU Space. In a separate deployment copy, replace the matching root and src files with those versions. Use the Spaces runtime with the spaces package and GPU-compatible PyTorch and torchvision. The root requirements pin CPU builds.

## Research files

- [Tables T01–T15](results/) preserve the displayed precision of the final research export. T01 uses percentages. T04 and T05 report F1 on a 0–1 scale. Columns ending in `pp` use percentage points. NaN marks unavailable values.
- [Confusion matrix](figures/confusion_matrix.png) and [counts](results/confusion_matrix.csv) use true classes as rows and predicted classes as columns.
- [Grad-CAM comparison](figures/MQ-LGNet_GradCAM_Comparison.png) and [dual-branch error example](figures/MQ-LGNet_GradCAM_Dual_Branch.png) illustrate model responses. Heatmaps do not establish lesion location.
- [Automatic mask pilot](results/automatic_mask_pilot_summary.csv) summarises 40 internal images. [CPU timings](results/benchmark_summary.json) cover eight warm runs on a separate local benchmark.

This repository contains inference code and recorded results. The original training environment, raw dataset and signed academic documents are excluded.
