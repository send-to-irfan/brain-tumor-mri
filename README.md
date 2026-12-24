# Brain Tumour MRI Classification (4 classes)

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-brain-tumor-mri/blob/main/notebooks/train_colab.ipynb)

**Modality:** MRI
**Dataset:** [masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
**Task:** classification

Glioma / meningioma / pituitary / no tumour.

## What this project tries to beat
Public CNNs already score high, so the edge comes from rigorous evaluation (macro-F1, per-class recall), ensembling and explainability.

## Method
- Backbone: `convnext_small.fb_in22k_ft_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Leakage-aware splitting with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | resnet50.a1_in1k | auc=0.9991, accuracy=0.9843, macro_f1=0.9843, balanced_accuracy=0.9843 |
| **ours** | convnext_small.fb_in22k_ft_in1k | auc=0.9989, accuracy=0.9861, macro_f1=0.9861, balanced_accuracy=0.9861 |

![confusion.png](results/03_brain_tumor_mri/confusion.png)
![roc.png](results/03_brain_tumor_mri/roc.png)
![curves.png](results/03_brain_tumor_mri/curves.png)
![gradcam.png](results/03_brain_tumor_mri/gradcam.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: 1,080 images, single run. 98.61% vs 98.43% accuracy is a difference of about 2 images; AUC is slightly lower than the baseline (0.9989 vs 0.9991). Treat the two models as equivalent.
<!-- /NOTES -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/folder --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- Swin/ConvNeXt vs CNN comparison
- Ablation of augmentations
- Grad-CAM tumour localisation sanity check

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
