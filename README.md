# Image Classification on TinyImageNet-100: MLP and CNN Approaches

A comparative study of image classification architectures on a 15-class subset of TinyImageNet, progressing from a flattened-input multilayer perceptron baseline to a fully convolutional pipeline.

## Approach

1. **Phase 1/2 — MLP baseline and optimized MLP.** A simple flattened-pixel MLP baseline, followed by an optimized version with regularization and architectural tweaks to address overfitting observed in the baseline.
2. **Phase 3 — CNN baseline and optimized CNN.** Spatial inputs are reintroduced and a baseline CNN is compared against an optimized CNN architecture, with full evaluation and comparison against the MLP phase.

Trained checkpoints for both CNN variants are included in `submission_models/` (`baseline_cnn.pt`, `optimized_cnn.pt`), saved via `save_submission_models.py`.

## Data

This uses a 15-class, 64x64 subset of [TinyImageNet](https://www.kaggle.com/c/tiny-imagenet) (class list driven by WordNet synset IDs, sampled with a fixed seed for reproducibility). The dataset itself isn't included in this repo — download TinyImageNet and place the folder as `TinyImageNet100_2026/` alongside the notebook (or point the `DATA_DIR` variable in section 2 at wherever you keep it).

## Tech stack

PyTorch, torchvision, scikit-learn, NumPy, Matplotlib, Seaborn.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook image_classification_tinyimagenet.ipynb
```

To regenerate the submission checkpoints after training, run `save_submission_models.py` from within the notebook's namespace:

```python
%run -i save_submission_models.py
```
