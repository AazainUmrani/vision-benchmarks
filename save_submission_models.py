"""
Save trained PyTorch models from the training notebook for downstream use.

Models saved (when present in the namespace):
  - model_baseline      -> baseline_mlp.pt
  - model_opt           -> optimized_mlp.pt
  - model_cnn_baseline  -> baseline_cnn.pt
  - model_cnn_opt       -> optimized_cnn.pt

Each file is a torch checkpoint dict with keys:
  - state_dict: model weights (tensors moved to CPU for portability)
  - model_type: short label for reconstructing the correct nn.Module class

Run AFTER executing the full notebook so all four models exist.

From Jupyter, use the notebook's global namespace:
  %run -i save_submission_models.py

From Python (only works if you have already populated globals(), e.g. after exec):
  python save_submission_models.py
"""

from __future__ import annotations

import json
import os
from typing import Any

SUBMISSION_DIR = "submission_models"

# (notebook variable name, output filename, label stored in checkpoint)
MODEL_ENTRIES: tuple[tuple[str, str, str], ...] = (
    ("model_baseline", "baseline_mlp.pt", "BaselineMLP"),
    ("model_opt", "optimized_mlp.pt", "OptimizedMLP"),
    ("model_cnn_baseline", "baseline_cnn.pt", "BaselineCNN"),
    ("model_cnn_opt", "optimized_cnn.pt", "OptimizedCNN"),
)


def _state_dict_cpu(module) -> dict[str, Any]:
    """Copy state dict tensors to CPU so checkpoints load on machines without CUDA."""
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _optional_metadata(namespace: dict[str, Any]) -> dict[str, Any]:
    """Collect small JSON-safe fields from the notebook namespace for inference scripts."""
    meta: dict[str, Any] = {}
    for key in ("NUM_CLASSES", "INPUT_DIM", "IMAGE_SIZE", "SAMPLE_SEED", "SEED"):
        if key in namespace and namespace[key] is not None:
            val = namespace[key]
            if hasattr(val, "item"):
                val = val.item()
            meta[key] = val
    if namespace.get("num_classes") is not None:
        meta["num_classes_runtime"] = namespace["num_classes"]
    ct = namespace.get("class_to_idx")
    if isinstance(ct, dict):
        meta["class_to_idx"] = {str(k): int(v) for k, v in ct.items()}
    return meta


def save_models(namespace: dict[str, Any] | None = None) -> list[str]:
    """Create submission_models/, save all PyTorch checkpoints from this run, optional metadata JSON."""
    import torch

    if namespace is None:
        namespace = globals()

    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    generated: list[str] = []

    for var_name, filename, model_type in MODEL_ENTRIES:
        model = namespace.get(var_name)
        if model is None:
            continue
        path = os.path.join(SUBMISSION_DIR, filename)
        payload = {
            "state_dict": _state_dict_cpu(model),
            "model_type": model_type,
            "source_variable": var_name,
        }
        torch.save(payload, path)
        generated.append(path)

    meta = _optional_metadata(namespace)
    if meta:
        meta_path = os.path.join(SUBMISSION_DIR, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        generated.append(meta_path)

    print("Submission models directory:", os.path.abspath(SUBMISSION_DIR))
    print("Saved checkpoints (this run):")
    print("-" * 60)
    if not generated:
        print("  (none — train all phases in the notebook first)")
    else:
        for f in sorted(generated):
            print(" ", f)
    print("-" * 60)
    print("Total files:", len(generated))
    if len(generated) == 0:
        print("WARNING: No models found. Expected variables:")
        print(" ", [e[0] for e in MODEL_ENTRIES])
        print("Run from the notebook after training:")
        print("  %run -i save_submission_models.py")
    return generated


if __name__ == "__main__":
    save_models(globals())
