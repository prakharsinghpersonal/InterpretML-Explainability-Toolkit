# InterpretML-Toolkit — Model Explainability Framework

Open-source Python/TensorFlow toolkit integrating SHAP into ML architectures with automated interpretability reports. Reduced model drift diagnosis from **3 days to under 4 hours**.

## Overview

InterpretML-Toolkit provides automated model interpretability for any ML architecture:
- **SHAP integration** — TreeExplainer, DeepExplainer, KernelExplainer support
- **Grad-CAM** — Spatial attention visualization for CNNs
- **Auto-generated reports** — Summary plots, dependence graphs, drift heatmaps
- **Drift detection** — KS-test based SHAP distribution shift detection
- **Visualization modules** — Matplotlib-based summary, dependence, and force plots

## Key Results

| Metric | Value |
|:---|:---|
| Drift diagnosis time | **3 days → under 4 hours** |
| Supported model types | Tree-based, Deep Learning, Any (Kernel) |
| Report generation | Automated, single command |
| Visualization types | Summary, dependence, force, confusion, drift |

## Project Structure

```
InterpretML-Toolkit/
├── README.md
├── requirements.txt
├── interpretml/
│   ├── __init__.py
│   ├── explainer.py          # Unified SHAP explainer interface
│   ├── gradcam.py            # Grad-CAM for CNN interpretability
│   ├── drift.py              # Feature drift detection
│   ├── report.py             # Auto-generated interpretability reports
│   └── visualize.py          # Matplotlib visualization modules
└── examples/
    └── example_usage.py      # End-to-end usage example
```

## Quick Start

```bash
pip install -r requirements.txt
```

```python
from interpretml import ModelExplainer

# Wrap any trained model
explainer = ModelExplainer(model, X_train)

# Generate full interpretability report
explainer.generate_report(X_test, output_dir="./reports")

# Detect feature drift
drifted = explainer.detect_drift(X_train, X_new, threshold=0.05)

# Grad-CAM for CNN models
heatmap = explainer.grad_cam(image, target_class=1)
```

## Why Interpretability Matters in Drug Discovery

1. **Regulatory** — FDA expects explainable ML-assisted decisions
2. **Scientific integration** — Scientists need to connect ML outputs to biological hypotheses
3. **Failure diagnosis** — Understanding why a model makes wrong predictions

## Technologies

Python, SHAP, TensorFlow, PyTorch, Matplotlib, NumPy, SciPy, scikit-learn
