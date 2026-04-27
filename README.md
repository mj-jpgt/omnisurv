# OmniSurv

**A Multimodal Foundation Model for Pan-Cancer Survival Prediction**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

OmniSurv integrates whole-slide images (WSI), genomics (RNA, CNV, SNV), clinical features, and biological knowledge to predict patient survival across 33 TCGA cancer types with zero-shot generalization capabilities.

## Key Features

- **Multimodal Fusion**: Semantic tokenization converts heterogeneous data into unified token sequences
- **Zero-Shot Transfer**: Generalizes to unseen cancer types using biological knowledge graphs
- **Retrieval Augmentation**: kNN-based inference with biology pathway embeddings
- **Robust Training**: VICReg, EBR, and modality dropout prevent representation collapse
- **Comprehensive Evaluation**: C-index, time-dependent AUC, calibration, and per-cancer metrics

## Installation

### From PyPI (coming soon)

```bash
pip install omnisurv
```

### From Source

```bash
git clone https://github.com/omnisurv/omnisurv.git
cd omnisurv
pip install -e .
```

### With All Dependencies

```bash
pip install -e ".[full]"
```

## Quick Start

### Basic Usage

```python
from omnisurv import MetaInterSurvFoundation, CONFIG, set_seed

# Set seed for reproducibility
set_seed(42)

# Initialize model
model = MetaInterSurvFoundation(
    d_latent=CONFIG["d_latent"],
    n_cancers=33,
    n_layers=CONFIG["n_layers"],
    n_heads=CONFIG["n_heads"],
)

# Prepare patient data
patient_data = {
    "wsi": wsi_embeddings,           # (B, T, 1536) tile embeddings
    "clinical": clinical_features,    # (B, 156) clinical features
    "rna": rna_embeddings,           # (B, 100) RNA embeddings
    "cnv": cnv_features,             # (B, 20) CNV features
    "snv": snv_features,             # (B, 20) SNV features
    "cancer_type_id": cancer_ids,    # (B,) cancer type indices
    "times": survival_times,         # (B,) survival times
    "events": event_indicators,      # (B,) event indicators
}

# Predict risk
risk_scores = model.predict_risk(patient_data, device="cuda")

# Get embeddings
embeddings = model.get_embedding(patient_data, device="cuda")
```

### Training

```python
from omnisurv import CONFIG
from omnisurv.data import FoundationDataset, OmicsDataStore, create_semantic_splits
from omnisurv.training import SurvivalFinetuner

# Load data
omics_store = OmicsDataStore(CONFIG)
omics_store.load()

# Create splits
train_ids, val_ids, test_ids, tier_labels = create_semantic_splits(
    surv_df, cancer_to_id
)

# Create datasets
train_dataset = FoundationDataset(train_ids, cancer_to_id, surv_df, omics_store)
val_dataset = FoundationDataset(val_ids, cancer_to_id, surv_df, omics_store)

# Train
finetuner = SurvivalFinetuner(model, CONFIG, device="cuda")
history = finetuner.train(train_loader, val_loader)
```

### Evaluation

```python
from omnisurv.evaluation import evaluate_survival, run_comprehensive_evaluation

# Basic evaluation
results = evaluate_survival(
    model, test_loader, device="cuda",
    id_to_cancer=id_to_cancer,
    tier_labels=tier_labels,
)

print(f"C-index: {results['c_index']:.4f}")
print(f"95% CI: [{results['c_index_ci_lower']:.4f}, {results['c_index_ci_upper']:.4f}]")

# Per-cancer results
for cancer, metrics in results["per_cancer"].items():
    print(f"  {cancer}: {metrics['c_index']:.4f} (n={metrics['n']})")
```

## Model Architecture

```
Patient Data
    |
    v
+-------------------+
| Semantic Tokenizer|  WSI, Clinical, RNA, CNV, SNV, Text -> Tokens
+-------------------+
    |
    v
+-------------------+
| Cancer Context    |  RAG-augmented cancer embeddings
+-------------------+
    |
    v
+-------------------+
| Transformer Blocks|  Self-attention + Cross-attention
+-------------------+
    |
    v
+-------------------+
| Survival Head     |  Risk prediction + Per-cancer baseline
+-------------------+
    |
    v
Risk Score
```

## Data Requirements

OmniSurv expects the following data modalities:

| Modality | Shape | Description |
|----------|-------|-------------|
| WSI | (B, T, 1536) | H-optimus-0 tile embeddings |
| Clinical | (B, 156) | Clinical features |
| RNA | (B, 100) | Geneformer embeddings |
| CNV | (B, 20) | Copy number features |
| SNV | (B, 20) | Mutation features |
| Text | (B, 768) | Optional text embeddings |

## Configuration

Key configuration parameters:

```python
CONFIG = {
    # Architecture
    "d_latent": 128,        # Embedding dimension
    "n_layers": 2,          # Transformer layers
    "n_heads": 4,           # Attention heads
    
    # Training
    "batch_size": 128,
    "surv_lr": 5e-5,        # Fine-tuning learning rate
    "surv_epochs": 50,
    "patience": 10,
    
    # LP-FT Strategy
    "lp_epochs": 5,         # Linear probe epochs
    "ft_backbone_lr_mult": 0.1,  # Backbone LR multiplier
    
    # kNN Retrieval
    "knn_k": 50,
    "knn_temperature": 0.5,
}
```

## Project Structure

```
omnisurv/
├── __init__.py          # Package entry point
├── config.py            # Configuration management
├── models/              # Neural network architectures
│   ├── foundation.py    # Main model
│   ├── tokenizer.py     # Semantic tokenizer
│   ├── encoders.py      # Modality encoders
│   ├── heads.py         # Prediction heads
│   ├── losses.py        # Loss functions
│   └── components.py    # Auxiliary components
├── data/                # Data loading
│   ├── dataset.py       # Dataset classes
│   ├── omics.py         # Omics data store
│   ├── splits.py        # Train/val/test splits
│   └── rag.py           # Biology RAG generation
├── training/            # Training utilities
│   ├── pretraining.py   # Self-supervised pretraining
│   ├── finetuning.py    # Survival fine-tuning
│   └── schedulers.py    # LR schedulers
├── evaluation/          # Evaluation metrics
│   ├── metrics.py       # C-index, AUC, Brier
│   └── tasks.py         # Evaluation tasks
├── inference/           # Inference utilities
│   ├── knn.py           # kNN retrieval
│   ├── ood.py           # OOD detection
│   └── prototype.py     # Prototype ensembling
└── utils/               # Utilities
    ├── reproducibility.py
    ├── checks.py
    └── io.py
```

## Citation

If you use OmniSurv in your research, please cite:

```bibtex
@article{omnisurv2026,
  title={OmniSurv: A Multimodal Foundation Model for Pan-Cancer Survival Prediction},
  author={OmniSurv Authors},
  journal={},
  year={2026}
}
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- TCGA for providing the pan-cancer dataset
- H-optimus-0 for WSI embeddings
- Geneformer for RNA embeddings
- MSigDB for pathway annotations
