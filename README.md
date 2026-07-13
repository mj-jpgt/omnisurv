# OmniSurv

**Multimodal pan-cancer survival modeling with pathology, omics, clinical data, and cancer context.**

OmniSurv is a PyTorch research package for learning patient representations and relative survival-risk scores from heterogeneous cancer data. The model combines whole-slide-image (WSI) tile embeddings, RNA, copy-number variation (CNV), single-nucleotide variant (SNV), clinical features, and optional biology/text context.

> **Research use only.** OmniSurv is not a medical device and must not be used for diagnosis, prognosis, or treatment decisions without appropriate validation, governance, and regulatory review.

## What is included

- A V2 multimodal transformer (`MetaInterSurvFoundation`) with semantic tokenization, cancer conditioning, cross-attention blocks, and learned attention pooling.
- Encoders for WSI tiles and tabular clinical/RNA/CNV/SNV inputs that tolerate missing values and variable feature widths.
- Training utilities for EMA/self-supervised pretraining and survival fine-tuning.
- Evaluation utilities for concordance index, time-dependent AUC, Brier score, calibration, retrieval, and per-cancer analyses.
- Inference helpers for kNN augmentation and out-of-distribution routing.

## Installation

Python 3.9+ and PyTorch 2.0+ are required. Clone the repository and install it in editable mode:

```bash
git clone https://github.com/mj-jpgt/omnisurv.git
cd omnisurv
pip install -e .
```

Install optional evaluation, retrieval, enrichment, and plotting dependencies when needed:

```bash
pip install -e ".[full]"
```

For development and tests:

```bash
pip install -e ".[dev]"
```

## Quick start

The model accepts a batch dictionary. At minimum, supply `cancer_type_id` and one supported modality; all tensors must be on, or movable to, the selected device.

```python
import torch
from omnisurv import CONFIG, MetaInterSurvFoundation, set_seed

set_seed(CONFIG["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"

model = MetaInterSurvFoundation(
    d_latent=CONFIG["d_latent"],
    n_cancers=33,
    n_layers=CONFIG["n_layers"],
    n_heads=CONFIG["n_heads"],
    dropout=CONFIG["dropout"],
    wsi_tile_dim=CONFIG["wsi_tile_dim"],
).to(device).eval()

batch = {
    "cancer_type_id": torch.tensor([0, 1], device=device),
    "clinical": torch.randn(2, CONFIG["clinical_dim"], device=device),
    "rna": torch.randn(2, CONFIG["rna_dim"], device=device),
    "cnv": torch.randn(2, CONFIG["cnv_dim"], device=device),
    "snv": torch.randn(2, CONFIG["snv_dim"], device=device),
    # Optional WSI tile embeddings: (batch, tiles, 1536)
    "wsi": torch.randn(2, 128, CONFIG["wsi_tile_dim"], device=device),
}

with torch.no_grad():
    risk = model.predict_risk(batch, device=device)       # (batch,)
    embedding = model.get_embedding(batch, device=device) # (batch, d_latent)
```

The values above demonstrate tensor shapes only. Meaningful predictions require a checkpoint trained for the same architecture, cancer-ID mapping, and feature processing.

## Data and configuration

`CONFIG` in `config.py` provides default model and data settings. The current defaults expect the following feature widths:

| Input | Expected shape |
| --- | --- |
| WSI | `(batch, tiles, 1536)` |
| RNA | `(batch, 1152)` |
| CNV | `(batch, 256)` |
| SNV | `(batch, 66)` |
| Clinical | `(batch, 22)` |
| Cancer ID | `(batch,)` integer IDs |

The data loader reads the paths configured by `survival_path`, `wsi_root`, `rna_path`, `cnv_path`, `cnv_meta_path`, `snv_path`, and `clinical_path`. Update these paths for your environment before training or full-cohort evaluation. See [REQUIRED_DATA.md](REQUIRED_DATA.md) for expected files and formats, and [SETUP_GUIDE.md](SETUP_GUIDE.md) for evaluation setup notes.

## Training

`examples/train_model.py` is the end-to-end reference workflow: it loads survival labels and omics data, creates semantic splits, prepares retrieval-augmented context, trains, evaluates, and saves a checkpoint.

```bash
python examples/train_model.py
```

Before running it, ensure the data paths in `CONFIG` resolve from your working directory and that the WSI loader/data resources are available. Training configuration includes the architecture, batch size, modality dropout, pretraining, and LP-FT fine-tuning settings.

## Checkpoint evaluation

The inference-only evaluator expects a checkpoint directory containing model weights, configuration, a cancer mapping, and split files:

```bash
python evaluate.py \
  --checkpoint path/to/checkpoint_directory \
  --output omnisurv_results.json \
  --device cuda
```

For a production-oriented batch evaluation entry point:

```bash
python run_evaluation.py \
  --checkpoint path/to/checkpoint_directory \
  --output omnisurv_results.json
```

See [FINAL_SETUP_GUIDE.md](FINAL_SETUP_GUIDE.md) for the expected checkpoint contents and execution details.

## Project layout

```text
omnisurv/
├── models/       # Tokenizer, modality encoders, transformer, survival heads, losses
├── data/         # Datasets, omics store, semantic splits, biology RAG helpers
├── training/     # Pretraining, fine-tuning, schedules
├── evaluation/   # Survival metrics and evaluation tasks
├── inference/    # kNN, OOD, and prototype inference helpers
├── utils/        # Reproducibility, I/O, checks, and embedding utilities
├── examples/     # Training and evaluation reference scripts
└── tests/        # Model and metric tests
```

## Testing

```bash
pytest tests -v
```

## Citation

If you use OmniSurv in research, please cite the repository and replace the placeholder below with the project publication once available:

```bibtex
@software{omnisurv,
  title = {OmniSurv: Multimodal Pan-Cancer Survival Modeling},
  author = {OmniSurv Authors},
  year = {2026},
  url = {https://github.com/mj-jpgt/omnisurv}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).

## Acknowledgments

This work builds on public cancer resources and foundation-model ecosystems, including TCGA, GDC, H-optimus, Geneformer, and MSigDB.
