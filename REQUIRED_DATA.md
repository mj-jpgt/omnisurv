# Required Datasets and Model Weights

This document lists all required data files, model weights, and configurations needed to run OmniSurv evaluation.

## Directory Structure

```
biorag/
├── data/
│   ├── embeddings/
│   │   ├── patient_master/
│   │   │   ├── survival_labels_OS.parquet          # REQUIRED: Survival outcomes
│   │   │   ├── clinical_features.parquet           # REQUIRED: Clinical data
│   │   │   └── snv_reduced_features.parquet        # REQUIRED: SNV mutations
│   │   ├── rna_geneformer/
│   │   │   └── emb_out/
│   │   │       └── tcga_bulk_patient.embeddings.with_pid.parquet  # REQUIRED: RNA
│   │   └── cnv_gistic/
│   │       ├── cnv_svd256.npy                      # REQUIRED: CNV data
│   │       └── cnv_features.parquet                # REQUIRED: CNV metadata
│   └── tcga_ut/
│       └── embeddings_hoptimus0/                   # REQUIRED: WSI tile embeddings
│
├── data_cache/
│   └── biology_rag/                                # REQUIRED: RAG embeddings
│       ├── bio_rag_embeddings.npy
│       └── text_rag_embeddings.npy
│
└── meta-intersurv/
    └── training_runs/
        └── genomic_recovery_20260213_230544/       # Checkpoint directory
            ├── best_model.pt                       # REQUIRED: Model weights
            ├── config.json                         # REQUIRED: Configuration
            ├── cancer_to_id.json                   # REQUIRED: Cancer mapping
            ├── train_ids.csv                       # REQUIRED: Train split
            ├── val_ids.csv                         # REQUIRED: Val split
            ├── test_ids.csv                        # REQUIRED: Test split
            ├── best_genomic_branch.pt              # OPTIONAL: Genomic branch
            └── time_breaks.npy                     # OPTIONAL: Time bins
```

## Required Data Files

### 1. Survival Data
**File**: `data/embeddings/patient_master/survival_labels_OS.parquet`

**Format**: Parquet file with columns:
- `patient_id` or `case_id`: Patient identifier (e.g., "TCGA-XX-XXXX")
- `OS.time` or `time`: Overall survival time in days
- `OS` or `event`: Event indicator (1 = death, 0 = censored)
- `cancer_type`: Cancer type abbreviation (e.g., "BRCA", "LUAD")

**Source**: TCGA PanCanAtlas clinical data
- Download from: https://gdc.cancer.gov/about-data/publications/pancanatlas
- Or GDC Data Portal: https://portal.gdc.cancer.gov/

### 2. Clinical Features
**File**: `data/embeddings/patient_master/clinical_features.parquet`

**Format**: Parquet file with 156 clinical features per patient
- Columns: age, gender, stage, grade, etc.
- Missing values allowed (handled by model)

### 3. RNA Expression
**File**: `data/embeddings/rna_geneformer/emb_out/tcga_bulk_patient.embeddings.with_pid.parquet`

**Format**: Parquet file with:
- `patient_id`: Patient identifier
- 100-dimensional gene expression embeddings (from Geneformer or similar)

**Alternative**: Raw TCGA RNA-seq data can be preprocessed with Geneformer

### 4. Copy Number Variation (CNV)
**Files**:
- `data/embeddings/cnv_gistic/cnv_svd256.npy`: NumPy array of CNV embeddings
- `data/embeddings/cnv_gistic/cnv_features.parquet`: Metadata with patient IDs

**Format**: 20-dimensional CNV features per patient (SVD-reduced)

**Source**: TCGA GISTIC2 copy number data

### 5. Single Nucleotide Variants (SNV)
**File**: `data/embeddings/patient_master/snv_reduced_features.parquet`

**Format**: 20-dimensional mutation features per patient
- Binary indicators for key driver mutations
- Mutation burden features

### 6. WSI Tile Embeddings
**Directory**: `data/tcga_ut/embeddings_hoptimus0/`

**Format**: One file per patient containing tile embeddings
- File naming: `{patient_id}.pt` or `{patient_id}.npy`
- Each file: `[n_tiles, 1536]` array of tile embeddings
- Embeddings from H-optimus-0 or similar foundation model

**Source**: TCGA whole-slide images processed through vision foundation model

### 7. RAG Embeddings
**Files**:
- `data_cache/biology_rag/bio_rag_embeddings.npy`: `[n_cancers, 128]` biology embeddings
- `data_cache/biology_rag/text_rag_embeddings.npy`: `[n_cancers, 768]` text embeddings

**Format**: Pre-computed RAG context for each cancer type

## Model Weights and Configs

### Required Checkpoint Files

**Location**: `meta-intersurv/training_runs/genomic_recovery_20260213_230544/`

1. **`best_model.pt`** (15.8 MB)
   - Main model weights
   - Contains: `model_state_dict`, `optimizer_state_dict`, `epoch`, `val_c_index`

2. **`config.json`** (3.5 KB)
   - Model hyperparameters
   - Data paths
   - Training configuration

3. **`cancer_to_id.json`** (466 bytes)
   - Mapping of cancer types to integer IDs
   - Example: `{"BRCA": 0, "LUAD": 1, ...}`

4. **`train_ids.csv`**, **`val_ids.csv`**, **`test_ids.csv`**
   - Patient IDs for each split
   - Format: One patient ID per line

### Optional Files

5. **`best_genomic_branch.pt`** (1.6 MB)
   - Enhanced genomic branch weights
   - Used for ensemble predictions

6. **`time_breaks.npy`**
   - Time bins for discrete-time survival modeling

## Data Statistics

### Expected Sizes
- **Total patients**: ~7,000 (TCGA PanCanAtlas)
- **Train**: ~3,137 patients (11 cancer types)
- **Val**: ~349 patients (10 cancer types)
- **Test**: ~3,455 patients (22 unseen cancer types)

### Cancer Types
**Training cancers** (11):
- BRCA, LUAD, COAD, KIRC, HNSC, LGG, PRAD, THCA, STAD, BLCA, LIHC

**Test cancers** (22 unseen):
- LUSC, UCEC, KIRP, SKCM, OV, GBM, PAAD, ESCA, CESC, SARC, READ, PCPG, LAML, TGCT, THYM, ACC, MESO, UVM, DLBC, UCS, KICH, CHOL

## How to Obtain Data

### Option 1: Download from TCGA
1. **Survival data**: GDC Data Portal → Clinical data → PanCanAtlas
2. **RNA-seq**: GDC Data Portal → Transcriptome Profiling → HTSeq-FPKM
3. **CNV**: GDC Data Portal → Copy Number Variation → GISTIC2
4. **WSI**: GDC Data Portal → Biospecimen → Diagnostic slides

### Option 2: Use Preprocessed Data
If you have access to the original training data, the checkpoint already contains:
- Patient splits (train/val/test IDs)
- Cancer type mappings
- Model configuration

You only need to ensure the data files exist at the paths specified in `config.json`.

## Minimal Setup for Evaluation

If you only want to run **inference** without full evaluation:

**Minimum required**:
1. `best_model.pt` - Model weights
2. `config.json` - Configuration
3. `cancer_to_id.json` - Cancer mapping
4. Patient data for inference (WSI, RNA, CNV, SNV, clinical)

**Not required for inference**:
- Train/val/test splits (only needed for evaluation metrics)
- RAG embeddings (model can run without, but performance may degrade)

## Verification Checklist

Before running evaluation:
- [ ] All data files exist at paths in `config.json`
- [ ] Checkpoint files exist in checkpoint directory
- [ ] Patient IDs in splits match available data
- [ ] WSI embeddings exist for all patients
- [ ] Data dimensions match config (RNA: 100, CNV: 20, SNV: 20, Clinical: 156)

## Troubleshooting

**"FileNotFoundError: Survival data not found"**
→ Check that `survival_labels_OS.parquet` exists at the path in `config.json`
→ Paths in config are relative to `biorag/` root directory

**"No WSI embeddings found"**
→ Ensure WSI files are named `{patient_id}.pt` or `{patient_id}.npy`
→ Check that `wsi_root` path in config points to correct directory

**"Dimension mismatch"**
→ Verify data dimensions match config expectations
→ RNA: 100, CNV: 20, SNV: 20, Clinical: 156, WSI tiles: 1536

## Contact

For questions about data access or preprocessing:
- TCGA Data Portal: https://portal.gdc.cancer.gov/
- GDC Support: support@nci-gdc.datacommons.io
