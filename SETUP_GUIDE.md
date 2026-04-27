# OmniSurv Production Setup Guide

## What We've Built

### ✅ Completed Components

1. **Production Directory Structure** (`omnisurv/`)
   - Modular organization separating models, data, losses, inference, evaluation
   - Clean separation of concerns for production deployment

2. **Extracted Components**
   - `models/encoders_extracted.py` - ImprovedValueEncoder, ImprovedWSIEncoder (word-for-word from currentimp.py)
   - `utils/embedding.py` - strict_extract_embedding utility
   - `run_model.py` - Integration script for inference
   - `evaluate.py` - Pure evaluation script (NO TRAINING)

3. **Documentation**
   - `README_PRODUCTION.md` - Production structure overview
   - `EXTRACTION_GUIDE.md` - Complete map of currentimp.py components
   - `REQUIRED_DATA.md` - Comprehensive data requirements
   - `SETUP_GUIDE.md` - This file

### 📋 Current Status

**Working**: 
- Production structure created
- Core encoders extracted
- Evaluation script created (inference-only)
- Documentation complete

**Issue**: 
- Data files not present at expected paths
- Need to either:
  1. Provide actual data files, OR
  2. Update paths in config.json to point to existing data

## Quick Start (When Data is Available)

### Step 1: Verify Data Files

Check that these files exist:

```bash
# Required data files
data/embeddings/patient_master/survival_labels_OS.parquet
data/embeddings/patient_master/clinical_features.parquet
data/embeddings/patient_master/snv_reduced_features.parquet
data/embeddings/rna_geneformer/emb_out/tcga_bulk_patient.embeddings.with_pid.parquet
data/embeddings/cnv_gistic/cnv_svd256.npy
data/embeddings/cnv_gistic/cnv_features.parquet
data/tcga_ut/embeddings_hoptimus0/  # Directory with WSI embeddings

# Required checkpoint files
meta-intersurv/training_runs/genomic_recovery_20260213_230544/best_model.pt
meta-intersurv/training_runs/genomic_recovery_20260213_230544/config.json
meta-intersurv/training_runs/genomic_recovery_20260213_230544/cancer_to_id.json
meta-intersurv/training_runs/genomic_recovery_20260213_230544/train_ids.csv
meta-intersurv/training_runs/genomic_recovery_20260213_230544/val_ids.csv
meta-intersurv/training_runs/genomic_recovery_20260213_230544/test_ids.csv
```

### Step 2: Run Evaluation

```bash
# Pure inference evaluation (NO TRAINING)
python omnisurv/evaluate.py \
    --checkpoint meta-intersurv/training_runs/genomic_recovery_20260213_230544 \
    --output omnisurv_results.json
```

### Step 3: View Results

```bash
cat omnisurv_results.json
```

## What the Evaluation Script Does

The `omnisurv/evaluate.py` script performs **INFERENCE ONLY**:

1. ✅ Loads checkpoint and config
2. ✅ Loads data splits (train/val/test patient IDs)
3. ✅ Builds datasets from raw data
4. ✅ Builds model architecture
5. ✅ Loads trained weights
6. ✅ Encodes all splits (forward pass only, no gradients)
7. ✅ Computes evaluation metrics (C-index, etc.)
8. ✅ Saves results to JSON

**What it does NOT do**:
- ❌ NO training
- ❌ NO fine-tuning
- ❌ NO parameter updates
- ❌ NO gradient computation (except for forward pass)

## Required vs Optional Files

### Absolutely Required for Evaluation

**Model Files**:
- `best_model.pt` - Trained model weights (15.8 MB)
- `config.json` - Model configuration (3.5 KB)
- `cancer_to_id.json` - Cancer type mapping (466 bytes)

**Data Splits**:
- `train_ids.csv` - Training patient IDs
- `val_ids.csv` - Validation patient IDs
- `test_ids.csv` - Test patient IDs

**Patient Data** (for all patients in splits):
- Survival labels (time, event, cancer type)
- Clinical features (156 dimensions)
- RNA embeddings (100 dimensions)
- CNV features (20 dimensions)
- SNV features (20 dimensions)
- WSI tile embeddings (n_tiles × 1536)

### Optional Files

- `best_genomic_branch.pt` - Genomic branch for ensemble (improves performance)
- `data_cache/biology_rag/` - RAG embeddings (improves performance)
- `time_breaks.npy` - Time bins for discrete-time modeling

## Current Blockers

### Issue: Missing Data Files

**Error**: `FileNotFoundError: Survival data not found`

**Cause**: Data files specified in `config.json` don't exist at those paths

**Solutions**:

#### Option 1: Provide Data Files
Place data files at the paths specified in `config.json`:
- `data/embeddings/patient_master/survival_labels_OS.parquet`
- `data/embeddings/patient_master/clinical_features.parquet`
- etc.

#### Option 2: Update Config Paths
If data exists elsewhere, update `config.json` to point to actual locations:

```json
{
  "survival_path": "/actual/path/to/survival_labels_OS.parquet",
  "wsi_root": "/actual/path/to/wsi_embeddings/",
  ...
}
```

#### Option 3: Use Checkpoint Data Only
If you have `patient_level_data.pkl` in the checkpoint directory:

```python
# Load precomputed embeddings and labels
import pickle
with open('meta-intersurv/training_runs/genomic_recovery_20260213_230544/patient_level_data.pkl', 'rb') as f:
    data = pickle.load(f)

# This contains:
# - embeddings: Patient embeddings
# - risks: Predicted risks
# - times: Survival times
# - events: Event indicators
# - cancers: Cancer type IDs
# - pids: Patient IDs
```

## Next Steps

### Immediate Actions

1. **Locate Data Files**
   - Check if data exists in `data/` directory
   - Check if `patient_level_data.pkl` exists in checkpoint
   - Determine which option above to use

2. **Update Paths if Needed**
   - Edit `config.json` with correct paths
   - Or move data files to expected locations

3. **Run Evaluation**
   - Execute `omnisurv/evaluate.py`
   - Fix any remaining import errors
   - Verify results

### Future Work (Extract Remaining Components)

According to `EXTRACTION_GUIDE.md`, still need to extract:

**Priority 1** (Core Model):
- SemanticTokenizer (lines 2237-2551)
- CancerConditionedBlock (lines 2560-2625)
- MetaInterSurvFoundation (lines 2848-3073)
- ContextToken2 (lines 2104-2232)

**Priority 2** (Losses):
- CoxLoss (lines 554-592)
- VICRegLoss (lines 4525-4673)
- InfoNCELoss (lines 3978-4015)

**Priority 3** (Data):
- FoundationDatasetFixed (lines 1694-2100)
- OmicsDataStore (lines 1618-1690)
- collate_fn_fixed

**Priority 4** (Inference):
- ImprovedPrototypeEnsembler (lines 942-1100)
- RetrievalAugmentedInference
- TestTimeSelfAlignment

## File Organization

```
omnisurv/
├── models/
│   ├── encoders_extracted.py      ✅ Done
│   ├── tokenizer.py                ⏳ TODO
│   ├── attention.py                ⏳ TODO
│   ├── foundation.py               ⏳ TODO
│   └── rag.py                      ⏳ TODO
│
├── losses/
│   ├── cox_loss.py                 ⏳ TODO
│   ├── vicreg.py                   ⏳ TODO
│   └── contrastive.py              ⏳ TODO
│
├── data/
│   ├── dataset.py                  ⏳ TODO
│   ├── omics_store.py              ⏳ TODO
│   └── collate.py                  ⏳ TODO
│
├── utils/
│   ├── embedding.py                ✅ Done
│   ├── survival.py                 ⏳ TODO
│   └── ood_detection.py            ⏳ TODO
│
├── inference/
│   ├── predictor.py                ⏳ TODO
│   ├── ensemble.py                 ⏳ TODO
│   └── knn_retrieval.py            ⏳ TODO
│
├── evaluate.py                     ✅ Done (needs data)
├── run_model.py                    ✅ Done
├── REQUIRED_DATA.md                ✅ Done
├── EXTRACTION_GUIDE.md             ✅ Done
├── README_PRODUCTION.md            ✅ Done
└── SETUP_GUIDE.md                  ✅ Done (this file)
```

## Summary

**What works**: Production structure, evaluation script, documentation

**What's needed**: Data files at correct paths OR update config.json

**Next action**: Determine data availability and run evaluation

Once evaluation runs successfully, we can:
1. Extract remaining components from currentimp.py
2. Replace imports with omnisurv components
3. Create fully standalone production package
4. Add unit tests
5. Create deployment scripts
