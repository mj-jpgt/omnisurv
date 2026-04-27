# Complete Extraction Guide from currentimp.py

This guide shows exactly where each component is located in `currentimp.py` for word-for-word extraction.

## ✅ Already Extracted

### 1. ImprovedValueEncoder
- **Location**: `currentimp.py` lines 748-862
- **Extracted to**: `omnisurv/models/encoders_extracted.py`
- **Status**: ✅ Complete

### 2. ImprovedWSIEncoder  
- **Location**: `currentimp.py` lines 868-936
- **Extracted to**: `omnisurv/models/encoders_extracted.py`
- **Status**: ✅ Complete

### 3. strict_extract_embedding
- **Location**: `currentimp.py` lines 18-55
- **Extracted to**: `omnisurv/utils/embedding.py`
- **Status**: ✅ Complete

## 📋 To Extract Next

### Priority 1: Core Model Components

#### SemanticTokenizer
- **Location**: `currentimp.py` lines 2237-2551
- **Extract to**: `omnisurv/models/tokenizer.py`
- **Dependencies**: ImprovedWSIEncoder, ImprovedValueEncoder, ContextToken2
- **Size**: ~315 lines

#### CancerConditionedBlock
- **Location**: `currentimp.py` lines 2560-2625
- **Extract to**: `omnisurv/models/attention.py`
- **Dependencies**: None (pure PyTorch)
- **Size**: ~65 lines

#### MetaInterSurvFoundation
- **Location**: `currentimp.py` lines 2848-3073
- **Extract to**: `omnisurv/models/foundation.py`
- **Dependencies**: SemanticTokenizer, CancerConditionedBlock, SurvivalModel
- **Size**: ~225 lines

#### ContextToken2 (RAG)
- **Location**: `currentimp.py` lines 2104-2232 and 3589-3750
- **Extract to**: `omnisurv/models/rag.py`
- **Dependencies**: None
- **Size**: ~270 lines

### Priority 2: Loss Functions

#### CoxLoss
- **Location**: `currentimp.py` lines 554-592
- **Extract to**: `omnisurv/losses/cox_loss.py`
- **Dependencies**: None
- **Size**: ~38 lines

#### VICRegLoss
- **Location**: `currentimp.py` lines 4525-4673
- **Extract to**: `omnisurv/losses/vicreg.py`
- **Dependencies**: None
- **Size**: ~148 lines

#### InfoNCELoss
- **Location**: `currentimp.py` lines 3978-4015
- **Extract to**: `omnisurv/losses/contrastive.py`
- **Dependencies**: None
- **Size**: ~37 lines

### Priority 3: Data Components

#### FoundationDatasetFixed
- **Location**: `currentimp.py` lines 1694-2100
- **Extract to**: `omnisurv/data/dataset.py`
- **Dependencies**: OmicsDataStore
- **Size**: ~406 lines

#### OmicsDataStore
- **Location**: `currentimp.py` lines 1618-1690
- **Extract to**: `omnisurv/data/omics_store.py`
- **Dependencies**: None
- **Size**: ~72 lines

#### collate_fn_fixed
- **Location**: `currentimp.py` lines ~2101 (search for "def collate_fn_fixed")
- **Extract to**: `omnisurv/data/collate.py`
- **Dependencies**: None
- **Size**: ~50 lines

### Priority 4: Survival Components

#### SurvivalModel
- **Location**: `currentimp.py` lines 471-550
- **Extract to**: `omnisurv/models/survival_head.py`
- **Dependencies**: None
- **Size**: ~79 lines

#### DiscreteTimeHead
- **Location**: `currentimp.py` lines 4332-4520
- **Extract to**: `omnisurv/models/survival_head.py`
- **Dependencies**: None
- **Size**: ~188 lines

### Priority 5: Inference Components

#### ImprovedPrototypeEnsembler
- **Location**: `currentimp.py` lines 942-1100
- **Extract to**: `omnisurv/inference/ensemble.py`
- **Dependencies**: None
- **Size**: ~158 lines

#### RetrievalAugmentedInference (kNN)
- **Location**: Search for "class RetrievalAugmentedInference" in currentimp.py
- **Extract to**: `omnisurv/inference/knn_retrieval.py`
- **Dependencies**: None

#### TestTimeSelfAlignment (TTT)
- **Location**: Search for "class TestTimeSelfAlignment" in currentimp.py
- **Extract to**: `omnisurv/inference/ttt.py`
- **Dependencies**: VICRegLoss

### Priority 6: Utility Functions

#### Representation Quality Checks
- **Location**: `currentimp.py` lines 75-150
- **Extract to**: `omnisurv/utils/representation.py`
- **Functions**: `eff_rank`, `print_rank_sanity`, `cosine_stats`

#### OOD Detection
- **Location**: `currentimp.py` lines 200-400
- **Extract to**: `omnisurv/utils/ood_detection.py`
- **Functions**: `calibrate_ood_threshold`, `OODRouter`

#### Survival Helpers
- **Location**: Search for survival utility functions
- **Extract to**: `omnisurv/utils/survival.py`

## Extraction Template

For each component, follow this pattern:

```python
"""
[Component Name] - Extracted from currentimp.py
================================================

Word-for-word extraction from lines [START]-[END].
"""

import torch
import torch.nn as nn
# ... other imports

# Paste exact code from currentimp.py here
```

## Verification Checklist

For each extracted component:

- [ ] Copied word-for-word (no modifications)
- [ ] All imports included
- [ ] Docstrings preserved
- [ ] Line numbers documented in header
- [ ] Dependencies identified
- [ ] Added to appropriate `__init__.py`
- [ ] Integration tested in `run_model.py`

## Integration Order

1. Extract encoders ✅
2. Extract utilities ✅  
3. Extract tokenizer
4. Extract attention
5. Extract losses
6. Extract data components
7. Extract foundation model
8. Update `run_model.py` to use extracted components
9. Add unit tests
10. Create deployment script

## Current Status

**Completed**: 3/30+ components (~10%)
**Next**: SemanticTokenizer (lines 2237-2551)

## Quick Reference

To find a component in currentimp.py:
```bash
# Search for class definition
grep -n "^class ComponentName" currentimp.py

# Search for function definition  
grep -n "^def function_name" currentimp.py
```
