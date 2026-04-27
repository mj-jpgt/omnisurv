"""
OmniSurv: A Multimodal Foundation Model for Pan-Cancer Survival Prediction
===========================================================================

OmniSurv integrates whole-slide images (WSI), genomics (RNA, CNV, SNV), 
clinical features, and biological knowledge to predict patient survival 
across 33 TCGA cancer types with zero-shot generalization capabilities.

Key Features:
- Multimodal fusion via semantic tokenization and cross-attention
- Zero-shot transfer to unseen cancer types
- Retrieval-augmented inference with biological knowledge
- Test-time training for domain adaptation
- Comprehensive evaluation suite

Example:
    >>> from omnisurv import OmniSurv, CONFIG
    >>> model = OmniSurv(config=CONFIG)
    >>> risk = model.predict(patient_data)

Citation:
    If you use OmniSurv in your research, please cite:
    [Citation to be added upon publication]

License:
    Apache License 2.0
"""

__version__ = "0.1.0"
__author__ = "OmniSurv Authors"
__license__ = "Apache-2.0"

from omnisurv.config import CONFIG, get_default_config
from omnisurv.models import (
    MetaInterSurvFoundation,
    SemanticTokenizer,
    ContextToken2,
    DiscreteTimeHead,
)
from omnisurv.data import (
    FoundationDataset,
    OmicsDataStore,
    create_semantic_splits,
)
from omnisurv.training import (
    train_foundation_model,
    SurvivalFinetuner,
)
from omnisurv.evaluation import (
    evaluate_survival,
    run_comprehensive_evaluation,
)
from omnisurv.inference import (
    HybridKNN,
    OODRouter,
)
from omnisurv.utils import set_seed

__all__ = [
    # Version info
    "__version__",
    "__author__",
    "__license__",
    # Config
    "CONFIG",
    "get_default_config",
    # Models
    "MetaInterSurvFoundation",
    "SemanticTokenizer", 
    "ContextToken2",
    "DiscreteTimeHead",
    # Data
    "FoundationDataset",
    "OmicsDataStore",
    "create_semantic_splits",
    # Training
    "train_foundation_model",
    "SurvivalFinetuner",
    # Evaluation
    "evaluate_survival",
    "run_comprehensive_evaluation",
    # Inference
    "HybridKNN",
    "OODRouter",
    # Utils
    "set_seed",
]
