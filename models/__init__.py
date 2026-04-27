"""
OmniSurv Models
===============

Neural network architectures for multimodal survival prediction.
"""

from omnisurv.models.foundation import MetaInterSurvFoundation
from omnisurv.models.tokenizer import SemanticTokenizer, ContextToken2
from omnisurv.models.encoders import ImprovedValueEncoder, ImprovedWSIEncoder
from omnisurv.models.heads import DiscreteTimeHead, SurvivalHead, CoxLoss
from omnisurv.models.losses import (
    VICRegLoss,
    InfoNCELoss,
    ConsistencyLoss,
    MaskedLatentPrediction,
    CrossModalCompletion,
)
from omnisurv.models.components import (
    ModalityDiscriminator,
    AdaptiveVarianceController,
    CancerConditionedBlock,
)

__all__ = [
    # Main model
    "MetaInterSurvFoundation",
    # Tokenizer
    "SemanticTokenizer",
    "ContextToken2",
    # Encoders
    "ImprovedValueEncoder",
    "ImprovedWSIEncoder",
    # Heads
    "DiscreteTimeHead",
    "SurvivalHead",
    "CoxLoss",
    # Losses
    "VICRegLoss",
    "InfoNCELoss",
    "ConsistencyLoss",
    "MaskedLatentPrediction",
    "CrossModalCompletion",
    # Components
    "ModalityDiscriminator",
    "AdaptiveVarianceController",
    "CancerConditionedBlock",
]
