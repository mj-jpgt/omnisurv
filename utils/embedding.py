"""
Embedding Utilities - Extracted from currentimp.py
==================================================

Word-for-word extraction of embedding utility functions.
"""

import torch
from typing import Union, Dict


# ==============================================================================
# FIX #6: Strict Embedding Extraction
# ==============================================================================

def strict_extract_embedding(h, context="unknown"):
    """
    Fix #6: Strict embedding extraction without unsafe fallbacks.
    
    The old pattern `h.get("embedding", h.get("h_patient", list(h.values())[0]))`
    is ORDER-DEPENDENT and can silently select wrong tensors.
    
    Args:
        h: model output (tensor or dict)
        context: where this is called (for error messages)
    
    Returns:
        patient embedding tensor
    
    Raises:
        KeyError: if dict doesn't have expected keys
        TypeError: if h is neither tensor nor dict
    """
    if torch.is_tensor(h):
        return h
    
    if isinstance(h, dict):
        # Try expected keys in order
        for key in ("embedding", "h_patient", "patient_embedding", "patient_emb"):
            if key in h:
                emb = h[key]
                if torch.is_tensor(emb):
                    return emb
                raise TypeError(f"[{context}] Key '{key}' exists but value is {type(emb)}, not tensor")
        
        # No valid key found
        raise KeyError(
            f"[{context}] No embedding key found in dict. "
            f"Keys: {list(h.keys())}. "
            f"Expected one of: ['embedding', 'h_patient', 'patient_embedding']"
        )
    
    raise TypeError(f"[{context}] Expected tensor or dict, got {type(h)}")
