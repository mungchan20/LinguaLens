"""
Metrics computation for linguistic feature analysis.

This module provides core metrics computation including PS, PN, and FRC
for analyzing linguistic features in SAE activations.
"""

from typing import Dict, List, Any, Tuple


def _split_sentence_pairs(structured_data: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split structured data into positive and counterfactual sentence groups.

    The feature files use alternating lines where `sentence1` is the positive
    example and `sentence2` is the counterfactual. `TransformerWithSae`
    preserves the original order and assigns 0-based `sentence_id` values, so
    even IDs are treated as positive examples and odd IDs as counterfactuals.
    """
    pos_sents = [s for s in structured_data if s["sentence_id"] % 2 == 0]
    neg_sents = [s for s in structured_data if s["sentence_id"] % 2 == 1]
    return pos_sents, neg_sents


def compute_ps_pn_frc(structured_data: List[Dict], base_vector: int) -> Tuple[float, float, float]:
    """
    Compute PS, PN, and FRC for a specific base vector.
    
    Args:
        structured_data: List of sentence data with tokens and activations
        base_vector: The base vector ID to analyze
        
    Returns:
        Tuple of (ps, pn, frc) values
    """
    # Feature files are stored as alternating positive/counterfactual pairs.
    pos_sents, neg_sents = _split_sentence_pairs(structured_data)
    
    num_pos = len(pos_sents)
    num_neg = len(neg_sents)
    
    if num_pos == 0 or num_neg == 0:
        return 0.0, 0.0, 0.0
    
    # PS: Proportion of positive sentences containing the base vector
    ps = sum(
        1 for s in pos_sents
        if any(act["base_vector"] == base_vector 
               for t in s["tokens"] 
               for act in t["activations"])
    ) / num_pos
    
    # PN: Proportion of negative sentences NOT containing the base vector  
    pn = sum(
        1 for s in neg_sents
        if not any(act["base_vector"] == base_vector
                   for t in s["tokens"]
                   for act in t["activations"])
    ) / num_neg
    
    # FRC: Harmonic mean of PS and PN
    frc = 2 * ps * pn / (ps + pn) if (ps + pn) > 0 else 0.0
    
    return ps, pn, frc


def compute_layer_stats(structured_data: List[Dict]) -> Dict[int, Dict[str, float]]:
    """
    Compute PS, PN, FRC and average max activation for all base vectors.
    
    Args:
        structured_data: List of sentence data with tokens and activations
        
    Returns:
        Dictionary mapping base_vector -> {"ps": ps, "pn": pn, "frc": frc, "avg_max_activation": avg}
    """
    # Feature files are stored as alternating positive/counterfactual pairs.
    pos_sents, neg_sents = _split_sentence_pairs(structured_data)
    
    num_pos, num_neg = len(pos_sents), len(neg_sents)
    
    if num_pos == 0 or num_neg == 0:
        return {}
    
    # Collect all base vectors
    all_bases = {
        act["base_vector"]
        for s in structured_data
        for t in s["tokens"]
        for act in t["activations"]
    }
    
    stats = {}
    for b in all_bases:
        ps, pn, frc = compute_ps_pn_frc(structured_data, b)
        
        # Compute average maximum activation for this base vector in positive sentences
        max_acts = []
        for s in pos_sents:
            acts = [
                act["activation"]
                for t in s["tokens"]
                for act in t["activations"]
                if act["base_vector"] == b
            ]
            max_acts.append(max(acts) if acts else 0.0)
        
        avg_max = sum(max_acts) / len(max_acts) if max_acts else 0.0
        
        stats[b] = {
            "ps": ps,
            "pn": pn,
            "frc": frc,
            "avg_max_activation": avg_max
        }
    
    return stats


def get_top_features_by_frc(stats: Dict[int, Dict[str, float]], top_k: int = 10) -> List[Tuple[int, float]]:
    """
    Get top K base vectors ranked by FRC score.
    
    Args:
        stats: Statistics dictionary from compute_layer_stats
        top_k: Number of top features to return
        
    Returns:
        List of (base_vector, frc_score) tuples sorted by FRC descending
    """
    frc_list = [(base_vec, stat_dict["frc"]) for base_vec, stat_dict in stats.items()]
    frc_list.sort(key=lambda x: x[1], reverse=True)
    return frc_list[:top_k]
