"""
Metrics computation for linguistic feature analysis.

This module provides core metrics computation including PS, PN, and FRC
for analyzing linguistic features in SAE activations.

analyzer.py가 모델 돌려서 토큰 별 활성값을 모아오는 쪽이라면 metrics.py는 그 모아온 데이터를 세어서 PS/PN/FRC 점수로 바꾸는 파일
"""

from typing import Dict, List, Any, Tuple

# 문장 목록을 긍정 그룹과 반사실 그룹으로 가른다. PS는 긍정 쪽만, PN은 반사실 쪽만 세기 때문에 계산 전에 이 구분이 먼저 필요하다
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
    return pos_sents, neg_sents # 콤마로 두 값을 이어쓰면 파이썬이 튜플 하나로 묶어서 돌려준다.

# 벡터 하나를 지정하면 그 벡터가 특징을 나타내는 벡터로서 얼마나 믿을 만한지 세 숫자로 알려준다. (PS/PN/FRC)
def compute_ps_pn_frc(structured_data: List[Dict], base_vector: int) -> Tuple[float, float, float]:
    """
    Compute PS, PN, and FRC for a specific base vector.
    
    Args:
        structured_data: List of sentence data with tokens and activations
        base_vector: The base vector ID to analyze
        
    Returns:
        Tuple of (ps, pn, frc) values
    """
    # 긍정/반사실로 가름. 반환된 튜플은 언패킹으로 두 변수에 풀림
    # Feature files are stored as alternating positive/counterfactual pairs.
    pos_sents, neg_sents = _split_sentence_pairs(structured_data)

    # 각 그룹의 문장 수 셈
    num_pos = len(pos_sents)
    num_neg = len(neg_sents)

    # 한 그룹이라도 비어있으면 분모가 0이 되어 에러가남. 미리 0.0을 돌려주고 함수 끝냄 (전처리)
    if num_pos == 0 or num_neg == 0:
        return 0.0, 0.0, 0.0

    # PS 계산 
    # PS: Proportion of positive sentences containing the base vector
    ps = sum(
        1 for s in pos_sents # 긍정 문장 s를 하나씩 꺼내서 any가 참이면 1을 내보냄 -> sum이 내보낸 1을 다 더함 -> 조건에 맞는 문장 수 세기
        if any(act["base_vector"] == base_vector 
               for t in s["tokens"] 
               for act in t["activations"])
    ) / num_pos # 센 개수를 긍정 문장 수로 나눔
    """
    가장 안쪽 any를 단독으로 풀기 : 문장 s 안에 base_vector가 한번이라도 나오는가
    문장의 토큰 하나의 활성값(k개)를 하나씩
    any(...)는 하나라도 참이면 True -> 참을 하나 찾으면 즉시 멈춤.
    """

    
    # PN: Proportion of negative sentences NOT containing the base vector  
    pn = sum(
        1 for s in neg_sents
        if not any(act["base_vector"] == base_vector
                   for t in s["tokens"]
                   for act in t["activations"])
    ) / num_neg

    # FRC 계산
    # FRC: Harmonic mean of PS and PN
    frc = 2 * ps * pn / (ps + pn) if (ps + pn) > 0 else 0.0
    
    return ps, pn, frc

# compute_ps_pn_frc는 벡터 하나의 점수를 매김. 이 층에서 등장한 모든 벡터에 대해 반복하고 벡터마다 avg_max_activation(긍정 문장에서 얼마나 세게 켜지는가)도 더해 점수표 전체를 만듬
def compute_layer_stats(structured_data: List[Dict]) -> Dict[int, Dict[str, float]]:
    """
    Compute PS, PN, FRC and average max activation for all base vectors.
    
    Args:
        structured_data: List of sentence data with tokens and activations
        
    Returns:
        Dictionary mapping base_vector -> {"ps": ps, "pn": pn, "frc": frc, "avg_max_activation": avg}
    """
    # 긍정/반사실로 나누고 문장 수 셈
    # Feature files are stored as alternating positive/counterfactual pairs.
    pos_sents, neg_sents = _split_sentence_pairs(structured_data)
    
    num_pos, num_neg = len(pos_sents), len(neg_sents)

    # 한 쪽 그룹이 비면 빈 딕셔너리 돌려줌 (층 조용히 건너뛰기)
    if num_pos == 0 or num_neg == 0:
        return {}

    # 등장한 모든 벡터 번호 모으기
    # Collect all base vectors
    all_bases = {
        act["base_vector"] # 벡터 번호 - 누구의 점수인지를 구분하는 이름표
        for s in structured_data # 모든 문장
        for t in s["tokens"] # 그 문장의 모든 토큰
        for act in t["activations"] # 그 토큰의 모든 활성값 (K개(top k))
    }

    # 벡터마다 반복하며 PS/PN/FRC 계산
    stats = {} # 결과 담을 빈 딕셔너리
    for b in all_bases: 
        ps, pn, frc = compute_ps_pn_frc(structured_data, b)

        # 긍정 문장마다 최대 활성값 구하기
        # Compute average maximum activation for this base vector in positive sentences
        max_acts = [] # 문장마다의 최대 활성값을 모을 빈 리스트
        for s in pos_sents:
            # 이 문장에서 벡터 b가 켜진 모든 토큰의 활성값을 모은 리스트
            acts = [ 
                act["activation"]
                for t in s["tokens"]
                for act in t["activations"]
                if act["base_vector"] == b
            ]
            max_acts.append(max(acts) if acts else 0.0) # 활성값중 최대 활성값

        # 평균 내기
        avg_max = sum(max_acts) / len(max_acts) if max_acts else 0.0

        # 저장하고 돌려주기
        stats[b] = {
            "ps": ps,
            "pn": pn,
            "frc": frc,
            "avg_max_activation": avg_max
        }
    
    return stats

# compute_layer_Stats가 만든 점수표에서 FRC가 높은 순으로 위에서 k개만 골라서 (벡터번호,FRC) 목록으로 돌려줌. 하는 일은 정렬 -> 자르기
def get_top_features_by_frc(stats: Dict[int, Dict[str, float]], top_k: int = 10) -> List[Tuple[int, float]]:
    """
    Get top K base vectors ranked by FRC score.
    
    Args:
        stats: Statistics dictionary from compute_layer_stats
        top_k: Number of top features to return
        
    Returns:
        List of (base_vector, frc_score) tuples sorted by FRC descending
    """
    # 1. (번호,FRC) 쌍 리스트 만들기
    frc_list = [(base_vec, stat_dict["frc"]) for base_vec, stat_dict in stats.items()]
    # 2. FRC 큰 순으로 정렬
    frc_list.sort(key=lambda x: x[1], reverse=True) # lambda는 무엇을 기준으로 정렬할지 알려줌
    # 3. 앞에서 k개 자르기
    return frc_list[:top_k]
