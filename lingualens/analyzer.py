# 코드 리뷰

"""
Core linguistic feature analyzer using Sparse Autoencoders.

This module provides the main LinguisticAnalyzer class for analyzing
linguistic features in language models using SAE activations.

언어 특징을 분석하는 메인 파일
문장 쌍 파일을 넣으면 층마다 그 특징을 가장 잘 나타내는 SAE 벡터(기저 벡터)를 찾아서 순위표로 만들어주는 파일
논문의 "특징 추출" 부분(PS,PN,FRC 계산)에 해당
"""

import os
from typing import Dict, List, Any, Optional, Union

try:
    import torch
except ImportError:  # pragma: no cover - exercised in lightweight test envs
    torch = None

try:
    from opensae.transformer_with_sae import TransformerWithSae # LLM 중간에 SAE 끼워넣은 모델
    from opensae import OpenSae # SAE 체크포인트(저장된 학습완료 가중치) 불러오는 도구
except ImportError:  # pragma: no cover - exercised in lightweight test envs
    TransformerWithSae = Any
    OpenSae = None

from .metrics import compute_layer_stats, get_top_features_by_frc
from .utils import (
    load_text_data,
    save_json_results,
    setup_tokenizer,
    get_available_device,
    ProgressLogger,
)


class LinguisticAnalyzer: # SAE로 LLM의 언어특징을 분석하고 층마다 PS/PN/FRC를 계산한다
    """
    Main analyzer for linguistic features using Sparse Autoencoders.
    
    This class provides functionality to analyze linguistic features in language models
    by computing PS, PN, and FRC metrics across different layers.
    """
    
    def __init__(
        self,
        model_path: str,
        sae_path_template: str = "/path/to/sae/layer_{:02d}", # SAE 폴더 경로 틀
        device: Optional[str] = None
    ):
        """
        Initialize the linguistic analyzer.
        
        Args:
            model_path: Path to the base language model
            sae_path_template: Template for SAE model paths with layer placeholder
            device: Device to use for computation (auto-detected if None)
        """
        self.model_path = model_path
        self.sae_path_template = sae_path_template
        self.device = device or get_available_device()
        self.tokenizer = setup_tokenizer(model_path)
        
        # Cache for loaded models
        # 한 번 불러온 모델을 보관해두는 캐시 창고
        self._model_cache = {}
    
    def _get_sae_model(self, layer_idx: int) -> Any: # 층 번호로 모델 불러오기
        """
        Get or load SAE model for specific layer.
        
        Args:
            layer_idx: Layer index for SAE
            
        Returns:
            TransformerWithSae model for the specified layer

                    layer_idx=15 요청
         ├ 캐시에 있나? ── 있음 → 바로 반환
         └ 없음
            ├ "/.../layer_15" 경로 만들기
            ├ 폴더 있나? / opensae 설치됐나? → 아니면 에러
            ├ SAE 체크포인트 읽기
            ├ Llama 본체 로드 + SAE 연결 + 훅 등록
            ├ 캐시에 저장
            └ 반환
        """
        # 1. 캐시 확인
        if layer_idx in self._model_cache: # 이 번호로 키가 이미 있나?
            return self._model_cache[layer_idx] # 있으면 return으로 함수를 끝냄    
                                                # 없으면 아래 코드 실행

        # 2. 경로 만들기
        sae_path = self.sae_path_template.format(layer_idx)

        # 3. 안전 확인 (일찍 실패하기)
        if not os.path.exists(sae_path):
            raise FileNotFoundError(f"SAE model not found: {sae_path}")
        if OpenSae is None:
            raise ImportError("opensae is required to load SAE models")

        # 4. 실제 로드
        # Load SAE and create wrapped model
        sae = OpenSae.from_pretrained(sae_path)
        model = TransformerWithSae(self.model_path, sae, self.device)

        # 5. 저장하고 돌려주기
        # Cache the model
        self._model_cache[layer_idx] = model
        
        return model

    # "특징 파일 하나"와 "층 목록"을 받아서 층마다 그 특징을 가장 잘 나타내는 base vector 찾아 정리한 결과표 돌려줌
    def analyze_feature(
        self,
        feature_file: str,
        layers: List[int],
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        Analyze a linguistic feature across multiple layers.
        
        Args:
            feature_file: Path to file containing feature examples
            layers: List of layer indices to analyze
            top_k: Number of top features to extract per layer
            
        Returns:
            Dictionary containing analysis results for each layer
        """
        # 1. 파일 읽기
        # Load text data
        lines = load_text_data(feature_file)

        # 2. 결과 상자 준비 (요청 정보는 먼저 채우고 분석 결과는 비워뒀다가 반복문에서 채움)
        results = {
            "feature_file": feature_file,
            "total_examples": len(lines),
            "layers_analyzed": layers,
            "top_k": top_k,
            "layer_results": {},
            "unified_results": []
        }

        # 3. 진행표시기
        progress = ProgressLogger(len(layers), "Analyzing layers")

        4. 층마다 반복
        for layer_idx in layers:
            # 4.1 한 층 분석하기
            try:
                layer_stats = self._analyze_single_layer(lines, layer_idx) # analyze_single_layer는 이 층의 모델을 불러와서 문장을 돌린 다음 PS/PN/FRC 계산

                # 4.2 결과가 있을때만 정리
                if layer_stats:
                    # 4.3 상위 k개 뽑기
                    # Get top features by FRC
                    top_features = get_top_features_by_frc(layer_stats, top_k) # FRC 점수 기준으로 정렬

                    # 4.4 층 결과 저장
                    results["layer_results"][layer_idx] = {
                        "total_base_vectors": len(layer_stats),
                        "top_features": top_features,
                        "full_stats": layer_stats
                    }

                    # 4.5 특징 이름 뽑기
                    # Add to unified results
                    feature_name = os.path.splitext(os.path.basename(feature_file))[0]
                    # 4.6 상위 3개를 평평한 표로
                    for base_vector, frc_score in top_features[:3]:  # Top 3 for unified
                        stats = layer_stats[base_vector]
                        results["unified_results"].append({
                            "feature": feature_name,
                            "layer": layer_idx,
                            "base_vector": int(base_vector),
                            "ps": stats["ps"],
                            "pn": stats["pn"], 
                            "frc": stats["frc"],
                            "avg_max_activation": stats["avg_max_activation"]
                        })

                # 4.7 진행 표시
                progress.update()

            # 5. 에러 처리
            except Exception as e:
                print(f"⚠️ Error analyzing layer {layer_idx}: {e}")
                results["layer_results"][layer_idx] = {"error": str(e)}
                progress.update()

        # 6. 마무리
        progress.finish()
        return results
    
    def _analyze_single_layer(self, lines: List[str], layer_idx: int) -> Dict[int, Dict[str, float]]:
        """
        Analyze feature for a single layer.
        
        Args:
            lines: List of text examples
            layer_idx: Layer index to analyze
            
        Returns:
            Dictionary of statistics for each base vector
        """
        # Get model for this layer
        # 1. 모델 가져오기
        model = self._get_sae_model(layer_idx)

        # 2. 문장을 숫자로 바꾸기
        # Encode text
        encodings = self.tokenizer(
            lines, 
            return_tensors="pt", # 결과를 파이토치 텐서로 돌려달라는 뜻
            padding=True, 
            truncation=True # 너무 긴 문장은 자르는 옵션(Llama의 한계 길이)
        ).to(self.device) # 텐서를 GPU로 옯김

        # 3. 모델 실행하고 SAE 활성값 모으기
        # Extract SAE activations
        structured_data = model.extract_data(encodings, self.tokenizer)

        # 4. 통계 계산해서 돌려주기
        # Compute statistics
        return compute_layer_stats(structured_data)

    # analyze_feature는 특징 파일 하나를 분석하고 이 메서드는 그걸 여러 파일에 대해 반복하면서 파일마다 결과를 JSON으로 저장하고 마지막에 전체 요약도 하나 저장.
    # 1. 함수 머리
    def batch_analyze_features(
        self,
        feature_files: List[str],
        layers: List[int],
        output_dir: str,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        Analyze multiple linguistic features in batch.
        
        Args:
            feature_files: List of paths to feature files
            layers: List of layer indices to analyze
            output_dir: Directory to save results
            top_k: Number of top features to extract per layer
            
        Returns:
            Summary of batch analysis results
        """
        # 2. 저장 폴더 만들기
        os.makedirs(output_dir, exist_ok=True)

        # 3. 요약 상자 준비
        batch_results = {
            "total_features": len(feature_files),
            "layers_analyzed": layers,
            "successful_analyses": 0,
            "failed_analyses": 0,
            "unified_results": [],
            "feature_summaries": {}
        }

        # 4. 진행 표시기
        progress = ProgressLogger(len(feature_files), "Batch analysis")

        # 5. 파일마다 반복
        for feature_file in feature_files:
            try:
                # Analyze single feature
                # 5-1. 한 특징 분석
                feature_results = self.analyze_feature(feature_file, layers, top_k)
                
                # Save individual results
                # 5-2. 특징 이름과 저장 경로 만들기
                feature_name = os.path.splitext(os.path.basename(feature_file))[0]
                output_file = os.path.join(output_dir, f"{feature_name}_analysis.json")

                # 5-3. 개별 결과 저장
                save_json_results(feature_results, output_file)
                
                # Add to batch results
                # 5-4. 전체 표에 이어 붙이기
                batch_results["unified_results"].extend(feature_results["unified_results"])
                # 5-5. 특징별 요약
                batch_results["feature_summaries"][feature_name] = {
                    "total_examples": feature_results["total_examples"], # 이 특징 파일의 문장 수
                    "layers_completed": len([l for l in layers if l in feature_results["layer_results"] # 성공적으로 분석된 층의 개수 
                                           and "error" not in feature_results["layer_results"][l]])
                }

                # 5-6. 성공 처리
                batch_results["successful_analyses"] += 1
                progress.update()

            # 6. 실패 처리
            except Exception as e:
                print(f"⚠️ Failed to analyze {feature_file}: {e}")
                batch_results["failed_analyses"] += 1
                progress.update()
                
        # 7. 마무리
        progress.finish()
        
        # Save batch summary
        summary_file = os.path.join(output_dir, "batch_summary.json")
        save_json_results(batch_results, summary_file)
        
        return batch_results
    
    def clear_cache(self):
        """Clear the model cache to free up memory."""
        self._model_cache.clear()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
