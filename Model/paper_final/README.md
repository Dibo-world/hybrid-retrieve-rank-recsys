# paper_final

독립적인 Retailrocket retrieve-then-rank 실험 파이프라인이다. `Model/final_model/`을 기준으로 시작했으며, 입력 원본은 기존 Retailrocket raw 데이터를 읽지만 최종 제출용 단일 실행 산출물은 전용 `data/retailrocket/paper_final_submission/final/`에 저장한다 (기본 `RunId="final"`). 기존 `final_v1`, `processed_final_model`, `processed_paper_final` 결과는 덮어쓰지 않는다.

## 실험 흐름

```text
Raw events + item properties
  -> 정제 / K-core=3 / 시간순 70:10:20
  -> ALS + BPR 학습
  -> ScoreFusion @500 후보 생성
  -> LightGCN (고정 UI+Category 그래프, 시간 누수 방지)
  -> 후보군 안에서 Ret/GNN 1:1 fusion
  -> Validation 기반 checkpoint 선택
  -> 잠금된 설정으로 Final Test
  -> Inventory cutoff 평가
  -> 해시/설정 검증, 보고서, 그림/표 생성
```

최종 모델은 `pipeline_config.json`에 잠겨 있다. 그래프는 **UI+Category만** 사용하며 UI-only 그래프 및 Union 후보 방식 비교 실험은 실행하지 않는다. Retrieve/Ranking 비교에서는 ScoreFusion@500을 최종 방식으로 두고, ALS-only/BPR-only는 기준선으로만 비교한다. Test 결과로 graph나 하이퍼파라미터를 고르지 않는다.

## 실행

모든 커맨드는 저장소 루트의 PowerShell에서 실행한다. Validation 기반 OFAT sensitivity sweep은 논문 보고를 위해 지원하며, `-WithSensitivity`로 전체 pipeline과 함께 실행하거나 기존 Retrieve/Rank 결과에 별도로 실행할 수 있다. Category ablation 및 Union 후보 비교 경로는 제공하지 않는다. 변경된 Retrieve 산출물과 섞이지 않도록 이전 실행과 다른 RunId를 사용한다.

전체 pipeline과 sensitivity를 한 번에 실행 (기본 출력: `data/retailrocket/paper_final_submission/final/`):
```powershell
powershell -ExecutionPolicy Bypass -File .\Model\paper_final\run_pipeline.ps1 -RunId final -WithSensitivity
```

기존 실행의 Retrieve/Rank 결과에 sweep만 추가하려면 해당 경로와 RunId를 지정:
```powershell
.\.venv\Scripts\python.exe .\Model\paper_final\main.py sensitivity --processed-root data\retailrocket\processed_paper_final --run-id paper_final_candidate_als4_lr001_20261218
```

저장 결과에서 그림/표만 다시 생성 (재학습하지 않음):
```powershell
.\.venv\Scripts\python.exe .\Model\paper_final\main.py plot --run-id final --primary-k 50 --scope warm_users --protocol shared_candidate
```

테스트:
```powershell
.\.venv\Scripts\python.exe -m pytest .\Model\paper_final\tests
```

## 주요 파일

- `PREPROCESSING_DATA_STATISTICS.md`: 전처리 전/후 및 Train/Validation/Test 데이터 통계
- `GRAPH_STATISTICS.md`: UI+Category 학습 그래프의 Categories, Node, Edge 통계
- `main.py`, `runner.py`, `run_pipeline.ps1`: CLI, 실행 순서 및 Windows 실행 도구
- `pipeline_config.json`: 잠금된 최종 파라미터와 시드
- `data_adapter.py`, `preprocessing.py`: 원본 스키마 변환, 정제, 분할, 속성 이력 추출
- `retrieve.py`, `retrieval_strategies.py`, `candidate_analysis.py`: ALS/BPR 학습 및 후보 전략
- `rank.py`: UI+Category LightGCN, warm-user Validation NDCG@50 checkpoint 선택, 1:1 Ret/GNN 점수 결합
- `model_comparison.py`, `evaluation.py`, `inventory.py`: 모델 비교, 잠긴 Test, cutoff 재고 평가
- `sensitivity.py`: Validation-only OFAT 하이퍼파라미터 분석 도구
- `artifacts.py`, `plotting.py`, `progress.py`: 산출물 무결성·집계·시각화·진행률
- `tests/`: 합성 데이터 기반 단위/통합/누수/산출물 검증

## 의존성

프로젝트 루트에서 기존 가상환경을 사용할 수 있다. 새 환경을 만들 때는 `pip install -r Model\paper_final\requirements.txt`로 설치한다. CUDA 사용 시 PyTorch 설치판은 시스템 CUDA와 호환되는 빌드를 선택한다.
