# RAISE 초기 프로토타입

투자 결과가 아니라 **투자 판단의 근거**를 다섯 기준으로 채점하는 규칙 기반 엔진입니다.

> **논문과 숫자가 다릅니다.** 이 저장소는 PlatCon 2026에서 Best Paper Award를 받은 RAISE 논문보다 앞선 버전입니다. 여기에는 응답 30개와 개발용 라벨이 들어 있고, 논문 결과는 이후 응답 90개로 넓힌 실험에서 얻었습니다.

| | 이 저장소 | 논문 |
|---|---|---|
| 응답 수 | 30개 | 90개 |
| 최종 점수 오차(MAE) | 0.300 | 0.389 |
| 최종 점수 순위 상관(Spearman) | 0.963 | 0.915 |

두 결과는 데이터와 라벨이 달라서 직접 비교할 수 없습니다.

## 무엇을 채점하나

금융 불안이 퍼지는 시나리오에서 사용자가 고른 행동과 자유롭게 쓴 이유를 봅니다. 기준마다 1~5점을 매기며, 꼭 봐야 할 요인을 빠뜨리거나 판단 오류가 있으면 점수가 낮아집니다.

| 코드 | 기준 | 보는 것 |
|---|---|---|
| M1 | 핵심 정보 식별 | 꼭 봐야 할 정보를 찾았는가 |
| M2 | 정보 해석 | 정보의 의미와 방향을 맞게 읽었는가 |
| M3 | 위험 인식 | 위험과 위험을 줄이는 요인을 함께 봤는가 |
| M4 | 행동과 근거의 일치 | 고른 행동이 근거와 맞는가 |
| M5 | 논리적 일관성 | 원인, 영향, 행동이 이어지는가 |

## 실행

```bash
pip install pandas numpy scipy scikit-learn
python src/run_all.py
```

데이터 검사, 채점, 라벨과 비교, 결과표 생성, 오류 분석을 차례로 실행합니다. 결과는 `outputs/`에 저장됩니다.

## 코드 구조

| 파일 | 하는 일 |
|---|---|
| `src/rule_score.py` | M1~M5 채점 규칙 |
| `src/evaluate_against_human.py` | 라벨과 비교해 오차와 상관 계산 |
| `src/analyze_score_errors.py` | 크게 틀린 응답 찾기 |
| `data/factor_dictionary_s001.csv` | 투자 판단 요인 사전 |
| `data/action_policy_s001.json` | 요인의 영향과 행동을 비교하는 기준 |

`src/run_phase2.py`와 `train_*`, `predict_*` 파일은 요인을 자동으로 찾아 보려던 실험 코드이고, 논문 결과에는 쓰지 않았습니다.

## 한계

- 시나리오가 하나뿐입니다.
- 요인과 오류 태그는 사람이 미리 달아 둔 것을 입력으로 씁니다. 글에서 자동으로 뽑는 단계는 검증하지 않았습니다.
- 논문에서도 M4가 가장 어려운 기준이었습니다(순위 상관 0.410).

## 논문

HyunWoo Lee, JungWoo Yun, HongKyung Kim, SungJun Joo, HyunWoo Cho, Jabin Yun, Chae Whan Lim. *RAISE: Rational-Aware Investment Scoring and Evaluation.* PlatCon 2026. **Best Paper Award.**

연구 소개: https://stakewant.github.io
