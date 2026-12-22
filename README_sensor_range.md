# RWARE 보상 셰이핑 진단 및 센서 범위 실험

## 1. 파일 배치

압축을 풀고 아래 5개 Python 파일을 기존 RWARE 프로젝트 루트에 둡니다.

- `diagnose_reward_shaping.py`
- `train_ppo_sensor.py`
- `evaluate_ppo_sensor.py`
- `rware_reward_shaping.py`
- `ppo_model.py`

**기존 `rware_reward_shaping.py`는 반드시 이번 패키지의 파일로 교체합니다.** 이번 버전에는 `potential_delta` 기록과 도달 불가능한 BFS 경로의 최대 비용 처리 수정이 포함되어 있습니다. `ppo_model.py`는 기존 파일과 동일하므로 이미 있다면 교체하지 않아도 됩니다. 교체 전 기존 파일을 백업해 두십시오.

## 2. 먼저 보상 셰이핑 진단

```powershell
python diagnose_reward_shaping.py
```

생성 파일:

- `logs/reward_shaping_diagnostic_trace.csv`
- `logs/reward_shaping_diagnostic_summary.csv`

진단은 다음을 확인합니다.

1. NOOP 및 회전만 수행했을 때 위치·작업 상태가 유지되고 Potential도 유지되는지
2. 요청 선반 위에서 TOGGLE_LOAD를 수행했을 때 실제 집기가 발생하는지, Potential 전후 값과 변화량이 어떻게 되는지
3. 배송 목표 위에 운반 중인 요청 선반을 배치했을 때 RWARE의 원래 GLOBAL 배송 보상이 발생하는지
4. 배송 후 비고속도로 셀에서 TOGGLE_LOAD를 수행했을 때 하역되는지
5. 추가 무작위 롤아웃에서 행동과 Potential 변화가 어떻게 나타나는지

주의: 집기·배송·하역 테스트 일부는 해당 전이의 의미를 분리해 확인하기 위해 진단 스크립트가 시뮬레이터 내부 위치를 직접 설정합니다. 이는 학습이나 정책 평가가 아니라 환경 및 보상 계산의 단위 테스트입니다. 실제 이동 경로 성능을 뜻하지 않습니다.

정상적인 경우 `stationary_formula`, `requested_shelf_pickup`, `delivery`, `post_delivery_unload`의 `passed`가 모두 1이어야 합니다. 하나라도 0이거나 예외가 발생하면 센서 범위 학습을 시작하지 말고 두 진단 CSV와 콘솔 출력을 먼저 확인합니다. 집기 시 Potential 변화량은 작업 할당이 재조정될 수 있으므로 반드시 양수여야 한다고 가정하지 않고, 실제 전후 값을 분석합니다.

## 3. 센서 범위별 학습

진단이 통과한 뒤 실행합니다. 우선 기존과 동일한 20,000 환경 스텝, seed 42를 유지합니다.

```powershell
python train_ppo_sensor.py --sensor-range 1 --seed 42 --total-timesteps 20000
python train_ppo_sensor.py --sensor-range 2 --seed 42 --total-timesteps 20000
python train_ppo_sensor.py --sensor-range 3 --seed 42 --total-timesteps 20000
python train_ppo_sensor.py --sensor-range 4 --seed 42 --total-timesteps 20000
python train_ppo_sensor.py --sensor-range 5 --seed 42 --total-timesteps 20000
python train_ppo_sensor.py --sensor-range 7 --seed 42 --total-timesteps 20000
python train_ppo_sensor.py --sensor-range 10 --seed 42 --total-timesteps 20000
```

각 실행은 고유한 모델 및 로그를 생성하며 이전 범위의 결과를 덮어쓰지 않습니다.

- 모델: `models/ppo_rware_tiny_sr{범위}_seed{시드}_shaped.pt`
- 학습 로그: `logs/ppo_training_sr{범위}_seed{시드}_shaped.csv`

센서 범위 외의 PPO 설정과 보상 셰이핑 설정은 동일하게 유지합니다. 관측 차원은 `8 + 7(2r+1)^2`로 계산되며 실행 시 실제 환경의 차원과 일치하는지도 검사합니다. 학습 로그에는 Potential의 평균 변화량과 증가·감소 비율도 기록합니다.

## 4. 센서 범위별 평가

학습이 끝난 범위마다 평가합니다.

```powershell
python evaluate_ppo_sensor.py --sensor-range 1 --seed 42 --episodes 100
python evaluate_ppo_sensor.py --sensor-range 2 --seed 42 --episodes 100
python evaluate_ppo_sensor.py --sensor-range 3 --seed 42 --episodes 100
python evaluate_ppo_sensor.py --sensor-range 4 --seed 42 --episodes 100
python evaluate_ppo_sensor.py --sensor-range 5 --seed 42 --episodes 100
python evaluate_ppo_sensor.py --sensor-range 7 --seed 42 --episodes 100
python evaluate_ppo_sensor.py --sensor-range 10 --seed 42 --episodes 100
```

평가는 셰이핑 보상을 적용하지 않은 원래 RWARE GLOBAL 보상으로 수행합니다. 따라서 배송 성능은 기존 PPO 평가와 직접 비교할 수 있습니다. PPO-Greedy, PPO-Sampled, Random을 같은 에피소드 시드로 평가합니다.

생성 파일:

- `logs/evaluation_sr{범위}_seed{시드}.csv`

CSV에는 배송, 선반 집기, 하역, 전진 성공률, 막힌 전진, 회전 성공률, 방문 셀 수, 맵 커버리지, 운반 시간, 행동 분포, 정책 엔트로피 등이 포함됩니다.

## 5. 실험 순서 및 해석상 주의

- 우선 진단 스크립트만 실행하고 결과를 확인합니다.
- 진단 통과 후 7개 범위를 각각 한 번씩 실행해 경향을 탐색합니다.
- 유망한 범위 2~3개를 선택해 seed를 바꿔 3~5회 반복합니다.
- 현재 실험은 Tiny 맵, 2대 로봇, 기존 요청 큐 설정에 대한 결과입니다. 다른 맵이나 로봇 수에 그대로 일반화할 수 없습니다.
- `sensor_range=10`은 현재 Tiny 맵 전체를 덮는 범위입니다. `15`는 추가 맵 정보를 제공하지 않으므로 1차 비교에 넣지 않았습니다.
- 현재 정책은 MLP 기반이므로 범위 증가에 따라 입력 차원과 첫 번째 계층의 파라미터 수가 크게 증가합니다. 성능뿐 아니라 학습 시간과 학습 안정성도 함께 기록해야 합니다.
