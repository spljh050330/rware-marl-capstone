# RWARE 다중 물류 로봇 강화학습 프로젝트

> 이 문서는 새 ChatGPT 세션이 GitHub 저장소만 확인해도 프로젝트의 목적, 구현 상태, 실험 이력, 해석상 주의점, 다음 작업을 이어갈 수 있도록 작성한 프로젝트 기준 문서다.
> 이 프로젝트와 무관한 다른 종합설계 주제는 포함하지 않는다.

## 1. 프로젝트 개요

**가제:** 강화학습 기반 다중 물류 로봇의 협력적 작업 수행 및 이동 경로 최적화 시스템 개발  
**영문:** Development of a Reinforcement Learning-Based Cooperative Task Execution and Path Optimization System for Multi-Robot Warehouses

본 프로젝트는 RWARE(Robotic Warehouse) 시뮬레이터를 이용해 다중 물류 로봇이 선반을 집어 배송 지점으로 운반하는 작업을 수행하도록 하고, 강화학습 정책과 규칙 기반 정책의 성능을 비교·분석하는 종합설계 연구다.

핵심 연구 방향은 다음과 같다.

- 창고 레이아웃·통로·크기 변화가 작업 완료율, 처리량, 이동 효율, 혼잡에 미치는 영향 분석
- 로봇 수와 요청 작업량 변화에 따른 협력적 작업 수행 및 성능 변화 분석
- PPO 기반 공유 정책과 규칙 기반 기준 정책의 비교
- 충분한 검증 이후, 학습에 사용하지 않은 레이아웃에 대한 일반화 가능성 탐색

실제 물리 로봇 제작이나 고품질 3D 시뮬레이션은 현재 범위에 포함하지 않는다. 우선 재현 가능한 시뮬레이터 실험과 성능 측정 체계를 완성한다. 일반화는 아직 검증 완료된 성과가 아니라 향후 연구 목표다.

## 2. 환경 및 개발 설정

- GitHub: https://github.com/spljh050330/rware-marl-capstone
- 운영체제: Windows
- IDE 콘솔: 프로젝트 루트에서 시작하며 가상환경 `rl_env`가 활성화된 상태
- PyTorch: CPU 전용 `2.15.0+cpu` (CUDA 사용 불가)
- RWARE 소스: 저장소의 `robotic-warehouse/` 디렉터리에 clone되어 있고 editable 설치되어 있음
- 학습 체크포인트와 원시 로그: `models/`, `logs/`에 저장하며 Git 추적 대상에서 제외
- 실험의 핵심 CSV와 재현 가능한 요약은 `results/`에 저장하고 Git으로 추적

사용자는 Python/RL 초보자이므로 명령을 안내할 때 가상환경 재활성화나 프로젝트 폴더 이동을 불필요하게 반복하지 않는다. 코드 변경 시 실제 로컬 실행 여부를 명확히 구분한다. GitHub에 파일을 기록했다는 사실을 로컬 Windows 런타임 테스트가 끝난 것처럼 표현하지 않는다.

## 3. 현재 저장소 구조

현재 프로젝트 코드와 과거 실험 스크립트가 함께 존재한다. 기존 스크립트를 한 번에 이동하지 말고, 새 구현은 패키지 구조에 추가한 뒤 점진적으로 정리한다.

```text
rware-marl-capstone/
├── README.md                         # 이 프로젝트 기준 문서
├── rware_marl/
│   ├── __init__.py
│   ├── baselines/
│   │   ├── __init__.py
│   │   ├── path_planner.py
│   │   └── expert_policy.py
│   └── evaluation/
│       ├── __init__.py
│       └── evaluate_baselines.py
├── tests/
│   └── test_expert_policy.py
├── results/                          # 추적하는 핵심 실험 결과
│   └── diagnostics/
├── robotic-warehouse/                # 외부 RWARE 소스 저장소
├── ppo_model.py
├── train_ppo.py
├── evaluate_ppo.py
├── diagnosis_ppo.py
├── rware_reward_shaping.py
├── train_ppo_shaped.py
├── evaluate_ppo_shaped.py
├── diagnose_reward_shaping.py
├── train_ppo_sensor.py
├── evaluate_ppo_sensor.py
├── test_ppo_setup.py
├── test_rware_action.py
└── test_rware_observation.py
```

위 목록은 현재까지 확인된 주요 파일이며 일부 파일은 추가로 존재할 수 있다. `robotic-warehouse/README.md`와 그 내부 문서는 upstream RWARE 프로젝트 문서이므로 삭제하거나 프로젝트 문서와 혼동하지 않는다.

향후 코드가 커지면 다음 구조로 점진적으로 정리할 계획이다.

```text
rware_marl/
├── environments/   # 환경 생성, 공통 설정
├── baselines/      # Random, BFS Expert, 기타 규칙 정책
├── rl/             # PPO 등 학습 알고리즘
├── evaluation/     # 평가 실행 및 지표 계산
└── visualization/  # 경로, 혼잡, 성능 시각화
configs/             # 실험별 설정
results/             # 핵심 결과 및 집계 CSV
tests/               # 단위·통합 테스트
```

`models/`와 `logs/`는 기본적으로 ignore한다. 원시 로그 전체를 무조건 push하지 말고, 비교에 필요한 집계표·핵심 CSV·실험 설정·해석을 `results/`에 보존한다.

## 4. RWARE 환경의 확인된 특성

### 4.1 작업과 행동

로봇은 요청된 선반을 집어 Goal(배송 지점)로 이동시킨다. RWARE의 원시 행동은 다음 5개다.

| Action | 값 | 의미 |
|---|---:|---|
| NOOP | 0 | 대기 |
| FORWARD | 1 | 현재 방향으로 한 칸 이동 |
| LEFT | 2 | 제자리에서 왼쪽 회전 |
| RIGHT | 3 | 제자리에서 오른쪽 회전 |
| TOGGLE_LOAD | 4 | 현재 칸의 선반 집기 또는 비고속도로 칸에서 하역 |

`Action`은 일반 Python `Enum`이다. `int(Action.FORWARD)`는 유효하지 않다. 정책 함수는 `Action` 멤버를 반환해야 한다. 환경에 정수 행동을 전달하는 평가기가 필요할 때는 `.value`를 사용하거나, 현재 구현처럼 RWARE의 `Action(action)` 변환이 가능한 Enum 객체를 전달한다.

회전 순서는 `UP → RIGHT → DOWN → LEFT → UP`이다. Direction의 숫자 enum 값 순서와 시계 방향 순서를 혼동하지 않는다.

### 4.2 Goal 좌표와 NumPy 배열 인덱싱

**중요: `base.goals`에 저장된 좌표는 `(x, y)`다.** 반면 격자 배열은 NumPy 관례에 따라 `grid[y, x]`로 인덱싱된다.

원본 `robotic-warehouse/rware/warehouse.py`에서 기본 Tiny 레이아웃은 `grid_size=(11, 10)`이며 Goal은 `(4, 10)`, `(5, 10)`으로 저장된다. 배송 처리 코드가 `for y, x in self.goals`처럼 작성된 것은 배열을 `grid[x, y]`로 조회하기 위한 지역 변수 분해일 뿐, `self.goals` 데이터의 저장 순서가 바뀌었다는 뜻이 아니다.

새 코드에서는 반드시 다음처럼 사용한다.

```python
for goal_x, goal_y in base.goals:
    goal = (goal_x, goal_y)       # BFS 좌표
    shelf_id = base.grid[1, goal_y, goal_x]  # NumPy 배열 접근
```

Goal을 다시 뒤집으면 Tiny의 x 좌표가 10이 되어 유효한 x 범위(0~9)를 벗어난다. 이 오류는 Expert가 모든 요청 선반을 도달 불가능으로 처리하고 NOOP만 반환하게 했던 실제 회귀 원인이었다. 현 브랜치에서 수정하고 회귀 테스트를 추가했다.

### 4.3 적재 및 배송 규칙

- 미적재 로봇은 선반이 있는 칸으로 이동할 수 있다.
- 적재 로봇은 다른 정지 선반이 차지한 칸으로 이동할 수 없다.
- `TOGGLE_LOAD`는 로봇이 선반 위에 있을 때 집기를 수행한다.
- 요청 선반을 Goal로 운반하면 RWARE가 자동으로 배송 처리하고 요청 대기열에서 해당 선반을 제거한 뒤 새 요청 선반으로 교체한다.
- **배송 직후에도 `agent.carrying_shelf`는 자동으로 None이 되지 않는다.** 로봇은 비고속도로 칸으로 이동해 `TOGGLE_LOAD`로 하역해야 다음 선반을 집을 수 있다.
- 이 때문에 Expert의 작업 단계는 선반 접근 → 집기 → Goal 배송 → 비고속도로 하역 → 다음 요청으로 반복된다.

### 4.4 Tiny 환경

`rware-tiny-2ag-v2` 기본 Tiny 구성에서 확인된 값:

- shelf_rows=1, shelf_columns=3, column_height=8
- 격자 크기: 높이 11, 너비 10
- 2 agents
- 기본 request queue size는 난이도와 에이전트 수에 따라 달라진다. 로봇 수를 비교할 때 요청 수가 함께 변하면 혼란변수이므로 `request_queue_size`를 명시적으로 고정한다.
- sensor_range=1일 때 flattened observation 차원은 71
- 일반 관측 차원: `8 + 7 × (2 × sensor_range + 1)^2`

관측에는 로봇 자신의 좌표·적재 여부·방향·고속도로 여부와 주변 격자의 에이전트·방향·선반·요청 선반 여부가 포함된다. 로컬 관측 범위 밖의 요청 선반 위치는 직접 볼 수 없다.

### 4.5 보상 유형

- GLOBAL: 요청 선반 배송 시 모든 로봇에 팀 보상
- INDIVIDUAL: 배송한 로봇에 개별 보상
- TWO_STAGE: 배송 시 0.5, 배송 후 하역 시 0.5

주요 PPO 실험은 GLOBAL reward를 사용했다.

## 5. PPO 구현과 실험 이력

### 5.1 기본 PPO

초기 알고리즘은 Parameter Sharing PPO다. 모든 로봇이 동일한 Actor-Critic 파라미터를 공유하고 각 로봇의 관측으로 행동을 선택한다. 각 로봇의 경험을 하나의 학습 배치에 모은다.

- Actor/Critic 공통 MLP: Linear(obs_dim,128) + Tanh + Linear(128,128) + Tanh
- Actor head: 5개 행동 logits
- Critic head: 로컬 관측 기반 scalar value
- GLOBAL team reward
- Critic은 중앙집중식 전체 상태를 받지 않는다. 따라서 이 구현을 MAPPO라고 부르지 않는다.
- 주요 설정: 20,000 환경 스텝, rollout 128, epochs 4, minibatch 128, LR 2.5e-4, gamma 0.99, GAE lambda 0.95, clip 0.2, entropy coefficient 0.01, value coefficient 0.5, max grad norm 0.5
- CPU 학습

기본 PPO 100-episode 평가 결과:

| 정책 | 배송 성공 에피소드 | 평균 배송 보상 |
|---|---:|---:|
| PPO-Greedy | 0/100 | 0.00 |
| PPO-Sampled | 2/100 | 0.02 |
| Random | 2/100 | 0.02 |

초기 20-episode 결과도 정책의 뚜렷한 능력을 보이지 않았다. Greedy는 NOOP에 크게 편중되었고 Sampled는 회전과 대기 비중이 높았다. 100회 평가에서도 PPO가 Random보다 낫다는 증거는 확인되지 않았다.

해석: **현재 구현·관측·보상·학습 예산 조합에서 정책 학습이 효과적이지 않았다.** 이것만으로 PPO 알고리즘 자체가 RWARE에서 작동할 수 없다고 결론 내리면 안 된다.

### 5.2 Potential-based reward shaping

희소한 배송 보상을 보완하기 위해 다음 형태의 potential-based shaping을 구현했다.

`r'_t = r_t + α(γΦ(s_{t+1}) - Φ(s_t))`

Potential은 요청 선반까지의 접근 거리, Goal까지의 적재 이동 거리, 배송 후 하역 거리와 운반 중인 요청 선반 비율을 사용한다. 이 값은 학습 보상 계산에만 사용하며 Actor observation은 바꾸지 않았다. 따라서 privileged training-time reward shaping이며, 정책에 전체 상태를 직접 입력한 것은 아니다.

제어된 진단에서 정지 상태, 요청 선반 집기, 배송, 배송 후 하역 테스트가 통과했다. 단, 이 진단 중 일부는 전이 의미를 검증하기 위해 시뮬레이터 내부 상태를 직접 설정한 단위 테스트이지, 정책의 실제 경로 수행 성공을 입증하지는 않는다.

Shaping PPO 20,000-step 결과도 뚜렷한 개선을 보이지 않았다.

| 정책 | 배송 성공 에피소드 | 평균 배송 보상 |
|---|---:|---:|
| PPO-Greedy | 0/100 | 0.00 |
| PPO-Sampled | 0/100 | 0.00 |
| Random | 2/100 | 0.02 |

따라서 reward shaping 단독으로는 문제를 해결하지 못했다. Undiscounted episode shaping return이 음수라고 해서 potential-based 수식이 곧바로 잘못된 것은 아니다. 학습 목적의 할인된 shaping 항과 로그에 기록한 비할인 에피소드 합계를 구분해야 한다.

### 5.3 Sensor-range sweep

동일 PPO 및 shaping 설정, seed 42, 범위별 25,600 환경 스텝으로 sensor range 1,2,3,4,5,7,10을 실험했다.

관측 차원:

| Sensor range | Observation dim |
|---:|---:|
| 1 | 71 |
| 2 | 183 |
| 3 | 351 |
| 4 | 575 |
| 5 | 855 |
| 7 | 1,583 |
| 10 | 3,095 |

각 범위를 100 에피소드씩 평가한 배송 횟수:

| Range | PPO-Greedy | PPO-Sampled | Random |
|---:|---:|---:|---:|
| 1 | 0 | 0 | 2 |
| 2 | 0 | 0 | 2 |
| 3 | 0 | 0 | 2 |
| 4 | 0 | 2 | 2 |
| 5 | 0 | 2 | 2 |
| 7 | 0 | 1 | 2 |
| 10 | 0 | 0 | 2 |
| **합계** | **0** | **5** | **14** |

PPO-Sampled는 어떤 범위에서도 Random을 넘지 못했다. 범위 2~3에서는 회전 비율이 매우 높았고, Greedy는 대부분 단일 행동으로 붕괴했다. 관측 범위를 키우는 것만으로 학습 성능이 단조롭게 증가하지 않았다.

현 단계 해석:
- 더 긴 학습만 반복하기 전에 정책이 실제로 무엇을 수행하는지 확인할 필요가 있다.
- 정보 부족, 희소 보상, 정책 표현력, 학습 설정, 작업 선택 실패 등이 함께 영향을 줄 가능성이 있다.
- 추가 PPO 대규모 실험은 Expert/규칙 기준 정책과 환경 작동을 확인한 뒤 재설계한다.

## 6. Expert Policy 및 현재 디버깅 단계

### 6.1 목적

PPO보다 먼저 RWARE 환경에서 작업 수행이 실제로 가능한지 검증할 BFS 기반 규칙 정책이 필요하다. 현재는 복수 로봇 조정에 앞서 단일 로봇 `rware-tiny-1ag-v2`부터 검증한다. `request_queue_size=1`, GLOBAL reward, max_steps=500을 명시한다.

### 6.2 구현

- `rware_marl/baselines/path_planner.py`: BFS 최단 경로, 적재 여부에 따른 선반 장애물 처리, 경로의 첫 칸을 RWARE primitive action으로 변환
- `rware_marl/baselines/expert_policy.py`: 요청 선반 선택, 이동, 집기, Goal 배송, 배송 후 하역
- `rware_marl/evaluation/evaluate_baselines.py`: Expert와 Random을 동일 seed로 비교
- `tests/test_expert_policy.py`: BFS, 장애물, 방향, Action Enum, Goal 좌표 회귀 테스트

이 Expert는 `env.unwrapped`에서 전체 요청 큐, 선반 위치, Goal, 로봇 상태를 직접 읽는다. 즉 local observation만 사용하는 PPO와 정보 조건이 다르다. 이는 **oracle-style simulator baseline**으로 명시해야 한다. 향후 Behavior Cloning 교사 데이터로 사용할 때도 정보 비대칭을 기록하고 학생 정책 입력을 명확히 정의한다.

### 6.3 이전 평가의 원인과 상태

20 episode 평가에서 Expert와 Random 모두 배송 0회였다. 그러나 저장된 CSV에서 Expert는 모든 에피소드 동안 `no_reachable_request`였고 NOOP 비율은 100%였다.

원인은 Goal 좌표를 잘못 뒤집은 것. 원본 RWARE의 `base.goals` 저장 순서는 `(x, y)`인데, Expert가 `(y, x)`로 재해석했다. Tiny 레이아웃에서 x=10인 범위 밖 목적지가 생성되어 모든 BFS 배송 후보가 실패했다.

또한 초기 구현의 Action 반환에서 일반 Enum을 `int()`로 변환하는 오류가 있었으며, 이는 `Action` Enum 객체를 직접 반환하도록 수정했다.

Goal 좌표 버그가 포함된 CSV는 실패 실험 기록으로 보존한다. 수정된 정책의 성능 결과로 해석하지 않는다. **현재 수정 브랜치의 좌표 회귀 테스트 및 로컬 런타임 평가를 다시 통과해야 한다.**

`gymnasium` passive checker가 RWARE의 `step()` reward 리스트 반환을 단일 scalar reward 기대와 다르다고 경고할 수 있다. RWARE의 multi-agent API가 reward list를 반환하기 때문에 발생하는 알려진 경고이며, 이 경고 자체가 Expert 배송 실패의 원인은 아니다.

## 7. 현재 GitHub 작업 상태

- 저장소: https://github.com/spljh050330/rware-marl-capstone
- `main`에는 아직 Expert baseline이 병합되지 않았다.
- PR #1: https://github.com/spljh050330/rware-marl-capstone/pull/1
  - `feature/single-agent-expert-baseline` → `main`
  - BFS Expert, evaluator, 테스트 및 최초 20-episode 진단 CSV를 포함한다.
  - 목표 좌표 오류가 발견되어 아직 병합하지 않는다.
- PR #2: https://github.com/spljh050330/rware-marl-capstone/pull/2
  - `fix/expert-goal-coordinate-and-project-readme` → `feature/single-agent-expert-baseline`
  - PR #1의 feature branch에서 분기한 stacked PR이다.
  - 좌표 수정, 회귀 테스트, 평가 진단 지표, 기준 README 통합 및 오래된 프로젝트 Markdown 정리를 포함한다.
  - 로컬 검증을 마친 뒤 PR #2를 먼저 feature branch에 병합하고, 이어서 PR #1을 main에 병합한다.
- PR #3: https://github.com/spljh050330/rware-marl-capstone/pull/3
  - `diagnose/expert-post-delivery-unload` → `fix/expert-goal-coordinate-and-project-readme`
  - 배송 직후의 선반 좌표, 원래 집기 위치의 점유 상태, 적재 BFS 도달 가능성, 비고속도로 빈 칸 등을 출력하는 진단 스크립트만 추가한다.
  - Expert 동작 자체는 변경하지 않았다. PR #3은 진단 결과를 확보한 뒤 처리한다.
- PR #4: https://github.com/spljh050330/rware-marl-capstone/pull/4
  - `fix/expert-allow-carried-shelf-unload-cell` → `diagnose/expert-post-delivery-unload`
  - 운반 중인 선반이 현재 로봇 위치에 기록된 경우에도, 그 위치가 비고속도로이고 선반 ID가 현재 운반 선반과 일치하면 하역 후보로 인정한다.
  - 다른 정지 선반은 계속 장애물로 취급한다. 하역 회귀 테스트 2개를 추가했다.
  - Windows 로컬 테스트 및 평가 결과를 받은 뒤 PR #4부터 순서대로 병합한다.

기존 프로젝트 설명 Markdown 중 `README_sensor_range.md`, `docs/expert_baseline_design.md`는 이 기준 README에 내용을 통합하고 정리한다. 외부 라이브러리인 `robotic-warehouse/` 내부 README와 문서는 upstream 문서이므로 유지한다.

## 8. 현재 실험 결과와 다음 작업

### 8.1 하역 버그 수정 후 단일 로봇 기능 평가

사용자가 Windows 환경에서 PR #4 수정 브랜치의 테스트 및 평가를 실행했다.

```powershell
python -m unittest discover -s tests -v
python -m rware_marl.evaluation.evaluate_baselines --episodes 20 --seed 42
```

**검증 결과: 단위 테스트 11개 모두 통과.** Expert/Random 비교 평가의 콘솔 출력은 다음과 같다.

| 지표 | Expert | Random |
|---|---:|---:|
| 평균 배송 횟수 | 15.35 | 0.00 |
| 배송 성공 에피소드 비율 | 100% | 0% |
| 평균 스텝 | 500 | 500 |

평가 CSV `results/expert_baseline_tiny_1ag.csv`에는 seed 42~61의 20개 paired episode가 기록되어 있다. Expert는 모든 에피소드에서 0이 아닌 배송 횟수를 달성했고, 에피소드별 배송 횟수는 14~17회였다. Expert의 idle_ratio는 모든 행에서 0이며, no_reachable_request_steps도 0이다.

CSV의 phase_counts에서 모든 Expert 에피소드가 `to_shelf`, `pickup`, `to_goal`, `to_unload`, `unload` 단계를 반복하는 것이 확인된다. `unload_successes`도 에피소드별로 양수이며 대부분 배송 횟수와 같거나 1회 적다. 따라서 기존에 수백 스텝 동안 `unload_unreachable`에 고착되던 문제는 이번 평가에서 재현되지 않았다.

**판정:** 현재 확인 범위에서 Goal 좌표 오류와 배송 후 자기 선반 점유로 인한 하역 후보 누락 문제가 해결되었다. 단일 로봇 Expert가 집기→배송→하역→다음 작업으로 이어지는 반복 사이클을 수행한다.

주의:
- 20개 에피소드·연속 seed 42~61 결과이므로 통계적 일반화나 다른 레이아웃 성능을 주장하는 근거로는 부족하다.
- Random의 배송 0회는 이번 20개 표본의 결과다. Random이 일반적으로 배송할 수 없다는 뜻은 아니다.
- 두 정책 모두 평균 500 steps인 것은 최대 에피소드 길이까지 평가했다는 뜻이다.
- Gymnasium passive checker의 reward 타입 경고는 RWARE의 다중 에이전트 reward list 반환과 단일 scalar 기대 사이의 차이에서 발생한다. 현재 성능 문제의 원인으로 볼 근거가 없어 환경 코드를 변경하지 않는다.

### 8.2 하역 문제의 원인과 수정 내역

배송 직후에도 RWARE의 `agent.carrying_shelf`는 None으로 초기화되지 않는다. 운반 선반 객체의 좌표는 로봇과 함께 이동하며, grid 재계산 때 해당 선반 ID가 로봇 현재 칸의 shelf layer에 기록된다.

기존 `_unload_target()`은 모든 하역 후보의 shelf layer가 0이어야 한다고 검사했다. 따라서 로봇이 원래 집기 위치에 도착해도 자기 자신이 운반하는 선반 때문에 그 칸이 점유된 것으로 판정되어 후보에서 탈락했다.

PR #4에서 다음과 같이 수정했다.
- 비고속도로 후보 칸의 shelf ID가 0이면 후보로 인정한다.
- 현재 위치의 shelf ID가 현재 운반 중인 선반 ID와 일치하는 경우에도 후보로 인정한다.
- 다른 정지 선반 ID는 계속 거부한다.
- 두 조건을 각각 검증하는 회귀 테스트를 추가했다.

두 번째 회귀 테스트는 현재 칸에 다른 선반 ID가 있고, 다른 모든 칸을 고속도로로 설정해 대체 후보가 생기지 않도록 구성했다. 이를 통해 현재 칸의 다른 선반을 운반 중인 선반으로 오인하지 않는 조건을 분리해 검증한다.

### 8.3 다음 검증 단계: 100-episode paired evaluation

20회 평가는 기능 수정 확인에는 충분히 유용하지만, Expert의 평균 성능과 seed 변동성을 안정적으로 추정하기에는 작다. 다음은 **동일한 tiny 단일 로봇 환경에서 100개 seed를 평가**한다.

기존 20-episode CSV를 덮어쓰지 않도록 출력 파일을 별도로 지정한다.

```powershell
python -m rware_marl.evaluation.evaluate_baselines --episodes 100 --seed 42 --output results/expert_baseline_tiny_1ag_100ep.csv
```

이 명령은 seed 42~141을 사용하며, 각 seed에서 Expert와 Random을 모두 실행한다. 두 정책이 동일 seed의 환경 초기화를 공유하는 paired 비교 구조다. 현재 evaluator는 각 정책 실행에서 별도의 환경을 만들고 동일 seed로 reset하므로, 정책 간 환경 초기 조건을 맞춘다.

100회 결과에서 확인할 지표:
1. Expert 평균·표준편차·최솟값·최댓값 배송 횟수
2. Expert 배송 성공 에피소드 비율
3. Random 평균 배송 횟수와 성공률
4. Expert의 pickup_successes 및 unload_successes
5. Expert의 phase_counts에서 반복 사이클이 유지되는지
6. idle_ratio와 no_reachable_request_steps
7. 에피소드별 배송 횟수의 편차 및 이상치

현재 evaluator의 콘솔은 평균 배송 횟수·성공률·평균 스텝만 출력한다. 상세 통계는 CSV를 기준으로 산출한다. 100회 결과를 받은 뒤 필요한 경우 별도 집계 스크립트를 추가해 평균, 표준편차, 중앙값, 사분위수 및 신뢰구간을 계산한다. 결과를 확인하기 전에는 성능 기준을 임의로 통과/실패 판정하지 않는다.

### 8.4 하역 해결 후 진행 순서


1. 하역 성공 및 다음 요청 선반 재집기 확인
2. 20회 기능 평가 후 100~200회 이상, 복수 seed 평가
3. 배송 횟수/에피소드, 작업 사이클 완료율, 평균 배송당 스텝, 집기·하역 성공, 이동·대기 비율 측정
4. 단일 로봇 기준 정책 확정
5. 2대 로봇으로 확장하며 중복 할당, 충돌, 교착, 부하 분산 문제 분석
6. 이후 4·8·16대 및 레이아웃·통로·요청량 변화 실험
7. Expert/Random 기준이 확보된 뒤 PPO 구조를 재검토하고, 필요하면 Expert demonstration을 활용한 학습을 검토
8. 학습에 사용하지 않은 레이아웃으로 일반화 성능 평가

현재 단계에서는 PPO 대규모 재학습이나 다중 로봇 실험을 시작하지 않는다. 먼저 단일 로봇이 집기→배송→하역→다음 요청을 반복할 수 있어야 한다.

## 9. 새 ChatGPT 세션을 위한 작업 규칙

새 세션에서 GitHub connector를 사용할 수 있도록 연결한 후, 먼저 이 `README.md`와 현재 PR/브랜치의 실제 파일을 확인한다. 이 문서만 무비판적으로 믿지 말고, 이후 커밋·실험 결과가 문서보다 최신일 수 있으므로 GitHub의 최신 상태를 우선한다.

코드 변경 프로토콜:
1. 작업 전 main, 관련 feature branch, PR 상태와 대상 파일의 최신 내용을 확인한다.
2. main에 직접 쓰지 않는다. 작업 단위별 feature/fix 브랜치를 만들고 PR을 통해 반영한다. stacked PR이면 base branch를 명확히 한다.
3. 수정 전 원본 RWARE 코드를 확인하고, 좌표·배열 인덱스·Enum·reward 반환 구조를 검증한다.
4. 가능한 경우 회귀 테스트를 추가한다.
5. GitHub에 push한 사실과 로컬 Windows에서 실행 검증한 사실을 구분한다.
6. 실험 핵심 CSV/집계/설정을 `results/`에 저장하고, 원시 `logs/`와 모델 체크포인트는 기본적으로 추적하지 않는다.
7. 테스트 또는 실제 평가 결과가 확보되기 전에는 정상 완료·병합 가능이라고 단정하지 않는다.
8. PR을 병합할 때는 대상 브랜치, 테스트 결과, 최신 head commit을 다시 확인한다.

**현재 세션에서 이어받을 가장 중요한 작업은 Section 8의 단일 로봇 Expert 좌표 수정본 검증이다.**
