# RWARE 다중 물류 로봇 강화학습 프로젝트

## 1. 프로젝트 목적

**가제:** 강화학습 기반 다중 물류 로봇의 협력적 작업 수행 및 이동 경로 최적화 시스템 개발  
**영문:** Development of a Reinforcement Learning-Based Cooperative Task Execution and Path Optimization System for Multi-Robot Warehouses

RWARE(Robotic Warehouse) 시뮬레이터에서 물류 로봇이 요청된 선반을 집어 배송 지점으로 운반하는 작업을 수행하도록 하고, 강화학습 정책과 규칙 기반 정책을 비교·분석한다.

주요 연구 질문은 다음과 같다.

- 로봇 수, 창고 레이아웃, 통로 구조 및 요청량이 처리량·작업 효율·혼잡에 어떤 영향을 주는가?
- 여러 로봇이 작업을 분담할 때 중복 할당, 충돌, 교착 및 부하 불균형을 어떻게 줄일 수 있는가?
- PPO 기반 공유 정책은 규칙 기반 기준 정책과 비교해 어떤 장단점을 보이는가?
- 학습에 사용하지 않은 레이아웃에서도 성능을 유지할 수 있는가?

현재는 시뮬레이터 기반 실험과 재현 가능한 평가 체계에 집중한다. 실제 물리 로봇 제작과 고품질 3D 시뮬레이션은 범위에 포함하지 않는다. 일반화 성능은 아직 검증된 결과가 아니라 후속 실험 목표다.

## 2. 개발 환경 및 저장소 운영

- 저장소: https://github.com/spljh050330/rware-marl-capstone
- 운영체제: Windows
- Python 가상환경: `rl_env` (IDE 콘솔에서 프로젝트 루트와 가상환경이 이미 설정됨)
- PyTorch: CPU 전용 `2.15.0+cpu`; CUDA 사용 불가
- RWARE 원본: `robotic-warehouse/`에 clone 및 editable 설치
- `models/`, `logs/`: 체크포인트와 원시 로그를 저장하며 Git 추적 대상에서 제외
- `results/`: 핵심 실험 CSV, 집계 결과 및 재현에 필요한 결과 파일을 추적

새 세션이나 작업에서는 README 내용만 신뢰하지 말고 GitHub의 최신 브랜치·PR·파일 상태를 먼저 확인한다. GitHub에 코드가 반영된 사실과 사용자의 Windows 환경에서 테스트된 사실을 구분한다.

## 3. 코드 구성

현재 확인된 주요 파일:

```text
rware-marl-capstone/
├── README.md
├── rware_marl/
│   ├── baselines/
│   │   ├── path_planner.py
│   │   └── expert_policy.py
│   └── evaluation/
│       ├── evaluate_baselines.py
│       └── diagnose_expert_unload.py
├── tests/
│   └── test_expert_policy.py
├── results/
│   ├── expert_baseline_tiny_1ag.csv
│   └── diagnostics/
├── robotic-warehouse/
├── ppo_model.py
├── train_ppo.py
├── evaluate_ppo.py
├── rware_reward_shaping.py
├── train_ppo_shaped.py
├── evaluate_ppo_shaped.py
├── train_ppo_sensor.py
└── evaluate_ppo_sensor.py
```

위 목록은 핵심 파일을 나타내며 저장소 전체 파일 목록은 아니다. 새 기능은 패키지 구조에 추가하고 기존 스크립트는 import와 실행 경로를 확인하면서 점진적으로 정리한다. `robotic-warehouse/` 내부 문서는 외부 RWARE 프로젝트 문서이므로 프로젝트 README와 혼동하거나 임의로 삭제하지 않는다.

## 4. RWARE 구현 시 주의할 환경 특성

- 행동은 `NOOP`, `FORWARD`, `LEFT`, `RIGHT`, `TOGGLE_LOAD`의 5개다.
- RWARE `Action`은 일반 Python `Enum`이다. 정책은 `Action` 멤버를 반환한다.
- `base.goals` 좌표는 `(x, y)`이고 NumPy grid는 `grid[y, x]`로 접근한다.
- 미적재 로봇은 선반 칸으로 이동할 수 있지만, 적재 로봇은 다른 정지 선반이 있는 칸으로 이동할 수 없다.
- 요청 선반을 Goal로 운반하면 배송이 자동 처리된다. 다만 배송 직후에도 로봇은 선반을 계속 들고 있으므로, 다음 작업 전에 비고속도로 칸에서 하역해야 한다.
- `GLOBAL` 보상은 요청 선반 배송 시 모든 로봇에 팀 보상을 준다. `INDIVIDUAL`은 배송한 로봇에 개별 보상을 주며, `TWO_STAGE`는 배송과 후속 하역에 각각 0.5를 준다.
- 로봇 수 비교에서는 `request_queue_size`와 `max_steps` 등 다른 조건을 명시적으로 고정해야 한다.
- `sensor_range=1`의 flattened observation 차원은 71이며, 일반식은 `8 + 7 × (2 × sensor_range + 1)^2`다.

이 항목들은 과거 구현 오류를 반복하지 않기 위한 간단한 참조다. 현재 작업에서 별도 문제가 재현되지 않는 한 이전 디버깅 절차를 다시 수행할 필요는 없다.

## 5. 현재 기준 정책

### 5.1 BFS Expert

`rware_marl/baselines/path_planner.py`는 BFS 경로 탐색과 RWARE 행동 변환을 담당한다. `expert_policy.py`는 요청 선반 선택, 접근, 집기, Goal 배송, 배송 후 하역을 반복한다.

중요한 비교 조건: 현재 Expert는 `env.unwrapped`의 요청 큐·선반 위치·Goal·로봇 상태를 직접 읽는다. 따라서 전체 시뮬레이터 상태를 활용하는 **oracle-style simulator baseline**이다. 로컬 관측만 사용하는 PPO와 정보 접근 조건이 다르므로, 두 정책의 성능 비교에서는 이 차이를 명시해야 한다. Expert 결과를 PPO와 동일한 정보 조건의 공정한 경쟁 결과로 해석해서는 안 된다.

### 5.2 단일 로봇 평가 설정

| 항목 | 설정 |
|---|---|
| 환경 | `rware-tiny-1ag-v2` |
| 로봇 수 | 1 |
| 요청 큐 크기 | 1 |
| 보상 | GLOBAL |
| 최대 에피소드 길이 | 500 steps |
| 비교 정책 | BFS Expert, Random |
| 평가 seed | 42–141 (100개) |

각 seed에서 두 정책을 같은 seed로 초기화한 별도 환경에서 실행하는 paired 평가다.

### 5.3 최신 100-episode 결과

사용자가 Windows에서 다음 명령을 실행했고, 단위 테스트 11개가 모두 통과했다.

```powershell
python -m unittest discover -s tests -v
python -m rware_marl.evaluation.evaluate_baselines --episodes 100 --seed 42 --output results/expert_baseline_tiny_1ag_100ep.csv
```

콘솔 결과:

```text
expert: mean_deliveries=14.900, success_rate=100.0%, mean_steps=500.0
random: mean_deliveries=0.000, success_rate=0.0%, mean_steps=500.0
```

배송 횟수 통계:

| 지표 | Expert | Random |
|---|---:|---:|
| 에피소드 수 | 100 | 100 |
| 평균 배송 수 | **14.900** | **0.000** |
| 표본 표준편차 | 0.948 | 0.000 |
| 중앙값 | 15 | 0 |
| 최솟값–최댓값 | 13–17 | 0–0 |
| 25–75 백분위수 | 14–16 | 0–0 |
| 배송 성공 에피소드 비율* | **100%** | **0%** |
| 평균 pickup 성공 | 15.28 | 6.97 |
| 평균 unload 성공 | 14.55 | 6.14 |
| 평균 position changes | 355.03 | 70.36 |
| 평균 idle ratio | 0.000 | 0.202 |
| no-reachable-request step 합계 | 0 | 0 |

집계 파일: \`results/expert_baseline_tiny_1ag_100ep_summary.csv\`. 에피소드별 원시 CSV는 사용자의 로컬 \`results/expert_baseline_tiny_1ag_100ep.csv\`에 있으며, 현재 PR 브랜치에는 집계 파일만 추가했다. 원시 CSV를 저장소에 보존하려면 아래 원격 동기화 절차를 거친 뒤 로컬 파일을 추가·push한다.

* 배송 성공 에피소드는 해당 에피소드에서 배송이 1회 이상 발생한 경우로 정의한다. 이는 요청 큐 전체 처리 또는 에피소드 내 모든 작업의 완수를 뜻하지 않는다.

Expert 배송 수 분포: 13회 6개, 14회 28개, 15회 40개, 16회 22개, 17회 4개. 평균 배송 수의 95% t 신뢰구간은 약 14.712–15.088이다. 이 구간은 해당 100개 seed 표본을 바탕으로 한 평균 추정치이며, 다른 레이아웃·로봇 수로 일반화되는 구간이 아니다.

해석:

- 100개 seed 모두에서 Expert가 배송을 수행했고, 배송 수는 13~17회 범위였다.
- Expert의 idle ratio와 no-reachable-request steps는 모두 0이다. pickup·delivery·unload 단계가 반복되어 단일 로봇 작업 사이클이 안정적으로 작동하는 것을 확인했다.
- 평균 pickup 수(15.28)가 delivery 수(14.90)보다 크고 unload 수(14.55)가 delivery 수보다 작은 것은 에피소드 종료 시점에 집기 또는 배송 후 하역이 완료되지 않은 작업이 남을 수 있기 때문이다. 배송 수와 하역 수를 같은 지표로 취급하지 않는다.
- Random은 이번 100개 seed에서 배송이 없었지만, 일부 seed에서는 선반 집기와 하역을 수행했다. 따라서 이 결과는 해당 환경·설정·seed 범위에서 Random이 배송을 달성하지 못했다는 뜻이지, Random의 배송 가능성이 일반적으로 0이라는 증명은 아니다.
- 두 정책의 평균 steps가 500인 것은 두 정책 모두 설정된 최대 에피소드 길이까지 실행되었기 때문이다.

**현재 판정:** 단일 로봇 Tiny 환경에서 Expert의 반복적인 집기→배송→하역 사이클이 검증되었다. 이는 규칙 기반 기준 정책을 다음 다중 로봇 단계로 확장할 수 있는 근거다. 다른 레이아웃이나 다중 로봇에서도 같은 성능이 유지된다는 의미는 아니다.

Gymnasium passive checker가 RWARE의 리스트형 multi-agent reward를 단일 scalar reward와 다르다고 경고할 수 있다. 이번 평가를 중단시키지 않은 API 호환 경고이며, 현재 Expert 결과의 실패 원인으로 볼 근거는 없다.

## 6. PPO 실험에서 확인한 점

초기 Parameter Sharing PPO는 로봇별 local observation을 입력으로 받는 공유 Actor-Critic이다. 중앙집중식 critic을 사용하지 않으므로 MAPPO가 아니다. 기본 PPO, potential-based reward shaping, sensor-range sweep에서 PPO가 Random보다 안정적으로 나은 성능을 보이지 못했다.

현재 결론은 기존 구현·관측·보상·학습 예산 조합에서 정책 학습이 충분하지 않았다는 것이다. PPO 자체가 RWARE에 부적합하다고 단정하지 않는다. 단일·다중 로봇 기준 정책과 평가 지표를 확립한 뒤 PPO를 재설계한다. 필요하면 Expert demonstration 기반 Behavior Cloning 또는 task-aware observation/architecture를 별도 가설로 검증한다.

## 7. 현재 작업 상태와 다음 단계

### 현재 상태

- 단일 로봇 Tiny Expert: 11개 단위 테스트 통과, 100-episode 평가 완료.
- 하역 후보 판정 오류: 수정 및 회귀 테스트 통과. 상세한 과거 진단 과정은 현재 작업의 전제 조건이 아니므로 반복하지 않는다.
- PR #4: Expert 하역 수정 및 테스트가 포함된 stacked PR. 아직 병합되지 않았다.
- 100-episode 원시 CSV는 로컬에서 생성·검토한 결과다. 저장소에 추가할 때는 현재 PR 브랜치의 최신 원격 커밋을 먼저 동기화해야 한다.

### 바로 다음 작업

1. **2대 로봇 Expert baseline 설계 및 구현.**
   - 두 로봇이 동일 요청 선반으로 중복 이동하지 않도록 작업 할당을 명시한다.
   - 요청 선반과 로봇 사이의 거리만으로 단순 할당하지 말고, 적재 여부·Goal 접근 비용·하역 비용·현재 작업 상태를 고려한다.
   - 동시 이동, 통로 점유, 교착 및 충돌로 인한 이동 취소를 측정한다.
   - 각 로봇이 개별적으로 상태를 관리하되, oracle baseline의 중앙 작업 할당 로직을 분리해 테스트할 수 있게 한다.
2. 2대 로봇 환경에서 request queue size와 최대 스텝을 고정하고, Expert와 Random을 동일 seed로 평가한다.
3. 총 배송량뿐 아니라 로봇별 배송 수, 작업 완료율, 중복 할당, 충돌/대기, idle ratio, 이동량, 작업 사이클 시간을 기록한다.
4. 2대 로봇의 기준 정책을 검증한 뒤 4·8대 등으로 확장한다.
5. 이후 레이아웃·통로·요청량 변화 실험과 PPO 재설계를 진행한다.

### 실험 설계상 주의

- 로봇 수만 바꾸는 실험에서는 요청 큐 크기, 최대 스텝, 레이아웃, 보상 유형 등 나머지 조건을 고정하거나 변경 이유를 명시한다.
- 처리량(episode deliveries), 작업 성공률, 작업 사이클 완료율, 이동 효율, 대기·혼잡 지표를 구분한다.
- Expert는 oracle baseline, Random은 단순 기준선이다. 두 기준선만으로 강화학습 정책의 모든 장단점을 설명할 수 없으므로, 이후 비교 정책의 정보 접근 조건과 계산 비용도 명시한다.
- 결과는 평균만 보고하지 말고 seed별 분포와 표준편차를 함께 보존한다.

## 8. Git 작업 규칙

1. 작업 전 관련 브랜치와 PR의 최신 head/base를 확인한다.
2. `main`에 직접 수정하지 않는다. 작업별 브랜치와 PR을 사용하며 stacked PR의 base 관계를 유지한다.
3. 기존 브랜치에 GitHub 웹/API를 통해 새 커밋이 추가되었을 수 있으므로, 로컬 push 전에 반드시 `git fetch origin`으로 원격 상태를 갱신한다.
4. 로컬 변경을 보존한 상태에서 원격 변경을 통합한다. `git push --force`로 원격 커밋을 덮어쓰지 않는다.
5. 코드 변경에는 가능한 한 회귀 테스트를 추가하고, Windows 실행 결과와 GitHub 반영 여부를 별도로 기록한다.
6. 실험 CSV와 집계 결과는 `results/`에 추적하고, 모델 체크포인트·대량 원시 로그는 기본적으로 추적하지 않는다.
7. PR 병합은 최신 head/base와 테스트 결과를 확인한 뒤 진행한다. stacked PR은 하위 PR부터 순서대로 처리한다.

**새 세션에서 가장 먼저 할 일:** GitHub의 현재 PR/브랜치 상태와 이 README를 확인한 뒤, 단일 로봇 기준 정책을 2대 로봇용 작업 할당·충돌 처리 구조로 확장한다.
