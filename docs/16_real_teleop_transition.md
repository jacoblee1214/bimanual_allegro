# 16. 시뮬레이션에서 실물 양팔+양손 텔레옵으로 단계적 전환 (2026-12-10)

- 작성: Antigravity (Gemini), 기준 커밋 `4679f7e` (`bimanual_allegro`, 2026-12-10)
- 입력 자료: 실물 기준선 `data/runs/t5` (2026-11-26), 오늘 최신 시뮬레이션 `data/runs/b7` (2026-12-10)
- 목적: 오늘(`4679f7e`까지) 시뮬레이션으로 검증한 개선 사항(`hand/retarget_node_ego.py` 엄지 가드, `hand.scaling: 1.65`, `--big` 분할 화면, `arm/xarm_bridge_node_v4.py` 손목 속도 분리, `config/teleop_center_rot_v3.yaml`)을 **실물 xArm7 양팔 + 실물 Allegro Hand V6 양손**으로 안전하게 올리기 위한 사전 점검 도구·실행 래퍼·단계별 통과 기준을 정리합니다.
- 이 문서는 다음 세션의 **Claude(총괄 에이전트)** 가 바로 이어서 검토·실행·커밋할 수 있도록 `AGENTS.md` 규칙(기존 파일 보존, 새 버전 파일 추가, IP·시리얼 미기재, 미커밋 상태 유지, 실물 구동 전 사용자 승인)을 지켜 작성했습니다.

---

## 1. 추가한 파일 (기존 파일·손 저장소·드라이버 미수정)

| 파일 | 역할 | 비고 |
|---|---|---|
| `tools/preflight_real.py` | **읽기 전용(비침습) 실물 사전 점검기** | 명령·토크 0건. 카메라 USB/yaw, xArm7 에러·`home_q` 거리·`y_range`, Allegro 손 포트 502 점유·펌웨어·좌/우 일치·**폴트 비트마스크(`0x0066`)**·**모터 온도(`0x0040`)**·엔코더, ROS 2 노드 충돌을 한 번에 점검하고 `--json` 저장(IP/시리얼 제외) |
| `tools/run_teleop_real_v3.sh` | **단계별 실물 실행 스크립트 (`v2` 보존)** | 기존 `launch/teleop_real_v2.launch.py` 를 그대로 호출. `--preflight`, `--stage 1..5`, 전체 제한값 배너(손목 속도·회전 한계·`hand_gap`·`scaling`), 센터 설정 시 엄격한 `home_q` 검사, 시작 전 손 폴트/온도 검사, 종료 후 `eval_retarget_run.py` 자동 실행 및 `summary.txt` 저장 추가 |
| `tests/test_preflight_real.py` | `preflight_real.py` 순수 단위 테스트 | 하드웨어·네트워크 없이 `.venv-vision` 과 `.venv-arm` 양쪽에서 통과 |
| `docs/16_real_teleop_transition.md` | 이 문서 | 단계별 실물 전환 절차, 통과 기준, Claude 인수인계 메모 |

---

## 2. 시뮬레이션(`b7`)에서 실물로 넘어갈 때 확인된 주의점

코드 감사와 기존 기록(`t5`, `b7`) 비교에서 실물 투입 전에 막아야 할 4가지를 확인해 `preflight_real.py` 와 `run_teleop_real_v3.sh` 에 반영했습니다.

1. **센터/회전 설정(`hand_gap` 포함)에서의 시작 자세 불일치 위험**
   - `run_teleop_real_v2.sh` 는 팔이 `READY` 자세이기만 하면 `home_arms.py` 를 건너뛰고 실행합니다.
   - 하지만 `teleop_center*.yaml` 은 양팔이 안쪽으로 모인 `home_q`(플랜지 `x=0.35, y=±0.29 m`)를 전제로 `--y-range` 와 `0.22 m` 간격을 적용합니다. `v3` 는 `hand_gap` 이 있는 설정에서는 반드시 해당 설정의 `home_q`(`±2°`)에서 시작하도록 요구하고, `90°` 이내면 `tools/home_arms.py` 이동을 제안합니다.
2. **손 하드웨어 폴트(`0x0066`)와 모터 온도 미점검**
   - 기존 `check_hand.py` 는 펌웨어·좌/우·관절 각도만 읽고 하드웨어 폴트 비트마스크(`0x0066`: Overload/Shock/Overheat/Voltage/CommErr/Fault)와 모터 온도(`0x0040..0x0053`)는 읽지 않습니다.
   - `preflight_real.py` 는 Modbus FC03 읽기만으로 위 레지스터를 함께 점검해, 이상이 있으면 토크를 켜기 전에 차단합니다.
3. **확인 배너의 손목 속도·회전 한계 누락**
   - `teleop_center_rot_v3.yaml` 은 `arm/xarm_bridge_node_v4.py` 를 띄워 손목 관절 5~7번을 `0.6 rad/s`(기존 `0.3 rad/s` 의 2배)까지, EEF 회전을 `±45°` 까지 허용합니다. `v3` 는 `'yes'` 입력 직전 이 값을 전부 출력합니다.
4. **설정별 `hand.scaling` 유무 차이**
   - `teleop_same_15cm.yaml`, `teleop_center_rot_v3.yaml`, `teleop_wave.yaml` 은 `hand.scaling: 1.65` 가 고정돼 있으나, `teleop_real.yaml`, `teleop_center.yaml`, `teleop_center_rot_v2.yaml` 에는 아직 `scaling` 이 없어 첫 5초 자동 측정으로 동작합니다. `preflight_real.py` 가 이를 `[WARN]` 으로 알려 줍니다.

---

## 3. 단계별 실물 전환 절차 (반드시 순서대로, 한 단계 통과 후 다음 단계)

> **안전 원칙**: 실물을 움직이는 명령(`--stage 2` 이상, `--enable`, `--arms real`, `--hands left|right|both`)은 **항상 사용자가 직접 터미널에서 실행**합니다. 비상정지(E-stop)를 손 닿는 곳에 두고, 시작 전 테이블과 손 주변을 비웁니다.

모든 명령은 `cd ~/bimanual_allegro` 에서 실행합니다.

### Stage 0 — 읽기 전용 사전 점검 (아무것도 움직이지 않음)
```bash
tools/run_teleop_real_v3.sh --preflight --config config/teleop_same_15cm.yaml --hands both
```
- **통과 기준**:
  - `[1] Camera`: `USB=3.x` (또는 `--no-depth` 사용 시 USB 2 허용)
  - `[2] xArm7`: 양팔 `err=0`, `AT_CONFIG_HOME` 또는 `HOMEABLE` (`max_travel <= 90 deg`)
  - `[3] Hands`: 양손 `OK`, `status=0x0000`, `maxT < 55C`, 포트 502 미점유
  - `[4] ROS 2`: 활성 `/(left|right)/` 노드 `0`개

### Stage 1 — 실물 팔 Dry Run + 가상 손 (모터 구동 없음, 전체 경로 리허설)
```bash
tools/run_teleop_real_v3.sh real_s1 --stage 1 --big
```
- 내부 설정: `--arms dry --hands mock --config config/teleop_same_15cm.yaml`
- **통과 기준 (`data/runs/real_s1/summary.txt`)**:
  - `wrist z` 중앙값 `0.35~0.60 m` (오늘 `b7` 은 `0.24~0.29 m` 로 다소 가까웠으므로 카메라 거리를 확보)
  - `depth` 비율 `>= 85%`, `outside the box` `0`건, `Traceback` `0`건
  - `thumb behind the hand` `0.0%`

### Stage 2 — 실물 양손만 구동 (팔은 Dry Run, 손가락 펴기/쥐기·엄지 가드 실물 확인)
```bash
tools/run_teleop_real_v3.sh real_s2 --stage 2 --big
```
- 내부 설정: `--arms dry --hands both --config config/teleop_same_15cm.yaml`
- **주의**: 드라이버 기동 순간 두 손의 손가락이 펴집니다(손 주변 비우기).
- **통과 기준**:
  - 양손이 실제로 펴기/쥐기/핀칭을 따라가고, 엄지가 손등 뒤로 꺾이지 않음(`thumb behind the hand 0.0%`)
  - `outside limits 0`, `hand meas-cmd` p95 확인(`t5` 기준 `32.8°` 이하인지 비교)
  - 종료 후 포트 `502` 잔존 연결 없음

### Stage 3 — 실물 양팔(1:1, 15 cm, 위치만, 0.3 rad/s) + 실물 양손
```bash
tools/run_teleop_real_v3.sh real_s3 --stage 3 --big
```
- 내부 설정: `--arms real --hands both --config config/teleop_same_15cm.yaml`
- 이 설정의 팔 추종은 `s5` 에서 실물 확인된 조합이며, 여기에 오늘 검증한 손 리타게팅(`scaling: 1.65`, 엄지 가드)과 `--big` 화면을 결합합니다.
- **통과 기준**:
  - `outside the box` `0`건, 컨트롤러 에러 `0`건
  - EEF 이동 `<= 150 mm`, 팔 추종 방향이 조작자 손과 일치
  - 종료 후 `tools/home_arms.py --config config/teleop_same_15cm.yaml` 로 복귀 거리 확인

### Stage 4 — 안쪽 센터 시작 + 손목 회전(`±45°`), 전 관절 `0.3 rad/s` (보수적 회전 첫 실물)
```bash
tools/run_teleop_real_v3.sh real_s4 --stage 4 --big
```
- 내부 설정: `--arms real --hands both --config config/teleop_center_rot_v2.yaml` (`xarm_bridge_node_v3.py`, 전 관절 `0.3 rad/s`, `hand_gap: 0.22 m`)
- 시작 전 팔이 센터 `home_q` 에 없으면 스크립트가 `tools/home_arms.py --config config/teleop_center_rot_v2.yaml --enable` 로 이동할지 묻습니다(최대 이동 약 `59°`, `10 deg/s`, 왼팔 먼저).
- **주의**: `hand_gap: 0.22 m` 은 실물 손 두 개를 나란히 두고 잰 값이 아닌 추정치입니다. 양손을 가운데로 모을 때 실제 간격을 눈으로 확인합니다.

### Stage 5 — 안쪽 센터 시작 + 손목 회전(`±45°`) + 손목 관절 5~7번 `0.6 rad/s` (`xarm_bridge_node_v4.py` 첫 실물)
```bash
tools/run_teleop_real_v3.sh real_s5 --stage 5 --big
```
- 내부 설정: `--arms real --hands both --config config/teleop_center_rot_v3.yaml` (`hand.scaling: 1.65`, `wrist_joint_speed: 0.6 rad/s`)
- Stage 4 가 부드럽고 손 간격·회전 방향이 맞을 때만 진행합니다.

### 작업 종료 후 홈 복귀
```bash
.venv-arm/bin/python tools/home_arms.py --config config/teleop_same_15cm.yaml          # 계획 확인
.venv-arm/bin/python tools/home_arms.py --config config/teleop_same_15cm.yaml --enable # 10 deg/s 복귀
```

---

## 4. 단위 테스트 검증 방법

```bash
cd ~/bimanual_allegro
.venv-vision/bin/python -m pytest tests/test_preflight_real.py -v
.venv-arm/bin/python -m pytest tests/test_preflight_real.py tests/test_bridge_wrist_speed.py -v
```

---

## 5. 가정한 것과 아직 실물에서 확인하지 못한 것 (Claude 인수인계)

1. **아직 실물에서 돌리지 않은 것**:
   - `tools/preflight_real.py` 의 라이브 네트워크 경로(현재 세션에서는 `AGENTS.md` 규칙에 따라 로봇/네트워크에 접속하지 않고 순수 단위 테스트만 실행했습니다).
   - `arm/xarm_bridge_node_v4.py` (`wrist_joint_speed: 0.6 rad/s`) 및 `config/teleop_center_rot_v3.yaml` 의 실물 팔 구동.
   - `hand_gap: 0.22 m` 의 실물 손 간 충돌 여유 (Stage 4 에서 실측 필요).
   - `hand/retarget_node_ego.py` (엄지 `-70°` 시드) + `scaling: 1.65` 의 실물 양손 구동 (특히 왼손 벌림/핀칭 반응).
2. **가정한 것**:
   - Allegro Hand V6 레지스터 맵은 `v6_spec.hpp` (`0x0000` 위치, `0x0040` 온도, `0x0066` 상태 비트마스크, `0x0070` 펌웨어/손 종류)를 따릅니다.
   - 모터 온도 경고 `55°C`, 차단 `65°C` 는 보수적 안전값으로 잡았습니다(`safety_utils.py` 는 `60°C / 70°C`).
3. **Claude 가 이어서 할 일**:
   - 위 새 파일 4개(`tools/preflight_real.py`, `tools/run_teleop_real_v3.sh`, `tests/test_preflight_real.py`, `docs/16_real_teleop_transition.md`)는 `AGENTS.md` 규칙에 따라 **커밋하지 않고** 두었습니다. 검토 후 커밋해 주세요.
   - 사용자가 Stage 0~5를 실행하면 각 단계의 `data/runs/<tag>/summary.txt` 와 `record.csv` 를 분석해 `docs/results/` 에 실물 결과 보고서를 남기면 됩니다.
   - Stage 4 에서 `teleop_center_rot_v2.yaml` 의 `hand.scaling` 자동 측정이 흔들리면, `teleop_center_rot_v3.yaml` 을 복제한 `0.3 rad/s` 버전(또는 `scaling: 1.65` 추가)으로 맞추면 됩니다.
