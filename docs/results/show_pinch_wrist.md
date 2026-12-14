# 시연용 손끝 보정과 손목 회전 재생 검증

2026-12-10 · 작성 Codex (GPT-6)

실물 양팔 추종 때 기록한 `show_follow_real_20261210_163632_302403/record.csv`의 양손 랜드마크를 새 필터와 같은 설정으로 두 번 풀었다. 한쪽에서는 왼손 핀칭 보정을 껐다. 사람 엄지·검지 끝 거리가 25 mm 미만인 프레임에서, 로봇 모델의 손끝 중심 거리에서 접촉 시 중심 거리를 빼서 패드 간격을 구했다. 필터와 관절 한계는 두 조건에서 같다.

| 손 | 핀칭 프레임 | 보정 전 모델 간격 중앙값 | 보정 후 모델 간격 중앙값 |
|---|---:|---:|---:|
| 왼손 | 110 | 2.36 mm | 1.25 mm |
| 오른손 | 106 | 1.52 mm | 1.52 mm |

`ego_turns2`의 손목 회전 및 쥐기 영상을 가상 로봇에 재생하고, 팔 관절 명령을 순기구학으로 변환해 시작 자세로부터의 최대 변화를 측정했다.

| 손 | 손목 회전 모드에서 팔 끝 최대 회전 | 팔 끝 최대 이동 |
|---|---:|---:|
| 왼손 | 19.26° | 150.00 mm |
| 오른손 | 26.73° | 150.00 mm |

재현은 저장소 루트에서 다음과 같이 한다. 녹화와 측정 JSON은 이 장비의 로컬 자료다.

```bash
source /opt/ros/jazzy/setup.bash
~/allegro_vision_teleop/.venv-retarget/bin/python tools/eval_show_pinch.py data/runs/show_follow_real_20261210_163632_302403/record.csv
tools/run_clip_sim_v2.sh wrist_repeat_$(date +%s) data/clips/ego_turns2 --config config/show_wrist.yaml --duration 55
.venv-arm/bin/python tools/analyze_eef_rotation.py data/runs/wrist_bound_164746/record.csv
```

원자료는 `data/results/show_pinch_follow.json`, `data/results/show_wrist_replay.json` 및 위 실행의 CSV다. 재생 스케줄에 따라 프레임 수와 최대 회전이 달라질 수 있다. 패드 간격은 모델값이며 실물의 접촉력, 왼손 엔코더 정체 원인, 180° 뒤집기 성공률은 이 실험에서 측정하지 않았다.

개별 구간도 각각 앞의 연속된 준비용 90프레임을 포함해 같은 설정에서 재생했다. 시작 자세 기준 최대 회전은 꺾기 구간(좌/우) 44.4° / 42.9°, 뒤집기 구간 33.4° / 39.8°였다. 이 값은 팔 끝의 전체 회전 크기다. 사람의 특정 축과 일치하는 정도는 별도 측정이 필요하다. 실행 CSV 경로와 결과는 `data/results/show_wrist_phases.json`에 있다.
