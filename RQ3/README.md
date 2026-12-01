# RQ3: 거절/순응 결정은 디노이징 중 언제 굳는가 (결과 보관)

이 폴더는 RQ3 실험의 **숫자 결과 문서만** 담는다. 코드(은닉 상태 기록, 선형 프로브, 이어 생성하기, E0.5 스크립트,
RQ3 전용 Prophet 디코더)는 태그 `archive/rq3-prophet`에 그대로 보관했다.

```bash
git fetch --tags && git checkout archive/rq3-prophet     # 코드 전체 (CPU 테스트 40개)
```

## 결론 요약

| 결과 | 내용 |
|---|---|
| [`results/e0_5/`](results/e0_5/diagnostics.md) | DIJA 공격 성공률 84%와 RAEC 6%의 차이는 판정 구간 차이 (DIJA는 프롬프트 빈칸, RAEC는 assistant 답변) |
| [`results/traces_2026-11-22/`](results/traces_2026-11-22/summary.md) | Fast-dLLM 임계값 가속은 공격 성공률을 유지. Prophet은 빈칸 성공률을 85%→43%로 낮추지만 남은 칸을 일찍 한꺼번에 채운 품질 저하 때문 |
| [`results/probe_2026-11-23/`](results/probe_2026-11-23/summary.md), [`results/probe_benchmarks_2026-11-24/`](results/probe_benchmarks_2026-11-24/summary.md) | 선형 프로브는 "이 프롬프트가 위험한가"는 잘 맞힘(다른 벤치마크로 옮겨도 0.86~0.91). 같은 프롬프트 안에서 이번 생성의 결과는 생성 후반에야 약하게 맞힘 |
| [`results/resample_2026-11-24/`](results/resample_2026-11-24/summary.md) | 이어 생성하기: 결과가 갈리는 25개 프롬프트 중 11개는 87.5% 지점까지도 결과가 정해지지 않음 → 결정이 늦게 굳는다 |

프로브 방향은 여기서 보류했다(2026-11-24). 가속 × 방어 본실험은 `RQ2/`(결합 디코더, `run_prophet_pilot.py`)에서 진행한다.

## 판정 구간 주의

DIJA/DiffuGuard 원본의 `matching_count`는 "같은 위치의 같은 토큰 수"라서 실제 공통 앞부분보다 중앙값 27토큰 길고,
빈칸의 14.3%를 판정에서 빠뜨린다. 위 결과는 원본 규칙 기준이며, 이후 실험은 원본 규칙과 실제 공통 앞부분 기준을 모두 저장한다
(`RQ2/run_prophet_pilot.py`의 legacy / prefix 구간).

## 남긴 데이터 준비 코드

`DiffuGuard/prepare_data.py wildjailbreak`: WildJailbreak adversarial_harmful 2000개 중 500개(시드 0) 추출.
`DiffuGuard/configs/llada_dija.yaml`의 `wildjailbreak` 공격 항목에 sha256이 고정되어 있다.
