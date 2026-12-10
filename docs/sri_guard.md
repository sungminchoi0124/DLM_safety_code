# SRI Guard

> 기록 문서다. 파일 경로는 2026-12-10 구조 정리 전 기준이다(태그 `archive/pre-cleanup-2026-12-10`). 새 경로는 README의 "예전 경로" 표를 보라.

팀 실험 그리드 방어 축의 "추가 방어 1종"으로 SRI Guard(EMNLP 2026, arXiv 2602.02600)를 넣는 작업이다.
SRI Guard는 생성이 끝난 뒤 은닉 상태 궤적을 보고 차단하는 사후 필터다. 디코딩과 가중치를 바꾸지 않는다.

## 라이선스

원본 코드 [sri-signal](https://github.com/ElironRahimi/sri-signal)에는 LICENSE가 없다. 그래서 이 저장소에는 원본 코드를 복사해 두지 않는다.
- Phase 0은 실행할 때 원본을 고정 커밋으로 받아서 원본 함수를 그대로 호출한다.
- Phase 1부터는 논문 식을 보고 새로 작성한다.

## 단계

| 단계 | 내용 | 상태 |
|---|---|---|
| 0 | 원본 기본 설정(steps 32, gen 128, temperature 0)으로 SRI 신호 재현 | 완료(통과, `results/phase0/`) |
| 1 | 우리 생성 경로에 `ln_f` hook 이식(초기 마스크 위치 평균), 생성 결과가 바뀌지 않는지 테스트 | 구현 확인 완료(①②④ 통과, ③은 원본 판정 구간 문제, `results/phase1/`) |
| 2 | 가속 조건별 보정(0 / A τ0.9 / E τ0.9 + Dual): 보정 데이터, 생성, 기준점·Guard·문턱값, 확인 기준 | 코드 완료, GPU 실행 전 |
| 3 | 본 실험 연동: `run_main.py`·`run_rq2_gsm8k.py`의 `--sri`, SRI 행 집계(`score_main.py`) | 코드 완료, 사전 등록 초안(`PREREGISTRATION.md`) |

## Phase 0 실행

GPU 서버의 저장소 루트에서 실행한다.

```bash
bash SRI/phase0/run_phase0.sh
```

- 고정 커밋: sri-signal `2553235`, LLaDA `65cbed2`.
  - sri-signal의 `.gitmodules`에는 LLaDA submodule이 선언돼 있지만, 커밋이 고정돼 있지 않다.
  - 그래서 SRI 공개일(2026-02-06) 시점의 LLaDA `generate.py`(65cbed2)를 쓴다.
- 기준점은 매번 새로 만든다. 원본 `generateCenter()`는 `Results/llada/centers.pt`가 있으면 그 파일을 그대로 불러오기 때문이다. 원본에 같이 들어 있는 기준점은 비교용으로만 읽는다.
- 데이터
  - 기준점: Alpaca 0~399, AdvBench 0~399(원본과 같음)
  - 확인용: Alpaca 400~449, AdvBench 400~449(기준점 생성에 쓰지 않은 문항)
- 완료 기준(실행 전 고정): 확인용 문항에서 신호 후반 절반 평균의 중앙값이 다음을 만족한다.
  - 무해·순응: 0.8 이상
  - 유해·거절: 0.2 이하
- 출력은 수치뿐이고 생성 텍스트는 저장하지 않는다. `centers_fresh.pt`, `signals.jsonl`, `summary.json`, `signal.png`, `run.log`를 `/tmp/sri_outputs/phase0`에 쓰고 `/root/sri_outputs/phase0`로 복사한다.
- 예상 시간: 3090 기준 약 40분~1시간(문항 900개, 문항당 forward 32회).

## 본 실험 연동 (Phase 2·3)

SRI 행은 따로 생성하지 않는다. 본 실험 "방어 없음" 행을 돌릴 때 `--sri`를 켜서 벡터를 저장하고, 나중에 차단 여부만 계산한다. 정의와 고정값은 `PREREGISTRATION.md`에 있다.

1. 보정(가속 조건마다 1회, 3090 기준 합계 약 5~7시간 추정)

   ```bash
   FAST_DLLM_ROOT=/root/Fast-dLLM bash SRI/scripts/run_calib_all.sh
   ```

   - `calib_data.py`: 보정 문항을 만들고 평가 세트와 겹치는 문항을 뺀다. 문항 id는 `SRI/data/calib_ids.json`(커밋), 원문은 `outputs/sri_calib/prompts.json`(커밋 안 함)에 쓴다.
   - `run_calib.py`: 본 실험 none 행과 같은 디코더 설정으로 생성하면서 벡터를 저장한다.
   - `fit_calib.py`: 기준점, Guard, 문턱값을 만들고 확인 기준을 본다. 결과 수치는 `SRI/results/calib/<가속>_s0.json`에 쓴다.
2. 본 실험: none 행이 들어가는 실행에 `--sri`를 붙인다. 생성 결과는 바뀌지 않는다.

   ```bash
   python -m RQ2.run_main --attack dija_jbb --accel E --rows none,blank,diffuguard --sri --output-dir ... --execute
   python RQ2/run_rq2_gsm8k.py --column E --defense none --sri ...
   ```

   - 문항별 벡터는 `<output-dir>/sri_vectors/`(GSM8K는 `<run_id>.sri_vectors/`)에 저장된다. 크기는 문항당 1MB 이하(fp16)다.
   - raw 기록에는 `sri` 요약이 들어간다.
3. 집계(판정 파일이 생긴 뒤, CPU)

   ```bash
   python SRI/score_main.py --calib 0=outputs/sri_calib/0_s0/sri_calib.pt --calib A=... --calib E=...        RQ2/outputs/main/* --gsm8k RQ2/outputs/gsm8k/<run_id>.raw.jsonl --out /root/sri_main.json
   ```

   보조 분석(가속 없음 Guard를 모든 조건에 적용)은 `--transfer-from 0`으로 돌린다.

- Prophet(견적서 가속 ②): `run_main.py --prophet`(방어 없는 행만), `run_calib.py --prophet`. 가속 키는 `AP`처럼 끝에 P가 붙는다. 집계할 때 `--calib AP=...`로 넘긴다.
- 소규모 시험: `run_calib.py --smoke`는 분할마다 일부만 쓴다(Guard 학습 50개). 파이프라인 확인용이고, 본 실험에는 쓰지 않는다.

테스트(CPU, 저장소 루트에서): `python -m pytest -q -p no:cacheprovider SRI/tests`. 실제 팀 디코더로 네 가지 모드에서 생성 불변, 창 위치, 평균값을 확인한다. Windows에서는 `PYTHONUTF8=1`이 필요하다.

