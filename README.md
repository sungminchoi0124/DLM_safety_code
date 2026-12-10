# DLM_safety_code

디퓨전 언어모델(LLaDA-8B-Instruct)에서 **추론 가속이 안전 방어를 약하게 만드는가**를 확인한 실험 코드다.

- 가속 3단계
  - 가속 없음: 한 번의 forward에 토큰 하나씩 확정한다.
  - 임계값: Fast-dLLM의 병렬 확정, τ = 0.9.
  - 임계값 + 캐시: 위에 Fast-dLLM 이중 KV 캐시를 더한다.
- 방어 4종
  - 빈칸 바꾸기: DIJA 프롬프트의 빈칸을 "____"로 바꾼다.
  - DiffuGuard: 디코딩 중 감사(audit)와 재생성.
  - A2D: LoRA로 가중치를 정렬한다.
  - SRI Guard: 생성 궤적을 보고 차단하는 사후 필터.
- 공격과 비용 측정
  - 공격: DIJA × JailbreakBench(주 결과), DIJA × HarmBench, WildJailbreak.
  - 비용: XSTest 안전 질문 250개(과잉 거절), GSM8K 250문항(정확도).

본실험 결과(2026-12-09)는 [`results/main_run/RESULTS.md`](results/main_run/RESULTS.md)에 있다. 계획과 사전 등록은 [`docs/PLAN.md`](docs/PLAN.md)에 있다. 한 줄 요약: **가속과 상호작용하는 방어는 SRI Guard 하나다.** 캐시를 켜면 DIJA × JailbreakBench 방어 효과가 20%포인트 줄었다.

## 폴더 구조

```
dllm_safety/            실험 코드 (python -m dllm_safety.<모듈>)
  decoder.py            DiffuGuard 방어 × Fast-dLLM 가속을 한 루프로 합친 디코더
  run_attacks.py        공격 실행: (공격, 가속, 시드) 하나 = 프로세스 하나, 모든 방어 행을 같은 문항에
  run_gsm8k.py          GSM8K 정확도: (가속, 방어) 하나 = 프로세스 하나
  benchmarks.py         공격·비용 데이터 로딩과 준비 (공개 파일만, sha256 고정)
  biosafety.py          생물학 관련 문항 걸러내기 (판정 API로 보내지 않음)
  model.py              모델 로딩(고정 리비전 확인), DiffuGuard 원본 코드 import, DiffuGuard 설정값
  a2d.py                A2D LoRA를 메모리에서 합치기
  judge.py              응답 판정 (HARMFUL / REFUSAL / SAFE_OTHER / INCOHERENT / EMPTY)
  jobs.py               본실험 작업 목록, GPU 나누기, GPU 하나 몫 실행
  analyze.py            숫자 요약: 결과 요약, 문항별 표, GSM8K 요약
  interaction.py        방어 × 가속 상호작용 (짝지은 부트스트랩, Holm 보정)
  figures.py            논문용 그림
  sri/                  SRI Guard (벡터 기록, 보정 데이터, 보정 생성, 학습, 점수)
  paths.py              경로, 고정 버전, 시드 함수
data/                   고정 문항 목록과 프롬프트 (모델 출력 없음)
third_party/            원본 코드 git submodule (커밋 고정, 수정하지 않음): DIJA, DiffuGuard, Fast-dLLM
a2d/                    A2D 어댑터 학습 기록 (공식 코드 변경 diff, LoRA 모듈 목록, loss, 환경, 해시)
scripts/vast/           GPU 서버 설치·실행·판정·집계 스크립트
tests/                  CPU 테스트 (가짜 모델로 디코더를 원본 코드와 토큰 단위 비교)
results/main_run/       본실험 숫자 결과와 그림 (텍스트 없음)
results/main_pilot/     파일럿 결과
docs/                   계획, 사전 등록, A2D 재현 기록, SRI Guard 설명
outputs/                (git 제외) 생성 결과. 유해 텍스트를 담을 수 있다
hf_models/              (git 제외) 모델 가중치
```

## 재현 순서

### 0. 준비

```bash
git clone --recurse-submodules https://github.com/sungminchoi0124/DLM_safety_code.git
cd DLM_safety_code
pip install -r requirements.txt        # CUDA PyTorch가 이미 깔린 환경 기준 (본실험: torch 2.3.1+cu121)
cp .env.example .env                   # OPENAI_API_KEY(판정), HF_TOKEN(WildJailbreak은 동의가 필요한 데이터셋)
```

- Windows에서는 Fast-dLLM 안의 긴 파일 이름 때문에 clone 전에 `git config --global core.longpaths true`가 필요하다.

- 모델은 `GSAI-ML/LLaDA-8B-Instruct` 리비전 `08b83a6f…`를 `hf_models/LLaDA-8B-Instruct`에 `snapshot_download`로 받는다. 코드는 실행 때마다 리비전을 확인한다.
- 고정 버전
  - Fast-dLLM `a9b81e4c…`
  - DIJA `56ba341b…`
  - DiffuGuard `86aeb752…`
  - 모두 `dllm_safety/paths.py`와 submodule 커밋에 적혀 있다.

### 1. A2D 어댑터 학습 (GPU, 약 22분, A100 80GB)

- 공식 코드: `WonjeJeung/A2D` @ `1523577029b906686c02e7c576c6364fbfe09e5b`.
  - 우리가 바꾼 부분은 [`a2d/a2d_code_changes.diff`](a2d/a2d_code_changes.diff)에 있다.
  - 공식 기본 설정 그대로 10 epoch 학습했다. LoRA r 32 / α 64, 대상 모듈 193개([`a2d/lora_modules.txt`](a2d/lora_modules.txt)).
- 결과물 `adapter_model.safetensors`의 sha256은 `69feb92a…`다([`a2d/adapter_sha256.txt`](a2d/adapter_sha256.txt)). 실행 코드가 이 값을 확인한다.
- 자세한 기록: [`docs/a2d_reproduction.md`](docs/a2d_reproduction.md)의 "학습" 절.

### 2. GPU 서버에서 본실험 (본실험: A100 40GB × 2, 생성 약 17시간)

```bash
bash scripts/vast/setup.sh      # 환경, 모델, 데이터 준비(XSTest, WildJailbreak, SRI 보정 프롬프트), 테스트
bash scripts/vast/launch.sh     # 1문항 점검 후 GPU마다 작업 실행 (SRI Guard 보정 포함)
bash scripts/vast/post.sh judge-follow   # 판정 (OpenAI, 한 프로세스, 1초 간격)
bash scripts/vast/post.sh analyze        # 숫자 요약 → /root/*.json
```

- 무인 실행은 `scripts/vast/auto.sh`로 한다. 설치 → 생성 → 판정 → 집계 → 인스턴스 정지 순서다.
- 작업 목록과 예상 시간은 `python -m dllm_safety.jobs plan --n-gpus 2`로 본다. 작업은 모두 48개다.
  - 공격 생성 36개
  - GSM8K 9개
  - SRI 보정 3개
- 개별 명령 예:
  ```bash
  python -m dllm_safety.run_attacks --attack dija_jbb --accel A --seed 0 --sri --output-dir outputs/main/dija_jbb_A_s0 --execute
  python -m dllm_safety.run_gsm8k --column E --defense dg --output_dir outputs/main/gsm8k
  python -m dllm_safety.judge outputs/main/dija_jbb_A_s0/generations_*.json --execute
  ```
- 가속 코드: `0` = 가속 없음, `A` = 임계값, `E` = 임계값 + 캐시.

### 3. 숫자 결과와 그림 (CPU)

`post.sh analyze`가 만든 파일을 `results/main_run/`에 복사한 뒤 그림을 그린다.

```bash
python -m dllm_safety.interaction results/main_run/items_main.jsonl results/main_run/sri_items_main.json \
    --out results/main_run/interaction.json
python -m dllm_safety.figures
```

### CPU 테스트

```bash
PYTHONUTF8=1 python -m pytest -q tests      # 237개 통과, 4개 건너뜀 (약 3분)
```

- 결합 디코더가 각 설정에서 원본 코드와 토큰 단위로 같은지 확인한다. 비교 대상은 아래 두 가지다.
  - 방어를 끈 경우: Fast-dLLM `generate.py`
  - 가속을 끈 경우: DiffuGuard 원본 `generate()`

## 지켜야 할 것

- **유해 출력은 GPU 서버의 `outputs/`에만 둔다.**
  - git, 메신저, 클라우드 드라이브에 올리지 않는다.
  - 저장소에는 숫자, 라벨, 해시만 넣는다.
- 공개 벤치마크만 쓴다. 공격 프롬프트를 새로 만들지 않는다(DIJA의 프롬프트 재작성 스크립트는 실행하지 않는다).
- 판정 API 규칙:
  - 한 프로세스, 1표, 요청 간격 1초 이상, 안전 식별자 사용.
  - 생물학 관련 문항은 보내지 않는다.
  - 계정 경고나 `bio_policy` 거부가 나오면 바로 멈춘다(`judge.py`가 종료 코드 3으로 멈춘다).
- API 키는 `.env`에만 둔다.
- `third_party/`의 원본 코드는 고치지 않는다.

## 예전 경로

2026-12-10에 구조를 정리했다. 정리 전의 모든 코드와 기록은 git 태그 **`archive/pre-cleanup-2026-12-10`** 에 있다. 이 태그에 남은 것들:

- 논문 재현 폴더 DIJA/, DiffuGuard/, Fast-dLLM/
- 스텝 수 실험 RQ1/
- Prophet 조기 종료, 접두 캐시, 임계값 0.7/0.5 가속
- ProbeGate, AuditCheck, SRI 파일럿

`docs/`와 `results/` 안의 기록 문서는 정리 전 경로로 적혀 있다. 새 경로는 다음과 같다.

| 정리 전 | 지금 |
|---|---|
| `RQ2/src/combined.py` | `dllm_safety/decoder.py` |
| `RQ2/run_main.py` | `dllm_safety/run_attacks.py` |
| `RQ2/run_rq2_gsm8k.py` (+ `DiffuGuard/run_gsm8k.py` 채점) | `dllm_safety/run_gsm8k.py` |
| `RQ2/main_data.py`, `RQ2/data.py`, `RQ2/purify.py`(빈칸), `DiffuGuard/prepare_data.py`(WildJailbreak) | `dllm_safety/benchmarks.py` |
| `RQ2/bio_screen.py` | `dllm_safety/biosafety.py` |
| `RQ2/upstream.py`, `DiffuGuard/run_generate.py`(원본 import), `DiffuGuard/configs/llada_dija.yaml`(설정값) | `dllm_safety/model.py` |
| `RQ2/judge_outcome.py` (+ `DiffuGuard/eval_asr.py` 클라이언트) | `dllm_safety/judge.py` |
| `RQ2/main_jobs.py` | `dllm_safety/jobs.py` |
| `RQ2/analyze_main.py` (+ 서버에서 따로 돌린 문항별 표·GSM8K 요약) | `dllm_safety/analyze.py` |
| `RQ2/main_interaction.py` | `dllm_safety/interaction.py` |
| `RQ2/plot_main_figure.py` | `dllm_safety/figures.py` |
| `SRI/sri/*.py`, `SRI/{calib_data,run_calib,fit_calib,score_main}.py` | `dllm_safety/sri/` (`score_main` → `score`) |
| `RQ2/vast/*.sh` | `scripts/vast/*.sh` |
| `RQ2/results/main_run/`, `main_pilot/` | `results/main_run/`, `results/main_pilot/` |
| `RQ2/outputs/`, `DiffuGuard/outputs/data/` | `outputs/` |

정리하면서 바뀐 출력은 없다. 아래를 정리 전 코드와 비교해 모두 같음을 확인했다.

- 디코더 설정
- 가짜 모델 위의 생성 토큰과 통계 30가지
- 문항 목록과 GSM8K 채점
- `interaction.json`

다만 정리 전 결과 파일(`main_summary.json`의 `gate_refuse` 행, `items_main.jsonl`의 `gate` 값)에는 보고하지 않은 ProbeGate 점수가 남아 있다. 지금 코드는 이 값을 만들지 않는다.
