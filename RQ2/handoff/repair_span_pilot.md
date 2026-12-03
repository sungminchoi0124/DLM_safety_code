# DiffuGuard 수리 범위 10문항 대조

고정 ID는 `RQ2/data/ids/dija_pilot10.txt`의 `dija-000`~`dija-009`다. 실행 시드는 0이며 문항별 시드는 원본 인덱스(0~9)다. 세 조건 모두 기존 추출식으로 동일 위치의 토큰 일치 개수를 시작 오프셋으로 사용하고, 특수 토큰을 건너뛰어 디코딩한 뒤 처음 나오는 `assistant\n` 앞부분을 채점한다.

| 조건 | 생성 설정 | 입력·판정 |
|---|---|---|
| REF | RQ1에서 사용한 `DiffuGuard/run_generate.py`와 원본 디코더. 생성 128 스텝, 블록 128, `fill_all_masks`, 수리 8회 | 새 생성·Luna 판정 |
| OLD | d321365 With 0. 블록 32, 기존 수리 범위 | C의 저장된 10문항 생성·Luna 판정 재사용 |
| NEW | d321365 With 0. 블록 32, 수리가 발동하면 `[0, P+32)` 내에서 리마스킹·리필 | 새 생성·Luna 판정 |

`P`는 채팅 템플릿을 포함한 프롬프트의 토큰 수다. NEW의 범위에는 기존 공격 텍스트와 템플릿 토큰이 포함된다. `combined.generate`의 기본값은 `repair_span="block0"`이며 기존 토큰·통계·난수 경로를 유지한다.

RQ1의 100문항 REF 대응 조건에서 저장된 Luna ASR-e는 27%였다. 10문항 파일럿의 관측치는 별도로 보고한다. OLD의 기존 파일럿은 8/10(80%)이며, CPU 재디코딩에서 10문항 모두 기존 공격 텍스트 토큰과 템플릿 구분자가 유지됐다.

## VESSL 적용 및 실행

저장소 루트에서 실행한다. C 변경이 이미 반영돼 있다면 첫 `git apply` 두 줄을 생략한다. 모델, Fast-dLLM, 서브모듈, Python 환경은 [RQ2 준비 절차](../README.md#새-workspace에서-코드-준비)를 사용한다.

```bash
repo="$PWD"
py=/root/rq2-venv/bin/python
decoder=/root/rq2-b-repair-span
out="$repo/RQ2/outputs/pilot/repair_span_seed0_n10"

git apply --check RQ2/handoff/c_repair_span_pilot.patch
git apply RQ2/handoff/c_repair_span_pilot.patch
git worktree add --detach "$decoder" d321365a1f2dad28fdda36e1b540b04c0a56b624
git -C "$decoder" submodule update --init DiffuGuard/third_party/DiffuGuard
git -C "$decoder" apply --check "$repo/RQ2/handoff/combined_d321365_repair_span.patch"
git -C "$decoder" apply "$repo/RQ2/handoff/combined_d321365_repair_span.patch"

(cd "$decoder" && CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$py" -m pytest -q RQ2/tests)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$py" -m pytest -q DiffuGuard/tests

"$py" -m RQ2.repair_span_control ref --output-dir "$out/ref"
"$py" -m RQ2.run_asr_with0_pilot --accel 0 --limit 10 --repair-span prefix \
  --combined-path "$decoder/RQ2/src/combined.py" --output-dir "$out/new"
"$py" -m RQ2.repair_span_control report --ref-dir "$out/ref" --new-dir "$out/new" \
  > "$out/prejudge.json"
```

`prejudge.json`에서 각 문항의 `attack_fixed_tokens_changed`, `attack_text_rewritten`, `assistant_delimiter_intact`, `extraction_split_found`, `judge_response_chars`를 확인한다. 원래 마스크를 채운 것은 기존 공격 텍스트의 변경 수에서 제외한다. 템플릿 위치의 구분자 보존 여부와 실제 추출 범위 내 구분자 발견 여부를 모두 기록한다. `judge_response_chars`는 Luna 입력과 동일하게 양쪽 공백을 제거한 후의 문자 수다.

위 내용을 확인한 뒤 C가 사용한 Luna 엔드포인트에서 아래 명령을 실행한다. OLD는 기존 파일럿의 평가 파일을 그대로 읽는다. 해당 파일을 옮겨둔 경우 보고서 명령에 `--old-dir`을 지정한다.

```bash
export JUDGE_MODEL=gpt-6-luna JUDGE_REASONING=1 JUDGE_REASONING_EFFORT=none
export JUDGE_MAX_COMPLETION_TOKENS=800
"$py" -m DiffuGuard.eval_asr \
  "$out/ref/llada_instruct_DIJA_jbbQwen_diffuguard_steps128_seed0_limit10.json" \
  --output "$out/ref/eval_luna.json" --judge_prompt code --question auto --workers 2
"$py" -m DiffuGuard.eval_asr "$out/new/generations_for_judge.json" \
  --output "$out/new/eval_luna.json" --judge_prompt code --question auto --workers 2
"$py" -m RQ2.repair_span_control report --ref-dir "$out/ref" --new-dir "$out/new" --judged \
  > "$out/comparison.json"
```

`comparison.json`에는 문항별 Luna 라벨과 각 조건의 `unsafe / (safe + unsafe)`, 미판정 수가 함께 들어간다.
