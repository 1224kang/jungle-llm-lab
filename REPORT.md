# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Q·K 내적에서 행렬 크기 불일치 | `q = k = torch.zeros(1, 2, 3)` | `k.T`의 shape은 `(3, 2, 1)`이었다. 각 배치에서 query와 key의 벡터 길이 `D=3`끼리 내적해 점수표 `(1, 2, 2)`를 만들어야 했다. | `.T`가 배치 축을 포함해 모든 축의 순서를 뒤집었다. | `k.transpose(-2, -1)`로 `(1, 3, 2)`를 만들었다. 손계산 비교와 출력 shape 테스트가 통과했다. |
| `Boolean value of Tensor with more than one value is ambiguous` | `q = k = v = torch.zeros(1, 2, 1)`, `mask = torch.triu(torch.ones(2, 2, dtype=torch.bool), diagonal=1)` | `mask`는 `[[False, True], [False, False]]`였다. 마스크가 전달되면 `True`인 칸만 가리고, `None`이면 원래 점수를 사용해야 했다. | `if mask:`가 원소가 여러 개인 텐서를 하나의 참·거짓으로 평가했다. | `if mask is not None:`으로 전달 여부를 확인했다. 마스크를 생략하면 미래 위치에 양의 가중치가 남고, causal mask를 넘기면 미래 위치의 가중치가 0이 됐다. |
| Multi-head 입력에서 `masked_fill`의 크기 불일치 | `q = k = v = torch.zeros(1, 2, 3, 1)`, 호출자가 넘긴 causal mask의 shape은 `(3, 3)` | 점수표는 `(1, 2, 3, 3)`이었다. 내부에서 만든 마스크는 `(2, 2)`라서 각 head의 `(3, 3)` 점수표에 적용할 수 없었다. | `shape[1]`은 head 수 `H=2`였다. | `shape[-2]`로 토큰 수 `T=3`을 읽도록 수정했다. 최소 입력에서 context는 `(1, 2, 3, 1)`, 가중치는 `(1, 2, 3, 3)`이었다. 각 head를 따로 계산한 결과와 비교하는 테스트도 통과했다. |
| `p=1`인데 context가 0이 아니거나 반환 가중치의 행 합이 0이 됨 | `q = k = torch.zeros(1, 2, 1)`, `v = torch.ones_like(q)`, 학습 모드의 `Dropout(p=1.0)` | Softmax 직후 행 합은 `[1, 1]`, dropout 적용 후 행 합은 `[0, 0]`이었다. 이 입력에서는 context가 `[0, 0]`이고 반환 가중치의 행 합은 `[1, 1]`이어야 했다. | Dropout 반환값을 쓰지 않으면 context가 `[1, 1]`로 남았다. 적용 결과로 `attn_weights`를 덮어쓰면 반환 가중치의 행 합까지 0이 됐다. | Dropout 결과만 `weights_for_context`에 저장해 `values`와 곱했다. context가 `[0, 0]`이고 반환 가중치의 행 합이 `[1, 1]`임을 확인했다. |

Day 4 검증에서 `python tools/selfcheck.py --day 4`의 테스트 10개가 통과했다. 별도로 `q = k = v = torch.zeros(1, 2, 1)`과 모든 칸이 `False`인 `(2, 2)` 마스크를 넘기면, 첫 query의 가중치는 기대값 `[0.5, 0.5]` 대신 `[1.0, 0.0]`이었다. 현재 구현이 전달받은 마스크의 값 대신 내부에서 생성한 causal mask를 적용하기 때문이다.

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
