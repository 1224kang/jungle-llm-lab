# REPORT — mini GPT LLM 구현

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 301 | 5 | 강민서, 김건희, 이강현 | 개인 브랜치에서 구현과 단계별 테스트를 진행하고, 단계별 PR로 `main`에 통합했다. 시행착오는 개인 학습 로그에 기록했다. |


---

## 1. 전체 흐름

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

1. 원문을 UTF-8 바이트로 바꾸고 BPE 병합 규칙을 적용한다. Dataset은 토큰열을 길이 `T`로 자르고 타깃을 한 칸 뒤에서 가져온다. DataLoader가 입력·타깃을 각각 `(B, T)` 배치로 묶는다.
2. GPT는 토큰과 위치 임베딩을 더하고, causal attention으로 각 위치에서 자신과 앞선 토큰만 참조한다. TransformerBlock을 거친 표현을 어휘 크기 `V`만큼의 로짓으로 변환한다.
3. 사전 학습은 모든 위치의 로짓을 다음 토큰 정답과 비교해 cross entropy를 줄인다. 생성은 마지막 위치에서 다음 토큰을 골라 입력 뒤에 붙이고 이 과정을 반복한다.
4. 감성 분류는 사전 학습한 GPT의 출력층을 긍정·부정 2개 클래스로 바꾼다. 리뷰마다 마지막 유효 토큰의 로짓을 꺼내 리뷰 단위 정답과 비교한다.

---

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `get_pair_counts`는 겹치는 인접 쌍도 모두 센다. `merge_pair`는 왼쪽부터 병합하고, 병합할 때 두 칸을 건너뛴다. `[5, 5, 5]`에서 `(5, 5)`는 두 번 세고 한 번 병합한다.
- `train`은 병합할 때마다 토큰열을 갱신하고 빈도를 다시 센다. 동률이면 ID 쌍이 작은 후보를 고른다. 새 ID는 260부터 순서대로 부여하고 어휘표와 병합 순서를 함께 갱신한다. 목표 어휘 크기에 도달하거나, 후보가 없거나, 최고 빈도가 2 미만이면 멈춘다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- 길이 `max_length`의 창을 `stride`만큼 옮기며 타깃을 입력보다 한 칸 뒤에서 자른다. 입력이 `[10, 11, 12]`면 타깃은 `[11, 12, 13]`이다. 입력 뒤에 정답 토큰 한 칸이 남는 범위까지만 샘플을 만든다.
- 토큰 ID로 어휘 임베딩을 조회하고 위치 번호 `0..T-1`로 위치 임베딩을 조회한다. `(B, T, C)`와 `(T, C)`를 브로드캐스팅으로 더해 같은 토큰도 위치에 따라 다른 입력 벡터를 갖는다.

### 2.3 Attention (single-head, causal multi-head)

- `K.transpose(-2, -1)`로 마지막 두 축만 바꿔 `QKᵀ / √D`를 계산한다. 미래 위치의 점수를 softmax 전에 `-inf`로 채워 가중치를 0으로 만든다. 반환하는 가중치는 softmax 직후 값이고, V의 가중합에는 dropout을 적용한 값을 쓴다.
- Q·K·V를 먼저 `(B, T, H, D)`로 나눈 뒤 `(B, H, T, D)`로 전치해 같은 attention 함수를 재사용한다. 마스크 버퍼는 현재 길이 `T`에 맞춰 자른다. 문맥 벡터는 역순으로 전치하고 `contiguous()`를 거쳐 토큰별로 헤드를 합친 뒤 출력 투영한다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- LayerNorm은 토큰별 마지막 축을 정규화한다. FeedForward는 각 토큰의 벡터를 `C → 4C → C`로 변환하며 중간에 GELU를 적용한다. 블록은 attention과 FeedForward 각각의 입력을 저장해 정규화·변환·dropout 뒤에 잔차로 더한다.
- GPT는 마지막 블록 뒤에 LayerNorm과 출력층을 적용해 `(B, T, V)` 로짓을 만든다. 학습에서는 로짓을 `(B*T, V)`, 타깃을 `(B*T,)`로 펼쳐 cross entropy를 계산한다.
- Greedy 생성에서는 최근 `context_size`개 토큰을 모델에 넣고, 마지막 위치의 로짓에서 `argmax`로 다음 토큰 하나를 골라 붙인다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- 사전 학습 파라미터를 동결하고 출력층을 `Linear(emb_dim, 2)`로 바꾼다. 새 분류 헤드와 마지막 TransformerBlock, `final_norm`만 학습한다.
- 오른쪽 패딩을 전제로 유효 토큰 수에서 1을 빼 각 리뷰의 마지막 유효 위치를 구한다. 전부 패딩이면 위치 0을 쓴다. 배치 인덱스와 위치 인덱스를 함께 사용해 `(B, T, 2)`에서 리뷰당 로짓 `(B, 2)`를 뽑는다.

<br/>

---

## 3. 검증 결과

로컬 CPU에서 전체 테스트와 노트북의 Day 5·7 검증 셀을 다시 실행했다.

- **전체 테스트** — `python tools/selfcheck.py --all`에서 85개 통과.
- **초기 loss** — Smoke 모델에 임의 입력·타깃 `(4, 16)`을 넣었을 때 5.846. 어휘 300개에 균등한 확률을 줄 때의 손실 `ln(300) = 5.704`와 0.142 차이다.
- **Tiny-batch overfit** — 고정된 배치 `(2, 8)` 하나를 200회 학습해 loss가 5.718 → 0.0030으로 줄었다. 같은 배치의 정답을 학습할 수 있음을 확인했다.
- **Causal mask** — 가중치 shape는 `(1, 2, 5, 5)`였다. 아래는 헤드 0의 첫 query 행이다. 마스크 적용 후 미래 위치의 가중치는 모두 0이었다. 별도의 길이 8 입력에서 위치 5~7의 토큰 벡터를 바꿔도 위치 0~4의 출력은 허용 오차 `1e-5` 안에서 같았다.

| 마스크 | 위치 0 | 위치 1 | 위치 2 | 위치 3 | 위치 4 |
|---|---:|---:|---:|---:|---:|
| 적용 전 | 0.198 | 0.171 | 0.219 | 0.165 | 0.247 |
| 적용 후 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |

---

## 4. 규모별 실행

Smoke, Light, Basic은 로컬 Apple Silicon의 MPS에서 사전 학습했다. Basic은 BPE 어휘 3,000개를 구축하고 사전 학습 2 epoch를 완료했다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | MPS에서 사전 학습 1 epoch 완료 | 약 5.75 → 4.56 | 약 5.80 → 4.44 |
| Light | 1000 | 64 | 660,224 | 800 | MPS에서 사전 학습 5 epochs 완료 | 약 7.10 → 5.46 | 약 7.06 → 5.63 |
| Basic | 3000 | 128 | 2,954,112 | 784 | MPS에서 사전 학습 2 epochs 완료 | 약 8.16 → 6.74 | 약 8.16 → 6.80 |

Step은 체크포인트에 저장된 옵티마이저 갱신 횟수다. Loss는 그래프의 첫 평가와 마지막 평가에서 읽은 근삿값이다. 로그 인덱스 기준으로 Smoke는 0 → 60, Light는 0 → 700, Basic은 0 → 600이다.

### 사전 학습 loss 곡선

a. smoke 사전 학습 loss 곡선
![Smoke 사전 학습의 train·validation loss 곡선](https://raw.githubusercontent.com/1224kang/jungle-llm-lab/992d454b1af13b8d0976945b6ad89c1956992ca0/report-assets/loss_smoke.png)

b. Light 사전 학습 loss 곡선
![Light 사전 학습의 train·validation loss 곡선](https://raw.githubusercontent.com/1224kang/jungle-llm-lab/992d454b1af13b8d0976945b6ad89c1956992ca0/report-assets/loss_light.png)

c. Basic 사전 학습 loss 곡선
![Basic 사전 학습의 train·validation loss 곡선](https://raw.githubusercontent.com/1224kang/jungle-llm-lab/992d454b1af13b8d0976945b6ad89c1956992ca0/report-assets/loss_basic.png)

### Light 생성 예시

저장된 Light 체크포인트로 로컬 CPU에서 프롬프트 `이 영화는`에 greedy 방식(`temperature=0.0`)으로 새 토큰 40개를 이어 붙였다.

```text
이 영화는건가 있는 ㅇ�
정말
개도 아쉬이 없는거지않는 OOO�이 있는 OOO�이 없는건
정말
```

`OOO`, `정말`이 반복됐고 디코딩 결과에 UTF-8 대체 문자 `�`가 나타났다.

### Basic 생성 예시

저장된 Basic 체크포인트로 로컬 CPU에서 같은 프롬프트 `이 영화는`에 greedy 방식(`temperature=0.0`)으로 새 토큰 40개를 이어 붙였다.

```text
이 영화는 영화!
아야.. 이러지.
정말.. 정말 잘 보고...너무너무너무너무너무너무너무너무너무너무너무너무너무너무너무너무너무너무너무 한다..정말 이
```

이 샘플에는 UTF-8 대체 문자가 없었고, `너무`가 반복됐다.

### NSMC 감성 분류

저장된 사전 학습 체크포인트에서 시작해 노트북 조건으로 로컬 CPU에서 다시 실행했다. PyTorch 2.15.0, seed 42, AdamW(학습률 0.0005, weight decay 0.1), 학습 배치 16, 검증 배치 64를 사용했다.

| Backbone | 학습 / 검증 리뷰 수 | `max_length` | Epoch | Train loss | Validation loss | 최종 검증 정확도 |
|---|---:|---:|---:|---:|---:|---:|
| Smoke | 2,000 / 500 | 32 | 2 | 0.700 → 0.691 | 0.732 → 0.699 | 50.80% (254/500) |
| Light | 4,000 / 800 | 64 | 3 | 0.754 → 0.497 | 0.818 → 0.702 | 58.75% (470/800) |

Loss는 50 step마다 각 데이터 로더의 5개 배치로 평가한 첫값과 마지막 값이다. 정확도는 각 모델의 학습 종료 후 검증 리뷰 전체에서 계산했다.

| 검증 리뷰 | 정답 | Smoke 예측 | Light 예측 |
|---|---|---|---|
| 개재미없다. 감독의 연출력의 한계 | 부정 | 부정 | 긍정 |
| 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 부정 | 긍정 |
| 블랙 코미디가 싫어요. | 부정 | 긍정 | 부정 |

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| 연속된 토큰을 겹쳐서 병합 | `merge_pair([5, 5, 5], (5, 5), 99)` | 가운데 토큰을 두 쌍에서 중복 사용 | `for` 루프가 본문에서 바꾼 인덱스를 다음 반복에 덮어씀 | `while`로 바꾸고 병합 시 두 칸 이동. `[99, 5]` 확인. [강현 Day 2](learning_log_강현.md#day-2---2026-12-02) |
| `ValueError: max() iterable argument is empty` | `BPETokenizer(300).train("a")` | 인접 쌍 빈도표가 `{}` | 빈도 하한을 검사하기 전에 `max()` 호출 | 빈도표가 비면 `break` 후 `self` 반환. `"a"`와 빈 문자열 모두 어휘 260개 확인. [건희 Day 2](learning_log_건희.md#day-2---2026-12-02) |
| BPE에서 첫 병합만 기록 | `BPETokenizer(300).train("aaabdaaabac")` | 기대 병합 3개 중 `(101, 101)`만 기록 | 병합 결과로 토큰열을 갱신하지 않고 새 ID를 목표 어휘 크기로 고정 | 병합 결과를 `ids`에 다시 저장하고 현재 어휘 크기로 ID 부여. 인코딩 결과 `[262, 104, 262, 101, 103]` 확인. [민서 Day 2](learning_log_민서.md#day-2---2026-12-03) |
| `NameError: name 'd_out' is not defined` | `MultiHeadAttention.forward(x)` | 헤드를 `(B, T, d_out)`로 결합하는 단계에서 중단 | 생성자에만 있던 지역 변수 `d_out`을 `forward`에서 참조 | `self.d_out`으로 변경. Attention 테스트 12개 통과. [강현 Day 5](learning_log_강현.md#day-5---2026-12-05) |
| 공통 attention 함수로 교체한 뒤 테스트 실패 | Multi-head forward에서 `scaled_dot_product_attention` 호출 | 헤드 결합에 필요한 문맥 벡터와 가중치를 받지 못함 | 반환값을 받지 않았고 마스크를 넘기지 않은 채 V 가중합도 다시 계산 | `context_vec, attn_weights`를 받고 마스크·dropout을 전달. 반환된 문맥 벡터로 바로 헤드 결합. Attention 테스트 12개 통과. [건희 Day 5](learning_log_건희.md#day-5---2026-12-05) |
| Greedy 생성 중 `IndexError` | `idx[:, -context_size:0]` | 입력 길이가 0이 되어 마지막 위치의 로짓을 읽을 수 없음 | 슬라이스 끝을 `0`으로 지정. `-1`로 바꿔도 마지막 토큰이 빠짐 | `idx[:, -context_size:]`로 끝까지 선택. 문맥 길이와 마지막 위치 선택 테스트 통과. [강현 Day 7](learning_log_강현.md#day-7---2026-12-08) |
| 분류 함수가 로짓 대신 위치 인덱스 반환 | 오른쪽 패딩이 있는 리뷰 `[5, 6, 7, 0]` | 반환 shape가 `(B,)`, 기대 shape는 `(B, 2)` | 마지막 유효 위치를 계산한 뒤 해당 위치의 로짓을 조회하지 않음 | 배치 인덱스와 마지막 유효 위치로 로짓을 선택. 분류 테스트 11개 통과. [민서 Day 8](learning_log_민서.md#day-8---2026-12-09) |

---

## 6. 참고와 AI 사용

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 2.1~2.8, 과제 테스트 | BPE 병합 규칙, 슬라이딩 윈도, 토큰·위치 임베딩 | 짧은 토큰열의 병합 순서와 입력·타깃 한 칸 차이를 손으로 계산 | 병합 순서와 ID를 `tests/test_bpe.py`의 기대값과 비교하고 Dataset 테스트로 확인. [민서 Day 2](learning_log_민서.md#day-2---2026-12-03) · [건희 Day 3](learning_log_건희.md#day-3---2026-12-03) |
| Claude, 교재 3장 | K 전치 축, causal mask, 헤드 분리·결합의 shape와 구현 힌트 | 교재의 계산을 옮기고 작은 입력으로 Q·K·V와 가중치의 shape를 추적 | attention 테스트와 미래 토큰 변경 실험으로 확인. [강현 Day 4](learning_log_강현.md#day-4---2026-12-04) · [건희 Day 5](learning_log_건희.md#day-5---2026-12-05) |
| Claude, 교재 4.7·5.1~5.2 | 생성 슬라이스, loss 반환, 로짓과 타깃 펼치기 | 최근 토큰을 슬라이스해 생성하고 `cross_entropy`로 배치 손실 계산 시도 | 모델·학습 테스트와 Smoke의 초기 loss, 작은 배치 반복 학습으로 확인. [강현 Day 7](learning_log_강현.md#day-7---2026-12-08) · [건희 Day 7](learning_log_건희.md#day-7---2026-12-08) |
| Codex, 노트북·학습 로그 | 보고서 초안 작성, 실행 결과 정리, 저장된 체크포인트 재검증 | 팀원이 단계별 구현과 테스트를 진행하고 학습 로그에 시행착오 기록 | 전체 테스트와 노트북의 Day 5·7 검증을 재실행하고, 체크포인트로 생성·감성 분류를 실행해 출력 확인. |

---

## 7. 회고

- **이해한 개념** — 사전 학습에서는 모든 위치에서 다음 토큰을 맞힌다. 생성은 마지막 위치에서 다음 토큰을 고르고, 분류는 마지막 유효 위치에서 리뷰 전체의 감성을 판단한다.
- **남은 질문** — Light 감성 분류에서 train loss가 줄어드는 동안 validation loss는 오르내렸다. 데이터를 늘리거나 학습할 블록의 범위를 바꾸면 전체 검증 정확도와 loss가 어떻게 달라질까?
- **다시 구현할 때 확인할 것** — 코드 작성 전에 각 축의 의미와 기대 shape를 적는다. 겹치는 BPE 쌍, 마지막 타깃 한 칸, 미래 토큰 변경, 오른쪽 패딩처럼 경계가 드러나는 작은 입력부터 검증한다.
