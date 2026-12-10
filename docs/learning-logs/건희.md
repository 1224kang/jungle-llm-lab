# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-12-01

### 오늘 직접 구현한 것

- 코드 구현 없음 (Day 1은 교재 1장 개념 학습과 환경 준비)
- 개인 작업 branch `dev` 생성, fork(`origin`)에 push, 원본 저장소를 `upstream`으로 등록
- 개발 환경 구성
  - conda 대신 `py install 3.12` + `py -3.12 -m venv .venv`
  - `pip install -r requirements.txt` → torch 2.15.0+cpu, numpy, matplotlib, pytest
  - `python download_data.py` → `nsmc_lm_*.txt`, `nsmc_sentiment_*.jsonl` 생성
  - `python tools/selfcheck.py --day 1` 실행 확인
- 로컬에 GPU 없음(`cuda False`) → Unit·Smoke는 로컬, Light·Basic 학습은 Colab GPU 사용 예정

### 오늘 공부한 개념 (교재 1장)

**머신러닝 / 딥러닝 / LLM 관계**
- 인공지능 ⊃ 머신러닝 ⊃ 신경망 ⊃ 딥러닝. LLM은 딥러닝 모델의 한 종류
- 머신러닝: 사람이 틀(데이터·정답, 모델 구조, 손실 함수, 하이퍼파라미터)을 정하면, 기계가 순전파 → 손실 → 역전파 → 경사하강법을 반복해 W를 스스로 맞춤
- 딥러닝: 층을 깊게 쌓은 신경망. 기존 머신러닝은 사람이 특징(feature)을 설계하지만, 딥러닝은 특징까지 스스로 학습

**사전 학습 / 미세 튜닝 / 프롬프트**
- 사전 학습(pretraining): 레이블 없는 대량 텍스트로 "다음 단어 맞히기"를 학습
- 미세 튜닝(fine-tuning): 사전 학습된 W에서 시작해, 적은 데이터와 작은 학습률로 특정 용도에 맞게 추가 학습. W가 바뀌고 영구적
- 프롬프트: W는 그대로 두고 입력 x만 바꿔서 원하는 출력을 끌어냄. 순전파만 하고 효과는 그 요청에만 적용
  - 모델은 `출력 = f(x; W)` — W가 같아도 x가 다르면 출력이 다름
- 베이스 모델: 사전 학습만 끝난 모델(다음 단어 잇기만 함)
- 파운데이션 모델: 크게 학습해서 여러 작업의 토대로 쓰는 모델. 베이스 모델 ⊂ 파운데이션 모델 (대화용으로 파인튜닝한 모델도 포함)

**셀프 레이블링 / 자기 지도 학습**
- 문장 자체에서 정답(다음 단어)이 저절로 나옴 → 사람이 레이블을 달 필요 없음
  - "나는 오늘 밥을 먹었다": "나는" → "오늘", "나는 오늘" → "밥을", ...
- 그래서 인터넷 규모의 텍스트로 학습할 수 있음 → "대규모" 언어 모델이 가능
- Day 3의 "input과 target이 한 칸 차이"가 바로 이 원리

**제로샷 / 퓨샷 / 창발적 행동**
- 제로샷: 예시 없이 지시만 주고 시킴
- 퓨샷: 예시 몇 개를 프롬프트에 보여 주고 시킴 (하나면 원샷)
- 둘 다 W를 바꾸지 않음 (in-context learning). 미세 튜닝은 W를 바꿈
- 창발적 행동: 가르친 적 없는 능력이 모델 규모가 커지며 저절로 생기는 것. 다음 단어 예측만 배웠는데 번역·요약을 해냄
  - 제로샷은 일을 시키는 "방식", 창발적 행동은 모델의 "능력". 제로샷으로 되는 걸 보고 창발적 능력을 확인
  - mini GPT는 너무 작아서 퓨샷이 안 됨 → Day 8에서 미세 튜닝

**셀프 어텐션 / 트랜스포머**
- attention: 단어마다 같은 문장의 다른 단어를 얼마나 참고할지 비율을 정해 정보를 섞는 부품
  - 예: "고양이가 배가 고파서 그것은 밥을 먹었다"에서 "그것은"이 "고양이"를 많이 참고
  - "셀프": Q, K, V가 모두 같은 문장에서 나옴 (크로스 어텐션은 K, V를 다른 문장에서 가져옴)
  - 비율은 입력이 바뀔 때마다 새로 계산됨 (MNIST 모델은 학습 후 섞는 방식이 고정)
- 트랜스포머: attention + FeedForward(Affine → 활성화 → Affine)를 묶은 블록을 여러 번 쌓은 전체 구조
  - attention = 부품, 트랜스포머 = 그 부품으로 만든 모델 전체
- 인코더 vs 디코더
  - BERT: 인코더만 사용. 문장 전체를 양방향으로 보고 이해
  - GPT: 디코더만 사용. 앞쪽 token만 보고 다음 token 생성 (causal attention, Day 5)

### 오늘 확인한 shape와 수식

- attention 계산 (구현은 Day 4)
  - `Q = x @ Wq`, `K = x @ Wk`, `V = x @ Wv` — Q·K·V를 만드는 것도 Affine
    - Q(질문): 지금 단어가 찾는 정보 / K(열쇠): 각 단어의 꼬리표 / V(값): 실제로 넘겨줄 내용
  - 점수 = Q · K (내적, 방향이 비슷할수록 큼)
  - 비율 = softmax(점수) (0~1, 합 1)
  - 출력 = 비율로 V를 가중합
- 손으로 계산한 예 (벡터 길이 2)
  - "그것은"의 Q = [1, 0], K: 고양이 [2, 0], 밥을 [0, 2], 먹었다 [0, 1]
  - 점수 [2, 0, 0] → softmax [0.79, 0.11, 0.11] → "그것은"의 새 벡터에 고양이 정보 79%
- 트랜스포머 블록 흐름
  ```
  x ─Affine→ Q, K, V ─(Q·K, softmax, V 가중합)→ a ─Affine→활성화→Affine→ 출력
  ```
- GPT 전체 흐름 (Day 7)
  ```
  token → embedding(+위치) → [블록] × N → 출력층 → softmax → 다음 token 확률
  ```

### 막힌 지점과 해결 과정

- 증상 1: 과제는 Python 3.12를 요구하는데 PC에는 conda가 없고 Python 3.14만 설치되어 있음
  - 해결: `py install 3.12`로 3.12 설치 후 `py -3.12 -m venv .venv`로 가상환경 생성. `.venv/`는 이미 `.gitignore`에 포함
- 증상 2: Git Bash에서 `import torch` 시 `ImportError: DLL load failed while importing _C`
- 내가 세운 가설: Visual C++ 런타임 DLL이 없거나 오래됨
- 시도 1: `C:\Windows\System32`의 `vcruntime140.dll`, `msvcp140.dll` 확인 → 14.44 버전으로 존재. 가설 기각
- 시도 2: 같은 `.venv` Python으로 PowerShell에서 `import torch` → `2.15.0+cpu` 정상
- 결론: 설치 문제가 아니라 Git Bash 실행 환경 차이(정확한 원인은 미확인). 실행은 PowerShell에서 `.venv`를 켜고 진행


## Day 2 - 2026-12-02

### 오늘 직접 구현한 것

- `src/bpe.py` TODO 3개 구현 → `pytest tests/test_bpe.py` 17 passed, `selfcheck.py --day 2` 통과
  - `get_pair_counts`: `zip(ids, ids[1:])`로 인접 쌍을 꺼내 dict에 빈도를 셈
  - `merge_pair`: 인덱스 `i`를 직접 움직이는 `while`로 왼쪽부터 훑음. 쌍과 일치하면 `new_id`를 넣고 두 칸, 아니면 원래 값을 넣고 한 칸 이동. 새 리스트를 반환해 입력은 수정하지 않음
  - `train` 병합 루프: 쌍 세기 → 비었으면 중단 → 최다 쌍 선택 → 빈도 2 미만이면 중단 → 새 token 등록(`id_to_token`, `token_to_id`, `merges` 세 곳) → `ids` 병합
- 교재 2.2~2.4 실습 코드를 `pratice.py`에서 따라 작성
  - 정규표현식 토큰화(the-verdict.txt → 4690 token, vocabulary 1130개)
  - `SimpleTokenizerV1`(encode/decode), `SimpleTokenizerV2`(`<|unk|>`, `<|endoftext|>` 처리)

### 오늘 공부한 개념 (교재 2.1~2.5)

**token / token ID / vocabulary / 토크나이저**
- token: 텍스트를 자른 조각 하나 (`"I am good"` → `["I", "am", "good"]`)
- token ID: 각 token에 붙인 정수 번호. 번호 자체에는 의미가 없음
- vocabulary: token과 ID의 대응표. 전체 token에서 중복 제거 → 정렬 → 0부터 번호. 같은 token은 항상 같은 ID
- 토크나이저: 자르는 규칙 + vocabulary + encode(글 → ID) + decode(ID → 글)를 묶은 도구

**왜 벡터(임베딩)가 필요한가**
- ID는 번호표일 뿐이라 비교나 계산에 의미가 없음 (5와 6이 가깝다고 비슷한 단어가 아님)
- 벡터 = 숫자 여러 개의 목록. 비슷하게 쓰이는 단어끼리 비슷한 숫자를 갖도록 학습됨
- 임베딩 층 = ID번째 줄을 꺼내는 큰 표. 표 안의 숫자가 학습되는 W (Day 3)

**특수 token**
- 실제 글이 아니라 모델에게 신호를 주려고 만든 token
- `<|unk|>`: vocabulary에 없는 단어 대체. 에러는 피하지만 원래 단어 정보는 사라짐
- `<|endoftext|>`: 서로 다른 문서의 경계 표시
- BOS(시작), EOS(끝, 생성 중단 신호), PAD(batch 길이 맞추기)
- 과제: `0:<pad>`, `1:<unk>`, `2:<bos>`, `3:<eos>`, `4~259: byte 0~255`, `260~: merge token`

**BPE (Byte Pair Encoding)**
- 가장 자주 붙어 나오는 두 조각을 하나로 합치는 일을 반복해 token을 만듦
- 단어 단위(모르는 단어 → `<unk>`)와 글자 단위(문장이 너무 길어짐)의 중간
- 학습하는 것 = 어떤 쌍을 어떤 순서로 합쳤는지의 목록(`merges`). encode도 그 순서대로 적용
- 처음 보는 단어도 작은 조각, 최악의 경우 byte까지 쪼개므로 `<unk>`가 필요 없음
- 과제는 글자가 아닌 UTF-8 byte에서 시작 → 한글·영어·기호 모두 처리 가능
- 단점
  - 학습 데이터에 적은 언어(한국어 등)는 잘 안 합쳐져 token 수가 많아짐 → 비용 증가, 볼 수 있는 문장 길이 감소
  - 의미가 아니라 빈도로 자르므로 사람이 기대하는 경계와 다를 수 있음
  - 글자 세기, 자릿수 계산 같은 글자 단위 작업에 약함
  - 합칠 때마다 쌍을 다시 세므로 학습이 느림 (Basic 규모 약 9분)
  - vocabulary 크기를 사람이 정해야 함 (작으면 문장이 길고, 크면 임베딩·출력층이 커짐)

**RAG와 미세 튜닝 (읽다가 생긴 질문)**
- Claude, Gemini 자체는 모델(LLM)이고, RAG는 모델을 쓰는 방식
- RAG: 관련 자료를 검색해 입력 x에 붙여서 답을 생성. W는 그대로 (오픈북 시험)
  - 쓰는 경우: 학습 이후의 최신 정보, 내부 문서처럼 학습에 없던 정보, 근거가 필요한 정확한 정보
  - 항상 검색하도록 시스템이 짜 두기도 하고, 모델이 도구로 필요할 때 검색하기도 함
- 미세 튜닝: 학습된 모델을 특정 목적에 맞게 더 학습시켜 W 자체를 바꿈

### 오늘 확인한 shape와 수식

- `get_pair_counts([1, 2, 1, 2, 3])` → `{(1, 2): 2, (2, 1): 1, (2, 3): 1}`
  - `zip([1,2,1,2,3], [2,1,2,3])` → `(1,2) (2,1) (1,2) (2,3)`. 짧은 쪽에 맞춰 끝나서 범위 초과가 없음
- `merge_pair([5, 5, 5], (5, 5), 99)` → `[99, 5]` (겹쳐서 치환하지 않음)
- `"aaabdaaabac"` 손계산 (a=101, b=102, c=103, d=104)
  ```
  1) (a, a) 4회                    -> 260 = "aa"
  2) (260, a)와 (a, b) 2회 동률     -> ID가 작은 (a, b) -> 261 = "ab"
  3) (260, 261) 2회                 -> 262 = "aaab"
  4) 남은 pair 모두 1회             -> 중단
  encode("aaabdaaabac") = [262, 104, 262, 101, 103]
  ```
- 동률 처리 `max(counts, key=lambda p: (counts[p], -p[0], -p[1]))`
  - 빼기가 아니라 튜플을 앞에서부터 비교
  - `max`는 큰 값을 고르는데 작은 ID를 원하므로, ID에 마이너스를 붙여 순서를 뒤집음
  - 예: `(2,3):5 → (5,-2,-3)`, `(1,5):5 → (5,-1,-5)`, `(1,2):5 → (5,-1,-2)` → `(1, 2)` 선택
- UTF-8: `"한".encode("utf-8")` = `b'\xed\x95\x9c'` (byte 3개) → token ID는 byte 값 + 4

### 막힌 지점과 해결 과정

- 증상: `BPETokenizer(vocab_size=300).train("a")`에서 `ValueError: max() iterable argument is empty`
- 내가 세운 가설: 쌍이 없어도 아래의 "빈도 2 미만이면 중단"에서 걸러질 것
  - 확인해 보니 `max({})`가 먼저 실행되어 에러가 나므로 그 검사까지 가지 못함
  - 쌍이 없음(`"a"` → `{}`): `max` 전에 막아야 함
  - 쌍이 모두 1회(`"ab"` → `{(101,102): 1}`): `< 2` 검사가 막음
- 시도 1: `max` 전에 `if not counts: return` 추가 → 함수가 `None`을 반환해 `train(...)` 결과를 이어서 쓸 수 없음
- 시도 2: `if not counts: break`로 변경 → while만 빠져나가고 `return self` 실행. `train("a")`, `train("")` 모두 260 token으로 정상, 테스트 17 passed

### 테스트 설계에서 배운 점

- 왕복 테스트 `decode(encode(x)) == x`는 "글이 깨지지 않는가"만 확인
- encode가 merge를 적용하지 않는 버그가 있어도 byte token끼리 decode하면 원문이 복원되어 통과함
- "제대로 합쳤는가"는 `encode("abab", add_bos_eos=True) == [2, 260, 260, 3]`처럼 token ID를 직접 비교해야 잡힘


## Day 3 - 2026-12-03

### 오늘 직접 구현한 것

- `src/dataset.py` `GPTDatasetV1.__init__` 슬라이딩 윈도 루프 → `pytest tests/test_dataset.py` 6 passed, `selfcheck.py --day 3` 통과
  - `range(0, len(token_ids) - max_length, stride)`로 시작 위치 `i`를 stride 간격으로 이동
  - input = `token_ids[i : i+max_length]`, target = `token_ids[i+1 : i+max_length+1]` (한 칸 뒤로 민 것)
  - 각 조각을 `torch.tensor`로 바꿔 `self.input_ids`, `self.target_ids`에 추가
- 교재 2.6 실습 코드를 `pratice.py`에서 따라 작성 (`GPTDatasetV1`, `create_dataloader_v1`, tiktoken GPT-2 토크나이저)

### 오늘 공부한 개념 (교재 2.6~2.8)

**슬라이딩 윈도**
- 긴 token 목록 전체를 한 번에 넣을 수 없으므로 `max_length` 길이 창으로 잘라 샘플을 만듦
- 창을 `stride`만큼 옆으로 옮기며 반복. `stride < max_length`면 창끼리 겹침
- 창 하나에서 input x와 target y를 만들며, y는 x를 한 칸 민 것 → `y[i] = x[i+1]`
- x의 앞부분 `x[0..i]`을 보고 `y[i]`(= 다음 token)를 맞히는 문제가 창 하나에 `max_length`개 들어 있음 (그림 2-12는 이 예측 문제들을 보여 주는 것이지 창이 커지는 것이 아님)

**DataLoader 옵션**
- `batch_size`: 샘플 몇 개를 묶어 한 번에 넣을지
- `shuffle`: 매 epoch 순서를 섞어 데이터 순서에 따라 가중치가 한쪽으로 쏠리지 않게 함
- `drop_last`: batch_size를 못 채운 마지막 자투리 batch를 버림. 샘플 수가 적은 batch에서 기울기가 튀는 것을 막음

**PyTorch 텐서**
- 숫자를 여러 차원으로 담는 상자. numpy 배열과 거의 같고 GPU 계산과 자동 미분(autograd)이 추가됨
- `.shape`으로 각 차원의 크기 확인. 에러는 대부분 shape 불일치라 `print(x.shape)`이 주요 디버깅 도구

**token 임베딩**
- token ID는 번호일 뿐이라 의미가 없음 → token 하나를 숫자 C개(임베딩 벡터)로 바꿈
- `nn.Embedding(vocab_size, C)` = `vocab_size`줄 × C칸 표. ID번째 줄을 꺼내는 것 (one-hot @ W와 같음)
- 표의 숫자는 처음엔 랜덤, 학습으로 업데이트되는 가중치
- "크기가 3인 임베딩" = token 하나를 숫자 3개로 표현 (교재 예제는 `Embedding(6, 3)`, GPT-2는 768)
- token ID 묶음(`[40, 588, 290]`, token마다 숫자 1개)과 임베딩 벡터(token마다 숫자 C개)는 다른 것

**위치 임베딩**
- 셀프 어텐션은 벡터 내용끼리 곱해서 관련도를 계산하므로 순서를 모름
  - `"dog bites man"`과 `"man bites dog"`에서 dog와 man의 관련도가 똑같이 나옴 → 두 입력을 구분 못 함
- 자리 번호(0, 1, 2, ...)마다 벡터 하나를 갖는 표 `nn.Embedding(context_length, C)`
- 위치 벡터는 어떤 token이 오든 자리 번호로만 정해짐
- token 임베딩에 더해서 어텐션에 들어가기 전, 입력 단계에서 넣음
- 어텐션 안의 softmax(관련도 비율)와 모델 끝의 softmax(다음 token 확률)는 다른 것

### 오늘 확인한 shape와 수식

- 슬라이딩 윈도 예: `token_ids = [10, 11, 12, 13, 14]`, `max_length = 3`, `stride = 1`
  ```
  i=0: input [10, 11, 12]  target [11, 12, 13]
  i=1: input [11, 12, 13]  target [12, 13, 14]
  ```
  - 창 하나에 token `max_length + 1`개가 필요 → 마지막 시작 위치는 `len - max_length - 1`
  - 그래서 `range`의 끝을 `len(token_ids) - max_length`로 둠 (끝은 포함되지 않음). 샘플 수 = 2
- shape 흐름
  ```
  x                       (B, T)         token ID
  token_embedding(x)      (B, T, C)
  pos_embedding(arange(T)) (T, C)
  합                      (B, T, C)      B 방향은 broadcast로 자동 복사
  ```

### 막힌 지점과 해결 과정

구현은 막힘 없이 통과했고, 개념에서 헷갈린 부분을 기록함.

- 증상: 그림 2-12를 보고 슬라이딩 윈도는 창 크기가 점점 커지는 것이라고 이해함
  - 내가 세운 가설: 창이 한 token씩 늘어나며 다음 token을 맞히는 방식
  - 확인: 그림은 창 하나 안에 들어 있는 예측 문제들(앞 1개 → 다음, 앞 2개 → 다음, ...)을 펼친 것. 창 자체는 `max_length`로 고정되고 `stride`만큼 옮겨 감
- 증상: 임베딩 벡터를 token ID 묶음이라고 이해함
  - 확인: ID 묶음 `(T,)`는 token마다 숫자 1개, 임베딩은 token마다 숫자 C개 `(T, C)`. ID로 표의 줄을 꺼낸 결과가 임베딩 벡터
- 증상: 위치 임베딩은 "dog bites man"과 "man bites dog" 중 정답을 고르기 위해 디코딩 때 정하는 것이라고 이해함
  - 확인: 정답 선택이 아니라 들어온 두 입력을 구분하기 위한 것. 입력 단계에서 자리 번호로 표의 줄을 꺼내 더함


## Day 4 - 2026-12-04

### 오늘 직접 구현한 것

- `src/attention_practice.py` `scaled_dot_product_attention` → `pytest tests/test_attention_practice.py` 10 passed, `selfcheck.py --day 4` 통과
  - `queries @ keys.transpose(-2, -1)`: 마지막 두 축만 뒤집어 `(B, T, D)`와 `(B, H, T, D)` 모두 동작 (Day 5 재사용)
  - mask가 있으면 softmax 전에 `masked_fill_(mask, -torch.inf)`로 미래 칸을 채움
  - `keys.shape[-1] ** 0.5`로 나눈 뒤 `dim=-1`로 softmax
  - dropout은 v 가중합에 쓰는 가중치에만 적용하고, 반환하는 `attn_weights`는 dropout 전 값
- 교재 3.3~3.5 실습 코드를 `pratice.py`에서 따라 작성 (간소화 셀프 어텐션, `SelfAttention_v1`, causal mask)

### 오늘 공부한 개념 (교재 3.1~3.5.1)

**문맥 벡터 (context vector)**
- 셀프 어텐션의 출력. token 하나의 임베딩에 같은 문장 속 다른 token들의 정보를 섞은 벡터
- 문장 전체에 하나가 아니라 token마다 하나씩 만듦: 입력 `x(1)~x(T)` → 출력 `z(1)~z(T)`, shape `(T, C)` 그대로
- 만드는 법: 관련도(어텐션 가중치 α)만큼 모든 입력 벡터를 섞음
  ```
  z(2) = α21·x(1) + α22·x(2) + ... + α2T·x(T)     (α21 + ... + α2T = 1)
  ```
  - 관련 큰 token은 많이, 관련 작은 token은 조금 섞음
- `x(2)`와 `z(2)`의 차이
  - `x(2)`: "journey" 단어만의 정보. 어느 문장에 있든 같음
  - `z(2)`: "journey" + 이 문장 속 다른 단어들의 정보. 문장마다 달라짐 → "정보가 풍부한 임베딩"
- 전체 흐름
  ```
  텍스트 → token → token ID → 임베딩 x (T, C) → 셀프 어텐션 → 문맥 벡터 z (T, C) → ... → 다음 token 예측
  ```
- 왜 필요한가 (3.1~3.2)
  - RNN 인코더-디코더: 문장 전체를 고정 크기 은닉 상태 한 장에 덮어쓰며 요약 → 긴 문장은 앞부분 정보가 옅어짐. 디코더는 중간 은닉 상태를 볼 수 없음
  - 바다나우 어텐션: 디코더가 단어마다 입력의 모든 은닉 상태를 보고 필요한 곳에 집중
  - 셀프 어텐션: 같은 문장 안에서 각 token이 다른 모든 token을 보고 자기 문맥 벡터를 만듦 ("셀프" = 자기 문장)

**어텐션 4단계 (교재 그림 3-2)**
1. 간소화된 셀프 어텐션: W 없이 `x·x`로 점수 → 흐름 익히기용. 학습할 수 없어 실제 모델에는 없음
2. 셀프 어텐션: 학습되는 `W_q`, `W_k`, `W_v` 추가
3. 코잘 어텐션: 미래 token을 마스크로 가림
4. 멀티 헤드 어텐션: 3을 여러 개 나란히 돌려 이어 붙임 → 실제 GPT에 들어가는 것 (Day 5)

**어텐션 점수와 가중치**
- 점수 ω: 두 벡터의 점곱. 방향이 비슷할수록 큼. 합이 1이 아님
  - 첨자는 (보는 쪽, 보이는 쪽): `ω21 = q(2)·k(1)` = journey가 Your를 볼 때
- 가중치 α: 점수를 softmax로 바꾼 것. 줄(query)마다 합 1
  - 단순 나누기(`점수/합`)는 음수 점수나 합이 0 근처일 때 가중치가 음수·폭발 → softmax는 항상 0~1, 기울기도 안정적
  - `exp`는 항상 양수로 만들고 큰 점수를 더 벌림

**Q, K, V (훈련 가능한 가중치)**
- `x`에 서로 다른 W를 곱해(투영) 역할이 다른 벡터 세 개를 만듦
  - q(쿼리): 내가 찾는 것 / k(키): 각 단어의 꼬리표 / v(값): 실제로 가져갈 내용
- 점수는 q·k로만, 문맥 벡터는 v의 가중합
- W는 학습 시작 때 랜덤(작은 값), 학습으로 바뀜. 상용 모델은 학습이 끝난 W를 저장해서 씀. 층마다·헤드마다 따로 있음
- 1단계는 x 하나가 세 역할을 다 해서 벡터가 비슷한 단어끼리만 봄. W가 있으면 `it`과 `cat`처럼 벡터가 달라도 관련 있는 단어를 보도록 학습 가능
- `torch.manual_seed(123)`: 랜덤 숫자를 매번 같게 고정 → 책과 같은 값으로 비교, 재현 가능

**√d_k로 나누기 (scaled dot-product)**
- d_k = k 벡터의 칸 수. q와 k는 점곱하려면 칸 수가 같아야 하므로 d_q = d_k. v의 칸 수는 z의 칸 수를 정함
- 칸이 많을수록 점곱에서 더하는 항이 많아 점수가 커짐 → softmax 결과가 한 단어에 거의 1, 나머지는 거의 0으로 쏠림(포화)
  - `[1, 2]` → `[0.27, 0.73]`, `[8, 16]` → `[0.0003, 0.9997]`
- 포화되면 점수를 조금 바꿔도 결과가 거의 안 바뀌어 기울기가 0에 가까움 → W가 학습되지 않음
- 그래서 모든 점수를 같은 수 √d_k로 나눔 (순서는 그대로, 차이만 줄어듦). `d_k ** 0.5` = √d_k

**코잘 마스크 (3.5.1)**
- 다음 token을 맞히는 모델이므로 미래 token을 보면 답을 미리 보는 것 → 대각선 위쪽을 가림
- `torch.tril(torch.ones(T, T))`: 대각선 포함 아래쪽 1(볼 수 있음), 위쪽 0(가림). 줄 i는 자기와 앞 token만 봄
- 교재의 첫 방법: softmax 후 가중치에 마스크를 곱하고(`*`, 같은 자리끼리) 줄 합으로 다시 나눔
- 개선된 방법: softmax 전에 가릴 칸의 점수를 `-inf`로 채움 → `exp(-inf) = 0`이라 softmax 한 번으로 미래 가중치 0, 줄 합 1

**드롭아웃 (3.5.2)**
- 학습할 때 값 일부를 랜덤으로 0으로 끄고, 남은 값은 `1/(1-p)`배로 키워 크기를 맞춤
- 특정 연결에만 의존하지 않게 해 과대적합(외우기)을 줄임. `model.eval()`에서는 꺼짐
- 어텐션에서는 softmax 직후, v 가중합 전에 가중치에 적용
- shuffle과 다른 문제를 막음: shuffle은 데이터 순서에 따른 쏠림, dropout은 같은 데이터를 반복해 보며 외우는 것

### 오늘 확인한 shape와 수식

- 그림 3-17 z(2) 손계산 (`torch.manual_seed(123)`, `d_in=3`, `d_out=2`)
  ```
  q(2)  = x(2) @ W_q            = [0.4306, 1.4551]
  ω21   = q(2)·k(1) = 0.4306×0.3669 + 1.4551×0.7646 = 1.2705
  ω2    = [1.2705, 1.8524, 1.8111, 1.0795, 0.5577, 1.5440]
  ÷ √2  = [0.8984, 1.3098, 1.2806, 0.7633, 0.3944, 1.0918]
  α2    = [0.1500, 0.2264, 0.2199, 0.1311, 0.0906, 0.1820]   (합 1)
  z(2)  = Σ α2j · v(j)          = [0.3061, 0.8210]
  ```
- shape 흐름 (`SelfAttention_v1`)
  ```
  x                          (T, d_in)    (6, 3)
  queries / keys / values    (T, d_out)   (6, 2)
  queries @ keys.T           (T, T)       (6, 6)   [i, j] = q(i)·k(j)
  softmax(... / √d_k, -1)    (T, T)       줄마다 합 1
  attn_weights @ values      (T, d_out)   (6, 2)   i번째 줄 = z(i)
  ```
- `.T` / `transpose(-2, -1)`: `(6, 2) @ (6, 2)`는 안쪽 차원이 달라 불가 → 뒤집어 `(6, 2) @ (2, 6)`
- `dim=-1`: 마지막 축(가로) 방향. 2차원 표에서는 줄마다 계산

### 막힌 지점과 해결 과정

구현은 막힘 없이 테스트를 통과했고, 교재를 읽으며 헷갈린 부분을 기록함.

- 증상: 그림 3-11 어텐션 가중치 표의 가로 줄 합이 1이 안 됨 (journey 줄 0.96)
  - 내가 세운 가설: 줄마다 합이 1이어야 하는데 계산이 틀린 것
  - 확인: 실제 값 `0.1385`가 그림에 `0.13`으로 적혀 있음 → 반올림이 아니라 버림. 칸마다 버린 값이 모여 0.04 정도 모자람. `attn_weights.sum(dim=-1)`은 전부 1.0
- 증상: shuffle이 있는데 dropout이 왜 필요한지 의문
  - 확인: 막는 문제가 다름. shuffle은 순서 쏠림, dropout은 외우기


## Day 5 - 2026-12-05

### 오늘 직접 구현한 것

- `src/attention.py` `MultiHeadAttention.forward` → `pytest tests/test_attention.py` 12 passed, `selfcheck.py --day 5` 통과
  - `W_query`, `W_key`, `W_value`로 q, k, v를 한 번에 만듦 `(B, T, d_out)`
  - `view(B, T, H, D)`로 마지막 칸을 head 수만큼 자른 뒤 `transpose(1, 2)`로 head 축을 앞으로 `(B, H, T, D)`
  - `causal_mask=True`면 `self.mask.bool()[:T, :T]`, 아니면 `None`
  - Day 4 `scaled_dot_product_attention`에 `self.dropout`과 함께 넘겨 모든 head를 한 번에 계산
  - `transpose(1, 2)` → `contiguous().view(B, T, d_out)`로 head 결과를 이어 붙인 뒤 `out_proj`
  - `return_attention_weights=True`면 `(context_vec, attn_weights)` 반환
- 교재 3.5.3~3.6 실습 코드를 `pratice.py`에서 따라 작성 (`CausalAttention`, `MultiHeadAttentionWrapper`, `MultiHeadAttention`)

### 오늘 공부한 개념 (교재 3.5.3~3.6)

**코잘 어텐션 클래스 (3.5.3)**
- 셀프 어텐션 + 미래 token 마스크 + dropout을 한 클래스로 묶은 것
- `register_buffer("mask", ...)`: 학습하지 않는 값이지만 모델과 함께 저장·이동(GPU 등)되게 등록
- 입력에 batch 축이 생겨 `(B, T, d_in)` → 점수는 `queries @ keys.transpose(1, 2)`로 마지막 두 축만 뒤집음

**멀티 헤드 어텐션**
- head 하나 = 코잘 어텐션 하나. head마다 W_q, W_k, W_v가 따로 있음
- head마다 결과가 다른 이유: W가 서로 다른 랜덤 값으로 시작하고, 학습 중 받는 기울기도 달라 점점 다른 관계를 맡게 됨
  - 모든 head의 W를 같은 값으로 시작하면 계속 같은 결과가 나옴
- 왜 여러 개인가: head 하나의 가중치는 줄마다 합이 1이라 여러 단어를 동시에 강하게 보기 어려움. head가 여러 개면 각자 다른 단어(예: `it`→`cat`, `it`→`tired`)에 집중할 수 있음
- 평균·투표로 정확해지는 것이 아니라, head마다 다른 정보를 모아 이어 붙여 정보가 많아지는 것
- head가 많을수록 무조건 좋지는 않음: head 하나의 칸 수(`head_dim`)가 줄고 계산이 늘어남

**3.6.1 싱글 헤드 쌓기 vs 3.6.2 가중치 분할**
- 둘 다 "head마다 다른 W로 코잘 어텐션을 하고 결과를 옆으로 붙인다". 차이는 계산 방법
- 큰 W 하나 = 작은 W 여러 개를 옆으로 붙인 것: `W_q (3, 4) = [W_q1 | W_q2]` → `x @ W_q = [q1 | q2]`

| | 3.6.1 `MultiHeadAttentionWrapper` | 3.6.2 `MultiHeadAttention` |
| --- | --- | --- |
| W | head마다 작은 W 따로 | 큰 W 하나를 head 수로 나눠 씀 |
| 계산 | for문으로 head 하나씩 차례로 | `(B, H, T, D)`로 모든 head 동시에 |
| head 나누기 | 필요 없음 | `view` + `transpose` |
| 합치기 | `torch.cat(..., dim=-1)` | `transpose` + `contiguous().view` |
| `d_out` | head 하나의 칸 수 (출력 = `d_out × H`) | 전체 칸 수 (`head_dim = d_out // H`) |
| `out_proj` | 없음 | 있음 |

- 3.6.1도 개념상으로는 head끼리 독립이라 병렬로 볼 수 있지만, 코드는 `[head(x) for head in self.heads]`로 차례로 계산함

**새로 나온 연산**
- `view`: 데이터 순서는 그대로 두고 모양만 바꿈. 자르기(`(B,T,d_out)→(B,T,H,D)`)와 붙이기(반대) 둘 다에 씀. 숫자 개수는 같아야 함
- `transpose(1, 2)`: 두 축의 순서를 바꿈. "token마다 head 묶음" ↔ "head마다 token 묶음"
- `contiguous()`: transpose는 읽는 순서만 바꾸고 메모리 순서는 그대로 → `view` 전에 메모리를 실제 순서대로 다시 정렬
- `out_proj`: `nn.Linear(d_out, d_out)`. 이어 붙인 결과는 앞 칸은 head 1, 뒤 칸은 head 2 정보뿐 → 모든 칸에 모든 head 정보가 섞이게 함
- `nn.ModuleList`: 모듈 여러 개를 담는 리스트. 일반 리스트에 넣으면 안의 W가 학습 대상으로 등록되지 않음

### 오늘 확인한 shape와 수식

- 예시 `B=1, T=3, d_in=3, d_out=4, H=2, D=2`. queries 칸에 1~12를 넣고 위치 추적
  ```
  W 곱             (1, 3, 4)      token0 [1, 2 | 3, 4]   token1 [5, 6 | 7, 8]   token2 [9, 10 | 11, 12]
  view             (1, 3, 2, 2)   token0 [[1, 2], [3, 4]] ...       ← token마다 head 묶음
  transpose(1, 2)  (1, 2, 3, 2)   head1 [[1, 2], [5, 6], [9, 10]]   ← head마다 token 묶음
                                  head2 [[3, 4], [7, 8], [11, 12]]
  ```
- 전체 shape 흐름
  ```
  x                               (B, T, d_in)
  W_query / W_key / W_value       (B, T, d_out)
  view                            (B, T, H, D)
  transpose(1, 2)                 (B, H, T, D)
  q @ k.transpose(-2, -1)         (B, H, T, T)     앞 두 축(B, H)은 그대로, 마지막 두 축끼리 곱함
  mask (T, T) → ÷√D → softmax     (B, H, T, T)     mask는 broadcast로 모든 head에 같게 적용
  @ values                        (B, H, T, D)
  transpose(1, 2)                 (B, T, H, D)
  contiguous().view               (B, T, d_out)    = 3.6.1의 torch.cat
  out_proj                        (B, T, d_out)
  ```
  - 자르기(view) → head를 앞으로(transpose) → 어텐션 → head를 뒤로(transpose) → 붙이기(view): 앞뒤가 대칭
- 교재 `a (1, 2, 3, 4)`: `a @ a.transpose(2, 3)` → `(1, 2, 3, 3)`. `a[0, 0] @ a[0, 0].T`와 첫 head 결과가 같음 → 4차원 행렬 곱이 head마다 따로 곱한 것과 같음
- 교재 `MultiHeadAttentionWrapper(d_in=3, d_out=2, num_heads=2)` 출력 `(2, 6, 4)`: batch 2, token 6, `d_out 2 × head 2 = 4`
- 연습문제 3.2: head 2개 그대로 출력을 2칸으로 → `d_out=1`

### 막힌 지점과 해결 과정

**구현: Day 4 `scaled_dot_product_attention` 재사용으로 바꿀 때 반환값·중복 연산 오류**

- 증상: 교재 3.6.2처럼 직접 쓰던 어텐션 계산 부분을 Day 4 함수 호출로 바꾼 직후 `tests/test_attention.py` 12개 전부 실패
- 원인
  1. `scaled_dot_product_attention(...)` 호출 결과를 변수로 받지 않음 (`context_vec, attn_weights = ...` 누락). 인자 오타(`quers`)가 있었고 `mask=None`으로 고정해 둠
  2. 함수 안에서 이미 `weights @ values`까지 계산해 `context_vec`를 돌려주는데, 아래 줄에서 교재 코드대로 `(attn_weights @ values)`를 다시 계산하려 함
- 해결: `context_vec, attn_weights = scaled_dot_product_attention(queries, keys, values, mask=mask, dropout=self.dropout)`로 받고, 바로 `context_vec.transpose(1, 2)`로 head 결합하도록 수정 → 12 passed
- 배운 점: 함수로 바꿀 때는 그 함수가 어디까지 계산해서 무엇을 돌려주는지 먼저 확인해야 함. 교재 코드를 그대로 옮기면 함수 안에서 이미 한 계산을 한 번 더 하게 됨

**개념: 교재를 읽으며 헷갈린 부분**

- 증상: 코잘 어텐션을 여러 개 두면 같은 계산이라 같은 결과가 나올 것 같음
  - 확인: 계산 방법은 같지만 head마다 W가 다름(랜덤 시작 + 학습 중 다른 기울기) → q, k가 달라 보는 단어가 달라짐
- 증상: 3.6.1도 head를 병렬로 돌리는 것인데 3.6.2와 무엇이 다른지 모름
  - 확인: 3.6.1은 개념상 병렬이지만 코드는 for문으로 차례로 계산. 3.6.2는 큰 W 하나로 곱한 뒤 잘라서 `(B, H, T, D)`로 진짜 동시에 계산. 결과 의미는 같고 `d_out` 뜻과 `out_proj` 유무가 다름
- 증상: 문맥 벡터를 구할 때 `weights @ values.transpose(-2, -1)`로 values도 뒤집어야 하는지 헷갈림
  - 확인: `(T, T) @ (T, D)`로 안쪽 T가 이미 맞아 뒤집지 않음. keys만 점곱을 위해 뒤집음. T와 D가 우연히 같으면 뒤집어도 에러 없이 틀린 값이 나오므로 주의


## Day 6 - 2026-12-07

### 오늘 직접 구현한 것

- `src/model.py` → `pytest tests/test_model.py` Day 6 대상(LayerNorm, FeedForward, TransformerBlock) 13 passed, `selfcheck.py --day 6` 통과
  - `LayerNorm.forward`: 마지막 축(`dim=-1, keepdim=True`)의 평균·분산(`unbiased=False`)으로 정규화 → `scale * norm_x + shift`
  - `FeedForward.__init__`: `nn.Sequential(Linear(emb_dim, 4*emb_dim), GELU(), Linear(4*emb_dim, emb_dim))`
  - `TransformerBlock.forward`: pre-LN + shortcut
    - attention 경로: `norm1 → att → drop_shortcut → + shortcut`
    - FFN 경로: `norm2 → ff → drop_shortcut → + shortcut`
- 교재 4.1~4.5 실습 코드를 `pratice.py`에서 따라 작성 (`DummyGPTModel`, `LayerNorm`, `GELU`, `FeedForward`, `ExampleDeepNeuralNetwork`, `TransformerBlock`)

### 오늘 공부한 개념 (교재 4.1~4.5)

**GPT 모델 전체 흐름 (그림 4-2)**
- 각 단계를 "하는 일 / 결과 shape / 다음에 쓰이는 곳"으로 정리

1. 토큰화
   - 문장을 BPE로 쪼개 token ID로 바꿈
   - `"Every effort moves you"` → `[6109, 3626, 6100, 345]` `(1, 4)`
   - → 임베딩 층이 이 번호로 표를 조회
2. 임베딩 층
   - token 임베딩(단어 뜻) + 위치 임베딩(자리)을 더함. **문맥은 아직 없음**
   - `(1, 4)` → `(1, 4, 768)`
   - → dropout을 거쳐 첫 번째 트랜스포머 블록의 입력 x가 됨
3. 트랜스포머 블록 ×12
   - 어텐션으로 앞 token 정보를 섞어 **문맥 벡터**를 만들고, FeedForward로 token별로 가공 (LayerNorm·shortcut이 안정화)
   - `(1, 4, 768)` → `(1, 4, 768)` (shape는 그대로, 내용만 문맥화)
   - → 다음 블록의 입력. 마지막 블록 출력은 출력 층으로
4. 출력 층
   - `final_norm` → `Linear(768, 50257)`로 단어 후보별 점수(logits)
   - `(1, 4, 768)` → `(1, 4, 50257)`
   - → 학습 때는 target과 비교해 loss, 생성 때는 마지막 위치만 사용
5. 다음 단어 생성
   - 마지막 위치 logits → softmax → argmax → `"forward"`
   - → 입력 뒤에 붙여 1번부터 반복 (한 번에 한 단어씩)

**파라미터**
- 학습으로 바뀌는 숫자 전부 (W와 편향). 예: `nn.Linear(3, 2)` = 3×2 + 2 = 8개, `nn.Embedding(6, 3)` = 18개
- 데이터 개수와는 무관함. 데이터 하나를 학습할 때마다 모든 파라미터가 조금씩 고쳐짐
- causal mask 같은 buffer, `d_out` 같은 설정값은 파라미터가 아님
- GPT-2 small은 약 1억 2400만 개 (`GPT_CONFIG_124M`)

**층(layer)과 `n_layers`**
- 층 = 가중치 W를 곱하는 계산 한 단계 (예: `nn.Linear` 하나)
- `n_layers: 12`는 트랜스포머 블록 12개. 블록 하나 안에도 Linear가 여러 개 있음 (어텐션 4개 + FeedForward 2개)

**q, k, v는 어디서 만들어지나**
- 임베딩 층이 아니라 트랜스포머 블록 안의 어텐션에서 만들어짐 (`queries = self.W_query(x)`)
- 블록마다 자기 W_q, W_k, W_v가 따로 있어 12개 블록에서 각각 새로 만듦

**층 정규화 (LayerNorm, 4.2)**
- token 벡터 하나 안의 숫자들을 평균 0, 분산 1로 맞춤
- 왜 필요한가: 블록을 지날 때마다 W를 곱하므로 값이 계속 커지거나(1.5¹² ≈ 130배) 작아짐(0.7¹² ≈ 0.014배) → 학습 불안정
- `eps`(1e-5): 분산이 0일 때 0으로 나누는 것을 방지
- `scale`, `shift`: 학습 가능한 파라미터. 처음엔 1과 0이고, 필요하면 모델이 크기를 다시 조절
- `unbiased=False`: n으로 나누는 분산. `nn.LayerNorm`과 값을 맞추기 위함
- 배치 정규화와 달리 batch에 의존하지 않고 token 하나씩 따로 정규화

**`dim`과 `keepdim`**
- `dim`은 차원의 개수가 아니라 shape에서 몇 번째 축인지 가리키는 번호. `-1`은 마지막 축
- 지정한 축이 사라짐(하나로 합쳐짐): `(2, 3)`에 `dim=0` → `(3,)`, `dim=1` 또는 `dim=-1` → `(2,)`
- `keepdim=True`면 사라진 축이 크기 1로 남음 `(2, 1)` → 원래 x에서 바로 빼기 가능 (broadcast)
- GPT 텐서 `(B, T, 768)`에서 `dim=-1`은 token 벡터 하나 안(768칸)을 가리킴

**사전 층 정규화(Pre-LN) vs 사후 층 정규화(Post-LN)**

| | Post-LN | Pre-LN |
| --- | --- | --- |
| 식 | `LayerNorm(x + f(x))` | `x + f(LayerNorm(x))` |
| 사용처 | 원조 Transformer (2017) | GPT-2, 교재, 대부분의 최신 LLM |
| shortcut 길 | 매 블록 LayerNorm을 거침 | 더하기만 있어 x가 그대로 전달됨 |
| 학습 | 깊으면 불안정, warmup 필요 | 안정적 |
| 마지막 LayerNorm | 필요 없음 | 필요함 → `final_norm` |

**FeedForward와 GELU (4.3)**
- `768 → 3072 → GELU → 768`. 넓은 공간에서 특징을 조합한 뒤 원래 크기로 되돌림
- 어텐션은 token끼리 정보를 섞고, FeedForward는 token 각자 따로 계산함
- 활성화 함수가 없으면 Linear 두 개 = Linear 하나 (비선형성이 없음)
- GELU vs ReLU: ReLU는 음수를 0으로 자르고, GELU는 부드럽게 꺾여 작은 음수를 조금 통과시킴

  | 입력 | ReLU | GELU |
  | --- | --- | --- |
  | -1 | 0 | -0.159 |
  | 0 | 0 | 0 |
  | 2 | 2 | 1.954 |

**gradient**
- 파라미터를 조금 바꾸면 loss가 얼마나, 어느 방향으로 변하는지 나타내는 값
- 예: `y = w × x`, x=2, 정답 10, w=3 → loss = (6-10)² = 16, gradient = 2 × (6-10) × 2 = -16
  - `w = 3 - 0.01 × (-16) = 3.16` → loss ≈ 13.5로 감소
- 역전파: loss에서 출력층 → 블록 12 → … → 블록 1 순서로 거꾸로 전달되며 층마다 곱해짐

**gradient 소실·폭주와 해결**

| 문제 | 원인 | 결과 | 주 해결책 |
| --- | --- | --- | --- |
| 소실 | 1보다 작은 수가 반복해서 곱해짐 (0.5¹² ≈ 0.00024) | 아래쪽 블록 W가 거의 안 바뀜 | shortcut |
| 폭주 | 1보다 큰 수가 반복해서 곱해짐 (1.5¹² ≈ 130) | W가 정답을 크게 지나쳐 loss가 `nan` | gradient clipping (`clip_grad_norm_`) |
| 둘 다 | 값 크기가 불안정 | | LayerNorm, 작은 학습률·warmup, 가중치 초기화 |

**shortcut (4.4)**
- `출력 = x + f(x)`. 층을 통과한 결과에 통과하기 전 값을 그대로 더함
- x 쪽 길은 곱해지는 값이 1이라 gradient가 줄지 않고 아래 블록까지 전달됨
- 더하려면 x와 f(x)의 shape가 같아야 함 → 블록 입출력이 모두 `(B, T, emb_dim)`

### 오늘 확인한 shape와 수식

- GPT 전체 shape 흐름 (GPT-2 small 설정)
  ```
  token ID                    (B, T)            (2, 4)
  token 임베딩 + 위치 임베딩    (B, T, 768)       위치 임베딩 (T, 768)은 broadcast로 더함
  트랜스포머 블록 ×12          (B, T, 768)       입출력 shape 같음
  final_norm                  (B, T, 768)
  out_head                    (B, T, 50257)     logits
  ```
- `DummyGPTModel` 출력: batch `[[6109, 3626, 6100, 345], [6109, 1110, 6622, 257]]` → logits `(2, 4, 50257)`
- LayerNorm 손계산: `x = [2, 4, 6, 8]`
  ```
  평균 = 5, 분산 = (9 + 1 + 1 + 9) / 4 = 5, 표준편차 = √5 ≈ 2.236
  (x - 평균) / 표준편차 = [-1.342, -0.447, 0.447, 1.342]   → 평균 0, 분산 1
  ```
- 교재 `batch_example (2, 5)` → `Linear(5, 6) + ReLU` → `(2, 6)` → LayerNorm 후 행마다 평균 0, 분산 1
- FeedForward: `(2, 3, 768)` → `(2, 3, 3072)` → GELU → `(2, 3, 768)`
- TransformerBlock: `(2, 4, 768)` → `(2, 4, 768)`
- shortcut 유무에 따른 첫 층 평균 gradient (교재 4.4, `pratice.py` 실행 결과)

  | 층 | shortcut 없음 | shortcut 있음 |
  | --- | --- | --- |
  | layers.0 | 0.0002 | 0.2217 |
  | layers.4 | 0.0050 | 1.3259 |

  - shortcut이 없으면 마지막 층에서 첫 층으로 갈수록 작아짐 (소실). 있으면 첫 층까지 0.2 수준 유지

### 막힌 지점과 해결 과정

**개념: 교재를 읽으며 헷갈린 부분**

- 증상: 임베딩 층이 문맥 벡터를 만드는 것으로 생각함
  - 확인: 임베딩은 "단어 뜻 + 자리"만 담고 문맥은 없음. 같은 `bank`는 어떤 문장에서든 임베딩이 같음. 문맥 벡터는 블록 안 어텐션에서 생김
- 증상: q, k, v를 임베딩 층에서 만드는지, 블록에서 만드는지 헷갈림
  - 확인: 블록 안 어텐션의 `W_query(x)` 등에서 만듦. 블록마다 W가 따로 있음
- 증상: "층을 12개 지난다"에서 층이 무엇인지 모름
  - 확인: `n_layers=12`는 트랜스포머 블록 12개. 층은 W를 곱하는 계산 한 단계이고, 블록 안에도 여러 개 있음
- 증상: 파라미터가 10개면 데이터 10개를 학습할 수 있다고 생각함
  - 확인: 파라미터는 학습으로 바뀌는 숫자(W, 편향)의 개수. 데이터 개수와는 무관하고 매 step 전부 고쳐짐
- 증상: `dim=1`, `dim=0`이 차원의 개수를 뜻한다고 생각함
  - 확인: shape에서 몇 번째 축인지 가리키는 번호. 지정한 축이 계산으로 사라짐


## Day 7 - 2026-12-08

### 오늘 직접 구현한 것

- `src/model.py`, `src/train.py` → `selfcheck.py --day 7 --trace` 28 passed
  - `GPTModel.forward`: token 임베딩 + 위치 임베딩(`torch.arange(T, device=in_idx.device)`) → `drop_emb` → `trf_blocks` → `final_norm` → `out_head` → logits
  - `generate_text_simple`: `max_new_tokens`번 반복
    - `idx[:, -context_size:]`로 자르기 → `no_grad`로 forward → 마지막 위치 logits → softmax → argmax → `torch.cat`으로 이어 붙이기
  - `calc_loss_batch`: logits `(B, T, V)`를 `flatten(0, 1)` → `(B*T, V)`, target `(B, T)`를 `flatten()` → `(B*T,)` 한 뒤 `cross_entropy`
- 노트북 Day 7 Smoke 검증 1~4 실행 (SMOKE_CONFIG: vocab 300, context 32, emb 64, 2 layers, 파라미터 140,160개)

  | 검증 | 결과 | 기준 |
  | --- | --- | --- |
  | 1. 학습 전 loss | 5.846 | ln(300) = 5.704 근처 |
  | 2. tiny-batch overfit (200 step) | 5.718 → 0.0030 | 초기의 30% 이하 → 계산 graph 연결됨 |
  | 3. Smoke 학습 1 epoch (67 steps) | train 5.750 → 4.556, val 5.802 → 4.434 | pipeline이 끝까지 실행됨 |
  | 4. greedy 생성 | 길이 4 → 44 | context window를 넘지 않고 40 token 추가 |

  - 생성 문장은 `���`처럼 깨짐. vocab 300 BPE를 1 epoch만 학습해 한글 byte를 반쪽만 이어 붙인 결과이고, 구현 문제가 아님
- 교재 4.6~4.7, 5.1~5.2, 5.4 실습 코드를 `pratice.py`에서 따라 작성 (`GPTModel`, `generate_text_simple`, `calc_loss_batch`, `calc_loss_loader`, `train_model_simple`, 모델 저장·로드)

### 오늘 공부한 개념 (교재 4.6~4.7, 5.1~5.2, 5.4)

**가중치 묶기 (weight tying, 4.6)**
- 입력 token 임베딩(`tok_emb`, 50257×768)과 출력 층(`out_head`, 768→50257)이 같은 모양이라 같은 W를 함께 쓰는 방법
- 파라미터 수

  | | 개수 |
  | --- | --- |
  | 따로 둠 (교재 구현) | 163,009,536 |
  | 묶음 (원래 GPT-2) | 124,412,160 |
  | 차이 | 50257 × 768 = 38,597,376 (`out_head` 하나 분량) |

- 교재는 성능이 더 좋아서 따로 둠

**greedy 생성 (4.7)**
- 한 번에 token 하나씩: 입력 전체를 넣고 → 마지막 위치 logits만 사용 → 가장 큰 점수의 token(argmax)을 입력 뒤에 붙임 → 반복
- `context_size`보다 길어지면 앞부분을 잘라 마지막 `context_size`개만 넣음 (위치 임베딩이 그 길이까지만 있음)
- softmax는 순서를 바꾸지 않아서 argmax 결과는 logits와 probas가 같음. 확률로 보기 위해 넣은 단계

**`context_length` 1024 → 256 (5.1)**
- attention 점수 행렬이 T×T라서 1024² → 256²으로 1/16이 됨 → 메모리·계산량이 줄어 일반 노트북에서도 훈련 가능
- 파라미터 수는 위치 임베딩(`context_length × 768`)만 줄어들어 거의 변하지 않음

**logits와 확률 (그림 5-3)**
- logits `(B, T, 50257)`: 위치마다 어휘사전 50257개 단어 각각에 매긴 점수
- softmax → 위치마다 합이 1인 확률 분포
- 생성할 때는 가장 높은 칸(argmax)을 고르고, 훈련할 때는 **정답 token 칸의 확률**을 봄

**텍스트 생성 손실 = cross entropy (그림 5-7)**
- 입력과 target은 한 칸 차이: `"every effort moves"` → target `"effort moves you"`
- 단계
  1. logits
  2. softmax → 확률
  3. 위치마다 정답 token 칸의 확률만 꺼냄 (예: `[0.00007, 0.00003, 0.00001]`)
  4. log를 취함 (확률이 1이면 0, 작을수록 큰 음수)
  5. 평균
  6. 음수를 곱함 → 10.7940
- "정답 다음 token에 확률을 얼마나 낮게 줬나"를 하나의 숫자로 만든 것. 정답 확률이 1에 가까울수록 손실이 0에 가까워짐
- cross entropy 식은 `−Σ p_true · log q`이고, 정답이 one-hot이면 `−log(정답 확률)`만 남음. 단순히 부호를 바꾸는 작업 이름이 아님
- 학습 전 모델은 50257개에 확률을 거의 균등하게 줌 → `−log(1/50257) = ln(50257) ≈ 10.82` 근처
- perplexity = `exp(loss)`: "평균적으로 몇 개 후보 중에서 고민하는가"

**train_loader / val_loader (5.1.3)**

| | train_loader | val_loader |
| --- | --- | --- |
| 데이터 | 앞 90% | 뒤 10% |
| 용도 | 가중치 업데이트 | 처음 보는 데이터로 성능 확인 |
| `shuffle` / `drop_last` | True / True | False / False |

- train loss만 내려가고 val loss가 그대로이거나 오르면 과대적합 (훈련 데이터를 외움)

**배치, 스텝, 에포크**
- 배치: 가중치 업데이트 1번에 넣는 샘플 묶음. `batch_size=2`, `max_length=256` → `(2, 256)`
- 스텝: 배치 하나로 손실 계산 → 역전파 → 가중치 업데이트를 1번 하는 것
- 에포크: 훈련 데이터의 배치를 전부 한 바퀴 도는 것
- 배치 수는 직접 계산해서 쓰는 값이 아니라 데이터 크기 ÷ 배치 크기로 정해지는 결과. 총 업데이트 횟수(에포크 × 배치 수)와 `eval_freq`를 정할 때 참고함

**훈련 루프 (그림 5-11, 5.2)**
1. 에포크 반복
2. 배치 순회
3. `optimizer.zero_grad()`: PyTorch는 `.grad`를 누적하므로 이전 배치의 gradient를 지움
4. `loss = calc_loss_batch(...)`
5. `loss.backward()`: 모든 파라미터 각각의 gradient를 계산해 `.grad`에 저장
6. `optimizer.step()`: gradient 반대 방향으로 가중치를 조금 이동 (`w = w − lr × grad`)
7. `evaluate_model`로 train/val loss 출력 (추적용)
8. 샘플 텍스트 생성 (추적용)

- 3~6이 PyTorch 훈련의 기본 4줄. 7~8은 학습 결과에 영향이 없음
- `model.eval()`: 평가·생성할 때 dropout을 끔. 끝나면 `model.train()`으로 되돌림

**모델 저장·로드 (5.4)**
- `torch.save(model.state_dict(), "model.pth")`: 층 이름 → 파라미터 텐서 딕셔너리를 저장
- 불러올 때는 같은 구조의 `GPTModel`을 먼저 만들고 `load_state_dict`
- 이어서 훈련하려면 optimizer 상태(AdamW의 이동 평균 등)도 함께 저장해야 함

### 오늘 확인한 shape와 수식

- GPTModel forward (GPT-2 small, context 256)
  ```
  in_idx                (B, T)           (2, 4)
  tok_emb               (B, T, 768)
  pos_emb               (T, 768)         arange(T)로 조회, broadcast로 더함
  trf_blocks ×12        (B, T, 768)
  final_norm            (B, T, 768)
  out_head (logits)     (B, T, 50257)
  ```
- SMOKE_CONFIG shape trace (`--trace`): `(2, 8)` → `(2, 8, 64)` → 블록 2개 → `(2, 8, 300)`, 파라미터 140,160개
- `generate_text_simple` 한 번 반복의 shape
  ```
  idx_cond   (B, T)          마지막 context_size개
  logits     (B, T, V)
  logits[:, -1, :]  (B, V)   마지막 위치만
  idx_next   (B, 1)          argmax(keepdim=True)
  idx        (B, T+1)        cat(dim=1)
  ```
- `calc_loss_batch` flatten: logits `(2, 3, 50257)` → `(6, 50257)`, target `(2, 3)` → `(6,)`
- 교재 그림 5-7 재현 (`pratice.py`): 정답 확률의 log 평균 −10.7940 → 손실 10.7940, perplexity ≈ 48,725
- the-verdict 데이터 (`pratice.py`): train 배치 9개, val 배치 1개, 각 `(2, 256)`. 학습 전 train loss 10.988, val loss 10.981 (ln 50257 ≈ 10.82 근처)
- 10 epoch 훈련 결과 (`pratice.py`, 총 90 step)

  | 에포크 | train loss | val loss | 생성 예 |
  | --- | --- | --- | --- |
  | 2 | 5.961 | 6.616 | `, and, and, and, ...` |
  | 5 | 3.732 | 6.160 | 단어는 맞지만 문장이 안 됨 |
  | 10 | 0.391 | 6.452 | 원문 문장을 거의 그대로 외워서 출력 |

  - train loss는 계속 내려가지만 val loss는 6.1 근처에서 멈췄다가 다시 오름 → 작은 데이터에서 과대적합

### 막힌 지점과 해결 과정

**실행 오류: 교재 코드를 따라 치다 발생**

- 증상: `IndexError: too many indices for tensor of dimension 2` (`generate_text_simple`)
  - 원인: `logits[:, -1, :]` 자리 등에서 텐서 차원과 인덱스 개수가 맞지 않음
  - 해결: 각 줄의 shape를 위 표처럼 적어 보고 `(B, T, V)` → `(B, V)` → `(B, 1)` 흐름에 맞게 수정
- 증상: `NameError: name 'optimizer' is not defined`
  - 원인: `optimizer = torch.optim.AdamW(...)` 괄호 안에 `train_model_simple`의 인자를 넣어, 아직 만들어지지 않은 `optimizer`를 참조함
  - 해결: 교재처럼 `AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)`, `num_epochs = 10`, `train_model_simple(...)` 세 줄로 나눔

**개념: 교재를 읽으며 헷갈린 부분**

- 증상: 로짓 → 확률 → 가장 높은 단어를 찾는 것인데, 그림 5-7의 3~6단계가 왜 필요한지 모름
  - 확인: 생성은 가장 높은 칸을 고르고, 훈련은 정답 칸의 확률이 얼마인지를 봄. 3~6단계는 그 정답 확률들을 손실 숫자 하나로 바꾸는 과정
- 증상: 음수를 양수로 바꾸는 6단계 자체를 cross entropy라고 부르는 것으로 생각함
  - 확인: cross entropy는 정답 분포와 모델 분포의 차이를 재는 식 `−Σ p log q` 전체. 정답이 one-hot이라 `−log(정답 확률)`로 줄어든 것
- 증상: 교재 예시의 inputs와 targets에서 단어가 바뀐 이유를 모름
  - 확인: target은 input을 한 칸 민 것. 각 위치의 정답은 "다음 token"임
- 증상: 배치 수를 왜 구하는지 모름 (DataLoader가 알아서 하나씩 꺼내는데)
  - 확인: 코드에서 직접 쓰는 값이 아니라 한 에포크의 반복 횟수를 설명하는 값. 총 step 수를 가늠할 때 씀


## Day 8 - 2026-12-09

### 오늘 직접 구현한 것

- `src/finetune.py` → `selfcheck.py --day 8 --trace` 11 passed, 전체 테스트 85 passed
  - `prepare_for_classification`
    - 모든 파라미터 `requires_grad = False`로 동결
    - `out_head`를 `Linear(out_head.in_features, num_classes)`로 교체
    - 마지막 트랜스포머 블록(`trf_blocks[-1]`)과 `final_norm`만 다시 `requires_grad = True`
  - `last_token_logits`
    - `outputs = model(input_batch)` → `(B, T, num_classes)`
    - 샘플마다 마지막 non-pad 위치: `(input_batch != pad_token_id).sum(dim=1) - 1`, 전부 pad인 샘플은 `clamp(min=0)`으로 0번 위치
    - `outputs[arange(B), last]` → `(B, num_classes)`
- 교재 6.1~6.7 실습 코드를 `pratice.py`에서 따라 작성 (SMS 스팸 데이터 다운로드·균형 맞추기·분할, `SpamDataset`, DataLoader, 출력 층 교체, `calc_accuracy_loader`, 분류용 `calc_loss_batch`, `train_classifier_simple`, `plot_values`)

### 오늘 공부한 개념 (교재 6.1~6.7)

**분류 미세 튜닝 vs 지시 미세 튜닝 (6.1)**

| | 분류 미세 튜닝 | 지시 미세 튜닝 |
| --- | --- | --- |
| 목표 | 문장을 정해진 라벨 중 하나로 고르기 | 지시를 따라 자유 텍스트로 답하기 |
| 데이터 | 문장 + 라벨 (`"WIN a FREE prize"` → 스팸) | 지시 + 응답 쌍 |
| `out_head` | `768 → 클래스 수`로 교체 | `768 → 50257` 그대로 |
| 손실 위치 | 마지막 token 1개 | 응답 token 전체 |
| 평가 | 정확도 | 사람·LLM 판정 |

- 한 줄 요약: 분류는 "정답 라벨 고르기", 지시는 "지시에 맞게 글 쓰기"
- 분류는 "A면 B"를 외우는 표가 아니라 패턴을 학습함 → 처음 보는 문장도 분류. 출력은 미리 정한 라벨만 가능
- 지시가 더 범용적이지만, 할 일이 하나로 정해져 있으면 분류가 유리함: 출력 형식이 고정, 작은 모델·forward 1번으로 충분, 라벨만 붙이면 되는 데이터, 정확도로 바로 평가 (스팸 필터, 악성 댓글 탐지, 리뷰 감성 분석)

**데이터 준비 (6.2)**
- SMS 스팸 데이터: ham 4825개, spam 747개로 불균형
- 언더샘플링: ham에서 747개만 랜덤으로 골라 1:1로 맞춤 → 모델이 "전부 ham"이라고만 답해도 정확도가 높게 나오는 문제를 막음
- 클래스 레이블: 각 샘플이 어느 정답 그룹에 속하는지 표시한 번호. `{"ham": 0, "spam": 1}`
- 섞은 뒤 70% / 10% / 20%로 train / validation / test 분할

**패딩과 DataLoader (6.3)**
- 문장 길이가 제각각이라 batch로 묶으려면 길이를 맞춰야 함
- 훈련 세트에서 가장 긴 길이(120)에 맞춰 짧은 문장 뒤를 `<|endoftext|>`(50256)로 채움. 검증·테스트 세트는 120보다 길면 자름
- `batch_size = 8` → 훈련 130 batch, 검증 19 batch, 테스트 38 batch
- `drop_last`: 훈련은 True(덜 찬 마지막 batch를 버려 학습을 안정화), 검증·테스트는 False(샘플을 하나도 빠뜨리지 않고 평가)

**출력 층 교체 (6.5)**
- 은닉 계층(hidden layer): 입력층과 출력층 사이의 층. GPT에서는 임베딩, 트랜스포머 블록 ×12, `final_norm`
- 은닉 표현(hidden state): 은닉 계층이 내는 768차원 벡터. 각 칸에 사람이 정한 의미는 없음
- 원래 `out_head`: 은닉 표현(768) → 어휘사전 50257개 token 각각의 점수. 50257칸은 칸 하나가 token 하나에 대응하는 점수표
- 분류용 `out_head`: 768 → 2개 점수 `[스팸 아님, 스팸]`. 파라미터가 약 3,860만 개(768 × 50257)에서 1,538개(768 × 2 + 2)로 줄어듦
- 일부 층만 학습하는 이유: 사전 학습으로 얻은 언어 이해 능력은 그대로 쓰고, 마지막 블록·`final_norm`·새 `out_head`만 조정해 적은 데이터와 계산으로 빠르게 학습함

**마지막 token만 쓰는 이유**
- causal attention 때문에 각 token은 자기 앞만 볼 수 있음. 문장 전체를 본 것은 마지막 token뿐
- 출력 `(B, T, 2)`에서 마지막 위치 `(B, 2)`만 꺼내 손실과 정확도를 계산
- 뒤에 pad가 붙어 있으면 pad 위치가 아니라 마지막 **non-pad** 위치를 읽어야 함. 그렇지 않으면 같은 문장인데 padding 길이에 따라 결과가 달라짐

**정확도와 손실 (6.6)**
- 정확도: 마지막 token logits에서 `argmax` → 예측 라벨. 정답과 같은 비율. softmax는 순서를 바꾸지 않아 생략 가능
- 손실: 마지막 token logits `(B, 2)`와 정답 라벨 `(B,)`로 `cross_entropy`. Day 7과 같은 식인데 후보가 50257개에서 2개로 줄어든 것
- 정확도는 미분할 수 없어서 학습에는 손실을 쓰고, 정확도는 진행 상황 확인용으로 씀
- 사전 학습 손실은 "모든 위치에서 다음 token 맞히기", 분류 손실은 "마지막 위치에서 라벨 맞히기"

**훈련 루프 (6.7)**
- Day 7 `train_model_simple`과 구조가 같음 (`zero_grad` → 손실 → `backward` → `step`)
- 다른 점: token 수 대신 본 샘플 수(`examples_seen`)를 추적하고, 에포크마다 정확도를 계산함. 샘플 텍스트 생성은 없음 (`out_head`가 2칸이라 다음 token을 생성할 수 없음)

### 오늘 확인한 shape와 수식

- 분류 모델 shape
  ```
  input_batch            (B, T)        (8, 120)
  은닉 표현 (final_norm)  (B, T, 768)
  out_head (logits)      (B, T, 2)
  마지막 non-pad 위치     (B, 2)        → argmax → 예측 라벨 (B,)
  ```
- `pratice.py`에서 `"Do you have time"` 입력: `(1, 4)` → 출력 `(1, 4, 2)` → 마지막 token `[[0.3199, -0.0187]]` → 클래스 레이블 0
- `last_token_logits` 마지막 위치 계산 예 (`pad_token_id = 0`)
  ```
  input_batch = [[5, 7, 9, 0, 0],      non-pad 3개 → 위치 2
                 [4, 0, 0, 0, 0],      non-pad 1개 → 위치 0
                 [0, 0, 0, 0, 0]]      non-pad 0개 → -1 → clamp → 위치 0
  outputs[[0, 1, 2], [2, 0, 0]]  → (3, num_classes)
  ```
- 학습 전 (`pratice.py`, 랜덤 초기화 모델, 10 batch): 훈련 정확도 53.75%, 검증 55.00%, 테스트 51.25% → 2개 중 고르는 동전 던지기 수준
- 학습 전 손실 (5 batch): 훈련 0.815, 검증 0.789, 테스트 0.837 → ln(2) ≈ 0.693 근처

### 막힌 지점과 해결 과정

**실행 오류: 교재 코드를 따라 치다 발생**

- 증상: `NameError: name 'BASE_CONFIG' is not defined`
  - 원인: `BASE_CONFIG`는 6.4의 사전 훈련 가중치 로드에서 만드는 설정인데 그 부분을 건너뜀
  - 해결: 모델을 만들 때 쓴 `GPT_CONFIG_124M["emb_dim"]`(768) 사용

**개념: 교재를 읽으며 헷갈린 부분**

- 증상: "은닉 표현을 50,257개 token 로짓으로 매핑하는 출력 층을 2개 클래스로 매핑하는 층으로 바꾼다"가 무슨 뜻인지 모름
  - 확인: 모델 맨 끝에서 점수를 몇 개 낼지를 50257개에서 2개로 바꾸는 것. 코드로는 `model.out_head = Linear(768, 2)` 한 줄
- 증상: LLM의 5만 차원이 그저 숫자의 나열인지 헷갈림
  - 확인: 형태는 숫자 나열이지만 자리마다 정해진 token 하나에 대응함. 그래서 `argmax`한 칸 번호가 다음 token ID가 됨
- 증상: 교재의 `print(model)` 출력도 따라 쳐야 하는지 헷갈림
  - 확인: 실행 결과일 뿐이고 코드는 `print(model)` 한 줄. 내 모델은 context 256, `qkv_bias=False`라 출력이 책과 조금 다름


### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 1장 | LLM 개념, 사전 학습·미세 튜닝, 트랜스포머, GPT 구조 | Day 1은 구현 없음. selfcheck Day 1 질문으로 확인 |
| AI (Claude) | 셀프 어텐션, 트랜스포머, 제로샷·퓨샷, 셀프 레이블링, 창발적 행동, 파인튜닝·프롬프트, 베이스·파운데이션 모델 개념 설명 | attention 점수·softmax를 작은 벡터로 손계산. Day 4~5 구현 때 테스트로 검증 예정 |
| AI (Claude) | 환경 설정(Python 3.12, venv), torch DLL 오류 원인 확인 | 패키지 import, `selfcheck.py --day 1` 실행으로 확인 |
| 교재 2.1~2.5 | 토큰화, vocabulary, 특수 token, BPE 원리 | `pratice.py`에서 교재 코드 실행 결과(4690, 1130, token ID 목록)와 비교 |
| AI (Claude) | token·벡터·토크나이저·특수 token·BPE 개념 설명, `zip(ids, ids[1:])` 설명, 교재 실습 코드 오타 수정 | 교재 출력과 실행 결과 비교 |
| AI (Claude) | `train`의 `NameError`, 빈 `counts` 처리, `return`과 `break` 차이 지적 (구현 코드는 직접 작성) | `pytest tests/test_bpe.py` 17 passed, `train("a")`·`train("")` 직접 실행 |
| 교재 2.6~2.8 | 슬라이딩 윈도, DataLoader, token·위치 임베딩 | `pratice.py`에서 교재 DataLoader 출력과 비교 |
| AI (Claude) | 슬라이딩 윈도·x/y 한 칸 차이, 텐서, 임베딩, 위치 임베딩 개념 설명 (구현 코드는 직접 작성) | `pytest tests/test_dataset.py` 6 passed, `selfcheck.py --day 3` 통과 |
| 교재 3.1~3.5 | RNN 한계, 셀프 어텐션, Q·K·V, √d_k 스케일링, causal mask, dropout | `pratice.py`에서 교재 출력(`[0.3061, 0.8210]` 등)과 비교 |
| AI (Claude) | 문맥 벡터·어텐션 점수·softmax·√d_k·`.T`·`dim`·마스크·드롭아웃 개념 설명, 그림 3-17 수치 재현, 실습 코드 오타 지적 (구현 코드는 직접 작성) | `pytest tests/test_attention_practice.py` 10 passed, `selfcheck.py --day 4` 통과 |
| 교재 3.5.3~3.6 | `CausalAttention`, 멀티 헤드(Wrapper, 가중치 분할), `view`·`transpose`·`out_proj` | `pratice.py`에서 교재 출력(`(2, 6, 4)` 문맥 벡터)과 비교 |
| AI (Claude) | 멀티 헤드 개념, 3.6.1·3.6.2 비교, `view`·`transpose`·`contiguous`·`out_proj` 설명, 실습 코드 오타 지적 (구현 코드는 직접 작성) | `pytest tests/test_attention.py` 12 passed, `selfcheck.py --day 5` 통과 |
| 교재 4.1~4.5 | GPT 구조, 층 정규화, GELU·FeedForward, shortcut, 트랜스포머 블록 | `pratice.py`에서 교재 출력(logits `(2, 4, 50257)`, gradient 0.0002 vs 0.2217)과 비교 |
| AI (Claude) | GPT 단계별 역할, 파라미터, LayerNorm·`dim`·Pre/Post-LN, gradient 소실·폭주, shortcut 설명, 실습 코드 오타 지적 (구현 코드는 직접 작성) | `pytest tests/test_model.py` Day 6 대상 13 passed, `selfcheck.py --day 6` 통과 |
| 교재 4.6~4.7, 5.1~5.2, 5.4 | GPTModel, 가중치 묶기, greedy 생성, cross entropy, 훈련 루프, 저장·로드 | `pratice.py`에서 교재 출력(손실 10.7940, train/val 10.99/10.98, 10 epoch 생성 결과)과 비교 |
| AI (Claude) | 가중치 묶기·logits·cross entropy·그림 5-7·배치·gradient·훈련 루프 설명, 실습 코드 오타·`NameError` 지적 (구현 코드는 직접 작성) | `selfcheck.py --day 7 --trace` 28 passed, 노트북 Smoke 검증 1~4 실행 |
| 교재 6.1~6.7 | 분류·지시 미세 튜닝, 데이터 균형·분할, 패딩, 출력 층 교체, 층 동결, 마지막 token, 정확도·손실, 분류 훈련 루프 | `pratice.py`에서 교재 출력(ham/spam 747개씩, 최대 길이 120, 출력 `(1, 4, 2)`)과 비교 |
| AI | 분류·지시 미세 튜닝 비교, 출력 층 교체·은닉 계층·클래스 레이블·50257차원 의미 설명, 실습 코드 오타·`return` 누락·비교 방향 오류 지적 (구현 코드는 직접 작성) | `selfcheck.py --day 8 --trace` 11 passed, 전체 테스트 85 passed |

### 코드 없이 답할 질문 3개



