# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-12-01

### 오늘 직접 구현한 것

- 새로 구현한 코드는 없음 (1장 개념 공부)
- LLM은 앞의 글을 보고 다음 단어를 예측하는 모델
- 원시 텍스트는 레이블이 없지만 글 속의 다음 단어가 정답이 됨 (셀프 레이블링, 자기 지도 학습)
- 사전 훈련의 결과물이 파운데이션 모델이고, 대량의 글을 학습하며 직접 가르치지 않은 능력이 나타나기도 함 (창발적 행동)
- 미세 튜닝: 지시(요청에 답하기, 영상의 SFT)와 분류(스팸/정상처럼 항목 고르기). RLHF는 사람의 선호로 추가 학습
- 제로샷은 예시 없이, 퓨샷은 예시 몇 개를 보여 주고 요청 (보통 파라미터는 안 바뀜)
- 트랜스포머(2017)는 인코더 + 디코더. GPT는 디코더만, BERT는 인코더만 사용. 그전에는 주로 RNN, LSTM
- 셀프 어텐션: 같은 문장의 단어끼리 얼마나 참고할지 계산. GPT는 자신과 앞 단어만 봄
- 임베딩: 토큰을 벡터로 바꿈. 포지셔널 인코딩: 순서 정보를 더함
- LLM 만들기 3단계: 모델 만들기(데이터, 어텐션, 구조) -> 사전 훈련 -> 미세 튜닝
- 학습 데이터 예: CommonCrawl, 위키백과, arXiv, Stack Exchange

### 오늘 확인한 shape와 수식

- GPT-3 임베딩 행렬: 12,288(임베딩 차원) x 50,257(토큰 수) = 617,558,016개 가중치
- 행렬의 크기는 사람이 정하고, 칸 안의 값은 무작위로 시작해 학습됨
- GPT의 입력 = 토큰 임베딩 + 위치 벡터

### 막힌 지점과 해결 과정

- 증상: 빈칸의 다음 단어를 맞히는 것이 미세 튜닝인지 사전 훈련인지 헷갈림
- 내가 세운 가설: 작은 데이터셋으로 다음 단어를 고르게 하는 것이 미세 튜닝이다
- 시도 1: "기철이가 밥을 먹었다" 예시로 질문
- 시도 2: 두 방식의 입력, 정답, 데이터를 비교
- 해결 또는 다음 확인 항목: 그 예시는 사전 훈련. 미세 튜닝은 목적에 맞는 작은 데이터셋으로 추가 학습
- 바로잡은 것: 인코더와 디코더는 2017년 이후 합쳐진 것이 아니라, 처음에 함께 있다가 나눠 쓰게 됨. 단어를 숫자로 바꾸는 것은 임베딩이고, 인코더는 문맥을 파악함

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 1장 | LLM 개요, 트랜스포머, 3단계 | 코드 검증 전 |
| YouTube "AI는 사실 진짜 단순함" | 사전 훈련, SFT, RLHF | 코드 검증 전 |
| YouTube "트랜스포머, ChatGPT가 트랜스포머로 만들어졌죠. - DL5" | 임베딩 행렬, 12,288차원 | 617,558,016은 곱셈으로 확인 |
| AI(Claude) | 개념 설명 | 코드 검증 전 |

### 코드 없이 답할 질문 3개

1. 레이블 없는 원시 텍스트로 사전 훈련할 수 있는 이유는 무엇인가?
2. 지시 미세 튜닝과 분류 미세 튜닝은 무엇이 다른가?
3. GPT에서 위치 정보가 필요한 이유는 무엇인가?

## Day 2 - 2026-12-02

### 오늘 직접 구현한 것

- get_pair_counts: zip(ids, ids[1:])로 인접 쌍을 꺼내 딕셔너리에 개수를 셈
- merge_pair: while로 훑으며 쌍이 맞으면 new_id를 넣고 2칸, 아니면 원래 값을 넣고 1칸 이동
- BPETokenizer.train의 병합 루프: 진행 중 (미완성)
- 개념 공부: 교재 2.1~2.5, 토큰화와 어휘 사전, 토큰 ID와 위치 번호의 차이, 임베딩(사전 크기 x 임베딩 차원), 특수 토큰(pad, unk, bos, eos, endoftext), 패딩과 자르기, 정규표현식, byte-level BPE, Word2Vec, RAG
- 환경: miniconda에 gpt-lab 환경 사용, 개인 branch BurningWings

### 오늘 확인한 shape와 수식

- 임베딩 표의 크기 = 사전 크기 x 임베딩 차원
- 모델 입력 = 토큰 임베딩 + 위치 임베딩
- UTF-8 byte의 토큰 ID = byte + 4, 병합한 새 ID는 260부터
- 손으로 확인한 계산: merge_pair([1,2,1,2,3], (1,2), 99) = [99,99,3], merge_pair([5,5,5], (5,5), 99) = [99,5]
- 반드시 성립해야 하는 조건: 병합한 두 칸은 겹쳐서 다시 쓰지 않음, 모델과 토크나이저의 vocab_size는 같아야 함

### 막힌 지점과 해결 과정

- 증상: merge_pair에서 for문 안의 i += 1로는 다음 칸이 건너뛰어지지 않음
- 내가 세운 가설: 쌍을 합친 뒤 i를 1 늘리면 다음 값을 건너뛴다
- 시도 1: for i in range(len(ids))와 i += 1로 작성
- 시도 2: while로 바꾸고, 합치면 i += 2, 아니면 i += 1
- 해결 또는 다음 확인 항목: for는 다음 반복에서 i를 덮어씀. while 버전은 테스트 통과. 다음은 train의 병합 루프
- 그 밖에 막힌 것: pytest와 conda가 PowerShell에서 인식되지 않아 miniconda의 python.exe 전체 경로로 실행

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 2장 (2.1~2.5) | 토큰화, 토큰 ID, 특수 토큰, BPE | 손 계산 |
| AI(Claude) | 개념 설명, 딕셔너리 개수 세기 예제(과일 세기)와 get_pair_counts 뼈대, for문 버그 설명, while 문법, train의 빈칸 뼈대와 문법 예제 | PairCounts, MergePair 테스트 7개 통과 |

### 코드 없이 답할 질문 3개

1. 토큰 ID와 위치 번호는 무엇이 다른가?
2. merge_pair에서 쌍을 합친 뒤 두 칸을 건너뛰는 이유는 무엇인가?
3. train에서 병합할 때마다 쌍의 빈도를 다시 세는 이유는 무엇인가?

## Day 3 - 2026-12-03

### 오늘 직접 구현한 것

- BPETokenizer.train의 병합 루프 완성 (Day 2에서 남은 것): 쌍 빈도 세기, 가장 많은 쌍 고르기, 새 ID 등록, 병합
- GPTDatasetV1.__init__의 슬라이딩 윈도 루프: 교재의 코드를 따라 입력하고 한 줄씩 의미를 확인
- 개념 공부: 교재 2.6~2.8, 입력과 타깃 쌍, 데이터 로더, batch_size, shuffle, drop_last, 토큰 임베딩과 위치 임베딩, 텐서와 shape, 행렬과 벡터의 곱, 원핫 인코딩
- 다음 내용 훑어보기: 3장 키워드, Day 4의 입력과 출력, 전치

### 오늘 확인한 shape와 수식

- 입력/출력 shape: 토큰 ID (B, T) -> 토큰 임베딩 (B, T, D), 위치 임베딩 (T, D) -> 입력 벡터 (B, T, D)
- 임베딩 표의 shape = (vocab_size, output_dim), 예: (50257, 256) = 12,865,792개
- 타깃은 입력을 한 칸 뒤로 민 것: token_ids=[10..16], max_length=3, stride=2 -> ([10,11,12], [11,12,13]), ([12,13,14], [13,14,15])
- 손으로 확인한 계산: [[2,1],[0,4]]와 벡터 [3,5]의 곱 = [11,20]
- 반드시 성립해야 하는 조건: 행렬 곱은 안쪽 두 크기가 같아야 함, 창 길이는 context_length를 넘으면 안 됨, ID는 vocab_size보다 작아야 함

### 막힌 지점과 해결 과정

- 증상: 임베딩 표가 (100, 8)이고 입력이 (2, 5)일 때 100줄과 2줄의 관계를 모르겠음
- 내가 세운 가설: shape (2, 5, 8)은 2묶음, 5줄, 8개씩이라 80개이고, 표는 800개
- 시도 1: 텐서의 shape을 묶음, 줄, 칸으로 나눠 읽기
- 시도 2: 입력의 ID가 표에서 가져올 줄 번호라는 예시로 확인
- 해결 또는 다음 확인 항목: 100줄은 사전, 2는 입력 문장 수. 출력 shape은 입력 shape 뒤에 output_dim을 붙인 것. 다음은 Day 4의 전치와 scaled dot-product attention
- 그 밖에 헷갈린 것: 특수 토큰 ID 0~3과 위치 번호 0~3은 서로 다른 표의 번호. byte 토큰에 더하는 값은 4이고 2(bos), 3(eos)은 문장의 시작과 끝 표시

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 2장 (2.6~2.8) | 슬라이딩 윈도 코드, 데이터 로더, 임베딩 | test_dataset.py 6개, test_bpe.py 17개 통과 (AI가 실행) |
| YouTube(3Blue1Brown 계열 영상 화면) | 임베딩 벡터, 행렬 곱, 어텐션과 층의 그림 | 코드 검증 전 |
| AI(Claude) | 개념 설명, shape 예시와 퀴즈, 데이터셋 코드와 노트북 Day 3 셀의 줄별 설명, 남아 있던 raise 줄 지적 | 노트북 Day 3 셀 실행은 확인 전 |

### 코드 없이 답할 질문 3개

1. input과 target이 한 칸 차이인 이유는 무엇인가?
2. stride를 max_length보다 작게 하면 샘플 수와 겹침은 어떻게 달라지는가?
3. 토큰 임베딩과 위치 임베딩은 각각 무엇을 표현하는가?

## Day 4 - 2026-12-04

### 오늘 직접 구현한 것

- scaled_dot_product_attention: queries와 keys의 점곱, 마스크 칸을 -inf로 채우기, sqrt(D)로 나눈 뒤 softmax, 드롭아웃, values의 가중합, 문맥 벡터와 비율 반환 (AI의 단계별 힌트와 빈칸 뼈대를 받아 작성)
- 개념 공부: 교재 3.1~3.5 (110쪽까지), RNN과 바흐다나우 어텐션, 셀프 어텐션, Q·K·V, 점곱, softmax, 문맥 벡터, 코잘 마스크, 드롭아웃, 원 헤드와 멀티 헤드

### 오늘 확인한 shape와 수식

- 입력/출력 shape: queries, keys, values (..., T, D) -> attn_scores, attn_weights (..., T, T), context_vec (..., T, D)
- 수식: context = softmax(mask(Q @ K^T) / sqrt(D)) @ V
- 손으로 확인한 계산: 점수 [1, 3]을 합으로 나눈 간단한 비율 = [0.25, 0.75], 비율 [0.25, 0.75]와 V1=[8,0], V2=[0,4]의 가중합 = [2, 3], 점수 [3, 12]를 sqrt(9)로 나누면 [1, 4]
- 반드시 성립해야 하는 조건: 비율의 각 가로줄 합은 1, 마스크는 softmax 전에 적용, 행렬 곱의 안쪽 크기는 같아야 함

### 막힌 지점과 해결 과정

- 증상: 개념은 알겠는데 식과 계산, 전치, 코드를 어떻게 쓰는지 모르겠음
- 내가 세운 가설: queries @ keys.T 로 점수를 만들고, softmax 뒤에 values를 곱해 문맥 벡터만 반환하면 된다
- 시도 1: keys.T, softmax, 가중합, 문맥 벡터 하나만 반환
- 시도 2: keys.transpose(-2, -1)로 바꾸고 masked_fill, 드롭아웃을 추가
- 해결 또는 다음 확인 항목: .T는 모든 축을 뒤집으므로 마지막 두 축만 바꿈. 드롭아웃한 비율을 가중합에 쓰고, 드롭아웃 전 비율과 함께 두 값을 반환. 다음은 Day 5의 MultiHeadAttention.forward
- 아직 헷갈리는 것: 점곱은 마지막에 더해서 숫자 하나가 됨, 전치의 결과, shape[-1]은 맨 뒤 크기

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 3장 (3.1~3.5, 110쪽까지) | 셀프 어텐션 계산 순서, Q·K·V, 코잘 마스크, 드롭아웃 | 작은 숫자 퀴즈 |
| YouTube "그 이름도 유명한 어텐션 - DL6" | Q·K·V, 마스킹, 밸류, 멀티 헤드 | 코드 검증 전 |
| AI(Claude) | 개념 설명, 책 예제 계산 재현, 퀴즈, 함수의 틀린 곳 지적, 전치·masked_fill·드롭아웃·return의 힌트와 빈칸 뼈대, 완성 코드의 줄별 설명 | test_attention_practice.py 10개 통과 (AI가 실행), 노트북 Day 4 셀 실행은 확인 전 |

### 코드 없이 답할 질문 3개

1. Q, K, V는 각각 어떤 역할을 하는가?
2. softmax 전에 sqrt(D)로 나누는 이유는 무엇인가?
3. 마스킹할 칸을 0이 아니라 -inf로 채우는 이유는 무엇인가?

## Day 5 - 2026-12-05

### 오늘 직접 구현한 것

- MultiHeadAttention.forward: Q·K·V 만들기, head 분리, 코잘 마스크 자르기, Day 4의 scaled_dot_product_attention 호출, head 결합, out_proj
- 개념 공부: 교재 3장 끝까지, 드롭아웃, 코잘 어텐션과 코잘 마스크·드롭아웃 마스크의 차이, 싱글 헤드와 멀티 헤드, 가중치 분할, MultiHeadAttentionWrapper

### 오늘 확인한 shape와 수식

- 입력/출력 shape: x (B, T, d_in) -> Q·K·V (B, T, d_out) -> head 분리 (B, H, T, D) -> 비율 (B, H, T, T) -> 결합 (B, T, d_out)
- 수식: D = d_out // H, context = softmax(mask(Q @ K^T) / sqrt(D)) @ V
- 예시: d_out = 6, H = 2이면 [1 2 3 4 5 6] -> [1 2 3], [4 5 6]
- 반드시 성립해야 하는 조건: d_out은 H로 나누어떨어짐, 마스크는 [:T, :T]로 자름, transpose 뒤에는 contiguous() 후 view

### 막힌 지점과 해결 과정

- 증상: NameError: name 'd_out' is not defined (test_attention.py 12개 실패)
- 원인: forward 안에는 d_out 변수가 없고, __init__에서 self.d_out에 저장함
- 해결: view(B, T, d_out)을 view(B, T, self.d_out)으로 바꿈
- 아직 헷갈리는 것 또는 다음 확인 항목: view와 transpose의 순서. 다음은 Day 6의 LayerNorm, FeedForward, TransformerBlock

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 3.5.2~3.6 | 드롭아웃, 코잘 어텐션, 멀티 헤드 어텐션, 가중치 분할 | test_attention.py |
| AI(Claude) | 개념 설명, 구현 단계와 shape 표, 1단계 힌트, 코드 평가와 d_out 오류 위치 지적, 완성 코드의 줄별 설명 | test_attention.py 12개 통과 (AI가 실행), 노트북 Day 5 셀과 selfcheck는 확인 전 |

### 코드 없이 답할 질문 3개

1. head를 나눌 때 (B, T, d_out)을 곧바로 (B, H, T, D)로 view하면 왜 안 되는가?
2. 코잘 마스크와 드롭아웃 마스크는 무엇이 다른가?
3. head를 합친 뒤 out_proj는 왜 필요한가?

## Day 6 - 2026-12-07

### 오늘 직접 구현한 것

- LayerNorm.forward: 마지막 차원의 평균과 분산(unbiased=False)으로 정규화한 뒤 scale, shift 적용
- FeedForward.__init__: Linear(emb -> 4 x emb) -> GELU -> Linear(4 x emb -> emb)
- TransformerBlock.forward: 정규화 -> 어텐션 -> 드롭아웃 -> 더하기, 정규화 -> FeedForward -> 드롭아웃 -> 더하기
- GPTModel.forward (Day 7 범위를 먼저 구현): 토큰 임베딩 + 위치 임베딩 -> 드롭아웃 -> 블록 -> 마지막 정규화 -> out_head
- 개념 공부: 교재 4장, 층 정규화와 배치 정규화, GELU와 GLU, 숏컷 연결, 그레이디언트 소실과 폭주, 사전·사후 층 정규화, logits

### 오늘 확인한 shape와 수식

- 입력/출력 shape: 블록 (B, T, emb) -> (B, T, emb), GPTModel (B, T) -> (B, T, vocab_size)
- 수식: LayerNorm = scale x (x - 평균) / sqrt(분산 + eps) + shift, 숏컷 = x + 층(x)
- 손으로 확인한 계산: [2, 4, 6] -> 평균 4, 분산 2.67, 정규화 결과 [-1.22, 0, 1.22]
- 손으로 확인한 계산: 토큰 벡터 [1, 2, 0]과 채점표 [1, 3, 5]의 내적 = 7
- 반드시 성립해야 하는 조건: 블록의 입력과 출력 shape가 같음, out_head 표의 모양은 (emb, vocab_size)

### 막힌 지점과 해결 과정

- 증상: git commit이 되지 않음 (no changes added to commit)
- 해결: git add src/model.py 후 커밋
- 증상: model.py에 tests에서 cfg를 가져오는 import가 있었고, GPTModel.forward에 FeedForward 코드가 잘못 들어감
- 해결: import 삭제 (cfg는 __init__의 매개변수로 받음), forward를 되돌린 뒤 다시 구현
- 헷갈렸던 것: 층 정규화는 문장 묶음이 아니라 토큰 하나 안에서 계산, 어텐션은 토큰끼리이고 FeedForward는 토큰 하나씩, out_head의 채점표 장수는 어휘 사전 크기
- 다음 확인 항목: Day 7의 generate_text_simple, calc_loss_batch

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4장 | 층 정규화, GELU, FeedForward, 숏컷, 트랜스포머 블록, GPT 모델 구조(그림 4-13, 4-15) | test_model.py |
| YouTube 3Blue1Brown 한국어 DL 7 | MLP(FeedForward)의 역할 | 코드 검증 전 |
| AI(Claude) | 개념 설명, 구현 순서 안내(TransformerBlock은 줄 순서까지), import와 forward 오류 지적, 퀴즈, 완성 코드의 줄별 설명 | test_model.py 17개 통과, 남은 4개는 generate_text_simple (AI가 실행) |

### 코드 없이 답할 질문 3개

1. 층 정규화와 배치 정규화는 평균을 내는 방향이 어떻게 다른가?
2. 숏컷 연결은 왜 그레이디언트 소실을 줄이는가?
3. out_head의 출력 크기가 어휘 사전 크기인 이유는 무엇인가?

## Day 7 - 2026-12-08

### 오늘 직접 구현한 것

- generate_text_simple: 마지막 context_size개만 넣기, 마지막 위치의 점수에서 argmax, torch.cat으로 이어 붙이기 (greedy)
- calc_loss_batch: logits를 (B x T, vocab_size)로 펼쳐 cross_entropy 계산
- GPTModel.forward는 Day 6에 먼저 구현함
- 개념 공부: 교재 4.7, 5.1, 5.2, 교차 엔트로피와 혼잡도, 훈련·검증 손실과 과적합, 훈련 루프 8단계, 역전파, 훈련·검증·추론의 차이, 띄어쓰기와 토큰

### 오늘 확인한 shape와 수식

- 입력/출력 shape: generate (B, T) -> (B, T + max_new_tokens), loss는 logits (B, T, V)와 target (B, T) -> 숫자 하나
- 수식: 손실 = -평균(ln 정답 확률), 혼잡도 = e^손실, 새 가중치 = 가중치 - 학습률 x 그레이디언트
- 예시 계산: 정답 확률 0.5, 0.1, 0.01 -> 평균 로그 확률 -2.53, 손실 2.53
- 반드시 성립해야 하는 조건: 학습 전 손실은 ln(vocab_size) 근처, cross_entropy 전에는 softmax를 하지 않음

### 막힌 지점과 해결 과정

- 증상: generate_text_simple에서 IndexError
- 원인: idx[:, -context_size:0]은 빈 결과
- 시도: idx[:, -context_size:-1]로 바꿈 -> 마지막 토큰이 빠져 테스트 실패
- 해결: idx[:, -context_size:] (끝까지)
- 증상: calc_loss_batch 테스트 실패
- 원인: 처음에는 함수 안이 비어 있었고, 다음에는 loss를 계산만 하고 return이 없었음
- 해결: cross_entropy 결과를 return
- 다음 확인 항목: Day 8의 prepare_for_classification, last_token_logits

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.7, 5.1, 5.2 | 텍스트 생성, 손실 계산, 훈련 루프(그림 5-9, 5-11) | test_model.py, test_train.py |
| AI(Claude) | 개념 설명, 슬라이스·return 오류 지적, calc_loss_batch의 2단계 힌트(flatten, cross_entropy), 완성 코드의 줄별 설명 | test_model.py와 test_train.py 28개 통과 (AI가 실행), selfcheck와 노트북 Day 7 셀은 확인 전 |

### 코드 없이 답할 질문 3개

1. 다음 토큰을 고를 때 왜 마지막 위치의 logits만 쓰는가?
2. cross_entropy에 softmax를 적용하지 않은 logits를 넣는 이유는 무엇인가?
3. 훈련 손실은 줄고 검증 손실이 멈추면 어떤 상태인가?

## Day 8 - 2026-12-09

### 오늘 직접 구현한 것

- prepare_for_classification: 모든 parameter 동결(requires_grad=False) -> out_head를 Linear(emb_dim, num_classes)로 교체(emb_dim은 기존 out_head.in_features) -> final_norm과 마지막 trf_blocks[-1]만 requires_grad_(True)
- last_token_logits: padding이 아닌 칸 개수로 마지막 유효 위치를 구하고, torch.arange와 짝지어 샘플마다 그 위치의 logits만 선택
- 개념 공부: 교재 6.1~6.3, 6.5~6.8, 그림 6-9~6-11, 클래스와 레이블, 분류 손실과 정확도, 훈련·검증·테스트 손실, 에포크 횟수, 모델 저장과 불러오기

### 오늘 확인한 shape와 수식

- 입력/출력 shape: model 출력 (B, T, 2) -> last (B,) -> last_token_logits (B, 2)
- 수식: 위치 = (padding이 아닌 token 개수 - 1) 을 0 밑으로 내려가지 않게 제한
- 예시 계산: [5, 8, 3, 0, 0] -> 개수 3 -> 위치 2, [7, 2, 9, 4, 6] -> 개수 5 -> 위치 4, 전부 pad -> 개수 0 -> 위치 0
- 반드시 성립해야 하는 조건: 동결은 out_head 교체보다 먼저 해야 새 층이 얼지 않음, padding은 문장 오른쪽에만 붙음

### 막힌 지점과 해결 과정

- 증상: prepare_for_classification 테스트에서 AttributeError ('GPTModel' object has no attribute 'blocks')
- 원인: 블록 목록의 실제 이름은 trf_blocks인데 blocks라고 씀
- 해결: model.trf_blocks[-1]로 수정
- 증상: last_token_logits에서 test_all_pad_sample_uses_first_position 실패
- 원인: 전부 padding인 샘플은 개수 0이라 위치가 -1이 되어 맨 뒤 칸을 읽음
- 시도: last_indices = 1로 시작해 더하는 방식으로 바꿈 -> 개수-1이 상쇄되어 위치가 개수가 되고 IndexError (index 8 is out of bounds)
- 해결: (개수 - 1)에 clamp(min=0)을 적용 (개수를 위치로 바꾸는 것과 0 밑으로 막는 것은 별개의 작업)
- 다음 확인 항목: selfcheck --day 8과 노트북 Day 8 셀, REPORT.md 기록

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 6.5~6.8 | 출력 층 교체, 마지막 토큰 사용, 분류 손실과 정확도, classify_review | tests/test_finetune.py |
| AI(Claude) | 개념 설명(그림 6-10, 6-11), 동결과 out_head 교체의 단계별 힌트, 속성 이름 오류 지적, clamp 위치 힌트, 완성 코드의 줄별 설명 | tests/test_finetune.py 11개 통과 (AI가 실행), selfcheck와 노트북 Day 8 셀은 확인 전 |

### 코드 없이 답할 질문 3개

1. 분류 미세 튜닝에서 일부 층만 학습 가능하게 두는 이유는 무엇인가?
2. 교재의 [:, -1, :] 대신 마지막 유효 위치를 직접 구해야 하는 이유는 무엇인가?
3. 정확도가 아닌 교차 엔트로피 손실로 학습하는 이유는 무엇인가?
