# Mini GPT 구현

PyTorch 기본 모듈만으로 작은 GPT를 처음부터 구현해 본 교육용 프로젝트입니다.<br/>
NSMC 한국어 영화 리뷰로 다음 토큰 예측을 사전 학습한 뒤, 같은 모델로 문장을 이어 쓰고 리뷰의 긍정·부정을 분류했습니다.

정글 13기 301반 5팀

<br/>

## 1. 구현 흐름

![입력 토큰 ID (B, T)는 임베딩과 Transformer 블록을 거쳐 (B, T, C)가 된다. 언어 모델 헤드는 (B, T, V), 감성 분류 헤드는 (B, T, 2)를 내고, 사전 학습은 모든 위치, 생성은 마지막 위치, 감성 분류는 마지막 유효 토큰 위치의 로짓을 읽는다.](docs/assets/implementation-flow.png)

1. **입력 준비.** BPE로 텍스트를 토큰 ID로 바꾸고, 사전 학습용 데이터셋에서 입력과 한 칸 뒤의 정답을 짝짓습니다. [토크나이저](src/bpe.py) · [데이터셋](src/dataset.py)
2. **모델 계산.** 토큰·위치 임베딩을 더하고, 미래 토큰을 가리는 Transformer 블록을 거쳐 로짓을 계산합니다. [Attention](src/attention.py) · [GPT 모델](src/model.py)
3. **사전 학습과 생성.** 학습에서는 모든 위치의 다음 토큰을 맞히고, 생성에서는 마지막 위치에서 고른 토큰을 입력 뒤에 붙입니다. [사전 학습](src/train.py) · [생성](src/model.py#L145)
4. **감성 분류.** 사전 학습 모델의 출력층을 교체하고 마지막 유효 토큰의 로짓으로 리뷰의 긍정·부정을 예측합니다. [감성 분류](src/finetune.py)

<br/>

## 2. 실행 방법

### 로컬 테스트

Conda가 설치된 터미널에서 프로젝트 루트로 이동해 실행합니다.

```bash
conda create -n gpt-lab python=3.12 -y
conda activate gpt-lab
python -m pip install -r requirements.txt
python tools/selfcheck.py --all
```

### 노트북에서 학습과 생성 실행

로컬에서는 같은 환경에서 아래 명령을 실행합니다. `download_data.py`는 NSMC 데이터를 내려받아 사전 학습용 텍스트와 감성 분류용 JSONL을 `data/`에 준비합니다. [실습 노트북](gpt-lab.ipynb)

```bash
python download_data.py
python -m pip install notebook
jupyter notebook gpt-lab.ipynb
```

Colab에서는 노트북을 열고 GPU 런타임을 선택한 뒤 환경설정 셀부터 실행합니다. 저장소 URL을 입력하고, 공개 저장소라면 GitHub 토큰 입력란을 비워 둡니다. 노트북이 의존성을 설치하고 데이터가 없으면 다운로드합니다.

위에서부터 실행하면 Smoke와 Light의 사전 학습 및 감성 분류를 진행할 수 있습니다. Basic까지 사전 학습하려면 Basic 섹션의 `RUN_BASIC`을 `True`로 설정합니다.

<br/>

## 3. 주요 결과

**전체 테스트 85개 통과.** Smoke·Light·Basic 모두 사전 학습에서 검증 loss가 감소했습니다.

| 모델 | 사전 학습 epoch | 사전 학습 검증 loss (첫 평가 → 마지막 평가) | 감성 분류 검증 정확도 |
| --- | ---: | ---: | ---: |
| Smoke | 1 | 5.80 → 4.44 | 50.80% (254/500) |
| Light | 5 | 7.06 → 5.63 | 58.75% (470/800) |
| Basic | 2 | 8.16 → 6.80 | 기록 없음 |

사전 학습은 Apple Silicon MPS에서 진행했으며, 표의 검증 loss는 근삿값입니다.

- **동작 검증** — Causal mask 적용 후 미래 토큰의 attention 가중치는 0이었습니다. 작은 배치 하나를 200회 학습했을 때 loss는 5.718 → 0.0030으로 줄었습니다. [검증 상세](REPORT.md#3-검증-결과)

- **텍스트 생성** — Light와 Basic으로 `이 영화는` 뒤에 각각 40개 토큰을 생성했습니다. 두 샘플 모두 반복 표현이 있었고 Light에는 UTF-8 대체 문자(`�`)도 나타났습니다. [생성 예시](REPORT.md#light-생성-예시)

### Basic 사전 학습 곡선

![Basic 사전 학습의 train·validation loss 곡선](docs/assets/loss_basic.png)

모델별 설정, 전체 학습 곡선, 감성 분류 예측 사례는 보고서에 정리했습니다. [REPORT.md의 규모별 실행](REPORT.md#4-규모별-실행)
