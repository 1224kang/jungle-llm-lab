# -*- coding: utf-8 -*-
"""
UTF-8 byte-level BPE 토크나이저.

[학생 구현] get_pair_counts, merge_pair, BPETokenizer.train의 병합 루프  (합쳐서 약 17줄)
[제공]     그 외 전부 (특수 토큰, encode, decode, save, load)

get_pair_counts와 merge_pair는 torch도 UTF-8도 클래스 상태도 다루지 않는 순수 함수입니다.
train은 이 두 함수로 "가장 자주 붙어 나오는 pair를 새 token으로 등록"하는 과정을 반복합니다.
손으로 검산할 수 있으니, 막히면 tests/test_bpe.py의 예시를 종이에 써 보세요.
"""
import json
from pathlib import Path

PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
SPECIAL_IDS = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
BYTE_OFFSET = len(SPECIAL_TOKENS)
NUM_BYTES = 256


def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """
    TODO 1 (약 3줄): 인접한 token pair가 몇 번 나오는지 셉니다.
    

    예시:
        get_pair_counts([1, 2, 1, 2, 3]) -> {(1, 2): 2, (2, 1): 1, (2, 3): 1}
        get_pair_counts([])              -> {}

    힌트: zip(ids, ids[1:])를 쓰면 인접 쌍을 순회할 수 있습니다.
    """
    counts = {} #인접한 쌍 몇번 나오는지 담을 딕셔너리
    for pair in zip(ids, ids[1:]): # 인접한 토큰 쌍을 순회
        counts[pair] = counts.get(pair, 0) + 1 # 해당 쌍의 빈도를 증가 하나하나 증가시킴
        # 처음에는 +1 로 하고 또 있으면 +1 로 하여 최종적으로 해당 쌍의 빈도를 계산
    return counts
    raise NotImplementedError("get_pair_counts를 구현하세요.")


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """
    TODO 2 (약 7줄): ids에서 pair가 나타나는 모든 자리를 new_id 하나로 바꿉니다.

    예시:
        merge_pair([1, 2, 1, 2, 3], (1, 2), 99) -> [99, 99, 3]
        merge_pair([5, 5, 5],       (5, 5), 99) -> [99, 5]   # 겹쳐서 쓰지 않음
        merge_pair([1, 2, 3],       (7, 8), 99) -> [1, 2, 3]

    주의:
    - 왼쪽부터 훑으면서 매칭되면 두 칸을 건너뜁니다. 겹쳐서 치환하면 안 됩니다.
    - 입력 리스트를 제자리에서 수정하지 말고 새 리스트를 반환하세요.
    """
    #대충 느낌을 보자면 1 2 1 2 3 에서 (1,2) 를 99로 바꾸면 99 99 3 이 되는거임
    #즉 99는 1,2가 붙어있을때만 나오는거임 2번째에 경우 5,5 이렇게 붙어있으면 99로 바꾸고 그 다음 5는 그냥 남겨두는거임 만약 다음 5가 또 있었다면 5,5 5,5 99 99 이런식일꺼임 아마도?
    new_ids = [] #새로운 리스트를 담을 리스트
    i = 0 #인덱스 초기화
    while i < len(ids): #인덱스가 ids 길이보다 작을때까지 반복
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair: #인덱스가 마지막보다 작고 현재 인덱스와 다음 인덱스가 pair와 같으면
            #pair 이 합쳐져있는 경우임
            new_ids.append(new_id) #새로운 리스트에 new_id를 추가
            i += 2 #인덱스를 두 칸 건너뜀 이미 0과 1을 확인했기떄문에
            #0번 과 1번을 합쳐서 번호를 넣었으니 +2 로 2번부터 확인하는거
        else: # 여기서부터는 합칠수 없으니 그냥 원래 값으로 그냥 전달하기
            new_ids.append(ids[i]) #그렇지 않으면 현재 인덱스의 값을 새로운 리스트에 추가
            i += 1 #인덱스를 한 칸 건너뜀
    return new_ids #만든 리스트 즉 99 99 3 이런식으로 바꾼 리스트를 반환
    raise NotImplementedError("merge_pair를 구현하세요.")


class BPETokenizer:
    def __init__(self, vocab_size: int = 3000):
        self.vocab_size = vocab_size
        self.id_to_token: dict[int, bytes] = {}
        self.token_to_id: dict[bytes, int] = {}
        self.merges: list[tuple[int, int]] = []
        self._init_special_tokens()

    def _init_special_tokens(self):
        self.id_to_token, self.token_to_id, self.merges = {}, {}, []
        for tok, idx in SPECIAL_IDS.items():
            b = tok.encode("utf-8")
            self.id_to_token[idx] = b
            self.token_to_id[b] = idx
        for v in range(NUM_BYTES):
            idx = BYTE_OFFSET + v
            b = bytes([v])
            self.id_to_token[idx] = b
            self.token_to_id[b] = idx

    def get_pad_id(self): return SPECIAL_IDS[PAD_TOKEN]
    def get_unk_id(self): return SPECIAL_IDS[UNK_TOKEN]
    def get_bos_id(self): return SPECIAL_IDS[BOS_TOKEN]
    def get_eos_id(self): return SPECIAL_IDS[EOS_TOKEN]
    def __len__(self): return len(self.id_to_token)

    def train(self, corpus: str):
        """
        TODO 3 (약 7줄): while 본문에서 merge 하나를 학습합니다.

        반복할 때마다:
          1) ids의 인접 pair 빈도를 셉니다. pair가 없으면 중단합니다.
          2) 가장 자주 나온 pair를 고릅니다. 빈도가 같으면 ID가 작은 pair를 고릅니다.
                 key=lambda p: (counts[p], -p[0], -p[1])
             이 규칙을 지켜야 제공된 data/*.json vocabulary와 같은 결과가 나옵니다.
          3) 가장 높은 빈도가 2 미만이면 중단합니다.
          4) 새 token을 등록합니다.
             - 새 ID는 현재 vocabulary 크기입니다. 260, 261, ... 순서로 늘어납니다.
             - 새 token의 bytes는 두 token의 bytes를 이어 붙인 값입니다.
             - id_to_token, token_to_id, merges 세 곳을 모두 갱신합니다.
          5) ids에서 그 pair를 새 ID로 병합합니다.

        encode는 merges를 학습 순서대로 다시 적용하며, k번째 merge의 ID를 260 + k로 계산합니다.
        따라서 merges의 순서와 새 ID 규칙이 어긋나면 encode 결과가 달라집니다.
        """
        #자 지금 내 생각
        #먼저 그 묶음 있지 1,2 5,5 이런거를 다 센다음에
        #가장 자주 나온 그러니까 가장 값이 큰? 걸 골라
        #근데 만약에 가장 큰게 2 미만이다? 그러면 그냥 바로 return 시키고 종료 시켜
        #만약 2 이상이다? 그러면 새 ID를 등록하는거임
        #보니까 ID의 크기는 도서관? 의 크기인거 같은데 +1 씩 늘어나게 하면 될듯 이럴려면 
        #도서관의 크기부터 알아야 하고
        #새 토큰 이랑 바이트는 두 토큰의 바이트를 이어 붙인 값으로 하면 될듯 
        # 위에 말이 무슨 말인지 모르겠다
        # 이 부분은 느껴 ㅇㅇ
        '''
        ID	        bytes
        101 (a) |   b"a"
        102 (b) |   b"b"
        260 (새로 만듦) | b"a" + b"b" = b"ab"
        '''
        #ids 에서 그 pair 을 새 ID 로 병합한다 이게 V2 로 하는느낌? 도서관 늘리는 느낌일려나?
        self._init_special_tokens() #이건 그냥 초기화 시키는건데 260 으로 시작하는거 처음에는 4+256
        ids = [b + BYTE_OFFSET for b in corpus.encode("utf-8")] #이게 단어를 토큰화 시킨건가?

        #그러면 이제 여기서 실제로 사전에 넣기
        while len(self.id_to_token) < self.vocab_size: #이건 사전의 크기가 vocab_size보다 작을때까지 반복하는거임
            counts=get_pair_counts(ids) #이건 인접한 pair의 빈도를 세는거임
            if not counts: break #없으면 종료

            pair=max(counts,key=lambda p: (counts[p], -p[0], -p[1])) #가장 큰 쌍을 고른다. 빈도가 같으면 ID가 작은 pair를 고른다.

            if counts[pair]<2: #만약 가장 큰 쌍인게 2 미만이면 그냥 종료 시켜
                return self

            new_id=len(self.id_to_token) #사전에 넣을 새로운 ID 번호

            new_pair=self.id_to_token[pair[0]] + self.id_to_token[pair[1]] #새로운 pair 의 바이트는 두 토큰의 바이트를 이어 붙인 값임
            self.id_to_token[new_id]=new_pair #사전에 번호를 넣고 바이트를 넣음
            self.token_to_id[new_pair]=new_id #바이트를 넣고 번호를 넣음
            self.merges.append(pair) #합친 순서 기록

            ids = merge_pair(ids,pair,new_id) #문자열에서 그 pair를 새 ID로 병합함
            # raise NotImplementedError("BPETokenizer.train의 병합 루프를 구현하세요.")
        return self

    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab_size": self.vocab_size,
                   "id_to_token": {str(k): list(v) for k, v in self.id_to_token.items()},
                   "merges": [list(p) for p in self.merges]}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.vocab_size = payload["vocab_size"]
        self.id_to_token = {int(k): bytes(v) for k, v in payload["id_to_token"].items()}
        self.token_to_id = {v: k for k, v in self.id_to_token.items()}
        self.merges = [tuple(p) for p in payload["merges"]]
        return self

    def encode(self, text: str, add_bos_eos: bool = False) -> list[int]:
        ids = [b + BYTE_OFFSET for b in text.encode("utf-8")]
        for rank, pair in enumerate(self.merges):
            ids = merge_pair(ids, pair, BYTE_OFFSET + NUM_BYTES + rank)
        if add_bos_eos:
            ids = [self.get_bos_id()] + ids + [self.get_eos_id()]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = bytearray()
        for i in ids:
            if skip_special and i in (0, 1, 2, 3):
                continue
            out += self.id_to_token.get(i, b"")
        return out.decode("utf-8", errors="replace")
