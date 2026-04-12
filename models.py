"""
CTR 예측 모델 모음
==================
단순한 구조부터 복잡한 구조 순으로 네 가지 모델을 정의한다.
모델 1~4 의 forward 시그니처는 (x_general, x_group, x_seq, seq_len) 으로 통일한다.

모델 목록 (복잡도 오름차순):
  1. SimpleMLP           : 시퀀스 미사용 MLP 베이스라인
  2. TabularSeqModelV1   : BN + LSTM + Deep MLP
  3. TabularSeqModelDCN  : 그룹 투영 + LSTM + CrossLayer
  4. CTRModelLSTM        : SeqLSTMEncoder 모듈화 + CrossLayer + 경량 MLP

공용 빌딩 블록:
  CrossLayer      — DCN v1 스타일 명시적 피처 교차 레이어
  SeqLSTMEncoder  — 패딩 시퀀스를 고정 벡터로 요약하는 LSTM 인코더

모델 선택:
  MODEL_REGISTRY 에 등록된 키를 build_model() 에 전달한다.
  MODEL_KWARGS   에 모델별 기본 하이퍼파라미터가 정의되어 있다.
  data-dependent 파라미터(general_dim, group_dim)는 호출 시 별도로 전달한다.
"""

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# ===========================================================================
# 공용 빌딩 블록
# ===========================================================================

class CrossLayer(nn.Module):
    """
    DCN v1 (Deep & Cross Network) 스타일 교차 레이어.

    개념:
      명시적 다항식 피처 교차를 학습한다. 레이어를 쌓을수록 더 높은 차수의
      교차 항(x_i·x_j, x_i·x_j·x_k …)이 자동으로 생성된다.

    수식:
      x_{l+1} = x_0 ⊙ (w^T x_l) + b + x_l
        - x_0       : 첫 번째 레이어 입력 (교차의 기준 벡터)
        - w^T x_l   : x_l 을 스칼라 하나로 축약한 스코어
        - x_0 ⊙ s   : 스코어로 x_0 를 스케일해 교차 항 생성
        - + x_l     : 잔차 연결로 입력 정보 보존

    구조:
      xl [B, D] ──► (xl · w) ──► 스칼라 s [B, 1]
      x0 [B, D] ──► x0 × s + b + xl ──► 출력 [B, D]

    초기화:
      w, b 모두 zeros 로 초기화한다.
      학습 초기에 x_{l+1} = x_l (항등 변환)이 되어 학습이 안정적으로 시작된다.
      randn 초기화 시 dim 이 클수록 초기 출력 분산이 √dim 배로 커져 불안정해진다.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))  # 교차 가중치 벡터
        self.b = nn.Parameter(torch.zeros(dim))  # 바이어스 벡터

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x0: 첫 번째 레이어 입력 [B, D]  (교차의 기준 벡터)
            xl: 현재 레이어 입력   [B, D]
        Returns:
            x_{l+1}: 교차 적용 후 출력 [B, D]
        """
        s = (xl * self.w).sum(dim=1, keepdim=True)  # 내적 스코어 [B, 1]
        return x0 * s + self.b + xl                  # 잔차 포함 출력 [B, D]


class SeqLSTMEncoder(nn.Module):
    """
    패딩된 수치 시퀀스를 고정 차원 벡터로 요약하는 LSTM 인코더.

    개념:
      가변 길이 이벤트 시퀀스(예: 클릭 이력)를 단일 표현 벡터로 압축한다.
      pack_padded_sequence 로 패딩 토큰을 LSTM 연산에서 제외해 효율을 높인다.
      bidir=True 이면 순방향·역방향 hidden 을 concat 해 더 풍부한 표현을 생성한다.

    처리 흐름:
      [B, T] ──► Linear(1 → H) ──► [B, T, H]
             ──► PackedLSTM
             ──► 마지막 유효 hidden [B, H·dirs]
             ──► LayerNorm ──► [B, H·dirs]

    파라미터:
      hidden_dim : LSTM 은닉 차원 (bidir=True 이면 출력은 2×hidden_dim)
      bidir      : 양방향 LSTM 사용 여부
    """

    def __init__(self, hidden_dim: int = 64, bidir: bool = False):
        super().__init__()
        self.input_proj = nn.Linear(1, hidden_dim)  # 스칼라 값 하나를 hidden_dim 차원으로 확장
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidir,
        )
        self.out_dim = hidden_dim * (2 if bidir else 1)  # 외부에서 출력 차원을 참조할 때 사용
        self.norm = nn.LayerNorm(self.out_dim)           # 출력 분포 안정화

    def forward(self, seq_vals: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seq_vals: 수치 시퀀스 [B, T]  (패딩값 0.0)
            seq_lens: 각 샘플의 유효 길이 [B]
        Returns:
            시퀀스 요약 벡터 [B, out_dim]
        """
        x = self.input_proj(seq_vals.unsqueeze(-1))  # [B, T, H]

        # pack_padded_sequence 는 내림차순 정렬을 요구한다.
        seq_lens = seq_lens.clone().clamp(min=1)
        lens_sorted, sort_idx = seq_lens.sort(descending=True)
        packed = pack_padded_sequence(
            x.index_select(0, sort_idx),
            lengths=lens_sorted.cpu(),
            batch_first=True,
            enforce_sorted=True,
        )
        _, (hn, _) = self.lstm(packed)

        # 양방향이면 순방향·역방향 마지막 hidden 을 concat 한다.
        if self.lstm.bidirectional:
            h_last = torch.cat([hn[-2], hn[-1]], dim=1)  # [B, 2H]
        else:
            h_last = hn[-1]  # [B, H]

        # 정렬 전 원래 배치 순서로 복원 후 LayerNorm 적용.
        _, inv_idx = sort_idx.sort()
        return self.norm(h_last.index_select(0, inv_idx))  # [B, out_dim]


# ===========================================================================
# 모델 1: 순수 MLP 베이스라인  (시퀀스 미사용)
# ===========================================================================

class SimpleMLP(nn.Module):
    """
    시퀀스 피처를 전혀 사용하지 않는 가장 단순한 MLP 베이스라인.

    목적:
      시퀀스 인코딩이 성능에 얼마나 기여하는지 측정하기 위한 기준점.
      general + group 피처를 단순 concat 후 다층 퍼셉트론으로 CTR 을 예측한다.

    구조:
      x_general [B, G] ┐
                        ├─ cat ─► [B, G+H] ─► Linear→ReLU→Drop (×N) ─► Linear ─► squeeze ─► [B]
      x_group   [B, H] ┘

    설계 결정:
      - BN/LayerNorm 미적용: 피처가 이미 전처리된 수치형이므로 생략한다.
      - x_seq, seq_len 인자를 받지만 내부에서 사용하지 않는다.
        다른 모델과 동일한 forward 시그니처를 유지하기 위함이다.

    입력:
      x_general [B, G]  — 전처리된 일반 피처
      x_group   [B, H]  — 전처리된 그룹 피처 (flatten)
      x_seq     [B, T]  — 미사용 (시그니처 통일 목적)
      seq_len   [B]     — 미사용
    """

    def __init__(
        self,
        general_dim: int,
        group_dim: int,
        hidden_units: tuple = (512, 256, 128),
        dropout: float = 0.2,
        **_,  # 다른 모델과 동일한 호출 방식을 허용하기 위해 여분 인자를 무시한다.
    ):
        super().__init__()
        in_dim = general_dim + group_dim
        layers = []
        for h in hidden_units:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        x_general: torch.Tensor,
        x_group: torch.Tensor,
        x_seq: torch.Tensor,    # 미사용 — 시그니처 통일
        seq_len: torch.Tensor,  # 미사용 — 시그니처 통일
    ) -> torch.Tensor:
        return self.net(torch.cat([x_general, x_group], dim=1)).squeeze(1)  # [B]


# ===========================================================================
# 모델 2: BatchNorm + LSTM + Deep MLP
# ===========================================================================

class TabularSeqModelV1(nn.Module):
    """
    수치 피처와 수치 시퀀스를 결합하는 가장 단순한 시퀀스 처리 모델.

    목적:
      SimpleMLP 에 LSTM 시퀀스 인코딩을 추가했을 때의 성능 향상을 측정한다.
      피처 교차 없이 단순 concat → MLP 구조로 기준을 설정한다.

    구조:
      x_general [B, G] ┐
                        ├─ cat ─► BatchNorm ─► [B, G+H] ─────────────────────────────┐
      x_group   [B, H] ┘                                                              ├─ cat ─► MLP ─► [B]
      x_seq     [B, T] ──────────────────────────► LSTM ─► h_n [B, lstm_hidden] ──── ┘

    설계 결정:
      - BatchNorm: 수치 피처의 스케일 차이를 정규화해 학습을 안정화한다.
      - LSTM: SeqLSTMEncoder 와 달리 가장 단순한 형태의 인라인 LSTM 을 사용한다.
      - Deep MLP (기본 4개 히든 레이어): 피처 교차 없이 용량으로 성능을 확보한다.

    입력:
      x_general [B, G]  — 전처리된 일반 피처
      x_group   [B, H]  — 전처리된 그룹 피처 (flatten)
      x_seq     [B, T]  — 수치 시퀀스 (패딩 포함)
      seq_len   [B]     — 유효 길이
    """

    def __init__(
        self,
        general_dim: int,
        group_dim: int,
        lstm_hidden: int = 32,
        mlp_hidden: tuple = (1024, 512, 256, 128),
        dropout: float = 0.2,
        **_,
    ):
        super().__init__()
        d_feats = general_dim + group_dim
        self.bn   = nn.BatchNorm1d(d_feats)
        self.lstm = nn.LSTM(input_size=1, hidden_size=lstm_hidden, batch_first=True)

        layers, in_dim = [], d_feats + lstm_hidden
        for h in mlp_hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        x_general: torch.Tensor,
        x_group: torch.Tensor,
        x_seq: torch.Tensor,
        seq_len: torch.Tensor,
    ) -> torch.Tensor:
        # general + group 피처를 합쳐 BatchNorm 으로 정규화한다.
        x = self.bn(torch.cat([x_general, x_group], dim=1))  # [B, G+H]

        # 시퀀스를 LSTM 으로 인코딩해 마지막 hidden 을 추출한다.
        packed = nn.utils.rnn.pack_padded_sequence(
            x_seq.unsqueeze(-1), seq_len.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)  # h_n: [1, B, lstm_hidden]

        # 정규화된 피처와 시퀀스 벡터를 concat 해 MLP 에 입력한다.
        return self.mlp(torch.cat([x, h_n[-1]], dim=1)).squeeze(1)  # [B]


# ===========================================================================
# 모델 3: 그룹 투영 + LSTM + CrossLayer (DCN 스타일)
# ===========================================================================

class TabularSeqModelDCN(nn.Module):
    """
    그룹별 선형 투영과 CrossLayer 로 피처 교차 상호작용을 명시적으로 학습하는 모델.

    목적:
      TabularSeqModelV1 의 단순 concat 구조를 개선한다.
      general/group 피처를 낮은 차원으로 압축한 뒤 CrossLayer 로 교차를 학습한다.

    구조:
      x_general [B, G] ──► Linear→ReLU→LayerNorm ──► [B, gp] ──┐
      x_group   [B, H] ──► Linear→ReLU→LayerNorm ──► [B, hp] ──┼─ cat ─► x0 [B, fused]
      x_seq     [B, T] ──► LSTM ──► h_n ──────────── [B, lh] ──┘
                                                                    │
                              x0 ──► CrossLayer × N ──► xl ──► MLP ─► [B]

      fused = general_proj_dim + group_proj_dim + lstm_hidden

    설계 결정:
      - 그룹 투영: 고차원 그룹 피처를 낮은 차원으로 압축해 과적합을 방지한다.
      - LayerNorm: 투영 후 분포를 안정화해 CrossLayer 입력 품질을 높인다.
      - CrossLayer: 압축된 표현에서 2차 이상의 피처 교차를 명시적으로 학습한다.

    입력:
      x_general [B, G]  — 전처리된 일반 피처
      x_group   [B, H]  — 전처리된 그룹 피처 (flatten)
      x_seq     [B, T]  — 수치 시퀀스 (패딩 포함)
      seq_len   [B]     — 유효 길이
    """

    def __init__(
        self,
        general_dim: int,
        group_dim: int,
        general_proj_dim: int = 32,
        group_proj_dim: int = 32,
        lstm_hidden: int = 64,
        num_cross_layers: int = 2,
        mlp_hidden: tuple = (256, 128),
        dropout: float = 0.2,
        **_,
    ):
        super().__init__()

        # 일반 피처 투영: 고차원 → 저차원 압축
        self.gen_proj = nn.Linear(general_dim, general_proj_dim)
        self.gen_norm = nn.LayerNorm(general_proj_dim)

        # 그룹 피처 투영: 고차원 → 저차원 압축
        self.grp_proj = nn.Linear(group_dim, group_proj_dim)
        self.grp_norm = nn.LayerNorm(group_proj_dim)

        # 시퀀스 인코더 (인라인 LSTM)
        self.lstm = nn.LSTM(input_size=1, hidden_size=lstm_hidden, batch_first=True)

        # 교차 레이어: 압축된 표현에서 고차 피처 교차를 학습한다.
        fused_dim = general_proj_dim + group_proj_dim + lstm_hidden
        self.cross_layers = nn.ModuleList([CrossLayer(fused_dim) for _ in range(num_cross_layers)])

        # 최종 분류 MLP
        layers, in_dim = [], fused_dim
        for h in mlp_hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        x_general: torch.Tensor,
        x_group: torch.Tensor,
        x_seq: torch.Tensor,
        seq_len: torch.Tensor,
    ) -> torch.Tensor:
        # 일반·그룹 피처를 각각 투영·정규화한다.
        xg = self.gen_norm(torch.relu(self.gen_proj(x_general)))  # [B, gp]
        xh = self.grp_norm(torch.relu(self.grp_proj(x_group)))    # [B, hp]

        # 시퀀스를 LSTM 으로 인코딩한다.
        packed = nn.utils.rnn.pack_padded_sequence(
            x_seq.unsqueeze(-1), seq_len.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)  # h_n: [1, B, lstm_hidden]

        # 세 표현을 합쳐 CrossLayer 에 통과시킨 뒤 MLP 로 예측한다.
        x0 = torch.cat([xg, xh, h_n[-1]], dim=1)  # [B, fused]
        xl = x0
        for cl in self.cross_layers:
            xl = cl(x0, xl)

        return self.mlp(xl).squeeze(1)  # [B]


# ===========================================================================
# 모델 4: SeqLSTMEncoder 모듈화 + CrossLayer + 경량 MLP
# ===========================================================================

class CTRModelLSTM(nn.Module):
    """
    SeqLSTMEncoder 를 독립 모듈로 분리하고 양방향 LSTM 을 지원하는 CTR 모델.

    목적:
      TabularSeqModelDCN 의 구조를 유지하되 시퀀스 인코더를 재사용 가능한
      SeqLSTMEncoder 모듈로 추출한다. bidir=True 로 양방향 컨텍스트를 활용한다.

    구조:
      x_general [B, G] ──► BatchNorm ──────────────────────────────────────────────┐
      x_group   [B, H] ──► BatchNorm ──────────────────────────────────────────────┼─ cat ─► x0 [B, fused]
      x_seq     [B, T] ──► SeqLSTMEncoder(bidir) ──► [B, H·dirs] ─────────────────┘
                                                                                      │
                                    x0 ──► CrossLayer × N ──► xl ──► MLP ──► [B]

      fused = general_dim + group_dim + lstm_hidden × (2 if bidir else 1)

    TabularSeqModelDCN 대비 변경 사항:
      - 그룹 투영 제거: 투영 없이 BatchNorm 만으로 정규화한다 (파라미터 감소).
      - SeqLSTMEncoder: bidir 지원, LayerNorm 출력 정규화 내장.
      - MLP 단순화: 단일 히든 레이어로 경량화한다.

    입력:
      x_general [B, G]  — 전처리된 일반 피처
      x_group   [B, H]  — 전처리된 그룹 피처 (flatten)
      x_seq     [B, T]  — 수치 시퀀스 (패딩 포함)
      seq_len   [B]     — 유효 길이
    """

    def __init__(
        self,
        general_dim: int,
        group_dim: int,
        lstm_hidden: int = 64,
        bidir: bool = False,
        num_cross_layers: int = 2,
        mlp_hidden: int = 128,
        dropout: float = 0.2,
        **_,
    ):
        super().__init__()
        self.seq_enc = SeqLSTMEncoder(hidden_dim=lstm_hidden, bidir=bidir)
        fused_dim    = general_dim + group_dim + self.seq_enc.out_dim

        # 입력 차원이 0이면 Identity 로 대체해 빈 피처 그룹을 방어한다.
        self.bn_general = nn.BatchNorm1d(general_dim) if general_dim > 0 else nn.Identity()
        self.bn_group   = nn.BatchNorm1d(group_dim)   if group_dim   > 0 else nn.Identity()

        self.cross = nn.ModuleList([CrossLayer(fused_dim) for _ in range(num_cross_layers)])
        self.mlp   = nn.Sequential(
            nn.Linear(fused_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(
        self,
        x_general: torch.Tensor,
        x_group: torch.Tensor,
        x_seq: torch.Tensor,
        seq_len: torch.Tensor,
    ) -> torch.Tensor:
        xg   = self.bn_general(x_general)   # [B, G]
        xh   = self.bn_group(x_group)       # [B, H]
        svec = self.seq_enc(x_seq, seq_len)  # [B, out_dim]

        # 세 표현을 합쳐 CrossLayer 체인에 통과시킨다.
        x0 = torch.cat([xg, xh, svec], dim=1)  # [B, fused]
        xl = x0
        for cl in self.cross:
            xl = cl(x0, xl)

        return self.mlp(xl).squeeze(1)  # [B]


# ===========================================================================
# 모델 레지스트리 및 빌더
# ===========================================================================

# 단일 진실 소스(single source of truth): 모델 키와 클래스의 매핑.
# 노트북에서 MODEL_NAME 변수로 모델을 선택한다.
MODEL_REGISTRY: Dict[str, type] = {
    'mlp'    : SimpleMLP,
    'v1'     : TabularSeqModelV1,
    'dcn'    : TabularSeqModelDCN,
    'ctrlstm': CTRModelLSTM,
}

# 모델별 기본 하이퍼파라미터.
# data-dependent 파라미터(general_dim, group_dim)는 포함하지 않는다.
# 노트북에서 실험별로 값을 덮어쓸 수 있다.
MODEL_KWARGS: Dict[str, dict] = {
    'mlp'    : dict(hidden_units=(512, 256, 128), dropout=0.2),
    'v1'     : dict(lstm_hidden=32, mlp_hidden=(1024, 512, 256, 128), dropout=0.2),
    'dcn'    : dict(general_proj_dim=32, group_proj_dim=32,
                    lstm_hidden=64, num_cross_layers=2, mlp_hidden=(256, 128), dropout=0.2),
    'ctrlstm': dict(lstm_hidden=64, bidir=True, num_cross_layers=3,
                    mlp_hidden=128, dropout=0.2),
}


def build_model(name: str, **kwargs) -> nn.Module:
    """
    MODEL_REGISTRY 에서 모델을 생성한다.

    Args:
        name    : MODEL_REGISTRY 에 등록된 모델 키
        **kwargs: 모델 생성자에 전달할 파라미터
                  (일반적으로 general_dim, group_dim 과 MODEL_KWARGS[name] 을 합쳐 전달한다)
    Returns:
        초기화된 nn.Module 인스턴스
    Raises:
        ValueError: 등록되지 않은 이름 전달 시
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"미등록 모델: '{name}'. "
            f"선택 가능: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name](**kwargs)
