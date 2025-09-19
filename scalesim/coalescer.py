import numpy as np
from typing import Dict, Tuple, Optional

class Coalescer:
    """
    - secure_bits -> 'SEC_STORE'에, unsecure_bits -> 'UNS_STORE'에 저장
    - 주소 단위 : 'FP16 워드 인덱스(2바이트 단위)' (바이트 주소면 //2 스케일 필요)
    - 128B burst(= 64 FP16 words)를 위한 라인 경계 계산 포함
    """

    def __init__(self, secure_bits=8, word_bytes= 2, line_bytes = 128):
        assert 1 <= secure_bits <= 16
        self.fp_bits: int = 16
        self.secure_bits: int = secure_bits
        self.unsecure_bits: int = self.fp_bits - self.secure_bits

        self.word_bytes: int = word_bytes      # FP16이면 2
        self.line_bytes: int = line_bytes      # 128B 버스트
        self.words_per_line: int = self.line_bytes // self.word_bytes  # 128B/2B=64 word

        # 마스크(상위 secure_bits, 하위 unsecure_bits)
        self.sec_mask_bits: int = (1 << self.secure_bits) - 1
        self.uns_mask_bits: int = (1 << self.unsecure_bits) - 1
        self.sec_shift: int = self.unsecure_bits  # 상위 비트를 만들/합칠 때 쉬프트 양

        # 간단한 key: (kind, addr_word) -> 저장 파트
        self.SEC_STORE: Dict[Tuple[str, int], int] = {}
        self.UNS_STORE: Dict[Tuple[str, int], int] = {}

    # -------------------------
    # 기본 split/merge 비트 연산
    # -------------------------
    def split_u16(self, u16: int) -> Tuple[int, int]:
        """FP16 16비트를 (상위 secure, 하위 unsecure)로 분리"""
        u16 &= 0xFFFF
        sec = (u16 >> self.unsecure_bits) & self.sec_mask_bits
        uns = u16 & self.uns_mask_bits
        return sec, uns

    def merge_parts(self, sec: int, uns: int) -> int:
        """(secure, unsecure) 파트를 다시 16비트로 병합"""
        u16 = ((sec & self.sec_mask_bits) << self.unsecure_bits) | (uns & self.uns_mask_bits)
        return u16 & 0xFFFF

    # -------------------------
    # 128B 라인 경계/버스트 보조
    # -------------------------
    def line_base(self, addr_word: int) -> int:
        """128B 라인 기준 워드 인덱스 기준으로 라인 시작 주소"""
        return (addr_word // self.words_per_line) * self.words_per_line

    # -------------------------
    # 저장소 I/O (분리 저장 가정)
    # -------------------------
    def write_value_split(self, addr_word: int, kind: str, u16_value: int):
        """FP16 값을 상/하위로 쪼개서 각각의 STORE에 기록"""
        sec, uns = self.split_u16(u16_value)
        self.SEC_STORE[(kind, addr_word)] = sec
        self.UNS_STORE[(kind, addr_word)] = uns

    def read_value_merged(self, addr_word: int, kind: str) -> int:
        """STORE에서 상/하위 파트를 읽어 다시 16비트로 합치기(없으면 0으로 가정)"""
        sec = self.SEC_STORE.get((kind, addr_word), 0)
        uns = self.UNS_STORE.get((kind, addr_word), 0)
        return self.merge_parts(sec, uns)




    # -------------------------
    # merge_bits_before_compute
    # -------------------------

    def merge_bits_before_compute(self, cycle: int,
                                 ifmap_addrs: np.ndarray,
                                 filter_addrs: np.ndarray):
        
        #activation
        ifmap_list = [int(a) for a in ifmap_addrs.flatten() if int(a) != -1]
        
        #weight
        filter_list = [int(a) for a in filter_addrs.flatten() if int(a) != -1]

        # 128B 버스트 통계(몇 라인을 건드렸는지)
        ifmap_lines = { self.line_base(a) for a in ifmap_list }
        filter_lines = { self.line_base(a) for a in filter_list }

        # 실제 병합 read (값이 없으면 0)
        merged_count = 0
        sample_u16: Optional[int] = None

        for a in ifmap_list:
            u = self.read_value_merged(a, kind="ifmap")
            merged_count += 1
            if sample_u16 is None:
                sample_u16 = u

        for a in filter_list:
            u = self.read_value_merged(a, kind="filter")
            merged_count += 1
            if sample_u16 is None:
                sample_u16 = u

        # 로그
        print(f"[cycle {cycle}] IFMAP={len(ifmap_list)}({len(ifmap_lines)} lines) "
              f"FILTER={len(filter_list)}({len(filter_lines)} lines) → merged {merged_count}")
        if sample_u16 is not None:
            # half로 보기(선택): 실제 변환 필요 없으면 주석처리
            try:
                f16 = np.frombuffer(np.array([sample_u16], dtype=np.uint16).tobytes(),
                                    dtype=np.float16)[0]
                print(f"  sample u16=0x{sample_u16:04X}, f16={float(f16)}")
            except Exception:
                print(f"  sample u16=0x{sample_u16:04X}")

    # -------------------------
    # separate_bits_after_compute
    # -------------------------
    def separate_bits_after_compute(self, cycle: int,
                                   ofmap_addrs: np.ndarray,
                                   ofmap_values_u16: Optional[np.ndarray] = None):
        """
        연산 직후: ofmap 값을 상/하위 파트로 다시 쪼개 저장.
        - ofmap_values_u16가 None이면 주소만 보고 통계/로그만 출력
        """
        # output = activation
        ofmap_list = [int(a) for a in ofmap_addrs.flatten() if int(a) != -1]

        # 값이 있으면 실제 분리 저장
        if ofmap_values_u16 is not None and ofmap_values_u16.size:
            flat_vals = ofmap_values_u16.astype(np.uint16).flatten().tolist()
            n = min(len(ofmap_list), len(flat_vals))
            for i in range(n):
                self.write_value_split(ofmap_list[i], kind="ofmap", u16_value=int(flat_vals[i]))

        print(f"[cycle {cycle}] OFMAP={len(ofmap_list)} → "
              f"SEC_STORE={len(self.SEC_STORE)}, UNS_STORE={len(self.UNS_STORE)}")
