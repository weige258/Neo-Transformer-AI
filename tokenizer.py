from abc import abstractmethod
import math
import unicodedata

import torch

from config import CONFIG


class Tokenizer:
    @staticmethod
    @abstractmethod
    def encode(text: str) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def decode(tokens: torch.Tensor) -> str:
        raise NotImplementedError


class TextTokenizer(Tokenizer):
    # 特殊 token 放在词表末尾的保留区，偏移随 dict_size 自动推导。
    # 旧实现硬编码 59990（仅适用于 dict_size=60000）：一旦调小 dict_size，
    # 特殊 token 就超出词表范围，nn.Embedding / output_linear 取索引会直接报错。
    # 这里改为「dict_size - 预留数」，dict_size=60000 时仍精确等于 59990，
    # 与旧权重文件完全兼容；调小 dict_size 时偏移同步下移，不再越界。
    _SPECIAL_COUNT = 7
    _SPECIAL_RESERVE = 10  # 末尾预留 10 个位置，其中前 7 个分配给特殊 token
    _DICT_SIZE = int(CONFIG["dict_size"])
    if _DICT_SIZE <= _SPECIAL_RESERVE:
        raise ValueError(
            f"dict_size={_DICT_SIZE} 过小：至少需要 {_SPECIAL_RESERVE + 1} "
            f"才能容纳 {_SPECIAL_COUNT} 个特殊 token 与普通字符"
        )
    _BASE_OFFSET = _DICT_SIZE - _SPECIAL_RESERVE
    UNKNOWN_TOKEN = _BASE_OFFSET + 0
    START_GENERATION_TOKEN = _BASE_OFFSET + 1
    END_GENERATION_TOKEN = _BASE_OFFSET + 2
    HISTORY_CONTEXT_START_TOKEN = _BASE_OFFSET + 3
    HISTORY_CONTEXT_END_TOKEN = _BASE_OFFSET + 4
    THINK_START_TOKEN = _BASE_OFFSET + 5
    THINK_END_TOKEN = _BASE_OFFSET + 6
    # 词表外字符（emoji / 私用区 / 超出 dict_size 的码点）的占位符。
    # 取 '□'(U+25A1)：在 dict_size=60000 范围内、非私用区、非特殊保留区，
    # 因此可正常参与训练与解码。旧实现直接映射为 UNKNOWN 再被 decode 跳过，
    # 导致字符被静默吞掉（'😀' -> ''）。
    PLACEHOLDER_TOKEN = 0x25A1
    _SURROGATE_START = 0xD800
    _SURROGATE_END = 0xDFFF

    @staticmethod
    def _is_valid_token(idx: int) -> bool:
        """检查token ID是否为有效的Unicode码点
        """
        if idx <= 0:
            return False
        # Unicode最大码点是0x10FFFF = 1114111
        if idx > 0x10FFFF:
            return False
        # 【修复】排除Unicode私用区(U+E000-U+F8FF)
        # dict_size=60000 时特殊 token 59990-59996 恰落在私用区，
        # 不排除则外部输入(如爬虫数据)可直接注入特殊token
        if 0xE000 <= idx <= 0xF8FF:
            return False
        # 无论 dict_size 取何值，特殊 token 的保留区都必须排除：
        # 调小 dict_size 后该区间会落在普通 Unicode 区（如 990-996），
        # 若不显式排除，真实字符会被编码成特殊 token 导致数据损坏。
        if TextTokenizer._BASE_OFFSET <= idx < TextTokenizer._BASE_OFFSET + TextTokenizer._SPECIAL_COUNT:
            return False
        return not (TextTokenizer._SURROGATE_START <= idx <= TextTokenizer._SURROGATE_END)

    @staticmethod
    def encode(text: str) -> torch.Tensor:
        if not isinstance(text, str):
            if isinstance(text, float) and (math.isnan(text) or math.isinf(text)):
                text = ""
            else:
                text = str(text)

        if not text:
            return torch.tensor([], dtype=torch.long)

        # Normalize compatibility characters so fullwidth punctuation and alphanumerics map into trainable token range.
        text = unicodedata.normalize('NFKC', text)

        tensor: list[int] = []
        dict_size = int(CONFIG["dict_size"])

        for letter in text:
            idx = ord(letter)
            # 【修复】词表外的码点（emoji、私用区等）不再映射为 UNKNOWN。
            # 旧实现把越界码点编成 UNKNOWN_TOKEN(59990)，而 decode 会直接
            # continue 跳过它，于是 '😀' 经 encode→decode 变成 ''——字符被
            # 静默吞掉，既污染训练数据也让 decode 结果不可信。
            # 这里改用词表内的占位符 '□'(U+25A1)：它在 dict_size 范围内、
            # 可正常参与训练与解码，越界字符至少留下可见痕迹，不再无声消失。
            if TextTokenizer._is_valid_token(idx) and idx < dict_size:
                tensor.append(idx)
            else:
                tensor.append(TextTokenizer.PLACEHOLDER_TOKEN)

        return torch.tensor(tensor, dtype=torch.long)

    @staticmethod
    def decode(tokens: torch.Tensor) -> str:
        text: list[str] = []
        for idx in tokens:
            idx_int = int(idx)
            if idx_int in (
                TextTokenizer.UNKNOWN_TOKEN,
                TextTokenizer.START_GENERATION_TOKEN,
                TextTokenizer.END_GENERATION_TOKEN,
                TextTokenizer.HISTORY_CONTEXT_START_TOKEN,
                TextTokenizer.HISTORY_CONTEXT_END_TOKEN,
                TextTokenizer.THINK_START_TOKEN,
                TextTokenizer.THINK_END_TOKEN,
            ):
                continue
            if not TextTokenizer._is_valid_token(idx_int):
                continue
            text.append(chr(idx_int))
        return "".join(text)


def decode(indices: torch.Tensor) -> str:
    return TextTokenizer.decode(indices)