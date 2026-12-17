"""kvfork のクライアント（依存は標準ライブラリだけ）。

- `Kvfork`: プログラムを子プロセスで動かし、命令を 1 つずつ送る。
- `escape`・`field`・`parse_answer`・`parse_probs`: 命令の文字の逃がし方と、返事の読み方。
- `numbered`・`listing`・`reversed_listing`・`reversed_numbers`・`merge`: 一覧の番号の振り方と、2 本の一覧の合わせ方。
"""

from kvfork.adapters.outbound.client import Kvfork
from kvfork.domain.protocol import (
    MAX_JUDGE,
    MAX_TOP,
    NONE,
    Answer,
    escape,
    field,
    parse_answer,
    parse_probs,
)
from kvfork.domain.views import listing, merge, numbered, reversed_listing, reversed_numbers

__all__ = [
    "MAX_JUDGE",
    "MAX_TOP",
    "NONE",
    "Answer",
    "Kvfork",
    "escape",
    "field",
    "listing",
    "merge",
    "numbered",
    "parse_answer",
    "parse_probs",
    "reversed_listing",
    "reversed_numbers",
]
