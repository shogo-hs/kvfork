"""一覧の番号の振り方と、2 本の一覧（同じ一覧を逆に並べたもの）の結果の合わせ方。

先読みは一覧の前にある候補ほど上位に出やすい。同じ一覧を逆に並べて番号を振り直した 2 本目も読ませ、
2 本の確率を 1 本目の番号にそろえて平均すると、並びの偏りを打ち消せる。
"""

from collections.abc import Sequence

from kvfork.domain.protocol import NONE, Answer


def numbered(rows: Sequence[str]) -> dict[str, str]:
    """行に 4 桁の通し番号（0000 から）を振る。

    Args:
        rows: 一覧の行（候補の文字）。

    Returns:
        番号 → 行。

    Raises:
        ValueError: 行が予約番号（9999）に届くほど多い場合。
    """
    if len(rows) >= int(NONE):
        raise ValueError(f"一覧は {NONE} 件未満にしてください: {len(rows)}")
    return {f"{i:04d}": row for i, row in enumerate(rows)}


def reversed_numbers(count: int) -> dict[str, str]:
    """2 本目の一覧（1 本目を逆に並べて番号を振り直したもの）の番号を、1 本目の番号に直す対応を作る。

    Args:
        count: 一覧の行の数。

    Returns:
        2 本目の番号 → 1 本目の番号。
    """
    return {f"{i:04d}": f"{count - 1 - i:04d}" for i in range(count)}


def listing(rows: dict[str, str]) -> str:
    """番号を振った行を、1 行に「番号 空白 行」を並べた一覧の文字にする。

    Args:
        rows: 番号 → 行。

    Returns:
        一覧の文字（行は改行で区切る）。
    """
    return "\n".join(f"{n} {row}" for n, row in rows.items())


def reversed_listing(rows: dict[str, str]) -> str:
    """番号を振った行を逆に並べ、番号を振り直した 2 本目の一覧の文字にする。

    Args:
        rows: 1 本目の番号 → 行（numbered の結果）。

    Returns:
        2 本目の一覧の文字。番号は reversed_numbers で 1 本目に直せる。
    """
    return listing({alt: rows[first] for alt, first in reversed_numbers(len(rows)).items()})


def merge(answer: Answer, count: int, top: int) -> list[tuple[str, float]]:
    """Q の返事の上位を、1 本目の番号と確率の高い順に直す。

    2 本目の上位があれば、番号を 1 本目に直して、2 本の確率を平均する（片方にしか出ない番号は、もう片方を 0 とみる）。
    一覧に無い番号は捨てる。予約番号（9999）は 2 本で同じ番号として合わせる。

    Args:
        answer: Q の返事。
        count: 一覧の行の数。
        top: 返す件数。

    Returns:
        (1 本目の番号, 確率) の、確率の高い順の上位 top 件。
    """
    lists = [(answer.ids, answer.probs, {f"{i:04d}": f"{i:04d}" for i in range(count)})]
    if answer.alt_ids:
        lists.append((answer.alt_ids, answer.alt_probs, reversed_numbers(count)))
    score: dict[str, float] = {}
    for ids, probs, to_first in lists:
        for number, prob in zip(ids, probs, strict=True):
            key = NONE if number == NONE else to_first.get(number)
            if key is not None:
                score[key] = score.get(key, 0.0) + prob / len(lists)
    return sorted(score.items(), key=lambda kv: -kv[1])[:top]
