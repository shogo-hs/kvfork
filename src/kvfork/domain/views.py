"""一覧の番号の振り方と、2 本の一覧（同じ一覧を逆に並べたもの）の結果の合わせ方。

先読みは一覧の前にある候補ほど上位に出やすい。同じ一覧を逆に並べて番号を振り直した 2 本目も読ませ、
2 本の確率を 1 本目の番号にそろえて平均すると、並びの偏りを打ち消せる。
「まだ手がかりが無い」（予約番号）だけは平均せず、2 本がそろって言ったときだけ強く数える。
予約番号を除いた 1 位が 2 本で同じ行なら、手がかりはあるとみなして予約番号を外す。並びも番号も違う 2 本が、
手がかりの無いまま同じ行を選ぶことは少ないため。

1 位はいつも今の返事だけで決める。2 位から下は、同じ話の直前の返事にあった行も、確率を割り引いて候補に残す。
話が数文字進んだだけで、有力だった行が上位から消えることがあるため。
"""

from collections.abc import Sequence

from kvfork.domain.protocol import NONE, Answer

# 行の中身と関係なく出やすい番号（Qwen 3.8 27B で実測）。2 本目では別の行に当たるので、片方だけの支持は当てにしない
HABIT = "0999"
KEEP = 0.5  # これまでの返事の行の確率に、1 回さかのぼるごとに掛ける割合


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
    予約番号（9999）は平均ではなく低いほうを使い、片方の一覧で答えが見つかったときに上へ残らないようにする。
    予約番号を除いた 1 位が 2 本で同じ行なら、予約番号は返さない。
    中身と関係なく出やすい番号（HABIT）は、もう片方の上位に同じ行が無ければ捨てる。一覧に無い番号も捨てる。
    これまでの返事（answer.before）の行は、確率を割り引いて 2 位から下に入れる。1 位と予約番号は今の返事だけで決め、
    今の返事に使える番号が無ければ何も返さない。

    Args:
        answer: Q の返事。
        count: 一覧の行の数。
        top: 返す件数。

    Returns:
        (1 本目の番号, 確率) の、確率の高い順の上位 top 件。これまでの返事から残した行の確率は、
        割り引いたあとの値で、1 位の確率を超えない。
    """
    ranked = sorted(_scores(answer, count).items(), key=lambda kv: -kv[1])
    if not ranked:
        return []
    first, best = ranked[0]
    rest = dict(ranked[1:])
    for back, old in enumerate(answer.before, 1):
        for row, prob in _scores(old, count).items():
            if row not in (first, NONE):
                rest[row] = max(rest.get(row, 0.0), prob * KEEP**back)
    others = sorted(rest.items(), key=lambda kv: -kv[1])
    return [(first, best), *((row, min(prob, best)) for row, prob in others)][:top]


def _scores(answer: Answer, count: int) -> dict[str, float]:
    """返事 1 つの 2 本の上位を、1 本目の番号ごとの確率にまとめる（これまでの返事は見ない）。

    Args:
        answer: Q の返事。
        count: 一覧の行の数。

    Returns:
        1 本目の番号 → 確率。予約番号はそのまま入る。
    """
    second = reversed_numbers(count)
    views = [_by_row(answer.ids, answer.probs, {number: number for number in second})]
    if answer.alt_ids:
        views.append(_by_row(answer.alt_ids, answer.alt_probs, second))
    score: dict[str, float] = {}
    for row in dict.fromkeys(row for view in views for row in view):
        found = [view[row] for view in views if row in view]
        if len(found) < len(views) and found[0][0] == HABIT:
            continue
        probs = [prob for _, prob in found] + [0.0] * (len(views) - len(found))
        score[row] = min(probs) if row == NONE else sum(p / len(views) for p in probs)
    leaders = [next((row for row in view if row != NONE), None) for view in views]
    if len(views) > 1 and leaders[0] is not None and leaders[0] == leaders[1]:
        score.pop(NONE, None)
    return score


def _by_row(
    ids: Sequence[str], probs: Sequence[float], to_first: dict[str, str]
) -> dict[str, tuple[str, float]]:
    """一覧 1 本の上位を、1 本目の番号で引けるようにする。一覧に無い番号は捨てる。

    Args:
        ids: その一覧での番号。
        probs: ids と同じ並びの確率。
        to_first: その一覧の番号 → 1 本目の番号。

    Returns:
        1 本目の番号 → (その一覧での番号, 確率)。予約番号はそのまま入る。
    """
    known = {**to_first, NONE: NONE}
    return {known[n]: (n, p) for n, p in zip(ids, probs, strict=True) if n in known}
