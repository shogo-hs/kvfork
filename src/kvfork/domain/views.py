"""一覧の番号の振り方と、2 本の一覧（同じ一覧を逆に並べたもの）の結果の合わせ方。

先読みは一覧の前にある候補ほど上位に出やすい。同じ一覧を逆に並べて番号を振り直した 2 本目も読ませ、
2 本の確率を 1 本目の番号にそろえて平均すると、並びの偏りを打ち消せる。
「まだ手がかりが無い」（予約番号）だけは平均せず、2 本がそろって言ったときだけ強く数える。
予約番号を除いた 1 位が 2 本で同じ行なら、手がかりはあるとみなして予約番号を外す。並びも番号も違う 2 本が、
手がかりの無いまま同じ行を選ぶことは少ないため。

直近の文だけを読んだ答えもあれば、行の確率は 3 つの読みの平均にする。2 本の一覧はどちらも発話の全部を読むので、話が次の
質問に移っても、終わった質問の行を選び続けることがあるため。手がかりの有無は、全部を読んだ 2 本だけで決める。

1 位はいつも今の返事だけで決める。2 位から下は、同じ話の直前の返事にあった行も、確率を割り引いて候補に残す。
話が数文字進んだだけで、有力だった行が上位から消えることがあるため。

有力な行を発話のあとに書き直して見比べた答えもあれば、上位の行の並び順を決め直すのにだけ使う。書き直した行どうしは
よく見分けられるが、ほかの行を探す力と、手がかりが無いと見分ける力は弱まるため。

予約番号が 1 位でも、上位の行を 1 件ずつ確かめた答えがあれば、一覧で予約番号とどれだけ競っていたかと掛け合わせ、
両方を合わせて答えになりそうな行を 1 位に上げて、予約番号を外す。
"""

from collections.abc import Sequence

from kvfork.domain.protocol import MAX_TOP, NONE, Answer

# 行の中身と関係なく出やすい番号（Qwen 3.8 27B で実測）。2 本目では別の行に当たるので、片方だけの支持は当てにしない
HABIT = "0999"
# 1 件ずつ確かめた「はい」の確率 × 一覧での確率が、予約番号の確率のこの割合以上なら、答えになるとみなす
FITS = 0.02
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
    2 本がそろい、直近の文だけの読みもあれば、行の確率は 3 つの平均にする（予約番号の決め方は変えない）。
    中身と関係なく出やすい番号（HABIT）は、ほかの番号で同じ行を挙げた読みが無ければ捨てる。一覧に無い番号も捨てる。
    これまでの返事（answer.before）の行は、確率を割り引いて 2 位から下に入れる。1 位と予約番号は今の返事だけで決め、
    今の返事に使える番号が無ければ何も返さない。
    予約番号が 1 位でも、確かめて答えになるとみなせる行（answer.fit_ids）があれば、その行を 1 位にし、予約番号は返さない。
    見比べた答え（answer.check_ids）があれば、最後に上位の行の並び順だけを決め直す（_reorder）。

    Args:
        answer: Q の返事。
        count: 一覧の行の数。
        top: 返す件数。

    Returns:
        (1 本目の番号, 確率) の、確率の高い順の上位 top 件。これまでの返事から残した行の確率は、
        割り引いたあとの値で、1 位の確率を超えない。見比べて並び順を替えたときも、順位ごとの確率は替えない。
    """
    ranked = _lift(sorted(_scores(answer, count).items(), key=lambda kv: -kv[1]), answer)
    if not ranked:
        return []
    first, best = ranked[0]
    rest = dict(ranked[1:])
    for back, old in enumerate(answer.before, 1):
        for row, prob in _scores(old, count).items():
            if row not in (first, NONE):
                rest[row] = max(rest.get(row, 0.0), prob * KEEP**back)
    others = sorted(rest.items(), key=lambda kv: -kv[1])
    found = [(first, best), *((row, min(prob, best)) for row, prob in others)]
    return (_reorder(found[:MAX_TOP], answer, count) + found[MAX_TOP:])[:top]


def _lift(ranked: list[tuple[str, float]], answer: Answer) -> list[tuple[str, float]]:
    """予約番号が 1 位のとき、1 件ずつ確かめて答えになるとみなせる行を 1 位に上げ、予約番号を外す。

    一覧から選ばせた確率と、1 件だけを見せた「はい」の確率は、別の読み方で得た手がかりなので掛け合わせる。一覧で予約番号と
    競っていた行は「はい」が弱くても上げ、一覧でほとんど選ばれなかった行は「はい」が強いときだけ上げる。

    Args:
        ranked: 今の答え（確率の高い順）。
        answer: Q の返事。

    Returns:
        並べ直した答え。上げるのは、掛け合わせた値がいちばん高い 1 行だけ。それが線（FITS）に届かなければそのまま。
        上げた行の確率は、外した予約番号の確率にする（_reorder と同じく、1 位の確率は替えない）。
    """
    yes = dict(zip(answer.fit_ids, answer.fit_probs, strict=True))
    both = {row: prob * yes[row] for row, prob in ranked if row in yes}
    if not both or ranked[0][0] != NONE:
        return ranked
    none = ranked[0][1]
    lifted = max(both, key=lambda row: both[row])
    if both[lifted] < none * FITS:
        return ranked
    return [(lifted, none), *(kv for kv in ranked if kv[0] not in (NONE, lifted))]


def _reorder(found: list[tuple[str, float]], answer: Answer, count: int) -> list[tuple[str, float]]:
    """見比べた答えで、上位の行の並び順だけを決め直す。

    見比べた行のあいだで、今の確率と、見比べた確率（合計を今の確率の合計にそろえる）を平均して並べる。返す行の顔ぶれ、
    予約番号の順位、順位ごとの確率は替えない。予約番号が 1 位なら何もしない。

    Args:
        found: 今の答えの上位（確率の高い順）。
        answer: Q の返事。
        count: 一覧の行の数。

    Returns:
        並べ直した上位。
    """
    check = _by_row(answer.check_ids, answer.check_probs, reversed_numbers(count))
    both = {row: prob for row, prob in found if row != NONE and row in check}
    total = sum(check[row][1] for row in both)
    if len(both) < 2 or total <= 0 or found[0][0] == NONE:
        return found
    scale = sum(both.values()) / total
    score = {row: (both[row] + check[row][1] * scale) / 2 if row in both else p for row, p in found}
    rows = iter(sorted((row for row, _ in found if row != NONE), key=lambda row: -score[row]))
    return [(row if row == NONE else next(rows), prob) for row, prob in found]


def _scores(answer: Answer, count: int) -> dict[str, float]:
    """返事 1 つの上位（一覧ごとと、直近の文だけの読み）を、1 本目の番号ごとの確率にまとめる（これまでの返事は見ない）。

    Args:
        answer: Q の返事。
        count: 一覧の行の数。

    Returns:
        1 本目の番号 → 確率。予約番号はそのまま入る。
    """
    second = reversed_numbers(count)
    same = {number: number for number in second}
    views = [_by_row(answer.ids, answer.probs, same)]
    if answer.alt_ids:
        views.append(_by_row(answer.alt_ids, answer.alt_probs, second))
    reads = list(views)
    if answer.ids and answer.alt_ids and answer.recent_ids:
        reads.append(_by_row(answer.recent_ids, answer.recent_probs, same))
    score: dict[str, float] = {}
    for row in dict.fromkeys(row for read in reads for row in read):
        if row == NONE:
            score[row] = min(view[row][1] if row in view else 0.0 for view in views)
            continue
        found = [read[row] for read in reads if row in read]
        if len(found) < len(reads) and all(number == HABIT for number, _ in found):
            continue
        score[row] = sum(prob / len(reads) for _, prob in found)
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
