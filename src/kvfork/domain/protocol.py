r"""kvfork のプログラムと 1 行 1 命令でやり取りする決まり（命令の文字の逃がし方と、返事の読み方）。

命令は 1 行で送るので、本文の改行は \n、バックスラッシュは \\ と書く。欄はタブで区切るので、欄の中のタブは空白にする。
"""

from collections.abc import Sequence
from dataclasses import dataclass

NONE = "9999"  # 一覧の外の予約番号（「まだ手がかりが無い」などに使う）。一覧の番号は 0000..9998
MAX_TOP = 3  # Q で読める番号の件数の上限（プログラムの MAX_TOP と同じ）
MAX_BEFORE = 2  # 返事に添える、同じ話のこれまでの返事の数（merge が 2 位から下を選ぶのに使う）
MAX_JUDGE = 16  # J で 1 命令に送れる候補の上限（プログラムの MAX_JUDGE と同じ）


@dataclass(frozen=True)
class Answer:
    """Q の返事（番号の上位と確率）。

    Attributes:
        ids: 1 本目の一覧の番号（確率の高い順）。
        probs: ids と同じ並びの確率。
        alt_ids: 2 本目の一覧の番号（2 本目を読ませていなければ空）。
        alt_probs: alt_ids と同じ並びの確率。
        recent_ids: 発話のうち直近の文だけを読んだときの、1 本目の一覧の番号（その読みが無ければ空）。
            1 本目の一覧で発話の全部を読むのと交代で読むので、ids とのどちらかは 1 つ前の Q の時点の答えになる。
        recent_probs: recent_ids と同じ並びの確率。
        check_ids: 前の Q（無ければ今の Q）で有力だった行を発話のあとに書き直し、もう一度見比べさせた番号
            （2 本目の一覧の番号。見比べなければ空）。書き直した行に寄りやすいので、上位の並び順にだけ使う。
        check_probs: check_ids と同じ並びの確率（前の Q の行なら、上 3 桁まで。3 桁が同じ番号どうしは
            等分。今の Q の行なら、見比べた行の中での割合）。
        before: 同じ話のこれまでの返事（新しい順に MAX_BEFORE 個まで。クライアントが添える）。
        fit_ids: 「まだ手がかりが無い」が 1 位だったときに、答えになるかを 1 件ずつ確かめた行の番号（1 本目の一覧の
            番号。確かめなければ空）。
        fit_probs: fit_ids と同じ並びの、答えになる（「はい」の）確率。行どうしで足しても 1 にならない。
    """

    ids: tuple[str, ...]
    probs: tuple[float, ...]
    alt_ids: tuple[str, ...] = ()
    alt_probs: tuple[float, ...] = ()
    recent_ids: tuple[str, ...] = ()
    recent_probs: tuple[float, ...] = ()
    check_ids: tuple[str, ...] = ()
    check_probs: tuple[float, ...] = ()
    before: tuple[Answer, ...] = ()
    fit_ids: tuple[str, ...] = ()
    fit_probs: tuple[float, ...] = ()


def escape(text: str) -> str:
    r"""命令の本文に入れる文字の \ と改行を逃がす（プログラムの unescape で元に戻る）。

    Args:
        text: 元の文字。

    Returns:
        1 行に収まる文字。
    """
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def field(text: str) -> str:
    """タブで区切る命令の欄に入れる文字にする（タブは空白にしてから逃がす）。

    Args:
        text: 元の文字。

    Returns:
        欄に入れる文字。
    """
    return escape(text.replace("\t", " "))


def _numbers(ids: str, probs: str) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """カンマ区切りの番号と確率を、同じ長さの組にする。"""
    if not ids:
        return (), ()
    numbers = tuple(ids.split(","))
    values = tuple(float(p) for p in probs.split(","))
    if len(numbers) != len(values):
        raise ValueError(f"番号と確率の数が合いません: {ids!r} {probs!r}")
    return numbers, values


def parse_answer(fields: Sequence[str]) -> Answer:
    """Q の返事の欄（OK の後ろ）を読む。

    Args:
        fields: 番号のカンマ区切り、確率のカンマ区切り、内訳（名前=値）の欄。

    Returns:
        番号と確率。2 本目の一覧があれば alt_ids・alt_probs、直近の文だけの読みがあれば recent_ids・recent_probs、
        見比べがあれば check_ids・check_probs、1 件ずつ確かめた行があれば fit_ids・fit_probs も入る。

    Raises:
        ValueError: 欄が足りないか、番号と確率の数が合わない場合。
    """
    if len(fields) < 2:
        raise ValueError(f"Q の返事の形が違います: {list(fields)}")
    ids, probs = _numbers(fields[0], fields[1])
    info = dict(x.split("=", 1) for x in fields[2:] if "=" in x)
    alt_ids, alt_probs = _numbers(info.get("alt_ids", ""), info.get("alt_p", ""))
    recent_ids, recent_probs = _numbers(info.get("recent_ids", ""), info.get("recent_p", ""))
    check_ids, check_probs = _numbers(info.get("check_ids", ""), info.get("check_p", ""))
    fit_ids, fit_probs = _numbers(info.get("fit_ids", ""), info.get("fit_p", ""))
    return Answer(
        ids,
        probs,
        alt_ids,
        alt_probs,
        recent_ids,
        recent_probs,
        check_ids,
        check_probs,
        fit_ids=fit_ids,
        fit_probs=fit_probs,
    )


def parse_probs(fields: Sequence[str]) -> list[float]:
    """J の返事の欄（OK の後ろ）から、候補ごとの「はい」の確率を読む。

    Args:
        fields: 確率のカンマ区切りと内訳の欄。

    Returns:
        候補と同じ並びの確率。
    """
    return [float(x) for x in fields[0].split(",")]
