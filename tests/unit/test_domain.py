"""命令の文字の逃がし方・返事の読み方・一覧の番号と 2 本の合わせ方を確かめる。"""

from dataclasses import replace

import pytest

from kvfork import (
    Answer,
    escape,
    field,
    listing,
    merge,
    numbered,
    parse_answer,
    parse_probs,
    reversed_listing,
    reversed_numbers,
)


def test_escape_keeps_a_command_on_one_line() -> None:
    assert escape("a\\b\nc\td") == "a\\\\b\\nc\td"
    assert field("a\\b\nc\td") == "a\\\\b\\nc d"  # 欄の中のタブは空白にする


def test_parse_answer_reads_one_or_two_views() -> None:
    one = parse_answer(["0001,9999", "0.6,0.4", "suffix_n=3", "read_ms=10"])
    assert one == Answer(("0001", "9999"), (0.6, 0.4))
    two = parse_answer(["0001", "1.0", "out_ms=1", "alt_ids=0002,0000", "alt_p=0.7,0.3", "ms=5"])
    assert two.alt_ids == ("0002", "0000") and two.alt_probs == (0.7, 0.3)


def test_parse_answer_reads_the_recent_sentence_alone() -> None:
    fields = [
        "0001",
        "1.0",
        "alt_ids=0002",
        "alt_p=0.7",
        "recent_ids=0003,0001",
        "recent_p=0.6,0.2",
    ]
    assert parse_answer(fields) == Answer(
        ("0001",), (1.0,), ("0002",), (0.7,), ("0003", "0001"), (0.6, 0.2)
    )


def test_parse_answer_reads_the_checked_rows() -> None:
    got = parse_answer(["0001", "1.0", "check_ids=0002,0003", "check_p=0.6,0.2"])
    assert got == Answer(("0001",), (1.0,), check_ids=("0002", "0003"), check_probs=(0.6, 0.2))


def test_parse_answer_reads_the_confirmed_rows() -> None:
    got = parse_answer(["9999", "0.5", "fit_ids=0002,0003", "fit_p=0.9,0.2"])
    assert got == Answer(("9999",), (0.5,), fit_ids=("0002", "0003"), fit_probs=(0.9, 0.2))


def test_parse_answer_rejects_a_broken_reply() -> None:
    with pytest.raises(ValueError, match="形"):
        parse_answer(["0001"])
    with pytest.raises(ValueError, match="数が合いません"):
        parse_answer(["0001,0002", "0.5"])
    with pytest.raises(ValueError, match="数が合いません"):
        parse_answer(["0001", "1.0", "alt_ids=0001", "alt_p=0.5,0.5"])


def test_parse_probs_reads_the_judge_reply() -> None:
    assert parse_probs(["0.9,0.05", "head_n=3"]) == [0.9, 0.05]


def test_numbered_gives_four_digit_numbers_in_order() -> None:
    assert numbered(["a", "b"]) == {"0000": "a", "0001": "b"}


def test_numbered_rejects_9999_rows() -> None:
    assert len(numbered(["x"] * 9998)) == 9998  # 0000〜9998 なら予約番号に届かない
    with pytest.raises(ValueError, match="9999"):
        numbered(["x"] * 9999)


def test_the_second_view_is_the_reversed_list_numbered_again() -> None:
    rows = numbered(["a", "b", "c"])
    assert listing(rows) == "0000 a\n0001 b\n0002 c"
    assert reversed_listing(rows) == "0000 c\n0001 b\n0002 a"
    assert reversed_numbers(3) == {"0000": "0002", "0001": "0001", "0002": "0000"}


def test_merge_of_one_view_drops_unknown_numbers_and_keeps_the_order() -> None:
    got = merge(Answer(("0001", "7777", "9999", "0000"), (0.5, 0.3, 0.15, 0.05)), 2, 2)
    assert got == [("0001", 0.5), ("9999", 0.15)]


def test_merge_of_two_views_averages_on_the_first_numbers() -> None:
    answer = Answer(("0000", "9999"), (0.6, 0.4), ("0000", "9999"), (0.9, 0.1))
    # 2 本目の 0000 は、3 行の一覧の 1 本目の 0002
    assert merge(answer, 3, 3) == [("0002", 0.45), ("0000", 0.3), ("9999", 0.1)]


def test_merge_puts_no_clue_first_only_when_both_views_say_so() -> None:
    split = Answer(("9999", "0001"), (0.9, 0.1), ("0000", "9999"), (0.7, 0.2))
    assert merge(split, 3, 3) == [("0002", 0.35), ("9999", 0.2), ("0001", 0.05)]
    one_sided = Answer(("9999",), (0.9,), ("0001",), (0.6,))
    assert merge(one_sided, 3, 3) == [("0001", 0.3), ("9999", 0.0)]
    agreed = Answer(("9999", "0001"), (0.8, 0.2), ("9999", "0000"), (0.6, 0.4))
    assert merge(agreed, 3, 1) == [("9999", 0.6)]


def test_merge_drops_no_clue_when_both_views_lead_with_the_same_row() -> None:
    # 3 行の一覧: 2 本目の 0002 は 1 本目の 0000
    same = Answer(("9999", "0000", "0001"), (0.6, 0.2, 0.1), ("9999", "0002"), (0.5, 0.4))
    assert merge(same, 3, 3) == [("0000", pytest.approx(0.3)), ("0001", 0.05)]
    # 同じ行が 2 本の上位にあっても、片方で 1 位でなければ残す
    second = Answer(("9999", "0001", "0000"), (0.6, 0.2, 0.1), ("9999", "0002"), (0.5, 0.4))
    assert merge(second, 3, 1) == [("9999", 0.5)]
    # 一覧が 1 本なら比べる相手が無く、どちらにも行が無ければ一致とみなさない
    assert merge(Answer(("9999", "0000"), (0.6, 0.2)), 3, 1) == [("9999", 0.6)]
    assert merge(Answer(("9999",), (0.9,), ("9999",), (0.8,)), 3, 3) == [("9999", 0.8)]


def test_merge_drops_the_habit_number_that_only_one_view_supports() -> None:
    # 1,100 行の一覧: 2 本目の 0999 は 1 本目の 0100
    first = Answer(("0999", "0005"), (0.5, 0.2), ("9999",), (0.6,))
    assert merge(first, 1100, 3) == [("0005", 0.1), ("9999", 0.0)]
    second = Answer(("9999", "0005"), (0.6, 0.2), ("0999",), (0.5,))
    assert merge(second, 1100, 3) == [("0005", 0.1), ("9999", 0.0)]
    # 2 本目の番号が 0999 でなければ、1 本目の 0999 に当たる行でも捨てない
    assert merge(Answer(("9999",), (0.6,), ("0100",), (0.5,)), 1100, 1) == [("0999", 0.25)]


def test_merge_keeps_the_habit_number_that_every_view_supports() -> None:
    both = Answer(("0999", "0100"), (0.6, 0.2), ("0100", "0999"), (0.4, 0.1))
    assert merge(both, 1100, 3) == [("0999", 0.5), ("0100", pytest.approx(0.15))]
    assert merge(Answer(("0999",), (0.6,)), 1100, 3) == [("0999", 0.6)]


def test_merge_keeps_recent_rows_below_the_first_at_half_the_probability() -> None:
    old = Answer(("0002", "0001", "9999"), (0.8, 0.1, 0.1))
    older = Answer(("0003", "0002"), (0.6, 0.2))
    now = Answer(("0000", "0001", "0004"), (0.5, 0.3, 0.1), before=(old, older))
    assert merge(now, 5, 5) == [
        ("0000", 0.5),
        ("0002", 0.4),  # 1 つ前の 0.8 の半分。2 つ前の 0.2 の 4 分の 1 より高い
        ("0001", 0.3),  # 今の確率のほうが高いので、そのまま
        ("0003", 0.15),  # 2 つ前の 0.6 の 4 分の 1
        ("0004", 0.1),
    ]
    assert merge(now, 5, 1) == [("0000", 0.5)]


def test_merge_decides_the_first_and_no_clue_from_the_latest_answer_alone() -> None:
    old = Answer(("9999", "0001", "0000"), (0.6, 0.9, 0.3))
    # 前の返事の行は、割り引いても今の 1 位より高ければ、1 位と同じ確率にして下に置く。前の 9999 は戻さない
    assert merge(Answer(("0000",), (0.2,), before=(old,)), 3, 3) == [("0000", 0.2), ("0001", 0.2)]
    # 今の返事に使える番号が無ければ、前の行だけを返さない
    assert merge(Answer(("7777",), (0.9,), before=(old,)), 3, 3) == []


def test_merge_reads_both_views_of_a_recent_answer() -> None:
    old = Answer(("0001",), (0.4,), ("0000",), (0.8,))  # 2 本目の 0000 は 1 本目の 0002
    now = Answer(("0000",), (0.6,), ("0002",), (0.6,), before=(old,))
    assert merge(now, 3, 3) == [("0000", 0.6), ("0002", 0.2), ("0001", 0.1)]


def test_merge_averages_the_recent_sentence_with_both_views() -> None:
    # 5 行の一覧: 2 本目の 0004 は 1 本目の 0000
    old_topic = (("0000", "0001"), (0.5, 0.25), ("0004",), (0.5,))
    assert merge(Answer(*old_topic), 5, 1) == [("0000", 0.5)]
    got = merge(Answer(*old_topic, ("0001", "0002"), (0.89, 0.06)), 5, 3)
    assert [row for row, _ in got] == ["0001", "0000", "0002"]
    assert [prob for _, prob in got] == pytest.approx([0.38, 1 / 3, 0.02])


def test_merge_asks_only_the_full_talk_whether_there_is_a_clue() -> None:
    both = (("9999", "0000"), (0.6, 0.3), ("9999", "0001"), (0.5, 0.3))
    # 直近の文だけの読みの 9999 が高くても低くても、2 本の低いほうを使う
    for ids, probs in [(("9999",), (0.9,)), (("9999",), (0.1,)), (("0002",), (0.9,))]:
        assert ("9999", 0.5) in merge(Answer(*both, ids, probs), 5, 3)
    # 1 位の行がそろったかも、2 本だけで見る
    assert merge(Answer(*both, ("0000",), (0.9,)), 5, 1) == [("9999", 0.5)]


def test_merge_needs_both_views_to_add_the_recent_sentence() -> None:
    recent = (("0002",), (0.9,))
    assert merge(Answer(("0000",), (0.6,), (), (), *recent), 5, 3) == [("0000", 0.6)]
    assert merge(Answer((), (), ("0000",), (0.6,), *recent), 5, 3) == [("0004", 0.3)]


def test_merge_drops_the_habit_number_of_the_same_list_read_twice() -> None:
    # 1,100 行の一覧: 1 本目と直近の文は同じ番号なので、両方が 0999 を挙げても支えにならない
    same = Answer(("0999", "0005"), (0.6, 0.3), ("9999",), (0.1,), ("0999",), (0.6,))
    assert merge(same, 1100, 3) == [("0005", pytest.approx(0.1)), ("9999", 0.0)]
    backed = Answer(("0999",), (0.6,), ("0100",), (0.3,), ("0005",), (0.3,))
    assert [row for row, _ in merge(backed, 1100, 1)] == ["0999"]


def test_merge_uses_the_checked_rows_only_to_order_the_top() -> None:
    # 5 行の一覧: 見比べの番号は 2 本目のもの（0004 は 1 本目の 0000、0003 は 0001）
    ids, probs = ("0000", "0001", "0002"), (0.4, 0.3, 0.1)
    assert merge(Answer(ids, probs, check_ids=("0003", "0004"), check_probs=(0.5, 0.3)), 5, 3) == [
        ("0001", 0.4),  # 順位ごとの確率は替えない
        ("0000", 0.3),
        ("0002", 0.1),
    ]
    # 見比べた確率の大きさではなく割合を使う。差が小さければ、今の順番のまま
    for scale in (1.0, 0.01):
        check = (0.5 * scale, 0.4 * scale)
        got = merge(Answer(ids, probs, check_ids=("0003", "0004"), check_probs=check), 5, 3)
        assert [row for row, _ in got] == ["0000", "0001", "0002"]
    # 上位に無い行は足さず、比べる行が 1 件なら替えない
    for others in (("0000", "0003"), ("7777", "0003")):
        got = merge(Answer(ids, probs, check_ids=others, check_probs=(0.1, 0.9)), 5, 3)
        assert [row for row, _ in got] == ["0000", "0001", "0002"]
    zero = Answer(ids, probs, check_ids=("0003", "0004"), check_probs=(0.0, 0.0))
    assert [row for row, _ in merge(zero, 5, 3)] == ["0000", "0001", "0002"]


def test_merge_orders_the_top_before_cutting_it() -> None:
    answer = Answer(
        ("0000", "0001"), (0.4, 0.3), check_ids=("0003", "0004"), check_probs=(0.9, 0.1)
    )
    assert merge(answer, 5, 1) == [("0001", 0.4)]


def test_merge_keeps_no_clue_where_it_is_when_rows_are_checked() -> None:
    middle = Answer(
        ("0000", "9999", "0001"),
        (0.5, 0.3, 0.2),
        check_ids=("0003", "0004"),
        check_probs=(0.9, 0.1),
    )
    assert merge(middle, 5, 3) == [("0001", 0.5), ("9999", 0.3), ("0000", 0.2)]
    first = replace(middle, ids=("9999", "0000", "0001"))
    assert merge(first, 5, 3) == [("9999", 0.5), ("0000", 0.3), ("0001", 0.2)]
    # 予約番号を見比べに入れても、行とは比べない
    odd = Answer(("0000", "9999"), (0.5, 0.3), check_ids=("9999", "0004"), check_probs=(0.9, 0.1))
    assert merge(odd, 5, 3) == [("0000", 0.5), ("9999", 0.3)]


def test_merge_does_not_reuse_the_check_of_an_older_answer() -> None:
    old = Answer(("0001",), (0.2,), check_ids=("0003", "0004"), check_probs=(0.9, 0.1))
    assert merge(Answer(("0000",), (0.5,), before=(old,)), 5, 3) == [("0000", 0.5), ("0001", 0.1)]


def test_merge_lifts_a_confirmed_row_over_no_clue() -> None:
    ids, probs = ("9999", "0001", "0002"), (0.5, 0.25, 0.1)

    def fit(*found: float) -> list[tuple[str, float]]:
        return merge(Answer(ids, probs, fit_ids=("0001", "0002"), fit_probs=found), 5, 3)

    # 一覧で競っていた行ほど、弱い「はい」でも足りる（線は 0.5 × 0.02 = 0.01）
    assert fit(0.039, 0.09) == [("9999", 0.5), ("0001", 0.25), ("0002", 0.1)]
    assert fit(0.04, 0.0) == [("0001", 0.5), ("0002", 0.1)]  # 予約番号を外し、その確率を引き継ぐ
    assert fit(0.0, 0.11) == [("0002", 0.5), ("0001", 0.25)]
    # どちらも線を超えたら、「はい」だけでも今の確率だけでもなく、掛けた値の高いほうを上げる
    assert fit(0.3, 0.7) == [("0001", 0.5), ("0002", 0.1)]
    assert fit(0.3, 0.8) == [("0002", 0.5), ("0001", 0.25)]


def test_merge_uses_the_confirmed_rows_only_when_there_is_no_clue() -> None:
    ids, fits = ("0002", "0004"), (0.9, 0.9)
    row_first = Answer(("0001", "9999", "0002"), (0.5, 0.2, 0.1), fit_ids=ids, fit_probs=fits)
    assert merge(row_first, 5, 3) == [("0001", 0.5), ("9999", 0.2), ("0002", 0.1)]
    unseen = Answer(
        ("9999", "0001"), (0.5, 0.2), fit_ids=ids, fit_probs=fits
    )  # 今の答えに無い行は足さない
    assert merge(unseen, 5, 3) == [("9999", 0.5), ("0001", 0.2)]
