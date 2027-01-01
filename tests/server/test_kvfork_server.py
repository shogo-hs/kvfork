"""プログラム（server/kvfork_server.py）の命令の読み方・系列の割り当て・書き出しの区切りを確かめる（LLM は動かさない）。"""

import hashlib
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kvfork import MAX_JUDGE, MAX_TOP, NONE, escape, field, parse_answer

# llama_cpp は GPU の機械の環境にだけ入っている。ここでは空のモジュールで代える
sys.modules.setdefault("llama_cpp", types.ModuleType("llama_cpp"))
_spec = importlib.util.spec_from_file_location(
    "kvfork_server", Path(__file__).parents[2] / "server" / "kvfork_server.py"
)
assert _spec is not None and _spec.loader is not None
program = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(program)

TAIL = "」\n<答え>"


class FakeFork:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def __getattr__(self, name: str) -> Any:
        """どのメソッドも、呼ばれた名前と引数を覚えて "ok" を返す。"""

        def call(*args: object) -> str:
            self.calls.append((name, *args))
            return "ok"

        return call


def test_unescape_reverses_the_clients_escape() -> None:
    text = "1 行目\n2 行目 \\n は文字のまま \\ も"
    assert program.unescape(escape(text)) == text


def test_commands_are_parsed_the_way_the_client_sends_them() -> None:
    fork = FakeFork()
    for line in [
        "P " + escape("一覧\n0000 質問"),
        "P1 " + escape("逆の一覧\n0000 質問"),
        "R",
        "A " + escape("今日の"),
        f"Q 3 {field('値段は')}\t{escape(TAIL)}",
        f"Q 1 {escape(TAIL)}",  # タブが無ければ全体が締めくくり
        "J " + "\t".join(field(x) for x in ["頭\n質問", "候補 1\n", "候補 2"]),
        f"S 64\t{field('指示\n頭')}\t{field('続き\n')}",
        "C",
    ]:
        assert program.handle(fork, line) == "ok"
    assert fork.calls == [
        ("load", "一覧\n0000 質問"),
        ("load_alt", "逆の一覧\n0000 質問"),
        ("reset",),
        ("append", "今日の"),
        ("ask", 3, "値段は", TAIL),
        ("ask", 1, "", TAIL),
        ("judge", "頭\n質問", ["候補 1\n", "候補 2"]),  # タブで頭と候補を分ける
        ("start", 64, "指示\n頭", "続き\n"),
        ("continue_",),
    ]
    with pytest.raises(ValueError, match="知らない命令"):
        program.handle(fork, "X 1")


def test_limits_match_the_client() -> None:
    # クライアントが 1 命令に詰める候補の数・読む件数と、プログラムの上限がずれると、命令が ERR になる
    assert program.MAX_JUDGE == MAX_JUDGE
    assert program.MAX_TOP == MAX_TOP
    assert len(NONE) == program.DIGITS  # 予約番号はプログラムが読む桁数で書ける


@pytest.mark.parametrize(
    ("views", "gen", "seqs", "recent", "gen_head", "work"),
    [
        (1, False, ((0, 2, 1, 0),), None, None, range(2, 7)),
        (1, True, ((0, 4, 1, 0),), None, 2, range(4, 9)),
        (2, False, ((0, 5, 1, 0), (2, 8, 3, 3)), 4, None, range(5, 14)),
        (2, True, ((0, 7, 1, 0), (2, 10, 3, 3)), 4, 5, range(7, 16)),
    ],
)
def test_sequences_are_packed_and_the_branches_share_the_work_area(
    views: int,
    gen: bool,
    seqs: tuple[tuple[int, int, int, int], ...],
    recent: int | None,
    gen_head: int | None,
    work: range,
) -> None:
    lay = program.layout(views, gen)
    assert (lay.views, lay.recent, lay.gen_head, lay.work) == (seqs, recent, gen_head, work)
    kept = [s for base, _, live, _ in lay.views for s in (base, live)]
    if lay.recent is not None:
        kept.append(lay.recent)
    if lay.gen_head is not None:
        kept += [lay.gen_head, lay.gen_head + 1]
    assert sorted([*kept, *lay.work]) == list(range(lay.n_seq))  # 重ならず、隙間も無い
    views_ = [program.View(*v) for v in lay.views]
    branches = [s for v in views_ for s in (*v.branches, *v.checks)]
    assert len(set(branches)) == len(branches)  # 2 本の一覧の枝は同時に使うので、重ねない
    assert set(branches) <= set(lay.work)  # 残す系列を枝で上書きしない
    assert len(lay.work) > program.JUDGE_AT_ONCE  # 判定の頭と候補が入る


def test_layout_rejects_three_views() -> None:
    with pytest.raises(ValueError, match="1 本か 2 本"):
        program.layout(3, False)


def test_arguments_default_to_one_view_without_writing_and_q8_0() -> None:
    args = program.parse_args(["model.gguf", "32768"])
    assert (args.model, args.n_ctx, args.views, args.gen, args.kv) == (
        "model.gguf",
        32768,
        1,
        False,
        "q8_0",
    )
    args = program.parse_args(["m.gguf", "9", "--views", "2", "--gen", "--kv", "f16"])
    assert (args.views, args.gen, args.kv) == (2, True, "f16")
    with pytest.raises(SystemExit):
        program.parse_args(["m.gguf", "9", "--kv", "q4_0"])


def bare_fork(monkeypatch: pytest.MonkeyPatch, views: int, gen: bool) -> tuple[Any, list[Any]]:
    """モデルを読まない Fork（系列の消し・写しを ops に残す）。"""
    ops: list[Any] = []
    rm = lambda _m, s, _a, _b: ops.append(("rm", s))  # noqa: E731
    cp = lambda _m, a, b, _c, _d: ops.append(("cp", a, b))  # noqa: E731
    monkeypatch.setattr(program.lc, "llama_memory_seq_rm", rm, raising=False)
    monkeypatch.setattr(program.lc, "llama_memory_seq_cp", cp, raising=False)
    f = object.__new__(program.Fork)
    f._mem = f._vocab = None
    f._init_state(program.layout(views, gen))
    return f, ops


def test_writing_commands_need_the_gen_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    f, _ = bare_fork(monkeypatch, 1, gen=False)
    program.serve(f, ["S 5\t頭\t続き\n", "\n", "C\n"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2  # 空の行には答えない
    assert all(x.startswith("ERR\tValueError: 書き出し（S・C）は --gen") for x in lines)


def test_the_second_list_needs_two_views(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _ = bare_fork(monkeypatch, 1, gen=False)
    with pytest.raises(ValueError, match="--views 2"):
        f.load_alt("一覧")


def test_ask_rejects_too_many_answers_and_an_empty_ending(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _ = bare_fork(monkeypatch, 1, gen=False)
    f._tokenize = lambda text, special: list(text)
    with pytest.raises(ValueError, match="件数"):
        f.ask(MAX_TOP + 1, "a", "b")
    with pytest.raises(ValueError, match="空"):
        f.ask(1, "", "")


def test_first_digits_come_from_the_numbers_at_the_head_of_the_lines() -> None:
    text = "指示 2026 年\n12345 番地\n0000 住所\n0001 料金\n1699 解約\n9999 （まだ）\n# 発話\n「"
    assert program.first_digits(text) == ((0,), {1: "1699", 9: "9999"})
    assert program.first_digits(text + "\n1000 返品") == ((0, 1), {9: "9999"})
    assert program.first_digits(text + "\n9999 （同じ番号）") == ((0,), {1: "1699", 9: "9999"})
    assert program.first_digits("番号の無い文") == ((), {})


def test_a_short_list_keeps_branches_when_every_number_stands_alone() -> None:
    assert program.first_digits("0000 住所\n9999 （まだ）") == ((0, 9), {})


EOG = 999


def writer(monkeypatch: pytest.MonkeyPatch, pieces: list[bytes]) -> tuple[Any, list[Any]]:
    """モデルの代わりに pieces を 1 トークンずつ書く Fork（--gen。読ませた系列と位置を ops に残す）。"""
    f, ops = bare_fork(monkeypatch, 1, gen=True)
    monkeypatch.setattr(program.lc, "llama_vocab_is_eog", lambda _v, t: t == EOG, raising=False)
    tokens = iter([*range(len(pieces)), EOG])
    f._tokenize = lambda text, special: list(text)  # 1 文字 1 トークン
    f._feed = lambda toks, seq, pos: ops.append(("feed", seq, pos, len(toks)))
    f._argmax = lambda: next(tokens)
    f._piece = lambda t: pieces[t]
    return f, ops


def test_writing_goes_in_steps_and_carries_its_state_between_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 3 バイトの字が 3 トークンに分かれる
    pieces = [b"a"] * 40 + [bytes([b]) for b in "あ".encode()]
    f, ops = writer(monkeypatch, pieces)
    head, gen = 2, 3  # --views 1 --gen の書き出しの系列
    state, text, n = f.start(100, "頭", "続き").split("\t")
    assert (state, json.loads(text), n) == ("more", "a" * program.STEP, f"n={program.STEP}")
    assert ("feed", head, 0, 1) in ops and ("feed", gen, 1, 2) in ops  # 頭と続き
    assert ("feed", gen, 3, 1) in ops  # 作ったトークンは続きの後ろに読ませる
    state, text, n = f.continue_().split("\t")
    assert (state, json.loads(text), n) == ("end", "a" * 40 + "あ", "n=43")  # 字を割らずに
    assert ops[-1] == ("rm", gen) and f._gen is None  # 作り終えた系列は捨てる
    with pytest.raises(ValueError, match="始まっていません"):
        f.continue_()


def test_the_same_head_is_not_read_again_and_the_limit_stops_writing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, ops = writer(monkeypatch, [b"x"] * 50)
    f.start(100, "頭", "続き")
    ops.clear()
    state, text, n = f.start(5, "頭", "別の続き").split("\t")
    assert not [o for o in ops if o[:2] == ("feed", 2)]  # 同じ頭は読み直さない
    assert ("cp", 2, 3) in ops
    assert (state, len(json.loads(text)), n) == ("limit", 5, "n=5")
    f.start(5, "別の頭", "続き")
    assert ("feed", 2, 0, 3) in ops  # 頭が変われば読み直す
    with pytest.raises(ValueError, match="上限は 1 以上"):
        f.start(0, "頭", "続き")


@pytest.mark.parametrize(
    ("held", "parents", "out", "copies", "drops"),
    [
        ([1, 2, 3], [0, 1, 2], [1, 2, 3], [], []),  # 入れ替えが無ければ何もしない
        ([1], [0, 0, 0], [1, 2, 3], [(1, 2), (1, 3)], []),  # 1 桁目: 1 本から 3 本に分かれる
        ([1, 2, 3], [0, 0, 0], [1, 2, 3], [(1, 2), (1, 3)], [2, 3]),  # 子の無い系列を消してから写す
        ([1, 2, 3], [2, 0, 2], [3, 1, 2], [(3, 2)], [2]),  # 最初の子は親の系列を引き継ぐ
        ([3, 1], [1, 0], [1, 3], [], []),  # 順番が入れ替わるだけなら写さない
    ],
)
def test_plan_seqs_copies_only_the_extra_children(
    held: list[int],
    parents: list[int],
    out: list[int],
    copies: list[tuple[int, int]],
    drops: list[int],
) -> None:
    assert program.plan_seqs(held, parents, range(1, 4)) == (out, copies, drops)


def test_plan_seqs_needs_a_free_sequence_for_each_extra_child() -> None:
    with pytest.raises(ValueError, match="足りない"):
        program.plan_seqs([1], [0, 0], range(1, 2))


SUFFIX = "途中。"  # 途中の文字「途中」と締めくくり「。」


def _logps(text: str) -> Any:
    """系列の中身ごとに決まる、数字 0〜9 の対数確率（モデルの代わり。1 桁目は 0 がいちばん確からしい）。"""
    w = np.array(
        [int(hashlib.sha256(f"{text}{d}".encode()).hexdigest()[:8], 16) + 1 for d in range(10)]
    )
    if text.endswith(SUFFIX[-1]):
        w[0] = 2**33
    return np.log(w / w.sum())


def plain_beam(text: str, top: int, firsts: tuple[int, ...]) -> list[tuple[str, float]]:
    """系列を使わない素直なビーム探索（text は締めくくりまで読ませた中身、firsts は 1 桁目に使う数字）。"""
    beams = [("", 0.0)]
    for step in range(program.DIGITS):
        lps = [_logps(text + n) for n, _ in beams]
        digits = firsts if step == 0 else range(10)
        scored = sorted(
            ((lp + lps[i][d], i, d) for i, (_, lp) in enumerate(beams) for d in digits),
            reverse=True,
        )[:top]
        beams = [(beams[i][0] + str(d), lp) for lp, i, d in scored]
    return beams


def text_fork(monkeypatch: pytest.MonkeyPatch, views: int) -> tuple[Any, dict[int, str], list[int]]:
    """系列に読ませた文字を持つだけの Fork（KV の代わり）と、decode ごとの行の数。

    状態を持つ層は state で真似る。写すと位置の範囲によらず丸ごと差し替わり、途中から後ろだけは消せない。
    """
    f, _ = bare_fork(monkeypatch, views, gen=False)
    kv: dict[int, str] = {}
    state: dict[int, str] = {}
    calls: list[int] = []
    rows: list[str | None] = []

    def cp(_m: object, a: int, b: int, p0: int, _d: int) -> None:
        start = max(p0, 0)
        if len(kv[a]) > start:
            assert len(kv.get(b, "")) == start, "中身の残る系列に写した"
            kv[b] = kv.get(b, "") + kv[a][start:]
        state[b] = state[a]

    def rm(_m: object, seq: int, p0: int, _b: int) -> bool:
        if p0 > 0 and len(state[seq]) > p0:
            return False
        if p0 > 0:
            kv[seq] = kv[seq][:p0]
        else:
            kv.pop(seq, None)
            state.pop(seq, None)
        return True

    def decode(
        tokens: list[int], seqs: list[int], pos: list[int], out: list[bool] | None = None
    ) -> None:
        calls.append(len(tokens))
        rows.clear()
        for i, (token, seq, p) in enumerate(zip(tokens, seqs, pos, strict=True)):
            assert p == len(kv[seq]), "位置が系列の続きになっていない"
            assert state.get(seq, "") == kv[seq], "状態と KV が別の文字を読んでいる"
            kv[seq] += chr(token)
            state[seq] = kv[seq]
            rows.append(kv[seq] if out is None or out[i] else None)

    def digit_logps(row: int) -> Any:
        text = rows[row]
        assert text is not None, "出力を残していない行を読んだ"
        return _logps(text)

    monkeypatch.setattr(program.lc, "llama_memory_seq_cp", cp, raising=False)
    monkeypatch.setattr(program.lc, "llama_memory_seq_rm", rm, raising=False)
    f._digits = np.array([ord(str(d)) for d in range(10)])
    f._tokenize = lambda text, special: [ord(c) for c in text]
    f._decode_rows = decode
    f._feed = lambda toks, seq, pos: decode(toks, [seq] * len(toks), [*range(pos, pos + len(toks))])
    f._digit_logps = digit_logps
    for k, v in enumerate(f._views):
        kv[v.base] = "一覧" + "逆" * k  # 2 本目は長さも違う
        kv[v.live] = kv[v.base] + "と発話"
        v.loaded, v.n_base, v.n_live = True, len(kv[v.base]), len(kv[v.live])
    state.update(kv)
    return f, kv, calls


def with_branches(f: Any, before: dict[int, str]) -> dict[int, str]:
    """Q のあとの系列の中身。枝はどれも一覧だけを持ち、一覧と発話の系列は変わらない。"""
    return before | {seq: before[v.base] for v in f._views for seq in (*v.branches, *v.checks)}


@pytest.mark.parametrize(
    ("views", "top", "firsts", "at_once"),
    [
        (1, 3, (0, 1, 9), True),
        (2, 3, (0, 1, 9), True),
        (1, 2, (0, 1, 9), True),  # 枝より少ない件数
        (1, 1, (0, 1, 9), True),
        (1, 3, (0, 9), True),  # 1 桁目が 2 通りだけ
        (1, 3, (0, 1, 2, 9), False),  # 枝の本数を超えたら、順に読む
        (1, 3, (), False),  # 番号が見つからないときも、順に読む
        (2, 3, (1, 9), False),  # いちばん確からしい 0 が一覧に無いはず = 番号を見落としている
    ],
)
def test_ask_matches_a_plain_beam_search(
    monkeypatch: pytest.MonkeyPatch,
    views: int,
    top: int,
    firsts: tuple[int, ...],
    at_once: bool,
) -> None:
    f, kv, calls = text_fork(monkeypatch, views)
    for v in f._views:
        v.firsts = firsts
    before = dict(kv)
    reply = f.ask(top, SUFFIX[:-1], SUFFIX[-1]).split("\t")
    answer = parse_answer(reply)
    assert f"at_once={int(at_once)}" in reply
    got = [(answer.ids, answer.probs), (answer.alt_ids, answer.alt_probs)][:views]
    for (ids, probs), v in zip(got, f._views, strict=True):
        want = plain_beam(before[v.live] + SUFFIX, top, firsts if at_once else tuple(range(10)))
        assert list(ids) == [n for n, _ in want]
        assert probs == pytest.approx([math.exp(lp) for _, lp in want], abs=1e-6)
    assert kv == with_branches(f, before)
    if at_once:  # 締めくくりと 1 桁目で 1 回、2・3 桁目で 1 回ずつ
        assert len(calls) == 3
        assert calls[0] == (len(SUFFIX) + 1) * len(firsts) * views


def test_two_lists_may_have_different_first_digits(monkeypatch: pytest.MonkeyPatch) -> None:
    f, kv, _ = text_fork(monkeypatch, 2)
    f._views[0].firsts, f._views[1].firsts = (0, 9), (0, 1, 9)
    before = dict(kv)
    reply = f.ask(3, SUFFIX[:-1], SUFFIX[-1]).split("\t")
    answer = parse_answer(reply)
    assert "at_once=1" in reply
    for ids, v in zip((answer.ids, answer.alt_ids), f._views, strict=True):
        assert list(ids) == [n for n, _ in plain_beam(before[v.live] + SUFFIX, 3, v.firsts)]


@pytest.mark.parametrize("top", [1, 2, 3])
@pytest.mark.parametrize("nine", [-20.0, -2.0, 0.0])  # 1 桁目が 9 の対数確率
def test_a_number_decided_by_its_first_digit_gets_no_branch(
    monkeypatch: pytest.MonkeyPatch, top: int, nine: float
) -> None:
    def logps(text: str, original: Any = _logps) -> Any:
        found = original(text)
        if text.endswith(SUFFIX[-1]):
            found[9] = nine
        return found

    monkeypatch.setitem(globals(), "_logps", logps)
    f, kv, calls = text_fork(monkeypatch, 2)
    for v in f._views:
        v.firsts, v.lone = (0, 1), {9: NONE}
    before = dict(kv)
    reply = f.ask(top, SUFFIX[:-1], SUFFIX[-1]).split("\t")
    answer = parse_answer(reply)
    assert "at_once=1" in reply
    assert calls[0] == (len(SUFFIX) + 1) * 2 * 2  # 9 の枝は読まない
    got = [(answer.ids, answer.probs), (answer.alt_ids, answer.alt_probs)]
    for (ids, probs), v in zip(got, f._views, strict=True):
        text = before[v.live] + SUFFIX
        # 9999 の確率は 1 桁目の 9 の確率のまま。件数は 9999 も入れて top 件まで
        found = [*plain_beam(text, top, (0, 1)), (NONE, nine)]
        want = sorted(found, key=lambda x: -x[1])[:top]
        assert list(ids) == [n for n, _ in want]
        assert probs == pytest.approx([math.exp(lp) for _, lp in want], abs=1e-6)
    assert kv == with_branches(f, before)


@pytest.mark.parametrize("failing", [1, 2, 3])
def test_ask_reads_in_order_when_the_branches_do_not_fit(
    monkeypatch: pytest.MonkeyPatch, failing: int
) -> None:
    f, kv, calls = text_fork(monkeypatch, 1)
    f._views[0].firsts = (0, 1, 9)
    before, decode = dict(kv), f._decode_rows

    def full(*args: Any) -> None:
        if len(calls) + 1 == failing:
            calls.append(0)
            raise RuntimeError("文脈が足りない")
        decode(*args)

    f._decode_rows = full
    reply = f.ask(3, SUFFIX[:-1], SUFFIX[-1]).split("\t")
    assert "at_once=0" in reply
    want = plain_beam(before[f._views[0].live] + SUFFIX, 3, tuple(range(10)))
    assert list(parse_answer(reply).ids) == [n for n, _ in want]
    assert kv == with_branches(f, before)


def copies_from_the_start(f: Any, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """このあとの、一覧ごと丸ごと写す組（元, 先）を残す。"""
    whole: list[tuple[int, int]] = []
    cp = program.lc.llama_memory_seq_cp

    def spy(m: object, a: int, b: int, p0: int, p1: int) -> None:
        if p0 <= 0:
            whole.append((a, b))
        cp(m, a, b, p0, p1)

    monkeypatch.setattr(program.lc, "llama_memory_seq_cp", spy, raising=False)
    return whole


@pytest.mark.parametrize("firsts", [(0, 1, 9), ()])  # まとめて読む形と、順に読む形
def test_the_list_is_copied_to_the_branches_only_once(
    monkeypatch: pytest.MonkeyPatch, firsts: tuple[int, ...]
) -> None:
    f, kv, _ = text_fork(monkeypatch, 2)
    for v in f._views:
        v.firsts = firsts
    whole = copies_from_the_start(f, monkeypatch)
    first = f.ask(3, SUFFIX[:-1], SUFFIX[-1]).split("\t")
    assert whole == [(v.base, seq) for v in f._views for seq in (*v.branches, *v.checks)]
    for v in f._views:  # 発話が伸びても、一覧は写し直さない
        f._feed([ord("続")], v.live, v.n_live)
        v.n_live += 1
    second = f.ask(3, SUFFIX[:-1], SUFFIX[-1]).split("\t")
    assert len(whole) == 3 * MAX_TOP  # 番号の枝が 2 本ぶんと、見比べの枝
    assert parse_answer(first) != parse_answer(second)
    want = plain_beam(kv[f._views[0].live] + SUFFIX, 3, firsts or tuple(range(10)))
    assert list(parse_answer(second).ids) == [n for n, _ in want]


def test_branches_are_copied_again_when_the_tail_cannot_be_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, _ = text_fork(monkeypatch, 1)
    f._views[0].firsts = (0, 1, 9)
    before, rm = dict(kv), program.lc.llama_memory_seq_rm
    monkeypatch.setattr(
        program.lc, "llama_memory_seq_rm", lambda m, s, a, b: a <= 0 and rm(m, s, a, b)
    )
    want = plain_beam(before[f._views[0].live] + SUFFIX, 3, (0, 1, 9))
    for _ in range(2):
        answer = parse_answer(f.ask(3, SUFFIX[:-1], SUFFIX[-1]).split("\t"))
        assert list(answer.ids) == [n for n, _ in want]
        assert kv == with_branches(f, before)


def test_a_new_second_list_replaces_the_one_in_the_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, _ = text_fork(monkeypatch, 2)
    for v in f._views:
        v.firsts = (0, 1, 9)
    f.ask(3, SUFFIX[:-1], SUFFIX[-1])
    alt = f._views[1]
    feed = f._feed

    def fresh_feed(toks: list[int], seq: int, pos: int) -> None:
        if pos == 0:
            assert seq not in kv, "中身の残る系列に一覧を読ませた"
            kv[seq] = ""
        feed(toks, seq, pos)

    f._feed = fresh_feed
    text = "別の長い一覧\n0000 住所\n0001 返品\n1000 料金\n1001 解約\n9000 予約\n9999 （まだ）\n"
    f.load_alt(text)
    assert not {*alt.branches, *alt.checks} & set(kv)  # 前の一覧を残さない（文脈を占める）
    answer = parse_answer(f.ask(3, SUFFIX[:-1], SUFFIX[-1]).split("\t"))
    assert list(answer.alt_ids) == [n for n, _ in plain_beam(text + SUFFIX, 3, (0, 1, 9))]


def test_a_failed_ask_leaves_only_the_list_in_the_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    f, kv, _ = text_fork(monkeypatch, 2)
    before = dict(kv)

    def full(*_: Any) -> None:
        raise RuntimeError("文脈が足りない")

    f._decode_rows = full
    with pytest.raises(RuntimeError, match="足りない"):
        f.ask(3, SUFFIX[:-1], SUFFIX[-1])
    assert kv == with_branches(f, before)


def test_recent_start_goes_back_to_the_last_sentence_that_is_long_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(program, "RECENT", 4)
    assert program.recent_start("前の話。次の話") == 0  # 残りが 3 字
    assert program.recent_start("前の話。次の話は") == 4
    assert program.recent_start("前？次！最後の話です。") == 4  # 発話の終わりの記号では切らない
    assert program.recent_start("句点の無い文字起こしの長い発話") == 0


def talk_fork(
    monkeypatch: pytest.MonkeyPatch, views: int = 2
) -> tuple[Any, dict[int, str], list[int]]:
    """発話が空で、4 字あれば直近の文とみなす Fork。"""
    f, kv, calls = text_fork(monkeypatch, views)
    monkeypatch.setattr(program, "RECENT", 4)
    for v in f._views:
        v.firsts = (0, 1, 9)
    f.reset()
    return f, kv, calls


def ask_all(f: Any, top: int = 3) -> list[tuple[str, ...]]:
    """番号（1 本目で発話の全部・2 本目・1 本目で直近の文だけ）。"""
    a = parse_answer(f.ask(top, SUFFIX[:-1], SUFFIX[-1]).split("\t"))
    return [a.ids, a.alt_ids, a.recent_ids]


def plain_numbers(text: str) -> tuple[str, ...]:
    return tuple(n for n, _ in plain_beam(text + SUFFIX, 3, (0, 1, 9))) if text else ()


def test_the_first_list_reads_the_whole_talk_and_the_recent_sentence_in_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, calls = talk_fork(monkeypatch)
    lists = [kv[v.base] for v in f._views]
    said = ""
    # 足す文字、返す答えが読んだ発話（全部・直近の文）、発話を足す decode ごとの行の数
    for text, whole, recent, rows in [
        ("前の話。", "前の話。", "", [8]),  # 切れ目のあとが短いうちは、いつも全部を読む
        ("次の", "前の話。次の", "", [4]),  # 2 本に 1 回で足す
        ("話は", "前の話。次の", "次の話は", [4, 4]),  # 直近の文を頭から読み、全部は前の答え
        ("何", "前の話。次の話は何", "次の話は", [3]),  # 直近の文の系列にも一緒に足す
        ("？", "前の話。次の話は何", "次の話は何？", [3]),
        ("別の質問", "前の話。次の話は何？別の質問", "", [8]),  # 終わった文の答えは返さない
        ("は", "前の話。次の話は何？別の質問", "別の質問は", [2, 5]),  # 新しい文の頭から
        ("", "前の話。次の話は何？別の質問は", "別の質問は", []),  # 発話が同じでも交代する
    ]:
        said += text
        calls.clear()
        if text:
            f.append(text)
        got = ask_all(f)
        assert calls[:-3] == rows  # 残りの 3 回は番号の読み
        want = [lists[0] + whole, lists[1] + said, recent and lists[0] + recent]
        assert got == [plain_numbers(x) for x in want]
    assert ask_all(f, 2)[0] == got[0][:2]  # 使い回す答えも件数に合わせる
    f.reset()
    f.append("新しい。次の発話")
    assert ask_all(f) == [plain_numbers(x + "新しい。次の発話") for x in lists] + [()]


def test_reading_in_turns_keeps_the_number_that_gets_no_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, _ = talk_fork(monkeypatch)
    lists = [kv[v.base] for v in f._views]
    for v in f._views:
        v.firsts, v.lone = (0, 1), {9: NONE}

    def numbers(text: str) -> tuple[str, ...]:
        text += SUFFIX
        found = [*plain_beam(text, 3, (0, 1)), (NONE, _logps(text)[9])]
        return tuple(n for n, _ in sorted(found, key=lambda x: -x[1])[:3])

    said = "前の話。次の話は"
    f.append(said)
    whole, second = numbers(lists[0] + said), numbers(lists[1] + said)
    assert ask_all(f) == [whole, second, ()]
    assert ask_all(f) == [whole, second, numbers(lists[0] + "次の話は")]


def test_one_list_always_reads_the_whole_talk(monkeypatch: pytest.MonkeyPatch) -> None:
    for views in (1, 2):
        f, kv, calls = talk_fork(monkeypatch, views)
        for v in f._views[1:]:
            v.loaded = False  # --views 2 でも、2 本目を読ませるまでは同じ
        f.append("前の話。次の話は")
        assert calls == [8]
        for _ in range(2):
            assert ask_all(f) == [plain_numbers(kv[0] + "前の話。次の話は"), (), ()]


def test_nothing_is_answered_before_a_list_is_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _, calls = talk_fork(monkeypatch)
    for v in f._views:
        v.loaded = False
    f.append("発話")
    assert calls == []
    with pytest.raises(IndexError):  # serve が ERR にして返す
        ask_all(f)


def test_a_long_addition_is_split_to_fit_in_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    f, kv, calls = talk_fork(monkeypatch)
    monkeypatch.setattr(program, "N_BATCH", 7)
    before = [kv[v.live] for v in f._views]
    f.append("今日の天気は")
    assert calls == [6, 6]  # 2 本に 3 字ずつ
    assert [kv[v.live] for v in f._views] == [x + "今日の天気は" for x in before]
    assert [v.n_live for v in f._views] == [len(x) + 6 for x in before]


def test_the_total_counts_the_list_and_the_talk(monkeypatch: pytest.MonkeyPatch) -> None:
    f, kv, _ = talk_fork(monkeypatch)
    n = len(kv[f._views[0].base])
    assert f.append("前の話。") == f"n=4\ttotal={n + 4}"
    assert f.append("次の話は") == f"n=4\ttotal={n + 8}"


def test_the_recent_sentence_is_read_again_after_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    f, kv, _ = talk_fork(monkeypatch)
    head = kv[f._views[0].base]
    f.append("前の話。")
    ask_all(f)
    f.append("次の話は")
    decode = f._decode_rows

    def broken(toks: list[int], seq: int, pos: int) -> None:
        feed(toks[:1], seq, pos)  # 途中まで読んで落ちる
        raise RuntimeError("文脈が足りない")

    feed, f._feed = f._feed, broken
    with pytest.raises(RuntimeError, match="足りない"):
        ask_all(f)
    f._feed, f._decode_rows = feed, decode
    assert ask_all(f)[::2] == [plain_numbers(head + "前の話。次の話は"), ()]
    assert ask_all(f)[2] == plain_numbers(head + "次の話は")


def test_judge_leaves_the_recent_sentence_for_the_next_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    f, kv, _ = talk_fork(monkeypatch)
    f._judge = lambda head, cands: ([0.5], 1)
    f.append("前の話。次の話は")
    ask_all(f)
    first = ask_all(f)
    f.judge("頭", ["候補"])
    assert not set(f._work) & set(kv)
    assert ask_all(f) == ask_all(f) == first


def judge_fork(
    monkeypatch: pytest.MonkeyPatch, views: int = 1
) -> tuple[Any, dict[int, str], list[int]]:
    """候補ごとの「はい」の確率が、読ませた文字だけで決まる Fork。"""
    f, kv, calls = text_fork(monkeypatch, views)
    f._yes, f._no = 1, 0
    f._logits = lambda row: [0.0, _yes_logit(f._digit_logps(row))]
    feed = f._feed

    def fresh_feed(toks: list[int], seq: int, pos: int) -> None:
        assert seq not in kv, "中身の残る系列に頭を読ませた"
        kv[seq] = ""
        feed(toks, seq, pos)

    f._feed = fresh_feed
    return f, kv, calls


def _yes_logit(logps: Any) -> float:
    return float(logps[1])


@pytest.mark.parametrize("views", [1, 2])
def test_judge_reads_the_candidates_a_few_at_a_time(
    monkeypatch: pytest.MonkeyPatch, views: int
) -> None:
    f, kv, calls = judge_fork(monkeypatch, views)
    before, decode, at_once = dict(kv), f._decode_rows, []

    def count(tokens: Any, seqs: Any, pos: Any, out: Any) -> None:
        at_once.append(len(set(seqs)))
        decode(tokens, seqs, pos, out)

    f._decode_rows = count
    cands = [f"候補{i}" + "長" * (i % 3) for i in range(MAX_JUDGE)]
    probs = [float(p) for p in f.judge("頭", cands).split("\t")[0].split(",")]
    want = [1 / (1 + math.exp(-_yes_logit(_logps("頭" + c)))) for c in cands]
    assert probs == pytest.approx(
        want, abs=1e-6
    )  # 分けて読んでも、頭とその候補だけで決まり、順も同じ
    # 一覧の本数で作業場所の広さが違っても、いつも同じ数ずつ読む
    assert at_once[-4:] == [program.JUDGE_AT_ONCE] * (MAX_JUDGE // program.JUDGE_AT_ONCE)
    assert len(calls) == 1 + MAX_JUDGE // program.JUDGE_AT_ONCE  # 頭で 1 回、候補は何件かずつ
    assert kv == before  # 判定の系列を残さず、一覧と発話は変えない


def test_judge_splits_what_does_not_fit_in_a_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    f, kv, calls = judge_fork(monkeypatch)
    before = dict(kv)
    monkeypatch.setattr(program, "N_BATCH", 5)
    assert len(f.judge("頭", ["あい", "うえお", "か"]).split("\t")[0].split(",")) == 3
    assert calls == [1, 5, 1]  # ちょうど入る分まで読み、残りは次に回す
    with pytest.raises(ValueError, match="長すぎます"):
        f.judge("頭", ["あ", "い" * 6])
    assert kv == before  # 失敗しても残さない


def test_a_failed_judge_leaves_the_work_area_for_the_next_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, calls = judge_fork(monkeypatch)
    before, decode = dict(kv), f._decode_rows

    def full(*args: Any) -> None:
        if len(calls) == 2:
            raise RuntimeError("文脈が足りない")
        decode(*args)

    f._decode_rows = full
    with pytest.raises(RuntimeError, match="足りない"):
        f.judge("頭", [f"候補{i}" for i in range(6)])
    assert kv == before
    f._decode_rows, f._views[0].firsts = decode, (0, 1, 9)
    want = plain_beam(before[f._views[0].live] + SUFFIX, 3, (0, 1, 9))
    answer = parse_answer(f.ask(3, SUFFIX[:-1], SUFFIX[-1]).split("\t"))
    assert list(answer.ids) == [n for n, _ in want]


@pytest.mark.parametrize("views", [1, 2])
def test_judge_and_ask_take_turns_in_the_work_area(
    monkeypatch: pytest.MonkeyPatch, views: int
) -> None:
    f, kv, _ = judge_fork(monkeypatch, views)
    for v in f._views:
        v.firsts = (0, 1, 9)
    before = dict(kv)
    answers, probs = [], []
    for _ in range(2):
        answers.append(parse_answer(f.ask(3, SUFFIX[:-1], SUFFIX[-1]).split("\t")))
        probs.append(f.judge("頭", ["候補 1", "候補 2"]).split("\t")[0])
        assert kv == before  # 判定のあとは、枝の一覧も残らない
    assert answers[0] == answers[1] and probs[0] == probs[1]


def test_doubtful_rows_are_chosen_only_when_no_clue_leads() -> None:
    def beams(*found: tuple[str, float]) -> list[Any]:
        return [program.Beam(n, math.log(p)) for n, p in found]

    first = {"0000": "甲", "0001": "乙", "0002": "丙", NONE: "まだ"}
    other = {"0000": "丙", "0001": "乙", "0002": "甲", NONE: "まだ"}
    whole = beams((NONE, 0.6), ("0000", 0.3), ("0001", 0.03))
    reads = [(first, whole), (other, beams((NONE, 0.2), ("0002", 0.08)))]
    assert program.doubtful_rows(reads) == ["甲"]  # 甲 0.19 は 0.2 に届かず、乙 0.015 は低すぎる
    reads[1] = (other, beams((NONE, 0.18), ("0002", 0.08)))
    assert program.doubtful_rows(reads) == []  # 低いほうの 0.18 が 1 位でない
    reads[1] = (other, beams(("0002", 0.08)))
    assert program.doubtful_rows(reads) == []  # 片方だけの 9999 は数えない
    # 直近の文だけの読みは、行の確率にだけ使う
    reads = [
        (first, beams((NONE, 0.6))),
        (other, beams((NONE, 0.5))),
        (first, beams(("0001", 0.9))),
    ]
    assert program.doubtful_rows(reads) == ["乙"]
    rows = {f"{n:04d}": f"行{n}" for n in range(6)}
    many = beams((NONE, 0.5), *((n, 0.05 + int(n) / 1000) for n in rows))
    assert program.doubtful_rows([(rows, many)] * 2) == ["行5", "行4", "行3", "行2"]


def confirm_fork(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[int, str], list[int]]:
    """判定もできる check_fork。上位の 2 行を確かめることにしてある。"""
    f, kv, calls = check_fork(monkeypatch)
    f._yes, f._no, f._opening = 1, 0, "<始>\n"
    f._logits = lambda row: [0.0, _yes_logit(f._digit_logps(row))]
    f._piece = lambda t: chr(t).encode()
    feed = f._feed

    def fresh_feed(toks: list[int], seq: int, pos: int) -> None:
        kv.setdefault(seq, "")
        feed(toks, seq, pos)

    f._feed = fresh_feed
    monkeypatch.setattr(program, "doubtful_rows", lambda _reads: [" 行5", " 行800"])
    return f, kv, calls


def test_doubtful_rows_are_confirmed_without_the_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(program, "CLOSE", 2.0)  # 見比べを止めて、読んだ回数を数えやすくする
    f, kv, calls = confirm_fork(monkeypatch)
    before = dict(kv)
    f._said = "古" * program.CONFIRM_TALK
    got = parse_answer(f.ask(3, SAID, "閉" + SUFFIX[-1]).split("\t"))
    assert len(calls) == 3 + 2  # 番号を選ぶ 3 回と、判定の頭と候補
    talk = "古" * (program.CONFIRM_TALK - len(SAID)) + SAID  # 末尾だけを読ませる
    head = "<始>\n" + program.CONFIRM_HEAD.replace("{talk}", talk)
    want = {
        n: 1 / (1 + math.exp(-_yes_logit(_logps(head + ask + SUFFIX[-1]))))
        for n, ask in [
            ("0005", program.CONFIRM_ROW.replace("{row}", "行5")),
            ("0800", program.CONFIRM_ROW.replace("{row}", "行800")),
        ]
    }
    assert dict(zip(got.fit_ids, got.fit_probs, strict=True)) == pytest.approx(want, abs=1e-6)
    assert kv == before  # 判定の系列も、枝の一覧も残さない
    again = parse_answer(f.ask(3, SAID, "閉" + SUFFIX[-1]).split("\t"))
    assert (again.alt_ids, again.alt_probs) == (got.alt_ids, got.alt_probs)  # 枝は次に写し直す


def test_rows_are_confirmed_only_at_the_end_of_a_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    f, kv, _ = confirm_fork(monkeypatch)
    before = dict(kv)

    def confirmed(plain: str = SAID, tail: str = SUFFIX[-1]) -> bool:
        return bool(parse_answer(f.ask(3, plain, tail).split("\t")).fit_ids)

    assert confirmed()
    assert not confirmed(plain="途")
    assert not confirmed(tail="締め")  # 会話の区切りが無い
    f._opening = ""
    assert not confirmed()  # 会話の書式が分からない
    f._opening = "<始>\n"
    second, f._views[1].loaded = f._views[1].loaded, False
    assert not confirmed()  # 一覧が 1 本だけ
    f._views[1].loaded = second
    assert confirmed()
    assert kv == before


def test_ask_still_answers_when_the_rows_cannot_be_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, _ = confirm_fork(monkeypatch)
    before = dict(kv)

    def full(*_: Any) -> None:
        raise RuntimeError("文脈が足りない")

    f._judge = full
    got = parse_answer(f.ask(3, SAID, SUFFIX[-1]).split("\t"))
    assert len(got.ids) == 3
    assert got.fit_ids == ()
    assert kv == before


@pytest.mark.parametrize(("control", "want"), [(True, "<始>役\n"), (False, "")])
def test_loading_a_list_remembers_how_the_chat_opens(
    monkeypatch: pytest.MonkeyPatch, control: bool, want: str
) -> None:
    f, _ = bare_fork(monkeypatch, 1, gen=False)
    monkeypatch.setattr(program.lc, "llama_memory_clear", lambda *_: None, raising=False)
    monkeypatch.setattr(program.lc, "llama_vocab_is_control", lambda *_: control, raising=False)
    f._tokenize = lambda text, special: [ord(c) for c in text]
    f._feed = lambda *_: None
    f.load("<始>役\n指示\n0000 質問")
    assert f._opening == want


def test_judge_rejects_no_candidates_and_too_many(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _, _ = judge_fork(monkeypatch)
    for cands in ([], ["候補"] * (MAX_JUDGE + 1), ["候補", ""]):
        with pytest.raises(ValueError, match="1〜16 件"):
            f.judge("頭", cands)


def test_decode_rows_fills_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _ = bare_fork(monkeypatch, 1, gen=False)
    b = types.SimpleNamespace(
        token=[0] * 2, pos=[0] * 2, n_seq_id=[0] * 2, seq_id=[[0], [0]], logits=[None] * 2
    )
    f._batch, f._ctx = b, None
    codes = iter([0, 0, 1])
    monkeypatch.setattr(program.lc, "llama_decode", lambda _c, _b: next(codes), raising=False)
    f._decode_rows([7, 8], [1, 2], [30, 40], [False, True])
    assert (b.token, b.pos, b.seq_id, b.logits) == ([7, 8], [30, 40], [[1], [2]], [False, True])
    assert (b.n_tokens, b.n_seq_id) == (2, [1, 1])
    f._decode_rows([7], [1], [30])
    assert (b.n_tokens, b.logits[0]) == (1, True)  # 省くとすべて残す
    with pytest.raises(RuntimeError, match="文脈"):
        f._decode_rows([7], [1], [30])


# 300 は、最大を引かずに exp をとると単精度であふれる大きさ
@pytest.mark.parametrize("scale", [3.0, 300.0])
def test_digit_probabilities_match_the_double_precision_softmax(
    monkeypatch: pytest.MonkeyPatch, scale: float
) -> None:
    f, _ = bare_fork(monkeypatch, 1, gen=False)
    f._digits = np.arange(100, 110)
    logits = np.random.default_rng(0).normal(0, scale, 250_000).astype(np.float32)
    logits[f._digits] = logits.max() + np.arange(10, dtype=np.float32) / 2
    before = logits.copy()
    f._logits = lambda row: logits
    exact = logits.astype(np.float64) - float(logits.max())
    want = np.exp(exact[f._digits]) / np.exp(exact).sum()
    assert np.exp(f._digit_logps(0)) == pytest.approx(want, abs=1e-6)
    assert (logits == before).all()  # llama.cpp の出力の欄は書き換えない


def test_a_long_ending_is_read_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _, calls = text_fork(monkeypatch, 1)
    f._views[0].firsts = (0, 1, 9)
    fits = program.AT_ONCE_ROWS // 3 - 1  # 締めくくりの後ろに番号の 1 桁目が付く
    assert "at_once=1" in f.ask(3, "あ" * (fits - 1), "。")
    assert calls[0] == program.AT_ONCE_ROWS // 3 * 3
    assert "at_once=0" in f.ask(3, "あ" * fits, "。")
    assert 2 * program.AT_ONCE_ROWS <= program.N_BATCH  # 一覧 2 本でも 1 つの batch に入る


def test_loading_a_list_remembers_its_first_digits(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _ = bare_fork(monkeypatch, 1, gen=False)
    monkeypatch.setattr(program.lc, "llama_memory_clear", lambda _m, _d: None, raising=False)
    monkeypatch.setattr(program.lc, "llama_vocab_is_control", lambda *_: False, raising=False)
    f._tokenize = lambda text, special: list(text)
    f._feed = lambda toks, seq, pos: None
    f.load("一覧\n0000 住所\n0001 料金\n9999 （まだ）\n")
    assert (f._views[0].firsts, f._views[0].lone) == ((0,), {9: NONE})


def test_near_rows_are_matched_by_text_and_averaged_over_the_reads() -> None:
    def beams(*found: tuple[str, float]) -> list[Any]:
        return [program.Beam(n, math.log(p)) for n, p in found]

    first = {"0000": " 住所", "0001": " 料金", "0002": " 解約", "0003": " 返品", NONE: " （まだ）"}
    second = {"0000": " 返品", "0001": " 解約", "0002": " 料金", "0003": " 住所", NONE: " （まだ）"}
    reads = [
        (first, beams(("0001", 0.3), ("0000", 0.2), (NONE, 0.9))),
        (second, beams(("0002", 0.3), ("0001", 0.6), ("7777", 0.9))),  # 一覧に無い番号は見ない
    ]
    assert program.near_rows(reads) == [" 料金", " 解約", " 住所"]  # 0.3・0.3・0.1
    assert program.near_rows([*reads, (first, beams(("0003", 0.9)))])[0] == " 返品"
    likely = [(first, beams(("0001", program.LIKELY)))]
    assert program.near_rows(likely) == []  # 超えるまでは選ばない
    assert program.near_rows([]) == []


def test_rows_are_not_near_when_the_top_one_is_far_ahead() -> None:
    def near(second: float) -> list[str]:
        beams = [program.Beam("0000", math.log(0.5)), program.Beam("0001", math.log(second))]
        return list(program.near_rows([({"0000": " 住所", "0001": " 料金"}, beams)]))

    assert near(0.11) == [" 住所", " 料金"]
    assert near(0.09) == []  # 1 位の 2 割に届かない


SAID = "途。"  # 文の終わりまで来た、途中の文字


def check_fork(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[int, str], list[int]]:
    """どの番号にも行があり、2 本目は逆の並びの Fork（制御トークンは締めくくりの字だけ）。"""
    f, kv, calls = text_fork(monkeypatch, 2)
    for k, v in enumerate(f._views):
        v.firsts = (0, 1)
        v.rows = {f"{n:04d}": f" 行{1999 - n if k else n}" for n in range(2000)} | {NONE: " まだ"}
    control = lambda _v, t: t == ord(SUFFIX[-1])  # noqa: E731
    monkeypatch.setattr(program.lc, "llama_vocab_is_control", control, raising=False)
    return f, kv, calls


def test_likely_rows_are_written_after_the_talk_and_read_in_the_same_decodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, calls = check_fork(monkeypatch)
    before = dict(kv)
    plain = parse_answer(f.ask(3, SAID, SUFFIX[-1]).split("\t"))
    f._near = [" 行1", " 行5", " 行800"]  # 2 本目の 1998・1994・1199
    calls.clear()
    got = parse_answer(f.ask(3, SAID, SUFFIX[-1]).split("\t"))
    assert (got.ids, got.probs) == (plain.ids, plain.probs)  # 探す答えには混ぜない
    assert (got.alt_ids, got.alt_probs) == (plain.alt_ids, plain.alt_probs)
    assert len(calls) == 3  # 読む回数は増えない
    assert kv == with_branches(f, before)
    # 1 位を最後に置いて、会話の区切りの前に書く
    rows = "1199 行800\n1994 行5\n1998 行1"
    text = before[f._views[1].live] + SAID + program.CHECK_HEAD + rows + SUFFIX[-1]
    want = {}
    for number, same in [("1998", 2), ("1994", 2), ("1199", 1)]:  # 読むのは 3 桁目まで
        logp = sum(_logps(text + number[:i])[int(number[i])] for i in range(3))
        want[number] = math.exp(logp) / same
    assert dict(zip(got.check_ids, got.check_probs, strict=True)) == pytest.approx(want, abs=1e-6)
    assert list(got.check_probs) == sorted(got.check_probs, reverse=True)


def test_numbers_with_the_same_head_share_the_probability() -> None:
    check = program.Check(program.View(0, 1, 4), ["0011", "0012", "0021"], [], [0.0] * 3)
    for digits in ([0.5] * 10, [0.5] * 10, [0.1, 0.6, 0.2, *[0.0125] * 7]):
        check.score([np.log(digits)] * 3)
    probs = {b.number: math.exp(b.logp) for b in check.beams()}
    assert probs == pytest.approx({"0011": 0.075, "0012": 0.075, "0021": 0.05})


def test_the_rows_to_check_come_from_the_last_answer_and_go_with_the_talk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, _, _ = check_fork(monkeypatch)
    monkeypatch.setattr(program, "LIKELY", 0.0)

    def ask() -> Any:
        return parse_answer(f.ask(3, SAID, SUFFIX[-1]).split("\t"))

    monkeypatch.setattr(f, "_check_now", lambda *_: [])  # 前の答えから選ぶほうだけを見る
    first, second = ask(), ask()
    assert first.check_ids == ()
    score: dict[str, float] = {}
    for n, p in zip(first.ids, first.probs, strict=True):
        score[n] = score.get(n, 0) + p
    for n, p in zip(first.alt_ids, first.alt_probs, strict=True):
        n = f"{1999 - int(n):04d}"
        score[n] = score.get(n, 0) + p
    top = sorted(score, key=lambda n: -score[n])[:3]
    assert {f"{1999 - int(n):04d}" for n in second.check_ids} == set(top)
    f.reset()
    assert ask().check_ids == ()


def test_rows_are_not_checked_when_there_is_no_room_or_nothing_to_compare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, _ = check_fork(monkeypatch)
    monkeypatch.setattr(f, "_check_now", lambda *_: [])
    before = dict(kv)

    def checked(near: list[str], plain: str = SAID, tail: str = SUFFIX[-1]) -> int:
        f._near = near
        got = parse_answer(f.ask(3, plain, tail).split("\t"))
        assert kv == with_branches(f, before)
        return len(got.check_ids)

    near = [" 行1", " 行5", " 行800"]
    assert checked(near) == 3
    assert checked(near[:1]) == 0  # 1 件では比べられない
    assert checked([" 行1", " 無い行"]) == 0
    assert checked(near, tail="締め") == 0  # 会話の区切りが無い
    assert checked(near, plain="あ" * 60) == 0  # 1 桁目から順に読む長さ
    full = len(program.CHECK_HEAD + "1199 行800\n1994 行5\n1998 行1")
    for limit, want in [(full, 3), (full - 1, 2), (full - len("1199 行800\n") - 1, 0)]:
        monkeypatch.setattr(program, "CHECK_TOKENS", limit)  # 長ければ、確率の低い行から外す
        assert checked(near) == want


def test_rows_are_checked_only_at_the_end_of_a_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _, _ = check_fork(monkeypatch)

    def checked(said: str, plain: str) -> bool:
        f._said, f._near = said, [" 行1", " 行5"]
        return bool(parse_answer(f.ask(3, plain, SUFFIX[-1]).split("\t")).check_ids)

    assert checked("料金は？", "")  # 確定した発話だけで終わっている
    assert checked("料金", "は。 ")  # 途中の文字まで足すと終わっている
    assert not checked("料金は", "")
    assert not checked("料金は？", "あと")  # 次の文が始まっている


def reads(f: Any, monkeypatch: pytest.MonkeyPatch, whole: Any, second: Any) -> None:
    """一覧から読んだ答えを、決めた番号と確率に差し替える。"""
    beams = [[program.Beam(n, math.log(p)) for n, p in found] for found in (whole, second)]
    monkeypatch.setattr(f, "_ask_at_once", lambda *_: (beams, 0.0))


CLOSE_READS = ([("0001", 0.1), ("0005", 0.06)], [("1994", 0.02), ("1199", 0.05)])


def test_close_rows_of_this_answer_are_compared_when_none_were_expected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, calls = check_fork(monkeypatch)
    before = dict(kv)
    reads(f, monkeypatch, *CLOSE_READS)  # 行1 0.05・行5 0.04・行800 0.025。どれも LIKELY より低い
    got = parse_answer(f.ask(3, SAID, SUFFIX[-1]).split("\t"))
    assert len(calls) == 1  # 2 つの順を 1 回で読む
    assert kv == with_branches(f, before)
    near = [" 行1", " 行5", " 行800"]
    texts = [
        before[v.live]
        + SAID
        + program.COMPARE_HEAD
        + "\n".join(f"{i}{row}" for i, row in enumerate(rows, 1))
        + SUFFIX[-1]
        for v, rows in zip(f._views, (near, near[::-1]), strict=True)
    ]
    ahead, back = (_logps(text) for text in texts)
    weight = [math.exp((ahead[i] + back[4 - i]) / 2) for i in (1, 2, 3)]
    want = {n: w / sum(weight) for n, w in zip(("1998", "1994", "1199"), weight, strict=True)}
    assert dict(zip(got.check_ids, got.check_probs, strict=True)) == pytest.approx(want, abs=1e-6)
    assert list(got.check_probs) == sorted(got.check_probs, reverse=True)


@pytest.mark.parametrize(
    ("whole", "second", "plain", "tail", "count"),
    [
        (*CLOSE_READS, SAID, SUFFIX[-1], 3),
        (*CLOSE_READS, "途", SUFFIX[-1], 0),  # 文の途中
        (*CLOSE_READS, SAID, "締め", 0),  # 会話の区切りが無い
        ([("0001", 0.5)], [("1998", 0.5), ("1994", 0.1)], SAID, SUFFIX[-1], 0),  # 離れている
        ([(NONE, 0.5), ("0001", 0.1)], [(NONE, 0.5), ("1994", 0.1)], SAID, SUFFIX[-1], 0),
        ([(NONE, 0.5), ("0001", 0.1)], [("1994", 0.1)], SAID, SUFFIX[-1], 2),  # 片方だけ 9999
    ],
)
def test_rows_are_compared_only_when_the_order_can_change(
    monkeypatch: pytest.MonkeyPatch, whole: Any, second: Any, plain: str, tail: str, count: int
) -> None:
    f, _, calls = check_fork(monkeypatch)
    reads(f, monkeypatch, whole, second)
    got = parse_answer(f.ask(3, plain, tail).split("\t"))
    assert (len(got.check_ids), len(calls)) == (count, int(count > 0))


def test_expected_rows_are_not_compared_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    f, _, calls = check_fork(monkeypatch)
    f._near = [" 行1", " 行5"]
    f.ask(3, SAID, SUFFIX[-1])
    assert len(calls) == 3


def test_long_rows_are_left_out_and_a_failed_comparison_keeps_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, kv, _ = check_fork(monkeypatch)
    before = dict(kv)
    reads(f, monkeypatch, *CLOSE_READS)

    def ask() -> Any:
        got = parse_answer(f.ask(3, SAID, SUFFIX[-1]).split("\t"))
        assert kv == with_branches(f, before)
        f._near = []
        return got

    full = len(program.COMPARE_HEAD + "1 行1\n2 行5\n3 行800")
    for limit, want in [(full, 3), (full - 1, 2), (full - len("\n3 行800") - 1, 0)]:
        monkeypatch.setattr(program, "CHECK_TOKENS", limit)
        assert len(ask().check_ids) == want
    monkeypatch.setattr(program, "CHECK_TOKENS", full)

    def broken(*_: Any) -> None:
        raise RuntimeError("文脈が足りない")

    monkeypatch.setattr(f, "_decode_rows", broken)
    got = ask()
    assert (got.ids, got.check_ids) == (("0001", "0005"), ())
