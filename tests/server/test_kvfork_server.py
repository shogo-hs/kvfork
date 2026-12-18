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
    ("views", "gen", "seqs", "gen_head", "n_seq"),
    [
        (1, False, ((0, 1, 7),), None, 25),
        (1, True, ((0, 1, 7),), 25, 27),
        (2, False, ((0, 1, 7), (25, 26, 32)), None, 33),
        (2, True, ((0, 1, 7), (27, 28, 34)), 25, 35),
    ],
)
def test_sequences_are_packed_in_the_order_of_the_features(
    views: int, gen: bool, seqs: tuple[tuple[int, int, int], ...], gen_head: int | None, n_seq: int
) -> None:
    # 1 本目の一覧（0..7）→ 判定（8..24）→ 書き出し（2 本）→ 2 本目の一覧（8 本）
    lay = program.layout(views, gen)
    assert (lay.views, lay.gen_head, lay.n_seq) == (seqs, gen_head, n_seq)
    used = [s for base, _, live in lay.views for s in range(base, live + 1)]
    used += list(range(program.JUDGE, program.JUDGE + 1 + program.MAX_JUDGE))
    if lay.gen_head is not None:
        used += [lay.gen_head, lay.gen_head + 1]
    assert sorted(used) == list(range(lay.n_seq))  # 重ならず、隙間も無い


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


def test_ask_reads_both_views_and_drops_the_branches_afterwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f, ops = bare_fork(monkeypatch, 2, gen=False)
    for v in f._views:
        v.loaded, v.n_live = True, 10
    f._tokenize = lambda text, special: list(text)
    f._feed = lambda toks, seq, pos: ops.append(("feed", seq, pos, len(toks)))
    f._decode_rows = lambda toks, seqs, pos: ops.append(("rows", seqs, pos))
    found = [[program.Beam("0001", math.log(0.5))], [program.Beam("0002", math.log(0.25))]]
    f._search = lambda views, top, pos: found
    reply = f.ask(1, "ab", "c")
    answer = parse_answer(reply.split("\t"))
    assert (answer.ids, answer.probs) == (("0001",), (0.5,))
    assert (answer.alt_ids, answer.alt_probs) == (("0002",), (0.25,))
    assert ("cp", 7, 1) in ops and ("cp", 32, 26) in ops  # 発話の系列から枝分かれ
    assert ("rows", [1, 26], [12, 12]) in ops  # 最後のトークンは 2 本を同じ batch で
    after = ops[ops.index(("rows", [1, 26], [12, 12])) + 1 :]
    assert after == [("rm", 1), ("rm", 2), ("rm", 26), ("rm", 27)]  # 読み終えた枝を捨てる
    with pytest.raises(ValueError, match="件数"):
        f.ask(MAX_TOP + 1, "a", "b")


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
    head, gen = 25, 26  # --views 1 --gen の書き出しの系列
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
    assert not [o for o in ops if o[:2] == ("feed", 25)]  # 同じ頭は読み直さない
    assert ("cp", 25, 26) in ops
    assert (state, len(json.loads(text)), n) == ("limit", 5, "n=5")
    f.start(5, "別の頭", "続き")
    assert ("feed", 25, 0, 3) in ops  # 頭が変われば読み直す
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


def _logps(text: str) -> Any:
    """系列の中身ごとに決まる、数字 0〜9 の対数確率（モデルの代わり）。"""
    w = np.array(
        [int(hashlib.sha256(f"{text}{d}".encode()).hexdigest()[:8], 16) + 1 for d in range(10)]
    )
    return np.log(w / w.sum())


@pytest.mark.parametrize(("views", "top"), [(1, 3), (2, 3), (1, 2), (1, 1)])
def test_search_matches_a_plain_beam_search_and_reads_each_beam_from_its_own_sequence(
    monkeypatch: pytest.MonkeyPatch, views: int, top: int
) -> None:
    f, _ = bare_fork(monkeypatch, views, gen=False)
    kv: dict[int, str] = {}  # 系列 → 読ませた中身（KV の代わり）
    counts = {"cp": 0, "rm": 0}

    def cp(_m: object, a: int, b: int, _c: int, _d: int) -> None:
        counts["cp"] += 1
        kv[b] = kv[a]

    def rm(_m: object, s: int, _a: int, _b: int) -> None:
        counts["rm"] += 1
        kv.pop(s, None)

    monkeypatch.setattr(program.lc, "llama_memory_seq_cp", cp, raising=False)
    monkeypatch.setattr(program.lc, "llama_memory_seq_rm", rm, raising=False)
    f._digits = np.arange(10)  # 数字 d のトークンを d にする
    vs = f._views[:views]
    rows = [f"v{k}:" for k in range(views)]  # 締めくくりを読んだ直後の各一覧の出力
    for k, v in enumerate(vs):
        kv[v.first] = rows[k]

    def decode_rows(tokens: list[int], seqs: list[int], pos: list[int]) -> None:
        for token, seq in zip(tokens, seqs, strict=True):
            kv[seq] += str(token)
        rows[:] = [kv[seq] for seq in seqs]

    f._decode_rows = decode_rows
    f._digit_logps = lambda row: _logps(rows[row])
    found = f._search(vs, top, [10] * views)

    for k, v in enumerate(vs):  # 素直なビーム探索（系列を使わない）と同じ答え
        beams = [("", 0.0)]
        for _ in range(program.DIGITS):
            lps = [_logps(f"v{k}:" + n) for n, _ in beams]
            scored = sorted(
                ((lp + lps[i][d], i, d) for i, (_, lp) in enumerate(beams) for d in range(10)),
                reverse=True,
            )[:top]
            beams = [(beams[i][0] + str(d), lp) for lp, i, d in scored]
        assert [(b.number, b.logp) for b in found[k]] == beams
        used = {s for s in kv if v.first <= s < v.first + 2 * top}
        assert used <= set(range(v.first, v.first + top))  # 枝は先頭の top 本だけを使う
    # 写しは 1 桁ごとに多くて top - 1 回（前は 1 桁ごとに 2*top 回）
    assert counts["cp"] <= (program.DIGITS - 1) * (top - 1) * views
