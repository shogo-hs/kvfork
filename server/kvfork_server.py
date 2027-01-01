r"""kvfork のプログラム: 長い一覧を読ませたままの LLM に、話している途中の文字を足して、候補の番号の確率を読む。

llama.cpp を llama-cpp-python の低レベルの口（C の API をそのまま呼ぶ ctypes）で動かす。1 つのモデルで次の 3 つを受ける。

- 先読み: 一覧（候補に 4 桁の番号を振ったもの）までの先頭部分を一覧の系列に読ませ、発話はそのコピー（発話の系列）に
  足し続け、候補を読むときだけ別の系列に枝分かれさせて、読み終えたら捨てる。番号は書き出させず、桁ごとの確率を
  ビーム探索で読む。--views 2 のときは、並びを変えた 2 本目の一覧も持ち、2 本を同じ batch で読む。
  2 本とも発話の全部を読むので、話が次の質問に移っても、終わった質問の行を選び続けることがある。そこで発話に文の
  切れ目があれば、1 本目の一覧では「発話の全部」と「直近の文だけ」を Q ごとに交代で読み、読まなかったほうは 1 つ前の
  Q の答えを使い回す（1 回に読む量を増やさずに、3 つの答えを返す）。発話の続きは、どの系列にも 1 回の decode で足す。
  一覧は発話より前にあり、何を聞かれるかを知らずに読んだものなので、発話が文の終わりまで来たら、前の Q で有力だった行を、
  2 本目の一覧の別の枝で発話のあとに書き直し、その行の番号の確率も読む（見比べ。Fork._plan_check）。書き直すと、ほかの行を
  探す力と、答えが無いと見分ける力は弱まるので、見比べの答えは別に返し、呼ぶ側は上位の並び順にだけ使う。
  前の Q に有力な行が無ければ、今の答えの上位が競っているときだけ、もう 1 回の decode で見比べる（Fork._check_now）。
- 判定: 指示と発話の文字を 1 つの系列に読ませ、候補を JUDGE_AT_ONCE 件ずつ枝分かれさせて末尾だけを読ませ、次の
  トークンが「はい」である確率を読む。終わったら捨てる。先読みで、発話が文の終わりまで来たのに「まだ手がかりが無い」が
  1 位のときも、上位の行が答えになるかをこの読み方で確かめる（一覧の無い短い文脈で読む。Fork._confirm_rows）。
- 書き出し（--gen のときだけ）: 指示文の頭を頭の系列に読ませて残し（同じ頭なら読み直さない）、そのコピー（書き出しの
  系列）に続きを読ませて、貪欲法で文章を作る。1 命令で作るのは STEP トークンまでで、続きは次の命令で作る（書き出しの
  系列を命令の間で持ち越す）。1 命令で長く GPU を占めると、先読みと判定が待たされるため。

どの系列も途中から巻き戻さない。系列の途中から後ろだけを消せないモデル（状態を持つ層のあるハイブリッドのモデル）でも
動くように、一覧と発話の系列は丸ごと消すか、丸ごと写すだけにしている。

番号の枝には、命令が終わっても一覧の分を残し、次の Q では発話の分だけを写す（Fork._rewind）。系列を丸ごと写す・消す時間は
一覧の長さに比例し、4 万トークンでは 1 本で数 ms かかるため。

系列の番号は、機能ごとに必要な分だけを、次の順に詰めて決める（layout）。

    一覧            2 本ずつ  一覧までと、発話（--views 2 なら 4 本）
    直近の文        1 本      1 本目の一覧と、直近の文（--views 2 のときだけ）
    書き出し        2 本      頭と続き（--gen のときだけ）
    作業場所        5 本      番号の枝（一覧ごとに MAX_TOP 本）と、判定の頭と候補が、順番に使う（--views 2 なら、
                              見比べの枝 MAX_TOP 本も足して 9 本）

命令は 1 つずつ実行し、番号の枝は命令の終わりに一覧だけの状態に戻し、判定は始める前と終わりに作業場所を空にするので、
同じ系列を使い回せる。状態を持つ層のあるモデルでは、系列を 1 本確保するごとにメモリを使う。

標準入力の 1 行 = 1 命令（本文の改行は \n、バックスラッシュは \\ と書く）。命令ごとに標準出力へ 1 行返す
（「OK タブ 本文 タブ ms=<時間>」か「ERR タブ <理由>」）。起動してモデルを読み終えたら READY を出す。
    P <文>              全部を空にして <文> を 1 本目の一覧の系列に読む（特殊トークンを解釈する。会話の書式つきの、
                        一覧までの先頭部分）。2 本目の一覧と書き出しの系列も消える。Q が答える番号は、
                        予約番号（9999 など）も含めて、どれも行の頭に書く
    P1 <文>             2 本目の一覧（1 本目の並びを変えたもの）を 2 本目の系列に読む（--views 2 のときだけ。P のあとに送る）。
                        読んだあとは R・A が両方の一覧に効き、Q は 2 本目の上位を alt_ids・alt_p に足して返す。
                        発話に文の切れ目があれば、直近の文だけを読んだ上位も recent_ids・recent_p に足す。
                        前の Q に有力な行があれば、見比べたその行の 2 本目の番号と確率も check_ids・check_p に足す
    R                   発話を空にする（発話の系列を一覧の系列から作り直す）
    A <文>              発話の末尾に <文> を足す（ただの文字として読む）
    Q <件数> <文>[タブ<締めくくり>]
                        発話までの状態を枝分かれさせ、<文>（ただの文字。途中の文字）と <締めくくり>（特殊トークンを
                        解釈する）を読ませて、4 桁の番号の上位 <件数> 個（1〜MAX_TOP）と確率を返す。
                        タブが無ければ <文> 全体を締めくくりとして読む。返事は「番号,… タブ 確率,… タブ 内訳…」
    J <頭>タブ<候補 1>タブ<候補 2>...
                        判定: <頭> を読ませ、候補ごとに枝分かれさせて <候補> を何件かずつまとめて読ませ、
                        次のトークンが「はい」である確率を「はい」と「いいえ」の 2 つの中で比べて返す
                        （候補は 1〜MAX_JUDGE 件。どれも特殊トークンを解釈する）
    S <上限>タブ<頭>タブ<続き>
                        書き出しを始める（--gen のときだけ）: <頭> を頭の系列に読ませ（前の S と同じ頭なら読み直さない）、
                        そのコピーに <続き> を読ませて、STEP トークンまで作る（どちらも特殊トークンを解釈する）。
                        作るのは全部で <上限> トークンまで
    C                   書き出しの続きを STEP トークンまで作る（--gen のときだけ）
    S と C の返事は「<状態>タブ<ここまでの文字（JSON の文字列）>タブn=<作ったトークン数>」。状態は more（続きがある）・
    end（終わりのトークンで止まった）・limit（上限で止まった）。止まったら書き出しの系列を捨てる

使い方（GPU のある機械で。このフォルダの pyproject.toml の環境を使う）:
    CMAKE_ARGS=-DGGML_CUDA=on uv sync
    uv run python kvfork_server.py <モデルの gguf> <文脈の長さ> [--views 1|2] [--gen] [--kv q8_0|f16]
    文脈の長さは、一覧（2 本なら 2 本の合計）に発話・判定・書き出しの分を足した長さにする。
    系列ごとに状態を持つ層があると、系列を増やすほど GPU のメモリが増える（--views 2 と --gen は必要なときだけ付ける）
"""

import argparse
import ctypes
import json
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import llama_cpp as lc  # type: ignore[import-not-found]
import numpy as np

N_BATCH = 2048
MAX_TOP = 3  # Q で返す番号の件数の上限（番号の枝の系列もこの本数）
MAX_JUDGE = 16  # 1 命令で判定する候補の上限
JUDGE_AT_ONCE = 4  # まとめて読む判定の候補の数（増やすと、系列が増えてメモリを使う）
DIGITS = 4  # 番号の桁数
STEP = 32  # 書き出しで 1 命令に作るトークンの上限（先読みと判定をこれ以上待たせない）
AT_ONCE_ROWS = 100  # Q をまとめて読むときの、一覧 1 本の行の上限（27B で測ると、このあたりから順に読むほうが速い）
RECENT = 40  # 直近の文として読ませる最低の文字数（短い結びの文だけにならないようにする）
ENDS = "。？！?!"  # 文の終わりの記号
LIKELY = (
    0.2  # 前の Q の 1 位の確率がこれを超えたら、上位の行を見比べる（当てずっぽうの行を見せない）
)
CLOSE = (
    0.2  # 前の Q の 2 位の確率が 1 位のこの割合に届かなければ、見比べない（順番はまず替わらない）
)
CHECK_TOKENS = (
    100  # 書き直す文の上限（27B では 1 トークンで約 1ms 延びるので、長い行が並んでも遅らせない）
)
# 書き直す行の前置き。選択肢を絞ると「この中に無い」を選びすぎるので、ほかの番号も選べると書く
CHECK_HEAD = (
    "\n\n# 一覧のうち、ここまでの発話に近そうな行（ほかの行のほうが合えば、その番号を答える）\n"
)
# 今の答えで読み直すときの前置き（行には 1 からの 1 桁の数字を振る）
COMPARE_HEAD = "\n\n次のうち、発話にいちばん合うものを 1 桁の数字で答える。\n"
RESERVED = "9999"  # 一覧の外の予約番号（「まだ手がかりが無い」）
SEEN = 0.02  # 予約番号が 1 位のとき、確率がこれを超える行だけを判定に回す
CONFIRM_TALK = 800  # 判定に回すときに読ませる発話の、末尾の文字数
# 予約番号が 1 位のときの判定の頭と、行ごとの続き
CONFIRM_HEAD = """\
あなたは窓口の担当者の補助です。相手の話と、用意してある FAQ 1 件が与えられます。
FAQ の回答で相手の質問に答えられるかを判定します。対象（制度・施設・会社・人・数値）と観点（方法・理由・時期・額・場所・条件・見通し）が
質問と合っていれば「はい」。対象か観点が違うなら「いいえ」。相手が複数のことを聞いているときは、そのうち 1 つに答えられれば「はい」。「はい」か「いいえ」だけで答えます。

相手の話（ここまでの文字）: 「{talk}」
"""
CONFIRM_ROW = "FAQ の質問: {row}\nこの FAQ は、相手の質問の答えになりますか。"
KV_TYPES = ("q8_0", "f16")  # KV キャッシュの型（--kv）


@dataclass
class View:
    """一覧 1 本ぶんの系列と、読んだ長さ。

    Attributes:
        base: 一覧までを読む系列。
        first: 番号の枝の先頭の系列（first から MAX_TOP 本が枝）。
        live: 発話を足していく系列。
        n_checks: 見比べの枝の本数（番号の枝のすぐ後ろの系列を使う）。
        n_base: 一覧までのトークン数。
        n_live: 発話まで足したトークン数。
        loaded: 一覧を読んだか。
        firsts: 一覧の番号の 1 桁目に出る数字のうち、枝を分けて 2 桁目から先を読むもの。
        lone: 1 桁目だけで 1 つに決まる番号（1 桁目の数字 → 番号）。枝では読まない。
        ready: 枝がどれも一覧だけを読んだ状態か（偽なら、次の Q の前に一覧の系列から丸ごと写す）。
        rows: 一覧の番号 → 行の番号より後ろ。
    """

    base: int
    first: int
    live: int
    n_checks: int = 0
    n_base: int = 0
    n_live: int = 0
    loaded: bool = False
    firsts: tuple[int, ...] = ()
    lone: dict[int, str] = field(default_factory=dict)
    ready: bool = False
    rows: dict[str, str] = field(default_factory=dict)

    @property
    def branches(self) -> range:
        """番号の枝の系列。"""
        return range(self.first, self.first + MAX_TOP)

    @property
    def checks(self) -> range:
        """見比べの枝の系列。"""
        return range(self.branches.stop, self.branches.stop + self.n_checks)


@dataclass
class Beam:
    """ビーム探索の候補 1 本。

    Attributes:
        number: ここまでに決めた桁。
        logp: その桁の並びの対数確率。
    """

    number: str
    logp: float


@dataclass
class Check:
    """前の Q で有力だった行を発話のあとに書き直し、その行の番号の確率だけを読む読み（見比べ）。

    Attributes:
        view: 書き直して読ませる一覧。
        numbers: 見比べる行の番号。
        tokens: 書き直した行と締めくくりのトークン。
        logps: 番号ごとの、読んだ桁までの対数確率。
        known: 確率を読んだ桁の数。
    """

    view: View
    numbers: list[str]
    tokens: list[int]
    logps: list[float]
    known: int = 0

    def score(self, digits: list[np.ndarray]) -> None:
        """番号ごとの、次の桁の確率を足す。

        Args:
            digits: numbers と同じ並びの、数字 0〜9 の対数確率。
        """
        for i, (number, logps) in enumerate(zip(self.numbers, digits, strict=True)):
            self.logps[i] += float(logps[int(number[self.known])])
        self.known += 1

    def beams(self) -> list[Beam]:
        """番号ごとの確率。読んだ桁までが同じ番号どうしは見分けられないので、確率を等分する。

        Returns:
            確率の高い順の番号。
        """
        heads = [number[: self.known] for number in self.numbers]
        found = [
            Beam(number, logp - float(np.log(heads.count(head))))
            for number, logp, head in zip(self.numbers, self.logps, heads, strict=True)
        ]
        return sorted(found, key=lambda b: -b.logp)


@dataclass(frozen=True)
class Layout:
    """機能ごとの系列の番号。

    Attributes:
        views: 一覧ごとの (一覧の系列, 番号の枝の先頭, 発話の系列, 見比べの枝の本数)。枝は work の中。
        recent: 直近の文だけを読む発話の系列（1 本目の一覧のあとに足す）。一覧が 1 本なら None。
        gen_head: 書き出しの頭の系列（続きはその次）。--gen でなければ None。
        work: 番号の枝と判定が、順番に使う系列。
        n_seq: 使う系列の数（文脈に確保する系列の数）。
    """

    views: tuple[tuple[int, int, int, int], ...]
    recent: int | None
    gen_head: int | None
    work: range
    n_seq: int


def layout(views: int, gen: bool) -> Layout:
    """系列の番号を、一覧と発話 → 直近の文 → 書き出し → 作業場所の順に詰めて決める。

    書き出し・2 本目の一覧・直近の文・見比べの枝は、使うときだけ足す（系列ごとにメモリを使うため）。作業場所は、番号の枝
    （2 本目には見比べの枝も続ける）と判定の多いほうが入る本数にする。

    Args:
        views: 一覧の本数（1 か 2）。
        gen: 書き出しの系列を持つか。

    Returns:
        系列の番号。

    Raises:
        ValueError: 一覧の本数が 1 でも 2 でもない場合。
    """
    if views not in (1, 2):
        raise ValueError("一覧は 1 本か 2 本")
    recent = 2 * views if views == 2 else None
    kept = 2 * views + (recent is not None)
    gen_head = kept if gen else None
    start = kept + (2 if gen else 0)
    checks = MAX_TOP if views == 2 else 0
    work = range(start, start + max(views * MAX_TOP + checks, 1 + JUDGE_AT_ONCE))
    lists = tuple((2 * k, start + k * MAX_TOP, 2 * k + 1, k * checks) for k in range(views))
    return Layout(lists, recent, gen_head, work, work.stop)


def parse_args(argv: list[str]) -> argparse.Namespace:
    """起動の引数を読む。

    Args:
        argv: プログラム名を除いた引数。

    Returns:
        model・n_ctx・views・gen・kv を持つ値。
    """
    p = argparse.ArgumentParser(description="kvfork のプログラム（標準入出力の 1 行 1 命令）")
    p.add_argument("model", help="モデルの gguf")
    p.add_argument("n_ctx", type=int, help="文脈の長さ（トークン）")
    p.add_argument("--views", type=int, choices=(1, 2), default=1, help="一覧の本数（既定 1）")
    p.add_argument("--gen", action="store_true", help="書き出し（S・C）の系列を持つ")
    p.add_argument("--kv", choices=KV_TYPES, default="q8_0", help="KV キャッシュの型（既定 q8_0）")
    return p.parse_args(argv)


def unescape(text: str) -> str:
    r"""命令の本文の \n と \\ を元の文字に戻す。

    Args:
        text: 命令の本文。

    Returns:
        元の文字。
    """
    out, i = [], 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            i += 1
            out.append("\n" if text[i] == "n" else text[i])
        else:
            out.append(text[i])
        i += 1
    return "".join(out)


def numbered_rows(text: str) -> dict[str, str]:
    """一覧の行の頭にある番号と、その行の残りを集める。

    Args:
        text: 会話の書式つきの、一覧までの先頭部分。

    Returns:
        番号 → 行の番号より後ろ（区切りの空白も含む）。
    """
    return dict(re.findall(rf"^([0-9]{{{DIGITS}}})(?![0-9])(.*)$", text, re.MULTILINE))


def near_rows(reads: list[tuple[dict[str, str], list[Beam]]], likely: float = LIKELY) -> list[str]:
    """見比べる行を、読んだ答えの上位から選ぶ。

    番号の振り方は一覧ごとに違うので、行の文字でそろえて確率を平均する。有力な行がまだ無いとき（的外れな行を見せない
    ため）と、1 位が 2 位を大きく離しているとき（見比べても順番が替わらないため）は、どれも選ばない。

    Args:
        reads: 答えごとの、一覧の番号 → 行と、番号の上位。
        likely: いちばん高い確率がこれを超えたときだけ選ぶ。

    Returns:
        確率の高い順の行（番号より後ろ。MAX_TOP 件まで）。いちばん高い確率が likely 以下か、2 番目がその CLOSE 倍に
        届かなければ空。
    """
    score: dict[str, float] = {}
    for rows, beams in reads:
        for b in beams:
            if b.number != RESERVED and b.number in rows:
                row = rows[b.number]
                score[row] = score.get(row, 0.0) + float(np.exp(b.logp)) / len(reads)
    near = sorted(score, key=lambda row: -score[row])[:MAX_TOP]
    if len(near) < 2 or score[near[0]] <= likely or score[near[1]] < score[near[0]] * CLOSE:
        return []
    return near


def first_digits(text: str) -> tuple[tuple[int, ...], dict[int, str]]:
    """一覧の行の頭にある番号の 1 桁目を、枝を分けて読むものと、それだけで番号が 1 つに決まるものに分ける。

    1,700 件の一覧なら、0 と 1 は枝を分けて読み、9 は予約番号 9999 に決まる。どの数字でも 1 つに決まる短い一覧では、
    読む枝が無くならないように、全部を枝で読む。

    Args:
        text: 会話の書式つきの、一覧までの先頭部分。

    Returns:
        枝を分けて読む 1 桁目の数字（小さい順）と、1 つに決まる 1 桁目の数字 → その番号。
    """
    by_first: dict[int, list[str]] = {}
    for number in sorted(numbered_rows(text)):
        by_first.setdefault(int(number[0]), []).append(number)
    lone = {d: found[0] for d, found in by_first.items() if len(found) == 1}
    if len(lone) == len(by_first):
        lone = {}
    return tuple(d for d in by_first if d not in lone), lone


def row_scores(reads: list[tuple[dict[str, str], list[Beam]]]) -> dict[str, float]:
    """読んだ答えの上位の確率を、行ごとに平均する（番号の振り方は一覧ごとに違うので、行の文字でそろえる）。

    Args:
        reads: 答えごとの、一覧の番号 → 行と、番号の上位。

    Returns:
        行（番号より後ろ）→ 確率の平均。確率の高い順。予約番号と、一覧に無い番号は入らない。
    """
    score: dict[str, float] = {}
    for rows, beams in reads:
        for b in beams:
            if b.number != RESERVED and b.number in rows:
                row = rows[b.number]
                score[row] = score.get(row, 0.0) + float(np.exp(b.logp)) / len(reads)
    return dict(sorted(score.items(), key=lambda kv: -kv[1]))


def doubtful_rows(reads: list[tuple[dict[str, str], list[Beam]]]) -> list[str]:
    """予約番号が 1 位のときに、答えになるかを確かめる行を選ぶ。

    予約番号の確率は、発話の全部を読んだ 2 つの答えの低いほうとみる（呼ぶ側の合わせ方と同じ）。

    Args:
        reads: 答えごとの、一覧の番号 → 行と、番号の上位。初めの 2 つが、発話の全部を読んだ答え。

    Returns:
        確率が SEEN を超える行（確率の高い順に、1 回で判定できる JUDGE_AT_ONCE 件まで）。予約番号が 1 位でなければ空。
    """
    none = min(
        next((float(np.exp(b.logp)) for b in beams if b.number == RESERVED), 0.0)
        for _, beams in reads[:2]
    )
    score = row_scores(reads)
    if none < max(score.values(), default=0.0):
        return []
    return [row for row, p in score.items() if p > SEEN][:JUDGE_AT_ONCE]


def recent_start(text: str) -> int:
    """発話のうち、直近の文が始まる位置を決める。

    Args:
        text: 発話の全部。

    Returns:
        文の終わりの記号のすぐ後ろのうち、残りが RECENT 字以上になる、いちばん後ろの位置。無ければ 0。
    """
    ends = (m.end() for m in re.finditer(f"[{ENDS}]", text))
    return max((end for end in ends if len(text) - end >= RECENT), default=0)


def plan_seqs(
    held: list[int], parents: list[int], pool: range
) -> tuple[list[int], list[tuple[int, int]], list[int]]:
    """ビーム探索で候補が入れ替わるときの、系列の付け替えを決める（モデルに触れない）。

    子を持つ候補の系列は、最初の子がそのまま引き継ぐ（写さない）。同じ親の 2 番目からの子だけを空いた系列に写し、
    子の無い候補の系列は一覧だけの状態に戻す。系列の中身を毎回写し直すより、写しと削除の回数が少ない
    （文脈が長いと 1 回の写しが数 ms かかる）。

    Args:
        held: 今の候補 i を読ませている系列。
        parents: 新しい候補 j の親（今の候補の番号）。
        pool: 枝に使ってよい系列（今の候補と新しい候補の数以上の本数）。

    Returns:
        新しい候補 j を読ませる系列、写す組（元, 先）、戻す系列。戻してから写す。

    Raises:
        ValueError: 空いた系列が足りない場合。
    """
    kept = {parents[j] for j in range(len(parents))}
    drops = [seq for i, seq in enumerate(held) if i not in kept]
    busy = {seq for i, seq in enumerate(held) if i in kept}
    free = [seq for seq in pool if seq not in busy]
    out: list[int] = []
    copies: list[tuple[int, int]] = []
    taken: set[int] = set()
    for parent in parents:
        if parent not in taken:
            taken.add(parent)
            out.append(held[parent])
            continue
        if not free:
            raise ValueError("枝に使える系列が足りない")
        dst = free.pop(0)
        copies.append((held[parent], dst))
        out.append(dst)
    return out, copies, drops


class Fork:
    """一覧と発話を読んだ状態と、書き出しの途中の状態を持ち、枝分かれで確率を読む。"""

    def __init__(
        self, model_path: str, n_ctx: int, views: int = 1, gen: bool = False, kv: str = "q8_0"
    ) -> None:
        lay = layout(views, gen)
        lc.llama_backend_init()
        mp = lc.llama_model_default_params()
        mp.n_gpu_layers = 999
        model = lc.llama_model_load_from_file(model_path.encode(), mp)
        if not model:
            raise RuntimeError(f"モデルを読めません: {model_path}")
        self._vocab = lc.llama_model_get_vocab(model)
        cp = lc.llama_context_default_params()
        cp.n_ctx = n_ctx
        cp.n_batch = N_BATCH
        cp.n_seq_max = lay.n_seq
        # q8_0 は f16 より KV のメモリが少ない。V を量子化すると flash attention が要るが、既定の自動で有効になる
        cp.type_k = cp.type_v = getattr(lc, "GGML_TYPE_" + kv.upper())
        # 系列が先頭部分を共有するので、枝分かれは中身をコピーせず印を付けるだけで済む
        cp.kv_unified = True
        self._ctx = lc.llama_init_from_model(model, cp)
        if not self._ctx:
            raise RuntimeError("文脈を作れません（メモリが足りないか、文脈の長さが大きすぎる）")
        self._model = model
        self._mem = lc.llama_get_memory(self._ctx)
        self._n_vocab = lc.llama_vocab_n_tokens(self._vocab)
        self._batch = lc.llama_batch_init(N_BATCH, 0, 1)
        self._digits = np.array([self._single(str(d)) for d in range(10)])
        # 「はい」「いいえ」の頭のトークン（判定は、この 2 つの中で「はい」の確率を読む）
        self._yes = self._tokenize("はい", special=False)[0]
        self._no = self._tokenize("いいえ", special=False)[0]
        self._init_state(lay)

    def _init_state(self, lay: Layout) -> None:
        """系列の割り当てと、命令の間で持ち越す状態を用意する（モデルに触れない）。"""
        self._views = [View(*v) for v in lay.views]
        self._recent = lay.recent
        self._forget()
        self._gen_head = lay.gen_head
        self._work = lay.work
        self._head = ""  # 書き出しの頭の系列に読ませた頭
        self._n_head = 0
        # 書き出しの途中（位置・次のトークン・作った数・上限）
        self._gen: dict[str, int] | None = None
        self._out = b""
        self._opening = ""  # 会話の書式の始まり

    def _forget(self) -> None:
        """発話と、使い回す答えを忘れる。"""
        self._said = ""  # 足した発話
        self._start = 0  # 直近の文の系列に読ませた文の、発話の中での始まり（読ませていなければ 0）
        self._n_recent = 0  # 直近の文の系列のトークン数（一覧も含む）
        # 1 本目の一覧で、発話の全部を読んだ答えと、直近の文だけを読んだ答え
        self._whole: list[Beam] = []
        self._part: list[Beam] = []
        self._part_start = 0  # _part が読んだ文の、発話の中での始まり
        self._part_last = False  # 直前の Q で読んだのは、直近の文だけのほうか
        # 前の Q で有力だった行（番号は一覧ごとに違うので、行の文字で持つ）
        self._near: list[str] = []

    def _single(self, text: str) -> int:
        tokens = self._tokenize(text, special=False)
        if len(tokens) != 1:
            raise RuntimeError(f"{text!r} が 1 トークンではありません")
        return tokens[0]

    def _tokenize(self, text: str, special: bool) -> list[int]:
        raw = text.encode()
        buf = (lc.llama_token * (len(raw) + 16))()
        n = lc.llama_tokenize(self._vocab, raw, len(raw), buf, len(buf), special, special)
        if n < 0:
            raise RuntimeError("文字をトークンにできません")
        return list(buf[:n])

    def _feed(self, tokens: list[int], seq: int, pos: int) -> None:
        """トークンを 1 つの系列の pos から順に読ませる（出力は各 batch の最後の行だけ残す）。"""
        b = self._batch
        for start in range(0, len(tokens), N_BATCH):
            part = tokens[start : start + N_BATCH]
            for i, token in enumerate(part):
                b.token[i] = token
                b.pos[i] = pos + start + i
                b.n_seq_id[i] = 1
                b.seq_id[i][0] = seq
                b.logits[i] = i == len(part) - 1
            b.n_tokens = len(part)
            if lc.llama_decode(self._ctx, b) != 0:
                raise RuntimeError("読ませるのに失敗しました（文脈が足りない可能性）")

    def _feed_all(self, tokens: list[int], heads: list[tuple[int, int]]) -> None:
        """同じトークンを、いくつかの系列に 1 回の decode でまとめて読ませる（batch に入らなければ分ける）。

        Args:
            tokens: 読ませるトークン。
            heads: 系列と、読ませ始める位置の組。
        """
        size = N_BATCH // max(len(heads), 1)
        for start in range(0, len(tokens) if heads else 0, size):
            part = tokens[start : start + size]
            self._decode_rows(
                part * len(heads),
                [seq for seq, _ in heads for _ in part],
                [pos + start + i for _, pos in heads for i in range(len(part))],
                [i == len(part) - 1 for _ in heads for i in range(len(part))],
            )

    def _logits(self, row: int) -> np.ndarray:
        ptr = lc.llama_get_logits_ith(self._ctx, row)
        return np.ctypeslib.as_array(ptr, shape=(self._n_vocab,))

    def _digit_logps(self, row: int) -> np.ndarray:
        """次のトークンが数字 0〜9 である対数確率を、row 番目の出力から読む。

        全部の語彙（約 25 万）の和は、出力と同じ単精度のまま計算する。一覧 2 本の Q では
        20 行ほど読み、その間は GPU が待つため。
        """
        logits = self._logits(row)
        top = logits.max()
        weights = logits - top
        total = np.exp(weights, out=weights).sum()
        logps: np.ndarray = logits[self._digits].astype(np.float64) - float(top) - np.log(total)
        return logps

    def _rm(self, seqs: Iterable[int]) -> None:
        for seq in seqs:
            lc.llama_memory_seq_rm(self._mem, seq, -1, -1)

    def load(self, text: str) -> str:
        """全部を空にして、一覧までの先頭部分を 1 本目の一覧の系列に読ませる（2 本目の一覧と書き出しも消える）。

        Args:
            text: 会話の書式つきの先頭部分。

        Returns:
            返事の本文。
        """
        lc.llama_memory_clear(self._mem, True)
        for v in self._views:
            v.n_base = v.n_live = 0
            v.loaded = v.ready = False
        self._head, self._gen = "", None  # 書き出しの系列も消えた
        n = self._load_view(self._views[0], text)
        # 会話の書式の始まり（「<|im_start|>user」のような 1 行目）。書式つきでなければ空
        first = self._tokenize(text[:64], special=True)[:1]
        special = any(lc.llama_vocab_is_control(self._vocab, token) for token in first)
        self._opening = text[: text.find("\n") + 1] if special else ""
        return f"n={n}\t" + self.reset()

    def load_alt(self, text: str) -> str:
        """2 本目の一覧（1 本目の並びを変えたもの）を 2 本目の系列に読ませる。

        Args:
            text: 会話の書式つきの先頭部分。

        Returns:
            返事の本文。

        Raises:
            ValueError: 2 本目の系列が無い（--views 2 で起動していない）か、1 本目をまだ読んでいない場合。
        """
        if len(self._views) < 2:
            raise ValueError("2 本目の一覧は --views 2 で起動したときだけ読めます")
        if not self._views[0].loaded:
            raise ValueError("先に P で 1 本目の一覧を読ませてください")
        v = self._views[1]
        self._rm((v.base, v.live, *v.branches, *v.checks))  # 枝にも前の一覧が残っている
        v.ready = False
        n = self._load_view(v, text)
        self._reset_view(v)
        return f"n={n}\ttotal={v.n_live}"

    def _load_view(self, v: View, text: str) -> int:
        tokens = self._tokenize(text, special=True)
        self._feed(tokens, v.base, 0)
        v.n_base, v.loaded = len(tokens), True
        v.firsts, v.lone = first_digits(text)
        v.rows = numbered_rows(text)
        self._near = []  # 前の一覧の行を見比べさせない
        return len(tokens)

    def _loaded(self) -> list[View]:
        return [v for v in self._views if v.loaded]

    def _reset_view(self, v: View) -> None:
        lc.llama_memory_seq_rm(self._mem, v.live, -1, -1)
        lc.llama_memory_seq_cp(self._mem, v.base, v.live, -1, -1)
        v.n_live = v.n_base

    def reset(self) -> str:
        """発話を空にする（発話の系列を一覧の系列から作り直す。読んだ一覧すべて）。

        Returns:
            返事の本文。
        """
        for v in self._loaded():
            self._reset_view(v)
        self._forget()
        return f"total={self._views[0].n_live}"

    def append(self, text: str) -> str:
        """発話の末尾に文字を足す（読んだ一覧すべてと、読ませてあれば直近の文の系列）。

        どの系列にも同じトークンを足すので、1 回の decode にまとめる。読む時間は、行の数より decode の回数で決まるため。

        Args:
            text: 足す文字。

        Returns:
            返事の本文。
        """
        tokens = self._tokenize(text, special=False)
        self._said += text
        views = self._loaded()
        heads = [(v.live, v.n_live) for v in views]
        start = self._recent_start()
        in_step = start > 0 and start == self._start
        if in_step and self._recent is not None:
            heads.append((self._recent, self._n_recent))
        self._start = 0  # 読ませている途中で失敗したら、直近の文は次に作り直す
        self._feed_all(tokens, heads)
        for v in views:
            v.n_live += len(tokens)
        if in_step:
            self._start, self._n_recent = start, self._n_recent + len(tokens)
        return f"n={len(tokens)}\ttotal={self._views[0].n_live}"

    def _recent_start(self) -> int:
        """直近の文が始まる位置（切れ目が無いか、一覧を 1 本しか読んでいなければ 0）。"""
        return recent_start(self._said) if len(self._loaded()) > 1 else 0

    def _take_turn(self) -> View:
        """1 本目の一覧で、この Q に読む発話の系列を決める（直近の文が替わっていれば、頭から読ませる）。

        文の切れ目があれば、発話の全部と直近の文だけを交代にする。全部を読んだ答えがまだ無ければ、全部を先に読む。

        Returns:
            読む系列を発話の系列に入れた、1 本目の一覧。
        """
        v, start = self._views[0], self._recent_start()
        if start != self._part_start:
            self._part, self._part_start = [], start  # 終わった文の答えは使い回さない
        self._part_last = bool(start and self._whole and not self._part_last)
        if not self._part_last or self._recent is None:
            return v
        v = replace(v, live=self._recent, n_live=self._n_recent)
        if start != self._start:  # 系列の途中だけを消せないモデルがあるので、一覧の系列から作り直す
            self._reset_view(v)
            self._start = 0  # 読ませている途中で失敗したら、次に作り直す
            tokens = self._tokenize(self._said[start:], special=False)
            self._feed(tokens, v.live, v.n_live)
            v.n_live += len(tokens)
            self._start, self._n_recent = start, v.n_live
        return v

    def ask(self, top: int, plain: str, tail: str) -> str:
        """発話までの状態を枝分かれさせ、番号の上位と確率を読む（2 本目の一覧があれば、同じ batch で 2 本とも読む）。

        1 本目の一覧で、発話の全部と直近の文だけのどちらを読むかは _take_turn が決め、読まなかったほうは前の Q の答えを返す。
        文の終わりで予約番号が 1 位なら、上位の行を確かめて fit_ids・fit_p も返す（_confirm_rows）。

        Args:
            top: 返す件数（1〜MAX_TOP）。
            plain: ただの文字として読ませる途中の文字。
            tail: 特殊トークンを解釈して読ませる締めくくり。

        Returns:
            返事の本文（番号のカンマ区切り、確率のカンマ区切り、内訳。2 本目があれば alt_ids・alt_p、直近の文だけを
            読んだ答えがあれば recent_ids・recent_p、有力な行を見比べたら check_ids・check_p）。

        Raises:
            ValueError: 件数が範囲外か、読ませる文字が空の場合。
        """
        if not 1 <= top <= MAX_TOP:
            raise ValueError(f"件数は 1〜{MAX_TOP}")  # 枝の系列は一覧ごとに MAX_TOP 本
        suffix = self._tokenize(plain, special=False) + self._tokenize(tail, special=True)
        if not suffix:
            raise ValueError("締めくくりが空")
        started = time.perf_counter()
        views = self._loaded()
        self._fill_branches(views)
        if views:
            views[0] = self._take_turn()
        check = self._plan_check(views, plain, tail)
        try:
            try:
                at_once = self._ask_at_once(views, top, suffix, check)
            except RuntimeError:  # 締めくくりを枝の数だけ読むので、文脈の残りが少ないと先に落ちる
                at_once = None
            if at_once is None:
                self._rewind_branches(views, check)
                check = None  # 1 桁目から順に読むほど長いときは、見比べを足さない
            found, read_at = at_once or self._ask_in_order(views, top, suffix)
            read_ms, out_ms = (read_at - started) * 1000, (time.perf_counter() - read_at) * 1000
        finally:  # 失敗しても枝に発話を残さない（残すと文脈を占めて、次の発話や判定まで落ちる）
            self._rewind_branches(views, check)
        if self._part_last:
            self._part = found[0]
        else:
            self._whole = found[0]
        second = found[1] if len(found) > 1 else []
        self._near = self._find_near(second, LIKELY)
        checked = check.beams() if check else []
        if at_once and not check:  # 予想した行が無かったときだけ。1 回の Q で見比べるのは 1 度まで
            checked = self._check_now(second, plain, tail)
        ids, probs = self._columns(self._whole[:top])
        parts = [ids, probs]
        parts += [f"suffix_n={len(suffix)}", f"read_ms={read_ms:.0f}", f"out_ms={out_ms:.0f}"]
        parts.append(f"at_once={int(at_once is not None)}")
        fits = self._confirm_rows(second, plain, tail)
        extra = (("alt", second[:top]), ("recent", self._part[:top]))
        for name, beams in (*extra, ("check", checked), ("fit", fits)):
            if beams:
                ids, probs = self._columns(beams)
                parts += [f"{name}_ids={ids}", f"{name}_p={probs}"]
        return "\t".join(parts)

    @staticmethod
    def _columns(beams: list[Beam]) -> tuple[str, str]:
        """番号と確率を、それぞれカンマ区切りにする。"""
        return ",".join(b.number for b in beams), ",".join(f"{np.exp(b.logp):.6f}" for b in beams)

    def _find_near(self, second: list[Beam], likely: float) -> list[str]:
        """今の答えから、見比べる行を選ぶ（2 本目の一覧の答えが無ければ、どれも選ばない）。"""
        if not second:
            return []
        first, other = self._views[0].rows, self._views[1].rows
        reads = [(first, self._whole), (other, second), (first, self._part)]
        return near_rows([(rows, beams) for rows, beams in reads if beams], likely)

    def _plan_check(self, views: list[View], plain: str, tail: str) -> Check | None:
        """発話が文の終わりまで来ていれば、前の Q で有力だった行の見比べを用意する。

        文の途中では、見比べても 1 位の当たりはほとんど増えず、返事が遅くなるだけなので見比べない。
        書き直す場所は、締めくくりが発話を閉じたあと、最初の制御トークン（会話の区切り）の前。1 位を最後に置く。
        書き直した行どうしの比べにだけ使うので、予約番号の行は添えない。長すぎるときは、確率の低い行から外す。
        枝にだけ読ませるので、有力な行が替わっても発話は読み直さない。

        Args:
            views: 読んだ一覧。
            plain: 途中の文字。
            tail: 締めくくり。

        Returns:
            見比べ。文の途中か、比べる行が 2 件に満たないか、書く場所が無ければ None。
        """
        if len(views) < 2 or len(self._near) < 2:
            return None
        if not self._at_end(plain):
            return None
        v = views[1]
        numbers = {row: number for number, row in v.rows.items()}
        near = [numbers[row] for row in self._near if row in numbers]
        parts = self._split_tail(plain, tail)
        if parts is None:
            return None
        before, after = parts
        for n in range(len(near), 1, -1):
            text = CHECK_HEAD + "\n".join(number + v.rows[number] for number in reversed(near[:n]))
            again = self._tokenize(text, special=False)
            if len(again) <= CHECK_TOKENS:
                return Check(v, near[:n], before + again + after, [0.0] * n)
        return None

    def _at_end(self, plain: str) -> bool:
        """発話（途中の文字も含む）が、文の終わりまで来ているか。"""
        return (self._said + plain).rstrip().endswith(tuple(ENDS))

    def _split_tail(self, plain: str, tail: str) -> tuple[list[int], list[int]] | None:
        """途中の文字と締めくくりを、行を書き直す場所（最初の制御トークンの前）で 2 つに分ける。無ければ None。"""
        end = self._tokenize(tail, special=True)
        control = (i for i, t in enumerate(end) if lc.llama_vocab_is_control(self._vocab, t))
        cut = next(control, None)
        if cut is None:
            return None
        return self._tokenize(plain, special=False) + end[:cut], end[cut:]

    def _check_now(self, second: list[Beam], plain: str, tail: str) -> list[Beam]:
        """前の Q で有力な行が無く、見比べられなかったときに、今の答えの上位を見比べる。

        発話が文の終わりまで来て、今の答えの上位が競っているときだけ、もう 1 回の decode で読む。並び順にしか使わない
        ので、いちばん高い確率が低くても見比べる。行には 1 桁の数字を振り直し、次の 1 トークンの確率だけで決める。
        書いた順の偏りが大きいので、逆の順に書いたものも 2 本目の一覧の枝で一緒に読み、2 つの確率の幾何平均をとる。

        Args:
            second: 今の Q の、2 本目の一覧の答え。
            plain: 途中の文字。
            tail: 締めくくり。

        Returns:
            2 本目の一覧の番号と確率（合わせて 1、高い順）。見比べないか、読めなければ空。
        """
        if not self._at_end(plain) or not second:
            return []
        if all(beams and beams[0].number == RESERVED for beams in (self._whole, second)):
            return []  # 予約番号が 1 位なら、並び順は替えない
        numbers = {row: number for number, row in self._views[1].rows.items()}
        near = [row for row in self._find_near(second, likely=0.0) if row in numbers]
        parts = self._split_tail(plain, tail)
        if parts is None:
            return []
        for n in range(len(near), 1, -1):
            orders = [
                self._tokenize(
                    COMPARE_HEAD + "\n".join(f"{i}{row}" for i, row in enumerate(rows, 1)),
                    special=False,
                )
                for rows in (near[:n], near[:n][::-1])
            ]
            if max(map(len, orders)) <= CHECK_TOKENS:
                logps = self._compare(n, [parts[0] + text + parts[1] for text in orders])
                found = [Beam(numbers[row], p) for row, p in zip(near, logps, strict=False)]
                return sorted(found, key=lambda b: -b.logp)
        return []

    def _compare(self, count: int, orders: list[list[int]]) -> list[float]:
        """行を元の順と逆の順に書いたものを、一覧 1 本ずつの枝に 1 回の decode で読ませ、行ごとの確率を合わせる。

        Args:
            count: 見比べる行の数。
            orders: 元の順と逆の順の、途中の文字から締めくくりまでのトークン。

        Returns:
            元の順の、行ごとの対数確率（確率の合計は 1）。文脈に入らなければ空。
        """
        views = self._loaded()
        tokens: list[int] = []
        seqs: list[int] = []
        at: list[int] = []
        ends: list[int] = []
        try:
            for v, part in zip(views, orders, strict=True):
                self._fork(v, v.live, v.first)
                tokens += part
                seqs += [v.first] * len(part)
                at += range(v.n_live, v.n_live + len(part))
                ends.append(len(tokens) - 1)
            self._decode_rows(tokens, seqs, at, [i in ends for i in range(len(tokens))])
            ahead, back = (self._digit_logps(i)[1 : count + 1] for i in ends)
        except RuntimeError:  # 見比べられなくても、一覧から読んだ答えは返せる
            return []
        finally:
            for v in views:
                self._rewind(v, v.first)
        logps = (ahead + back[::-1]) / 2
        return [float(p) for p in logps - np.logaddexp.reduce(logps)]

    def _fill_branches(self, views: list[View]) -> None:
        """枝がまだ一覧を持っていなければ、一覧の系列から丸ごと写す（一覧か判定を読んだあとの 1 回だけ）。"""
        for v in views:
            if not v.ready:
                seqs = (*v.branches, *v.checks)
                self._rm(seqs)
                for seq in seqs:
                    lc.llama_memory_seq_cp(self._mem, v.base, seq, -1, -1)
                v.ready = True

    def _rewind_branches(self, views: list[View], check: Check | None) -> None:
        for v in views:
            for seq in v.branches:
                self._rewind(v, seq)
        if check:
            for seq in check.view.checks[: len(check.numbers)]:
                self._rewind(check.view, seq)

    def _rewind(self, v: View, seq: int) -> None:
        """枝を、一覧だけを読んだ状態に戻す（KV の一覧の分には触れない）。

        状態を持つ層は、系列の途中から後ろだけを消せない。先に一覧の系列から写すと、llama.cpp は位置の範囲によらず状態を
        一覧の終わりのものに差し替えるので、そのあとなら発話から後ろを消せる。消せなければ、丸ごと写し直す。
        """
        lc.llama_memory_seq_cp(self._mem, v.base, seq, v.n_base, -1)
        if not lc.llama_memory_seq_rm(self._mem, seq, v.n_base, -1):
            self._rm((seq,))
            lc.llama_memory_seq_cp(self._mem, v.base, seq, -1, -1)

    def _fork(self, v: View, src: int, dst: int) -> None:
        """一覧だけを読んだ枝 dst を、src（発話の系列か、ほかの枝）と同じ状態にする（一覧の後ろだけを写す）。"""
        lc.llama_memory_seq_cp(self._mem, src, dst, v.n_base, -1)

    def _ask_in_order(
        self, views: list[View], top: int, suffix: list[int]
    ) -> tuple[list[list[Beam]], float]:
        """締めくくりを読ませてから、番号を 1 桁目から順に決める。

        Args:
            views: 読んだ一覧。
            top: 返す件数。
            suffix: 途中の文字と締めくくりのトークン。

        Returns:
            一覧ごとの番号の上位と、締めくくりを読み終えた時刻。
        """
        for v in views:
            self._fork(v, v.live, v.first)
            self._feed(suffix[:-1], v.first, v.n_live)
        # 締めくくりの最後のトークンは、一覧ごとの枝に同じ batch で読ませ、番号の 1 桁目の確率をまとめて得る
        pos = [v.n_live + len(suffix) - 1 for v in views]
        self._decode_rows([suffix[-1]] * len(views), [v.first for v in views], pos)
        logps = [[self._digit_logps(i)] for i in range(len(views))]
        read_at = time.perf_counter()
        beams = [[Beam("", 0.0)] for _ in views]
        seqs = [[v.first] for v in views]
        return self._search(views, top, beams, seqs, logps, [p + 1 for p in pos]), read_at

    def _ask_at_once(
        self, views: list[View], top: int, suffix: list[int], check: Check | None
    ) -> tuple[list[list[Beam]], float] | None:
        """1 桁目に出る数字ごとに枝を分け、締めくくりと 1 桁目を 1 回の decode で読ませて、2 桁目から探す。

        行が少ないうちは、decode の時間は行の数より回数で決まるので、順に読むより回数の少ないこの形のほうが速い。一覧に無い数字で
        始まる番号は候補に入らない（返しても、使う側が捨てる番号）。1 桁目だけで 1 つに決まる番号（v.lone）は、1 桁目の
        確率をそのまま番号の確率とし、枝を分けない。見比べがあれば、同じ decode に相乗りさせて、読む回数を増やさない。

        Args:
            views: 読んだ一覧。
            top: 返す件数。
            suffix: 途中の文字と締めくくりのトークン。
            check: 一緒に読ませる見比べ（番号ごとの確率を書き込む）。

        Returns:
            一覧ごとの番号の上位と、締めくくりを読み終えた時刻。1 桁目の数字が枝の本数を超える、一覧に無いはずの数字が
            いちばん確からしい（行の頭に無い番号を見落としている）など、この形で読めなければ None。
        """
        n = len(suffix) + 1
        if not all(1 <= len(v.firsts) <= MAX_TOP for v in views):
            return None
        if any(n * len(v.firsts) > AT_ONCE_ROWS for v in views):
            return None
        tokens, rows = [], []
        at: list[int] = []
        out: list[bool] = []
        for v in views:
            for i, d in enumerate(v.firsts):
                self._fork(v, v.live, v.first + i)
                tokens += [*suffix, int(self._digits[d])]
                rows += [v.first + i] * n
                at += range(v.n_live, v.n_live + n)
                out += [False] * (n - 2) + [i == 0, True]
        self._decode_with_check(tokens, rows, at, out, check)
        beams, seqs, logps = [], [], []
        lone: list[list[Beam]] = []
        row = 0
        for v in views:
            root = self._digit_logps(row + n - 2)
            if int(root.argmax()) not in (*v.firsts, *v.lone):
                return None
            lone.append([Beam(number, root[d]) for d, number in v.lone.items()])
            ranked = sorted(((root[d], i, d) for i, d in enumerate(v.firsts)), reverse=True)
            for _, i, _ in ranked[top:]:
                self._rewind(v, v.first + i)
            ranked = ranked[:top]
            beams.append([Beam(str(d), logp) for logp, _, d in ranked])
            seqs.append([v.first + i for _, i, _ in ranked])
            logps.append([self._digit_logps(row + (i + 1) * n - 1) for _, i, _ in ranked])
            row += n * len(v.firsts)
        read_at = time.perf_counter()
        pos = [v.n_live + n - 1 for v in views]
        found = self._search(views, top, beams, seqs, logps, pos, check)
        merged = [
            sorted(a + b, key=lambda x: -x.logp)[:top] for a, b in zip(found, lone, strict=True)
        ]
        return merged, read_at

    def _decode_rows(
        self, tokens: list[int], seqs: list[int], pos: list[int], out: list[bool] | None = None
    ) -> None:
        """トークンを 1 つずつ、対応する系列と位置に読ませる（行 i の確率は _digit_logps(i)）。

        Args:
            tokens: 読ませるトークン。
            seqs: 行ごとの系列。
            pos: 行ごとの位置。
            out: 行ごとに出力を残すか。省くとすべて残す。

        Raises:
            RuntimeError: 読ませるのに失敗した場合。
        """
        b = self._batch
        for i, (token, seq, p) in enumerate(zip(tokens, seqs, pos, strict=True)):
            b.token[i] = token
            b.pos[i] = p
            b.n_seq_id[i] = 1
            b.seq_id[i][0] = seq
            b.logits[i] = out is None or out[i]
        b.n_tokens = len(tokens)
        if lc.llama_decode(self._ctx, b) != 0:
            raise RuntimeError("読ませるのに失敗しました（文脈が足りない可能性）")

    def _search(
        self,
        views: list[View],
        top: int,
        beams: list[list[Beam]],
        seqs: list[list[int]],
        logps: list[list[np.ndarray]],
        pos: list[int],
        check: Check | None = None,
    ) -> list[list[Beam]]:
        """途中まで決めた候補から、番号の残りの桁をビーム探索で決める（一覧どうしは同じ batch で進める）。

        Args:
            views: 読んだ一覧。
            top: 残す候補の数。
            beams: 一覧ごとの、ここまでの候補（桁の数はどの候補も同じ）。
            seqs: 候補ごとの、読ませている系列。
            logps: 候補ごとの、次の桁の対数確率。
            pos: 一覧ごとの、番号の 1 桁目を読ませる位置。
            check: 1 桁目の確率まで読んだ見比べ。decode のたびに、次の 1 桁を相乗りさせる。

        Returns:
            一覧ごとの番号の上位。
        """
        for step in range(len(beams[0][0].number), DIGITS):
            for k, v in enumerate(views):
                scored = sorted(
                    (
                        (b.logp + lp[d], i, d)
                        for i, (b, lp) in enumerate(zip(beams[k], logps[k], strict=True))
                        for d in range(10)
                    ),
                    reverse=True,
                )[:top]
                parents = [parent for _, parent, _ in scored]
                if step < DIGITS - 1:  # 最後の桁は読ませないので、系列を付け替えない
                    seqs[k] = self._reassign(v, seqs[k], parents)
                beams[k] = [
                    Beam(beams[k][parent].number + str(d), logp) for logp, parent, d in scored
                ]
            if step == DIGITS - 1:
                break  # 最後の桁は確率だけ要る。読ませない
            tokens, rows, at = [], [], []
            for k in range(len(views)):
                for b, seq in zip(beams[k], seqs[k], strict=True):
                    tokens.append(int(self._digits[int(b.number[-1])]))
                    rows.append(seq)
                    at.append(pos[k] + step)
            if check:
                self._add_digits(check, tokens, rows, at)
            self._decode_rows(tokens, rows, at)
            row = 0
            for k in range(len(views)):
                logps[k] = [self._digit_logps(row + i) for i in range(len(beams[k]))]
                row += len(beams[k])
            if check:
                check.score([self._digit_logps(i) for i in range(row, len(tokens))])
        return beams

    def _decode_with_check(
        self,
        tokens: list[int],
        rows: list[int],
        at: list[int],
        out: list[bool],
        check: Check | None,
    ) -> None:
        """締めくくりの行の後ろに見比べの行を足して読ませ、見比べる番号ごとの枝に分ける（足しても、前の行の番号は変わらない）。"""
        if check is None:
            self._decode_rows(tokens, rows, at, out)
            return
        v, n = check.view, len(check.tokens)
        first, *others = v.checks[: len(check.numbers)]
        self._fork(v, v.live, first)
        self._decode_rows(
            tokens + check.tokens,
            rows + [first] * n,
            at + list(range(v.n_live, v.n_live + n)),
            out + [False] * (n - 1) + [True],
        )
        check.score([self._digit_logps(len(tokens) + n - 1)] * len(check.numbers))
        for seq in others:
            self._fork(v, first, seq)

    def _add_digits(self, check: Check, tokens: list[int], rows: list[int], at: list[int]) -> None:
        """見比べる番号の、最後に確率を読んだ桁を、次に読ませる行に足す。"""
        last = check.known - 1
        for number, seq in zip(check.numbers, check.view.checks, strict=False):
            tokens.append(int(self._digits[int(number[last])]))
            rows.append(seq)
            at.append(check.view.n_live + len(check.tokens) + last)

    def _reassign(self, v: View, held: list[int], parents: list[int]) -> list[int]:
        """新しい候補に系列を割り当てる（plan_seqs の計画どおりに、一覧だけの状態に戻してから写す）。

        Args:
            v: 候補を読ませている一覧。
            held: 今の候補 i を読ませている系列。
            parents: 新しい候補 j の親（今の候補の番号）。

        Returns:
            新しい候補 j を読ませる系列。
        """
        out, copies, drops = plan_seqs(held, parents, v.branches)
        for seq in drops:
            self._rewind(v, seq)
        for src, dst in copies:
            self._fork(v, src, dst)
        return out

    def judge(self, head: str, cands: list[str]) -> str:
        """判定の頭を読ませ、候補ごとに枝分かれさせて「はい」の確率を読む。

        Args:
            head: 指示と発話の文字（特殊トークンを解釈する）。
            cands: 候補ごとの続き（候補・問い・締めくくり。特殊トークンを解釈する）。

        Returns:
            返事の本文（確率のカンマ区切り、内訳）。

        Raises:
            ValueError: 候補の数が範囲外か、空の候補があるか、1 つの候補が長すぎる場合。
        """
        if not 1 <= len(cands) <= MAX_JUDGE or not all(cands):
            raise ValueError(f"候補は 1〜{MAX_JUDGE} 件で、空の候補は送れません")
        started = time.perf_counter()
        probs, n_head = self._yes_probs(head, cands)
        ms = (time.perf_counter() - started) * 1000
        return ",".join(f"{p:.6f}" for p in probs) + f"\thead_n={n_head}\tread_ms={ms:.0f}"

    def _yes_probs(self, head: str, cands: list[str]) -> tuple[list[float], int]:
        """作業場所を空けて判定し、候補ごとの「はい」の確率と、頭のトークン数を返す（枝の一覧は次の Q で写し直す）。"""
        self._rm(self._work)  # 番号の枝に残した一覧を消して、判定に使う
        for v in self._views:
            v.ready = False
        try:
            return self._judge(head, cands)
        finally:  # 失敗しても判定の系列を残さない（残すと、同じ系列を使う先読みの枝を作れない）
            self._rm(self._work)

    def _closing(self, tail: str) -> int | None:
        """締めくくりのうち、最初の制御トークン（会話の区切り）が始まる文字の位置（無ければ None）。"""
        before = b""
        for token in self._tokenize(tail, special=True):
            if lc.llama_vocab_is_control(self._vocab, token):
                return len(before.decode())
            before += self._piece(token)
        return None

    def _confirm_rows(self, second: list[Beam], plain: str, tail: str) -> list[Beam]:
        """文の終わりで予約番号が 1 位なら、上位の行が答えになるかを、一覧の無い短い文脈で 1 件ずつ確かめる。

        長い一覧から選ばせると、答えの行があっても「まだ手がかりが無い」に寄ることがあるため。文の途中では、聞きたいことが
        まだ言われていないので確かめない。会話の書式は、一覧の先頭の 1 行（会話の始まり）と締めくくりから借りる。

        Args:
            second: 2 本目の一覧の、今の答え（一覧が 1 本なら空。そのときは確かめない）。
            plain: 途中の文字。
            tail: 締めくくり。

        Returns:
            確かめた行の 1 本目の番号と「はい」の対数確率。確かめなければ空。
        """
        talk = self._said + plain
        if not second or not self._opening or not talk.rstrip().endswith(tuple(ENDS)):
            return []
        first, other = self._views[0].rows, self._views[1].rows
        reads = [(first, self._whole), (other, second), (first, self._part)]
        rows = doubtful_rows([(rows, beams) for rows, beams in reads if beams])
        cut = self._closing(tail)
        if not rows or cut is None:
            return []
        head = self._opening + CONFIRM_HEAD.replace("{talk}", talk[-CONFIRM_TALK:])
        cands = [CONFIRM_ROW.replace("{row}", row.strip()) + tail[cut:] for row in rows]
        try:
            probs, _ = self._yes_probs(head, cands)
        except (RuntimeError, ValueError):
            return []  # 文脈の残りが少ないときなど。番号の答えは読めているので、そのまま返す
        numbers = {row: number for number, row in first.items()}
        return [
            Beam(numbers[row], float(np.log(max(p, 1e-9))))
            for row, p in zip(rows, probs, strict=True)
            if row in numbers
        ]

    def _judge(self, head: str, cands: list[str]) -> tuple[list[float], int]:
        head_seq, room = self._work[0], self._work[1 : 1 + JUDGE_AT_ONCE]
        head_tokens = self._tokenize(head, special=True)
        self._feed(head_tokens, head_seq, 0)
        n_head = len(head_tokens)
        tails = [self._tokenize(c, special=True) for c in cands]
        probs: list[float] = []
        while len(probs) < len(tails):  # 候補の続きを、系列とバッチに入る分ずつまとめて読ませる
            self._rm(room)
            tokens: list[int] = []
            seqs: list[int] = []
            pos: list[int] = []
            out: list[bool] = []
            for seq, tail in zip(room, tails[len(probs) :], strict=False):
                if len(tokens) + len(tail) > N_BATCH:
                    break
                lc.llama_memory_seq_cp(self._mem, head_seq, seq, -1, -1)
                tokens += tail
                seqs += [seq] * len(tail)
                pos += range(n_head, n_head + len(tail))
                out += [False] * (len(tail) - 1) + [True]
            if not tokens:
                raise ValueError("候補が長すぎます")
            self._decode_rows(tokens, seqs, pos, out)
            for row in (i for i, last in enumerate(out) if last):
                logits = self._logits(row)
                diff = float(logits[self._no]) - float(logits[self._yes])
                probs.append(1.0 / (1.0 + float(np.exp(diff))))
        return probs, n_head

    def _gen_seqs(self) -> tuple[int, int]:
        """書き出しの頭と続きの系列。

        Raises:
            ValueError: --gen で起動していない場合。
        """
        if self._gen_head is None:
            raise ValueError("書き出し（S・C）は --gen で起動したときだけ使えます")
        return self._gen_head, self._gen_head + 1

    def start(self, limit: int, head: str, rest: str) -> str:
        """書き出しを始める（頭は前と同じなら読み直さない）。

        Args:
            limit: 作るトークンの上限（全部で）。
            head: 指示文の頭（特殊トークンを解釈する。命令の間で残す）。
            rest: 指示文の続きと締めくくり（特殊トークンを解釈する）。

        Returns:
            返事の本文（continue_ と同じ形）。

        Raises:
            ValueError: --gen で起動していないか、上限が 1 未満か、続きが空の場合。
        """
        head_seq, gen = self._gen_seqs()
        if limit < 1 or not rest:
            raise ValueError("上限は 1 以上で、続きは空にできません")
        self._drop_gen()
        if head != self._head:
            lc.llama_memory_seq_rm(self._mem, head_seq, -1, -1)
            self._head = ""  # 読ませている途中で失敗しても、読み終えたことにしない
            tokens = self._tokenize(head, special=True)
            self._feed(tokens, head_seq, 0)
            self._head, self._n_head = head, len(tokens)
        lc.llama_memory_seq_cp(self._mem, head_seq, gen, -1, -1)
        tokens = self._tokenize(rest, special=True)
        try:
            self._feed(tokens, gen, self._n_head)
        except BaseException:
            self._drop_gen()
            raise
        # 次のトークンは今のうちに選んでおく（命令の間にほかの系列を読むと、出力の欄が上書きされる）
        self._gen = {
            "pos": self._n_head + len(tokens),
            "next": self._argmax(),
            "n": 0,
            "limit": limit,
        }
        self._out = b""
        return self.continue_()

    def continue_(self) -> str:
        """書き出しの続きを STEP トークンまで作る。

        Returns:
            返事の本文（状態・ここまでの文字（JSON の文字列）・作ったトークン数）。

        Raises:
            ValueError: --gen で起動していないか、書き出しが始まっていない場合。
        """
        _, gen = self._gen_seqs()
        g = self._gen
        if g is None:
            raise ValueError("書き出しが始まっていません（S で始める）")
        state = "more"
        try:
            for _ in range(STEP):
                if lc.llama_vocab_is_eog(self._vocab, g["next"]):
                    state = "end"
                    break
                if g["n"] >= g["limit"]:
                    state = "limit"
                    break
                self._out += self._piece(g["next"])
                g["n"] += 1
                self._feed([g["next"]], gen, g["pos"])
                g["pos"] += 1
                g["next"] = self._argmax()
        except BaseException:
            self._drop_gen()
            raise
        n = g["n"]
        if state != "more":
            self._drop_gen()  # 作り終えた系列は残さない（文脈を空ける）
        text = json.dumps(self._out.decode(errors="replace"), ensure_ascii=False)
        return f"{state}\t{text}\tn={n}"

    def _drop_gen(self) -> None:
        _, gen = self._gen_seqs()
        lc.llama_memory_seq_rm(self._mem, gen, -1, -1)
        self._gen = None

    def _argmax(self) -> int:
        return int(np.argmax(self._logits(-1)))  # 温度 0（貪欲法）

    def _piece(self, token: int) -> bytes:
        buf = ctypes.create_string_buffer(64)
        n = lc.llama_token_to_piece(self._vocab, token, buf, len(buf), 0, False)
        if n < 0:
            raise RuntimeError("トークンを文字にできません")
        return buf.raw[:n]


def handle(fork: Fork, line: str) -> str:
    """命令 1 行を実行して、返事の本文を返す。

    Args:
        fork: 状態。
        line: 命令。

    Returns:
        返事の本文。

    Raises:
        ValueError: 知らない命令か、形の合わない命令の場合。
    """
    cmd, _, arg = line.partition(" ")
    match cmd:
        case "P":
            return fork.load(unescape(arg))
        case "P1":
            return fork.load_alt(unescape(arg))
        case "R":
            return fork.reset()
        case "A":
            return fork.append(unescape(arg))
        case "Q":
            count, _, rest = arg.partition(" ")
            plain, tab, tail = rest.partition("\t")
            if not tab:
                plain, tail = "", rest
            return fork.ask(int(count), unescape(plain), unescape(tail))
        case "J":
            head, *cands = arg.split("\t")
            return fork.judge(unescape(head), [unescape(c) for c in cands])
        case "S":
            limit, head, rest = arg.split("\t")
            return fork.start(int(limit), unescape(head), unescape(rest))
        case "C":
            return fork.continue_()
    raise ValueError("知らない命令")


def serve(fork: Fork, lines: Iterable[str]) -> None:
    """命令に 1 行ずつ答える（1 つの命令の失敗でプログラムを止めない。呼ぶ側が ERR を見て対処する）。

    Args:
        fork: 状態。
        lines: 命令の行を順に返すもの（標準入力）。
    """
    for raw in lines:
        line = raw.rstrip("\n")
        if not line:
            continue
        started = time.perf_counter()
        try:
            body = handle(fork, line)
            print(f"OK\t{body}\tms={(time.perf_counter() - started) * 1000:.0f}", flush=True)
        except Exception as e:
            print(f"ERR\t{type(e).__name__}: {e}".replace("\n", " "), flush=True)


def main() -> None:
    """モデルを読み、標準入力の命令に 1 行ずつ答える。"""
    args = parse_args(sys.argv[1:])
    fork = Fork(args.model, args.n_ctx, args.views, args.gen, args.kv)
    print("READY", flush=True)
    serve(fork, sys.stdin)


if __name__ == "__main__":
    main()
