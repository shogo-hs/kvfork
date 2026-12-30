"""kvfork のプログラム（server/kvfork_server.py）を子プロセスで動かし、1 行 1 命令でやり取りするクライアント。

プログラムは 1 本なので、いくつの呼び出し元から使われても、命令は錠で 1 つずつ順に送る（返事を取り違えない）。
呼び出しが取り消されても、命令と返事の 1 往復は最後まで済ませる。返事を読まずに残すと、次の命令が前の返事を
受け取って 1 つずつずれるため。返事が来ないときや、起動の命令（一覧の読み込み）が通らないときはプロセスを止め、
次の呼び出しで起こし直す（起こしたら、覚えておいた起動の命令をまず送る）。
"""

import asyncio
import contextlib
import json
import os
import signal
from collections.abc import Awaitable, Callable
from dataclasses import replace

from kvfork.domain.protocol import (
    MAX_BEFORE,
    MAX_JUDGE,
    MAX_TOP,
    Answer,
    escape,
    field,
    parse_answer,
    parse_probs,
)

LOAD_SEC = 300.0  # 起動（モデルの読み込み）と起動の命令（一覧の読み込み）を待つ上限
REPLY_SEC = 20.0  # ふだんの 1 命令の返事を待つ上限
MAX_GEN = 1024  # 書き出し 1 回で作るトークンの既定の上限


class Kvfork:
    """kvfork のプログラムを子プロセスで動かし、命令を 1 つずつ送る（先読み・判定・書き出しで共有する）。

    Attributes:
        epoch: プロセスを起こした回数と、起動の命令を送り直した回数の和。変わったら、プログラムの発話と書き出しの
            途中の状態は消えている。
    """

    def __init__(
        self, command: str, *, load_sec: float = LOAD_SEC, reply_sec: float = REPLY_SEC
    ) -> None:
        """プロセスは warm_up か最初の呼び出しで起こす。

        Args:
            command: プログラムを起こすシェルのコマンド（別の機械なら ssh や socat ごと書く）。
            load_sec: 起動と起動の命令の返事を待つ上限（秒）。
            reply_sec: ふだんの 1 命令の返事を待つ上限（秒）。
        """
        self._command = command
        self._load_sec = load_sec
        self._reply_sec = reply_sec
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._writing = asyncio.Lock()  # 書き出しの途中の状態はプログラムに 1 本だけ
        self._setup: tuple[str, ...] = ()  # 起こしたときに最初に送る命令（一覧の読み込み）
        self._fed = ""  # プログラムの発話に足し終えた確定の文字
        self._fed_epoch = 0  # その文字を足したときの epoch
        self._before: tuple[Answer, ...] = ()  # 今の発話のこれまでの返事（新しい順）
        self.epoch = 0

    def preload(self, *lines: str) -> None:
        """起こしたときに最初に送る命令を覚える（起こし直したときも送り直す）。

        Args:
            *lines: 命令（一覧を読ませる P と、2 本目の一覧を読ませる P1 など）。順に送る。
        """
        self._setup = lines

    async def reload(self, *lines: str) -> None:
        """起こしたときに最初に送る命令を替え、動いているプログラムには今すぐ送る（一覧の読み直し）。

        P は発話と書き出しの系列も消すので、起こし直したのと同じに扱う（epoch を上げる）。動いていなければ起こさず、
        次に起こすときに新しい命令を送る。取り消されても往復は最後まで済ませる。

        Args:
            *lines: 命令（新しい一覧を読ませる P など）。

        Raises:
            RuntimeError: プログラムが命令を受け付けなかった場合（プロセスを止め、次の呼び出しで起こし直す）。
        """

        async def locked() -> None:
            async with self._lock:
                self._setup = lines
                if self._proc is None or self._proc.returncode is not None:
                    return
                try:
                    for line in lines:
                        await self._cmd(line, self._load_sec)
                except BaseException:
                    self._kill()  # 一覧を読めなかったプロセスに番号を答えさせない
                    raise
                self.epoch += 1

        await asyncio.shield(locked())

    async def warm_up(self) -> None:
        """プロセスを起こし、起動の命令を送っておく（最初の呼び出しを待たせない）。"""
        await self.run(asyncio.sleep, 0)

    async def run[T](self, fn: Callable[..., Awaitable[T]], *args: object) -> T:
        """錠を取り、プログラムを起こしてから fn を流す。

        呼び出しが途中で取り消されても、fn（命令と返事の往復）は最後まで済ませる。

        Args:
            fn: 錠を持ったまま流す処理（send で命令を送る）。
            *args: fn に渡す値。

        Returns:
            fn の結果。
        """

        async def locked() -> T:
            async with self._lock:
                await self._ensure()
                return await fn(*args)

        return await asyncio.shield(locked())

    async def send(self, line: str) -> list[str]:
        """命令を 1 つ送って返事を受け取る（錠は run で取ってから呼ぶ）。

        Args:
            line: 命令。

        Returns:
            返事のうち OK の後ろの欄。

        Raises:
            RuntimeError: プログラムが動いていない、ERR を返した、返事をしない場合。
        """
        return await self._cmd(line, self._reply_sec)

    async def reset(self) -> None:
        """発話を空にする（R。次の話に移るとき）。"""
        await self.run(self._reset)

    async def ask(self, final: str, interim: str, tail: str, top: int = MAX_TOP) -> Answer:
        """確定した文字の増えた分を発話に足し、途中の文字と締めくくりを枝分かれの先に読ませて、番号の上位を読む。

        確定した文字が前回の続きでなくなったとき（と、プログラムが起き直したとき）は、発話を空にしてから全文を足す。
        途中の文字はただの文字として、締めくくりは会話の書式（特殊トークン）として読ませる。

        Args:
            final: 確定した文字（前回の続きなら、増えた分だけ送る）。
            interim: 確定していない途中の文字（発話には足さない）。
            tail: 締めくくり（一覧の問いを閉じ、番号を答えさせる会話の書式）。
            top: 読む件数（1〜MAX_TOP）。

        Returns:
            番号の上位と確率（2 本目の一覧を読ませていれば、2 本目の上位も）。発話を空にしてからの直前の返事も
            before に添える。
        """
        return await self.run(self._ask, final, interim, tail, top)

    async def yes_probs(self, head: str, cands: list[str]) -> list[float]:
        """判定の頭と候補の続きを渡し、候補ごとに「はい」の確率を読む。

        Args:
            head: 指示と発話の文字。
            cands: 候補ごとの続き（MAX_JUDGE 件ずつに分けて送る）。

        Returns:
            cands と同じ並びの確率。
        """
        out: list[float] = []
        for s in range(0, len(cands), MAX_JUDGE):
            line = "J " + "\t".join(field(x) for x in [head, *cands[s : s + MAX_JUDGE]])
            out += parse_probs(await self.run(self.send, line))
        return out

    async def write(self, head: str, rest: str, limit: int = MAX_GEN) -> str:
        """指示文の頭と続きを渡し、モデルが書いた文章を返す（温度 0。終わりのトークンか上限で止まる）。

        1 命令で作るのは短い区切りだけで、区切りごとに錠を返す（その間に先読みと判定の命令が入れる）。
        区切りの間にプログラムが起き直したら（書き出しの途中の状態が消える）、頭から書き直させる。
        プログラムは --gen で起こしておく。

        Args:
            head: 指示文の頭（前と同じならプログラムは読み直さない）。
            rest: 指示文の続きと締めくくり。
            limit: 作るトークンの上限。

        Returns:
            モデルが書いた文章。

        Raises:
            RuntimeError: 上限まで書いても終わらなかった場合。
        """
        start = f"S {limit}\t{field(head)}\t{field(rest)}"
        epoch = 0  # S を送ったときの epoch

        async def step() -> list[str]:
            nonlocal epoch
            if epoch != self.epoch:
                epoch = self.epoch
                return await self.send(start)
            return await self.send("C")

        async with self._writing:
            reply = await self.run(step)
            while reply[0] == "more":
                reply = await self.run(step)
        if reply[0] != "end":
            raise RuntimeError(f"書き出しが上限（{limit} トークン）まで終わりませんでした")
        text: str = json.loads(reply[1])
        return text

    async def close(self) -> None:
        """プログラムを止める（呼び出し元の終了のとき）。"""
        self._kill()

    async def _reset(self) -> None:
        await self.send("R")
        self._fed, self._fed_epoch, self._before = "", self.epoch, ()

    async def _ask(self, final: str, interim: str, tail: str, top: int) -> Answer:
        if self._fed_epoch != self.epoch or not final.startswith(self._fed):
            await self._reset()
        if final != self._fed:
            await self.send("A " + escape(final[len(self._fed) :]))
            self._fed = final
        got = parse_answer(await self.send(f"Q {top} {field(interim)}\t{escape(tail)}"))
        answer = replace(got, before=self._before)
        self._before = (got, *self._before)[:MAX_BEFORE]
        return answer

    def _kill(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            # シェルごと、その下で動く ssh やプログラムもまとめて止める（シェルだけ止めると子が残る）
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._proc.pid, signal.SIGKILL)
        self._proc = None

    async def _ensure(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        self._proc = await asyncio.create_subprocess_shell(  # 設定した人のコマンドをそのまま動かす
            self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,  # 止めるときにプロセスのグループごと止められるようにする
        )
        try:
            ready = await self._line(self._load_sec)
            if ready != "READY":
                raise RuntimeError(f"kvfork のプログラムが起きません: {ready!r}")
            for line in self._setup:
                await self._cmd(line, self._load_sec)
        except BaseException:
            # 一覧を読ませられなかったプロセスを残すと、次の呼び出しが一覧なしで番号を返してしまう
            self._kill()
            raise
        self.epoch += 1

    async def _cmd(self, line: str, timeout: float) -> list[str]:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("kvfork のプログラムが動いていません")
        self._proc.stdin.write((line + "\n").encode())
        await self._proc.stdin.drain()
        out = (await self._line(timeout)).split("\t")
        if out[0] != "OK":
            raise RuntimeError(f"kvfork のプログラムが失敗しました: {out}")
        return out[1:]

    async def _line(self, timeout: float) -> str:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("kvfork のプログラムが動いていません")
        try:
            raw = await asyncio.wait_for(self._proc.stdout.readline(), timeout)
        except TimeoutError:
            # 返事が来ないプログラムを待ち続けると、錠を持ったまま以後の呼び出しも止まる。止めて次の呼び出しで起こし直す
            self._kill()
            raise RuntimeError(f"kvfork のプログラムが {timeout:.0f} 秒返事をしません") from None
        return raw.decode().rstrip("\n")
