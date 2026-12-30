"""偽のプログラムで、クライアントが命令を正しく組み立て、壊れたプログラムを止めて起こし直すかを確かめる。"""

import asyncio
import os
import sys
from pathlib import Path

import pytest

from kvfork import Answer, Kvfork, listing, merge, numbered, reversed_listing

COMMAND = f"{sys.executable} {Path(__file__).parent / 'fake_kvfork.py'}"
ROWS = numbered(["みかんの値段", "りんごの値段", "ぶどうの値段"])
TAIL = "」\n<答え>"


def started(mode: str = "", *, views: int = 1, reply_sec: float = 20.0) -> Kvfork:
    """一覧を起動の命令に覚えさせたクライアント（views=2 なら逆の並びの 2 本目も）。"""
    k = Kvfork(f"{COMMAND} {mode}", reply_sec=reply_sec)
    lines = ["P " + listing(ROWS).replace("\n", "\\n")]
    if views == 2:
        lines.append("P1 " + reversed_listing(ROWS).replace("\n", "\\n"))
    k.preload(*lines)
    return k


async def seen(k: Kvfork) -> str:
    """偽のプログラムがここまでに受けた命令の頭の文字。"""
    return (await k.run(k.send, "L"))[0]


async def heard(k: Kvfork) -> str:
    """偽のプログラムの発話に足した文字。"""
    return "\t".join((await k.run(k.send, "H"))[:-1])  # 最後の欄は ms=


def test_one_view_keeps_known_numbers_and_the_reserved_one() -> None:
    async def scenario() -> None:
        k = started()
        waiting = await k.ask("こんにちは", "えっと", TAIL)
        assert merge(waiting, len(ROWS), 3) == [("9999", 0.6), ("0000", 0.3)]  # 7777 は一覧に無い
        got = await k.ask("こんにちは", "りんごの", TAIL)  # 途中の文字も確率に効く
        assert merge(got, len(ROWS), 3) == [
            ("0001", 0.6),
            ("9999", 0.3),
            ("0000", 0.15),  # 今の 0.1 より、1 つ前の返事の 0.3 の半分のほうが高い
        ]
        assert await heard(k) == "こんにちは"  # 途中の文字は発話に足さない
        await k.close()

    asyncio.run(scenario())


def test_two_views_average_the_reversed_list_into_the_first_numbers() -> None:
    async def scenario() -> None:
        k = started(views=2)
        got = await k.ask("りんごは", "", TAIL)
        # 2 本目では「りんごの値段」は逆の並びの 0001。1 本目でも 0001 なので (0.6 + 0.8) / 2
        assert got.alt_ids == ("0001", "9999")
        assert [(n, round(p, 6)) for n, p in merge(got, len(ROWS), 3)] == [
            ("0001", 0.7),  # 2 本とも FAQ の 1 位がこの行なので、9999 は返さない
            ("0000", 0.05),
        ]
        assert (await seen(k)).startswith("PP1")  # 起こしたら 1 本目、2 本目の順に読ませる
        await k.close()

    asyncio.run(scenario())


def test_two_views_fail_loudly_when_the_program_has_one_view() -> None:
    async def scenario() -> None:
        k = started("no_alt", views=2)
        with pytest.raises(RuntimeError, match="失敗"):
            await k.warm_up()
        assert k._proc is None  # 2 本目を読めないプロセスで 1 本だけで続けない

    asyncio.run(scenario())


def test_final_text_is_appended_once_and_rebuilt_when_it_changes() -> None:
    async def scenario() -> None:
        k = started()
        await k.reset()
        await k.ask("りんごの", "", TAIL)
        await k.ask("りんごの値段は", "いくら", TAIL)
        assert await heard(k) == "りんごの値段は"  # 増えた分だけ足す
        await k.ask("みかんは", "", TAIL)  # 前回の続きでない → 空にして全文を足す
        assert await heard(k) == "みかんは"
        assert await seen(k) == "PR" + "AQ" + "AQ" + "H" + "RAQ" + "H" + "L"
        await k.close()

    asyncio.run(scenario())


def test_an_answer_carries_the_last_two_answers_of_the_same_utterance() -> None:
    async def scenario() -> None:
        k = started()
        first = await k.ask("こんにちは", "", TAIL)
        assert first.before == ()
        second = await k.ask("こんにちは", "りんごの", TAIL)
        third = await k.ask("こんにちは、りんごの", "", TAIL)
        fourth = await k.ask("こんにちは、りんごの値段は", "", TAIL)
        bare = [Answer(a.ids, a.probs) for a in (first, second, third)]
        assert second.before == (bare[0],)
        assert fourth.before == (bare[2], bare[1])  # 新しい順に 2 つまで。前の前までは連ねない
        assert (await k.ask("みかんは", "", TAIL)).before == ()  # 前回の続きでない
        await k.reset()
        assert (await k.ask("みかんは", "", TAIL)).before == ()  # 次の話に移った
        k._kill()
        assert (await k.ask("みかんは", "", TAIL)).before == ()  # 起こし直した
        await k.close()

    asyncio.run(scenario())


def test_tabs_and_newlines_in_the_text_do_not_break_the_command() -> None:
    async def scenario() -> None:
        k = started()
        await k.ask("1 行目\n2 行目 \\ と\tタブ", "りんご\tの", TAIL)
        # A は行の残り全部なのでタブも送れる
        assert await heard(k) == "1 行目\\n2 行目 \\\\ と\tタブ"
        assert merge(await k.ask("x", "り\tんご", TAIL), len(ROWS), 1) == [("9999", 0.6)]
        await k.close()

    asyncio.run(scenario())


def test_a_restarted_program_reads_the_list_and_the_utterance_again() -> None:
    async def scenario() -> None:
        k = started()
        await k.ask("りんごの", "", TAIL)
        k._kill()  # 返事をしないなどで止めた
        await k.ask("りんごの値段は", "", TAIL)
        assert await heard(k) == "りんごの値段は"  # 新しいプロセスに、確定の文字を頭から足し直す
        assert (await seen(k)).startswith("PRAQ")  # 起こしたら、まず一覧を読ませる
        await k.close()

    asyncio.run(scenario())


def test_a_failed_list_load_does_not_leave_a_process_without_the_list() -> None:
    async def scenario() -> None:
        k = started("fail_list")
        for _ in range(2):  # 2 回目も、一覧なしのプロセスに番号を答えさせずに失敗する
            with pytest.raises(RuntimeError, match="失敗"):
                await k.ask("りんご", "", TAIL)
            assert k._proc is None

    asyncio.run(scenario())


def test_a_program_that_does_not_start_is_not_kept() -> None:
    async def scenario() -> None:
        k = started("not_ready")
        for _ in range(2):
            with pytest.raises(RuntimeError, match="起きません"):
                await k.warm_up()
            assert k._proc is None

    asyncio.run(scenario())


def test_a_silent_program_is_killed_instead_of_blocking_later_calls() -> None:
    async def scenario() -> None:
        k = started("hang", reply_sec=0.2)
        with pytest.raises(RuntimeError, match="返事をしません"):
            await k.ask("りんご", "", TAIL)
        assert k._proc is None
        await asyncio.wait_for(k.warm_up(), 5)  # 錠が残っていれば、ここで止まる
        assert k._proc is not None
        group = k._proc.pid
        await k.close()
        await asyncio.sleep(0.1)
        with pytest.raises(ProcessLookupError):  # シェルの下のプログラムも含めて、何も残っていない
            os.killpg(group, 0)

    asyncio.run(scenario())


def test_a_cancelled_call_does_not_shift_later_replies() -> None:
    async def scenario() -> None:
        k = started()
        await k.warm_up()
        task = asyncio.create_task(k.yes_probs("遅い 質問", ["りんご"]))
        await asyncio.sleep(0.05)  # 命令を送ったところで取り消す
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await k.yes_probs("別の質問", ["みかん"]) == [0.05]  # 前の返事なら 0.9 が返る
        await k.close()

    asyncio.run(scenario())


def test_judges_from_many_callers_are_answered_one_by_one() -> None:
    async def scenario() -> None:
        k = started()
        await k.warm_up()
        calls = [
            k.yes_probs(
                "遅い 質問" if i % 2 == 0 else "早い 質問", ["りんご" if i % 2 == 0 else "x"]
            )
            for i in range(6)
        ]
        assert await asyncio.gather(*calls) == [[0.9], [0.05]] * 3
        await k.close()

    asyncio.run(scenario())


def test_judge_splits_the_candidates_by_the_limit_of_one_command() -> None:
    async def scenario() -> None:
        k = started()
        cands = ["りんご\tの候補", "みかん"] * 10  # 20 件は 16 件と 4 件に分けて送る
        assert await k.yes_probs("頭", cands) == [0.9, 0.05] * 10
        assert (await seen(k)).count("J") == 2
        assert await k.yes_probs("頭", []) == []
        await k.close()

    asyncio.run(scenario())


def test_writing_goes_in_steps_and_reads_the_text() -> None:
    async def scenario() -> None:
        k = started()
        got = await k.write("頭\n", "続き")
        assert got == "頭\\n|続き" + "、" * 60  # 偽のプログラムは命令の本文をそのまま書く
        log = await seen(k)
        assert log.startswith("PSC") and log.count("C") >= 3  # 短い区切りの続きを、終わるまで頼む
        await k.close()

    asyncio.run(scenario())


def test_predictions_get_in_between_the_steps_of_writing() -> None:
    async def scenario() -> None:
        k = started()

        async def ask_while_writing() -> None:
            while "S" not in await seen(k):
                await asyncio.sleep(0)
            await k.ask("りんご", "", TAIL)

        text, _ = await asyncio.gather(k.write("頭", "続き"), ask_while_writing())
        assert text.startswith("頭|続き")  # 間に先読みが入っても、書き出しは続きから
        log = (await seen(k)).replace("L", "")
        assert "Q" in log[log.index("S") : log.rindex("C")]
        await k.close()

    asyncio.run(scenario())


def test_writing_starts_over_when_the_program_restarts_between_steps() -> None:
    async def scenario() -> None:
        k = started()

        async def kill() -> None:
            k._kill()

        async def restart_while_writing() -> None:
            while "C" not in await seen(k):
                await asyncio.sleep(0)
            await k.run(kill)  # 命令の往復の間には割り込まない（錠を持って止める）

        text, _ = await asyncio.gather(k.write("頭", "続き"), restart_while_writing())
        assert text.startswith("頭|続き")
        assert (await seen(k)).startswith("PS")  # 新しいプロセスには頭から（S）書かせた
        await k.close()

    asyncio.run(scenario())


def test_writing_that_never_ends_is_an_error() -> None:
    async def scenario() -> None:
        k = started("endless")
        with pytest.raises(RuntimeError, match="上限"):
            await k.write("頭", "続き", limit=20)
        await k.close()

    asyncio.run(scenario())


def test_reload_sends_the_new_list_at_once_and_refeeds_the_utterance() -> None:
    async def scenario() -> None:
        k = started()
        await k.ask("りんごの", "", TAIL)
        epoch = k.epoch
        await k.reload("P 新しい一覧")
        assert k.epoch == epoch + 1
        await k.ask("りんごの値段", "", TAIL)
        assert await heard(k) == "りんごの値段"  # P で消えた発話を頭から足し直す
        assert await seen(k) == "PRAQ" + "P" + "RAQ" + "H" + "L"
        k._kill()
        await k.warm_up()
        assert await seen(k) == "PL"  # 起こし直したら新しい一覧を読む
        await k.close()

    asyncio.run(scenario())


def test_reload_does_not_start_a_stopped_program() -> None:
    async def scenario() -> None:
        k = started()
        await k.reload("P 新しい一覧")
        assert k._proc is None and k.epoch == 0

    asyncio.run(scenario())


def test_a_failed_reload_stops_the_program() -> None:
    async def scenario() -> None:
        k = started()
        await k.warm_up()
        with pytest.raises(RuntimeError, match="失敗"):
            await k.reload("X 知らない命令")
        assert k._proc is None  # 一覧を読めなかったプロセスに番号を答えさせない

    asyncio.run(scenario())
