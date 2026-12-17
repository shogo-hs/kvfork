"""kvfork のプログラムの代わりに動く偽のプログラム（LLM は動かさない）。

- P・P1・R・A: 一覧を読んだことにし（P1 は「りんご」の行の番号を覚える）、発話を空にし、発話に足す。
- Q: 発話と途中の文字に「りんご」があれば 0001,9999,0000、無ければ 9999,0000,7777 を 0.6,0.3,0.1 で返す。
  P1 を受けていれば、2 本目の上位（「りんご」が聞こえていれば、その行の番号と 9999 を 0.8,0.2）を alt_ids・alt_p で足す。
- J: 候補に「りんご」があれば 0.9、無ければ 0.05。頭に「遅い」があれば、返事の前に少し待つ。
- S・C: 「頭|続き」に読点を足した文字を、1 命令 8 字ずつ返す（途中の状態を命令の間で持ち越す）。P のあとの C は失敗する。
- H: 発話に足した文字を返す。L: ここまでに受けた命令の頭の文字を並べて返す（命令の順を確かめる）。
引数で壊れ方を選ぶ: hang（Q・J に返事をしない）、not_ready（起動の合図を出さない）、fail_list（P に ERR を返す）、
no_alt（P1 に ERR を返す。--views 2 で起こしていないプログラムの代わり）、endless（書き出しが終わらない）。
"""

import json
import sys
import time

STEP = 8
mode = sys.argv[1] if len(sys.argv) > 1 else ""
print("NOT READY" if mode == "not_ready" else "READY", flush=True)
heard, alt, out, done, limit, seen = "", "", "", 0, 0, ""
writing = False


def reply(body: str) -> None:
    print(f"OK\t{body}\tms=0", flush=True)


def fail(reason: str) -> None:
    print(f"ERR\t{reason}", flush=True)


def ask(arg: str) -> None:
    if mode == "hang":
        time.sleep(60)
    interim = arg.partition(" ")[2].partition("\t")[0]
    hit = "りんご" in heard + interim
    body = f"{'0001,9999,0000' if hit else '9999,0000,7777'}\t0.6,0.3,0.1\tsuffix_n=1"
    if alt:
        body += f"\talt_ids={alt},9999\talt_p=0.8,0.2" if hit else "\talt_ids=9999\talt_p=1.0"
    reply(body)


def step() -> None:
    global done, writing
    # endless は終わりのトークンを出さず、上限（S で受けたトークン数。ここでは字数）で止まる
    if mode == "endless":
        done = min(done + STEP, limit)
        state = "more" if done < limit else "limit"
        reply(f"{state}\t{json.dumps('x' * done)}\tn={done}")
    else:
        done = min(done + STEP, len(out))
        state = "more" if done < len(out) else "end"
        reply(f"{state}\t{json.dumps(out[:done], ensure_ascii=False)}\tn={done}")
    writing = state == "more"


for line in sys.stdin:
    cmd, _, arg = line.rstrip("\n").partition(" ")
    seen += cmd
    if cmd == "P":
        heard, alt, writing = "", "", False
        fail("一覧を読めない") if mode == "fail_list" else reply("n=1\ttotal=1")
    elif cmd == "P1" and mode == "no_alt":
        fail("ValueError: 2 本目の一覧は --views 2 で起動したときだけ読めます")
    elif cmd == "P1":
        rows = arg.replace("\\n", "\n").split("\n")
        alt = next(r.split(" ")[0] for r in rows if "りんご" in r)
        reply("n=1\ttotal=1")
    elif cmd == "R":
        heard = ""
        reply("total=1")
    elif cmd == "A":
        heard += arg
        reply("n=1\ttotal=2")
    elif cmd == "Q":
        ask(arg)
    elif cmd == "J":
        if mode == "hang":
            time.sleep(60)
        head, *cands = arg.split("\t")
        if "遅い" in head:
            time.sleep(0.2)
        reply(",".join("0.9" if "りんご" in c else "0.05" for c in cands) + "\thead_n=1")
    elif cmd == "S":
        n, head, rest = arg.split("\t")
        out, done, limit = f"{head}|{rest}" + "、" * 60, 0, int(n)
        step()
    elif cmd == "C" and writing:
        step()
    elif cmd == "C":
        fail("ValueError: 書き出しが始まっていません")
    elif cmd == "H":
        reply(heard)
    elif cmd == "L":
        reply(seen)
    else:
        fail("ValueError: 知らない命令")
