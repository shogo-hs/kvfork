# kvfork

長い候補の一覧を LLM の KV キャッシュに持ち続け、人が話している途中の文字から、答えになる候補の確率を読む
llama.cpp のプログラムと、その Python のクライアント。

目的・対象ユーザー・成功状態は [docs/product/vision.md](docs/product/vision.md) に書く。

紹介の動画（2 分 53 秒、音声つき）: [docs/assets/kvfork-pv.mp4](docs/assets/kvfork-pv.mp4)。ナレーションは音声合成、絵は画像生成。数字は 27B のモデル（4 ビット）・GPU 1 枚・FAQ 1,000 件で測ったもの。

## 何をするか

FAQ のような数百〜数千件の候補の一覧に 4 桁の番号を振って LLM に読ませておき、話し手の発話が届くたびに
「いまの発話の答えになるのはどの番号か」を確率で読む。たとえば、電話や会議で相手が質問を言い終わる前に、
答えになりそうな FAQ を画面に出しておく、といった使い方を想定している。

```text
系列 0  [一覧までの先頭部分（数万トークン）]                      ← 起動時に 1 回だけ読む
系列 1  [一覧までの先頭部分] + [確定した発話]                     ← 発話が増えたら末尾に足すだけ
系列 2  [一覧までの先頭部分] + [確定した発話] + [途中の文字・問い]  ← 番号を読むたびに枝分かれさせ、読んだら一覧だけに戻す
```

## 何が嬉しいか

- **一覧を毎回読み直さない。** 一覧を読んだ状態（KV キャッシュ）を系列として残し、発話はそのコピーの末尾に足すだけにする。
  番号を読むときは、そこから枝分かれさせた系列にだけ途中の文字を読ませる。一覧と発話の系列は途中から巻き戻さないので、
  確定していない文字が変わっても、一覧と確定した発話は読み直さない。
- **番号を書かせずに確率で読む。** 番号の桁ごとの確率をビーム探索で読み、上位の番号と確率を返す。文章を生成させて
  番号を取り出すより速く、候補ごとの確からしさも分かる。番号の 1 桁目に出る数字（一覧が 2,000 件までなら
  0・1・9）ごとに枝を先に分けておき、途中の文字・締めくくり・1 桁目を 1 回で読む。1 桁目が 4 通り以上になる一覧や、
  途中の文字が長いとき（1 桁目が 3 通りなら、締めくくりと合わせて 33 トークン以上）は、1 桁目から順に読む。
- **1 つのモデルで、先読み・判定・書き出しを受ける。** 同じプロセスで、候補ごとに「この候補は答えになるか」の「はい」の
  確率を読む判定（J）と、短い区切りで文章を書かせる書き出し（S・C）もできる。書き出しは 1 命令で作るトークンを区切るので、
  書き出しの途中でも先読みと判定が待たされない。

## 構成

```text
server/                   # プログラム（GPU の機械で動かす。ルートのパッケージとは別の環境）
  kvfork_server.py        #   標準入出力で 1 行 1 命令をやり取りする 1 ファイルのプログラム
  pyproject.toml・uv.lock  #   llama-cpp-python と numpy の環境（CUDA 対応でビルドする）
  Dockerfile              #   socat で TCP の 9100 番に出すコンテナ
src/kvfork/               # クライアント（依存は標準ライブラリだけ）
  domain/protocol.py      #   命令の文字の逃がし方と、返事の読み方
  domain/views.py         #   一覧の番号の振り方と、2 本の一覧の結果の合わせ方
  adapters/outbound/client.py  # プログラムを子プロセスで動かすクライアント（Kvfork）
tests/                    # unit/（クライアント・偽のプログラム）・server/（プログラム）・tools/（テンプレート由来）
docs/adr/                 # 設計判断の記録（server と client を分けた理由は ADR 0003）
docs/product/vision.md    # 何のために作るか
tools/                    # テンプレート由来のスクリプト
.agents/skills/           # エージェントの手順書（.claude/skills はそこへの symlink）
```

server と client を分けた理由、系列の割り当て、起動の引数の既定値の理由は
[ADR 0003](docs/adr/0003-split-server-and-client.md) にある。

## 前提

- server: NVIDIA の GPU の機械と、llama-cpp-python の CUDA 対応のビルド（`server/uv.lock` の版。ビルドに CUDA の開発環境が要る）。
- モデル: Qwen 系のハイブリッドのモデル（状態を持つ層のあるモデル）の gguf を想定している。
  - こうしたモデルは系列の途中から後ろだけを消せない（系列を丸ごと消す・写すのはできる）。kvfork は、枝分かれさせた系列を
    状態ごと一覧の終わりに差し替えて使い回すので、このモデルでも使える。
  - 数字 `0`〜`9` がそれぞれ 1 トークンであること、判定に使う「はい」「いいえ」が読めることが要る。
  - プロンプトの書式（会話の書式・特殊トークン）は client を使う側が書く。kvfork は書式を持たない。
- client: Python 3.14 以上。

## 使い方

### server を起こす

GPU の機械で、`server/` の中で環境を作って起こす。

```bash
cd server
CMAKE_ARGS=-DGGML_CUDA=on uv sync
uv run python kvfork_server.py <モデルの gguf> <文脈の長さ> [--views 1|2] [--gen] [--kv q8_0|f16]
```

| 引数 | 既定 | 意味 |
| --- | --- | --- |
| `<モデルの gguf>` | （必須） | モデルのファイル |
| `<文脈の長さ>` | （必須） | トークン数。一覧（2 本なら 2 本の合計）に、発話・判定・書き出しの分を足した長さにする |
| `--views 1\|2` | 1 | 一覧の本数。2 なら、並びを変えた 2 本目の一覧の系列を足す（P1） |
| `--gen` | なし | 書き出し（S・C）の系列を足す。付けずに S・C を送ると ERR を返す |
| `--kv q8_0\|f16` | q8_0 | KV キャッシュの型。q8_0 は f16 よりメモリが少ない |

モデルを読み終えると `READY` を出し、標準入力の命令に 1 行ずつ答える。Docker で動かすときは `server/Dockerfile` を使い、
引数は環境変数で渡す（`KVFORK_MODEL`・`KVFORK_CTX`・`KVFORK_VIEWS`・`KVFORK_GEN`（1 で `--gen`）・`KVFORK_KV`）。
モデルの gguf は `/models` に差し込む。コンテナは TCP の 9100 番で 1 本の接続を受ける。

```bash
docker build -t kvfork server
docker run --gpus all -v <モデルのフォルダ>:/models -e KVFORK_MODEL=<モデルの gguf> -e KVFORK_GEN=1 -p 9100:9100 kvfork
```

### 系列の割り当て

系列の番号は、機能ごとに必要な分だけを、次の順に詰めて決める。

| 機能 | 系列 | 本数 | いつ |
| --- | --- | --- | --- |
| 1 本目の一覧 | 一覧までと、発話 | 2 | 常に |
| 2 本目の一覧 | 一覧までと、発話 | 2 | `--views 2` のとき |
| 書き出し | 頭と続き | 2 | `--gen` のとき |
| 作業場所 | 番号の枝（一覧ごとに 3 本）と、判定の頭と候補が、順番に使う | 5（`--views 2` なら 6） | 常に |

命令は 1 つずつ実行するので、番号の枝と判定で同じ系列を使い回す。番号の枝は、Q の終わりに一覧だけの状態へ戻し、次の Q では
発話の分だけを写す（一覧ごと写す時間は、一覧の長さに比例する）。判定は、始める前に枝の一覧を消し、終わったら捨てる。
判定の候補は 4 件ずつ読む。
系列は、引数なしなら 7 本、`--views 2 --gen` なら 12 本。

### 命令

1 行 = 1 命令。本文の改行は `\n`、バックスラッシュは `\\` と書く。返事は 1 行で、`OK<タブ>本文…<タブ>ms=<時間>` か
`ERR<タブ><理由>`。

| 命令 | 形 | すること |
| --- | --- | --- |
| P | `P <文>` | 全部を空にして、一覧までの先頭部分を 1 本目の一覧の系列に読む（特殊トークンを解釈する）。Q に答えさせる番号は、予約番号（`9999` など）も含めて行の頭に書く |
| P1 | `P1 <文>` | 2 本目の一覧を読む（`--views 2` のとき。P のあとに送る）。以後 R・A は両方に効き、Q は `alt_ids`・`alt_p` も返す |
| R | `R` | 発話を空にする |
| A | `A <文>` | 発話の末尾に文字を足す（ただの文字として読む） |
| Q | `Q <件数> <途中の文字><タブ><締めくくり>` | 枝分かれさせて途中の文字と締めくくりを読ませ、番号の上位（1〜3 件）と確率を返す（`番号,…<タブ>確率,…<タブ>内訳…`） |
| J | `J <頭><タブ><候補 1><タブ><候補 2>…` | 頭を読ませ、候補ごとに枝分かれさせて、次のトークンが「はい」である確率を返す（1 命令に 16 件まで） |
| S | `S <上限><タブ><頭><タブ><続き>` | 書き出しを始め、32 トークンまで作る（`--gen` のとき。同じ頭なら読み直さない） |
| C | `C` | 書き出しの続きを 32 トークンまで作る（`--gen` のとき） |

S と C の返事は `<状態><タブ><ここまでの文字（JSON の文字列）><タブ>n=<作ったトークン数>` で、状態は `more`（続きがある）・
`end`（終わりのトークンで止まった）・`limit`（上限で止まった）。

### client を使う

```bash
uv add "kvfork @ git+https://github.com/<owner>/kvfork@<版>"
```

```python
import asyncio

from kvfork import Kvfork, escape, listing, merge, numbered

# プロンプトの書式は使うモデルに合わせて書く（ここでは Qwen の会話の書式で、思考を飛ばす）
HEAD = """<|im_start|>user
話し手がいま話している途中の発話から、答えになる候補を一覧から 1 つ選び、4 桁の番号だけを答える。
手がかりがまだ無ければ 9999 を答える。

# 一覧
{rows}
9999 （まだ手がかりが無い）

# ここまでの発話
「"""
TAIL = "」<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


async def main() -> None:
    rows = numbered(["住所を変えたい", "パスワードを忘れた", "料金を知りたい"])
    # プログラムを起こすコマンド。別の機械なら ssh ごと書く（標準入出力でつながればよい）
    k = Kvfork(
        "ssh <GPU の機械> 'cd kvfork/server && uv run python kvfork_server.py <モデルの gguf> 32768'"
    )
    # 起こしたとき（と起こし直したとき）に一覧を読ませる
    k.preload("P " + escape(HEAD.format(rows=listing(rows))))
    await k.warm_up()

    # 確定した文字は前回の続きなら増えた分だけ足し、途中の文字は枝分かれの先にだけ読ませる
    answer = await k.ask(final="あの、ログインの", interim="パスワードを", tail=TAIL)
    for number, prob in merge(answer, len(rows), top=3):
        print(rows.get(number, "（まだ手がかりが無い）"), prob)
    await k.reset()  # 次の話に移る
    await k.close()


asyncio.run(main())
```

- 2 本の一覧で並びの偏りを打ち消すとき: server を `--views 2` で起こし、`k.preload("P " + …, "P1 " + escape(HEAD.format(rows=reversed_listing(rows))))`
  のように 2 本目を逆の並びで読ませる。`merge` は返事の `alt_ids`・`alt_p` を 1 本目の番号に直して、2 本の確率を平均する。
- 判定: `await k.yes_probs(頭, [候補ごとの続き, …])` で候補ごとの「はい」の確率を読む（16 件ずつに分けて送る）。
- 書き出し: server を `--gen` で起こし、`await k.write(指示文の頭, 続き)` で文章を受け取る（温度 0）。
- 一覧を差し替える: `await k.reload("P " + …)`。動いているプログラムにはすぐ送り、止まっていれば次に起こすときに送る。
- 呼び出しが取り消されても、命令と返事の 1 往復は最後まで済ませる（返事がずれない）。返事が来ないとき（既定 20 秒、
  起動と一覧の読み込みは 300 秒）はプロセスのグループごと止め、次の呼び出しで起こし直して一覧から読ませ直す。

## 制約

- 発話の系列は 1 本なので、同時に先読みできる話は 1 つだけ。判定と書き出しは先読みと同じプロセスで、錠で 1 つずつ順に送る。
- 一覧の番号は 4 桁（0000〜9998。9999 はクライアントが「まだ手がかりが無い」に取ってある）。Q で読めるのは上位 3 件まで。
- 判定は「はい」と「いいえ」の頭のトークンの 2 つの中で比べる（日本語の指示を想定している）。
- 書き出しは貪欲法（温度 0）だけ。
- 系列ごとに状態を持つ層のあるモデルでは、系列を増やすほど GPU のメモリが増える。`--views 2` と `--gen` は要るときだけ付ける。
- プログラムに認証は無い。socat などで TCP に出すときは、信頼できるネットワークの中だけにする。

## 開発

### セットアップ

- [uv](https://docs.astral.sh/uv/) 0.10.7 以上（Python は `.python-version` の版を uv が入れる。CI も同じ版を使う）
- Codex か Claude Code で開発する場合、規約は [AGENTS.md](AGENTS.md)

clone したら、次の 2 つを実行する。

```bash
uv sync --locked --dev              # 依存を uv.lock どおりに入れる
uv run pre-commit install           # コミット前と push 前の検査を入れる
```

テストは GPU も llama-cpp-python も使わない（server は llama_cpp を空のモジュールで代えて読み込み、client は偽のプログラムにつなぐ）。

### よく使うコマンド

```bash
uv run ruff format .                # 整形
uv run ruff check .                 # lint（関数の複雑さ 10 まで）
uv run mypy .                       # 型の検査（server/ も含む）
uv run lint-imports                 # 層の依存方向の検査
uv run deptry src                   # 依存の過不足の検査
uv run pytest -q                    # テスト（カバレッジ 80% 以上）
uv run mutmut run '<モジュール>.x*'  # モジュールの関数に変異を入れる（前に mutants/ を消す。関数 1 つなら '<モジュール>.x_<関数>__mutmut_*'）
uv run mutmut results               # テストが落とせなかった変異の一覧（中身は mutmut show <名前>）
uv run python tools/code_graph.py --base <変更前の src> --head src   # 関係の差分を手元で見る
uv run python tools/changed_functions.py --base <変更前の src> --head src   # 中身の変わった関数を mutmut の名前で出す
uv run python tools/changed_functions.py --base <変更前の src> --head src --mutants mutants   # そのうち変えた行に入る変異を出す（先に mutmut run __prepare_only__ で mutants/ を作る）
```

品質ゲートは CI（`.github/workflows/ci.yml`）でも同じものを流す。PR には、CI がコードの関係の差分（増えた・消えた・引数が変わった関数、モジュールの依存の増減）と、PR で足した・変えた行の変異のうちテストが落とせなかったもの（ミューテーションテスト。CI は落とさない。変異を流すのは 15 分で打ち切り、確かめていない変異をコメントに出す）をコメントする。

### テンプレートの更新を取り込む

このプロジェクトは [python-project-template](https://github.com/shogo-hs/python-project-template) から作った。`AGENTS.md`・`.agents/skills/`・`tools/`・CI と pre-commit の設定・`pyproject.toml` はテンプレートに追従する。`tools/` を直したいときは、テンプレートに PR を出す。

```bash
uvx copier check-update             # 新しい版があるかを見る
```

取り込むときは、エージェントに「テンプレートの更新を取り込んで」と頼む（template-update スキル）。
