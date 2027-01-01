# ADR 一覧

このプロジェクトの設計判断の記録（Architecture Decision Record）。書き方は `.agents/skills/adr-management/SKILL.md`。

## 決まり

- 形式は `NNNN-short-title.md`（4 桁の連番）。1 本に 1 つの判断だけを書く。
- ステータスは `提案(proposed)` / `承認済み(accepted)` / `却下(rejected)` / `置換済み(superseded)`。
- 既存の判断を置き換えるときは、新しい ADR を足し、新旧の双方にリンクを張る。書いた ADR の本文は書き換えない。
- テンプレートから引き継いだ決まり（ADR 0002）の理由は、テンプレートの `docs/adr/` にある。本文では「テンプレート ADR 000N」と呼び、このプロジェクトの ADR 番号と区別する。テンプレートの決まりを外すときは、「テンプレート ADR 000N を採らない」という ADR を足す。

## 一覧

- [0001: ADR で設計判断を記録する](./0001-record-architecture-decisions.md) - 承認済み(accepted)
- [0002: テンプレートの設計の決まりを引き継ぐ](./0002-adopt-template-baseline.md) - 承認済み(accepted)
- [0003: kvfork を利用先から切り出し、プログラム（server）とクライアント（client）に分ける](./0003-split-server-and-client.md) - 承認済み(accepted)
- [0004: 1 本目の一覧では、発話の全部と直近の文だけを交代で読む](./0004-read-whole-talk-and-recent-sentence-in-turns.md) - 承認済み(accepted)
- [0005: 発話の続きは、全部の系列に 1 回の decode で足す](./0005-add-talk-to-all-sequences-at-once.md) - 承認済み(accepted)
- [0006: 有力な行を発話のあとで見比べ、上位の並び順にだけ使う](./0006-check-likely-rows-for-order-only.md) - 承認済み(accepted)
- [0007: 見比べる行を前の返事から選べなかったときだけ、今の返事の上位を読み直す](./0007-compare-again-when-no-row-was-expected.md) - 承認済み(accepted)
- [0008: 「まだ手がかりが無い」と答える前に、上位の行を短い文脈で確かめる](./0008-confirm-rows-before-answering-no-clue.md) - 承認済み(accepted)
