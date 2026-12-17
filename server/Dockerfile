# kvfork のプログラム（llama-cpp-python を CUDA 対応でビルドする。初回のビルドは数分かかる）。
# ホストの NVIDIA ドライバは 580 以上（CUDA 13.0）が要る。
# 標準入出力でやり取りするプログラムなので、socat で TCP の 9100 番に出す。socat は 1 本の接続を受けたら終わるので、
# 接続が切れるとコンテナが止まる。restart で起き直させ、モデルを読み直させる（起き直すまでの接続は失敗する）。
# モデルの gguf は /models に差し込む（ファイル名に空白を含めない）。
FROM nvidia/cuda:13.0.1-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv socat git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

WORKDIR /kvfork
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH CMAKE_ARGS=-DGGML_CUDA=on
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen
COPY kvfork_server.py ./

# 起動の引数（kvfork_server.py の引数と同じ）:
#   KVFORK_MODEL  モデルの gguf の名前（/models の下）
#   KVFORK_CTX    文脈の長さ（トークン）
#   KVFORK_VIEWS  一覧の本数（1 か 2。2 なら 2 本目の一覧の系列を足す）
#   KVFORK_GEN    1 なら書き出し（S・C）の系列を足す（--gen）。それ以外は付けない
#   KVFORK_KV     KV キャッシュの型（q8_0 か f16）
ENV KVFORK_MODEL=model.gguf KVFORK_CTX=32768 KVFORK_VIEWS=1 KVFORK_GEN=0 KVFORK_KV=q8_0
EXPOSE 9100
CMD ["sh", "-c", "gen=; [ \"$KVFORK_GEN\" = 1 ] && gen=--gen; exec socat TCP-LISTEN:9100,reuseaddr EXEC:\"python kvfork_server.py /models/${KVFORK_MODEL} ${KVFORK_CTX} --views ${KVFORK_VIEWS} --kv ${KVFORK_KV} $gen\""]
