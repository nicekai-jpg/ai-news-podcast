# AI 每日先锋 NAS 独立流水线镜像
# 固定基础镜像 digest（ghcr.io/astral-sh/uv:python3.11-bookworm-slim）
FROM ghcr.io/astral-sh/uv@sha256:4f5d923c9dcea037f57bda425dd209f3ec643da2f0b74227f68d09dab0b3bb36

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    TZ=Asia/Shanghai \
    PATH="/app/.venv/bin:$PATH"

# ffmpeg/sox 供 TTS 后处理；build-essential/git/curl 供首次安装 CosyVoice 环境
# 官方 deb.debian.org 在 NAS 上只有 ~0.3MB/s，换中科大源（实测 ~11MB/s）
RUN sed -i 's|http://deb.debian.org/debian|https://mirrors.ustc.edu.cn/debian|g' \
        /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        ffmpeg \
        git \
        build-essential \
        sox \
        libsox-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY config ./config
COPY scripts ./scripts
COPY assets ./assets
COPY deploy/nas ./deploy/nas

# 与 GHA 一致：主依赖 + kg extra。
# uv.lock 里写死了 files.pythonhosted.org 的下载地址，NAS 直连只有几十 KB/s；
# 所以按 lock 导出版本清单，再从阿里云镜像装同一批带 hash 的包。
# 注：spaCy 中英模型包暂不在构建期下载（GitHub Release 在 NAS 上只有 ~8KB/s）；
# 默认 KG_FACTS_ENABLED=false 不跑 Stage 2.5，不需要它们。要开启事实层时再补装。
RUN uv venv /app/.venv \
    && uv export --frozen --no-dev --extra kg -o /tmp/requirements.txt \
    && uv pip install --python /app/.venv/bin/python \
        --index-url https://mirrors.aliyun.com/pypi/simple/ \
        -r /tmp/requirements.txt \
    && chmod -R a+rX /app/src /app/config /app/scripts /app/assets /app/deploy \
    && chmod 755 /app/deploy/nas/*.sh \
    && chmod 644 /app/deploy/nas/Dockerfile /app/deploy/nas/docker-compose.yml

CMD ["bash", "/app/deploy/nas/run-daily.sh"]
