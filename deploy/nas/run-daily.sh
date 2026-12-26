#!/usr/bin/env bash
# NAS 容器内只负责 S1–S7（采集 → 推荐 → 日报 → 文稿）。
# TTS 与发布由 GitHub Actions 完成；主机 nas-daily.sh 负责状态回灌和交接包推送。
# 用法：run-daily.sh [YYYY-MM-DD]
set -euo pipefail

cd /app
export TZ="${TZ:-Asia/Shanghai}"
DATE="${1:-$(date +%F)}"
RSSHUB_BASE="${RSSHUB_BASE:-http://host.docker.internal:1200}"
MAX_WORKERS="${MAX_WORKERS:-24}"
PY="/app/.venv/bin/python"

mkdir -p /app/logs
exec 9>/app/logs/run-daily.lock
if ! flock -n 9; then
  echo "[$(date '+%F %T')] 已有任务在跑，跳过本次触发"
  exit 0
fi

log() { echo "[$(date '+%F %T')] $*"; }

log "开始: date=$DATE rsshub=$RSSHUB_BASE KG_FACTS_ENABLED=${KG_FACTS_ENABLED:-false}"
curl -fsS --max-time 10 "$RSSHUB_BASE/healthz" >/dev/null
log "RSSHub 健康检查通过"

if [ "${SKIP_PIPELINE:-0}" != "1" ]; then
  # S1–S5 走项目自带入口（--skip-script 只跑到日报点评）
  log "Stage 1–5 开始"
  "$PY" -m ai_news_podcast.presentation.cli.podcast_v3_controller \
    --date "$DATE" \
    --rsshub-base "$RSSHUB_BASE" \
    --max-workers "$MAX_WORKERS" \
    --cluster-mode components \
    --recommend-mode pipeline \
    --skip-script
  log "Stage 1–5 完成"

  # S6 长文稿改走流式（非流式请求在 NAS 上整段 10–25 分钟无响应后超时）
  log "Stage 6–7 开始（S6 流式）"
  "$PY" /app/deploy/nas/resume-s6-s7.py "$DATE" \
    --s6-timeout "${S6_TIMEOUT:-3600}" \
    --s6-retries "${S6_RETRIES:-1}" \
    --s7-timeout "${S7_TIMEOUT:-900}"
  log "Stage 6–7 完成"
fi

# 明确不在 NAS 上执行 TTS，也不在 NAS 上发布成品。
log "NAS 前端完成（不跑 TTS、不发布）：date=$DATE"
