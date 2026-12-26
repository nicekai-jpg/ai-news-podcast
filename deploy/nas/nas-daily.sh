#!/usr/bin/env bash
# NAS 主机编排：回灌 main 状态 → 容器内只跑 S1–S7 → 打包交接 → 推送 nas-inbox。
# 推送 nas-inbox 会触发 GHA 的 nas_daily.yml（只做 TTS + 发布）。
# 用法：
#   nas-daily.sh [YYYY-MM-DD]          正常生产（cron 默认今天）
#   nas-daily.sh --dryrun YYYY-MM-DD   不跑 S1–S7、不发布，只把现有产物推到 nas-dryrun 供手动干跑
set -euo pipefail

ROOT="${NAS_ROOT:-/vol1/1000/agents/ai-news-podcast}"
REPO="${NAS_REPO:-$ROOT/git-ops}"
APP="$ROOT/app"
LOGS="$ROOT/logs"
DOCKER="${DOCKER_BIN:-/usr/bin/docker}"

MODE="run"
DATE=""
case "${1:-}" in
  --help|-h)
    sed -n '2,8p' "$0"
    exit 0
    ;;
  --dryrun)
    MODE="dryrun"
    DATE="${2:-}"
    ;;
  "")
    DATE="$(TZ=Asia/Shanghai date +%F)"
    ;;
  *)
    DATE="$1"
    ;;
esac

log() { echo "[$(date '+%F %T')] [nas-daily] $*"; }
retry() {
  local attempt=1 max=3 delay=15
  while ! "$@"; do
    if [ "$attempt" -ge "$max" ]; then
      log "重试 ${max} 次仍失败: $*"
      return 1
    fi
    log "第 ${attempt}/${max} 次失败，${delay}s 后重试: $*"
    sleep "$delay"
    attempt=$((attempt + 1))
    delay=$((delay * 2))
  done
}

if ! [[ "$DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || [ "$(date -d "$DATE" +%F 2>/dev/null || true)" != "$DATE" ]; then
  echo "非法日期: $DATE" >&2
  exit 2
fi
mkdir -p "$LOGS"

if [ "$MODE" = "dryrun" ]; then
  BRANCH="nas-dryrun"
else
  BRANCH="nas-inbox"
fi

log "开始: mode=$MODE date=$DATE branch=$BRANCH"
retry git -C "$REPO" fetch --depth=1 origin main
MAIN_SHA="$(git -C "$REPO" rev-parse FETCH_HEAD)"
git -C "$REPO" checkout -f -B "$BRANCH" "$MAIN_SHA"
git -C "$REPO" clean -fd
log "基准 main=${MAIN_SHA:0:12}"

if [ "$MODE" = "run" ]; then
  # main 是跨日状态的唯一来源；NAS 不拿自己的旧账本覆盖 main。
  command -v rsync >/dev/null || { echo "缺少 rsync" >&2; exit 2; }
  mkdir -p "$APP/data"
  for DIR in coverage briefs gh_radar gh_snapshots reports facts; do
    if [ -d "$REPO/data/$DIR" ]; then
      mkdir -p "$APP/data/$DIR"
      rsync -a --delete "$REPO/data/$DIR/" "$APP/data/$DIR/"
    fi
  done
  cp "$REPO/data/episodes.json" "$APP/data/episodes.json"
  log "已从 main 回灌跨日状态；开始 NAS 前端（只到 S1–S7）"

  ( cd "$ROOT" && "$DOCKER" compose run --rm -T app /app/deploy/nas/run-daily.sh "$DATE" )
  log "NAS 前端结束"
fi

# 只接受结构完整、非空的产物，避免把半成品推给 GHA。
python3 - "$DATE" "$APP" <<'PY'
import json
import sys
from pathlib import Path

date, app = sys.argv[1], Path(sys.argv[2])
script = app / "site" / "episodes" / f"{date}.txt"
brief_path = app / "data" / "briefs" / f"brief_{date}.json"
ledger_path = app / "data" / "coverage" / "ledger.json"
assert script.is_file() and script.stat().st_size > 200, f"文稿为空或缺失: {script}"
brief = json.loads(brief_path.read_text(encoding="utf-8"))
assert isinstance(brief, dict) and brief.get("stories"), "brief 缺失或没有 stories"
ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
assert isinstance(ledger, dict) and isinstance(ledger.get("entries"), list), "覆盖账本结构不对"
print(f"产物校验通过: script={script.stat().st_size}B stories={len(brief['stories'])} ledger={len(ledger['entries'])}")
PY

FILES=(
  "site/episodes/${DATE}.txt"
  "data/briefs/brief_${DATE}.json"
)
if [ "$MODE" = "run" ]; then
  FILES+=("data/coverage/ledger.json")
fi
# 这些是可选的跨日/站点数据，存在才随交接一起提交。
for REL in "data/gh_radar/radar_${DATE}.json" "data/gh_snapshots/snap_${DATE}.json" "data/facts/facts-${DATE}.jsonl" "data/facts/manifest-${DATE}.json"; do
  if [ -s "$APP/$REL" ]; then
    FILES+=("$REL")
  fi
done

for REL in "${FILES[@]}"; do
  mkdir -p "$REPO/$(dirname "$REL")"
  cp "$APP/$REL" "$REPO/$REL"
done

DATE="$DATE" BASE_MAIN="$MAIN_SHA" MODE="$MODE" python3 - "$REPO" "${FILES[@]}" <<'PY'
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

repo = Path(sys.argv[1])
files = sys.argv[2:]
date, base_main, mode = os.environ["DATE"], os.environ["BASE_MAIN"], os.environ["MODE"]
manifest = {
    "version": 1,
    "producer": "nas",
    "date": date,
    "mode": mode,
    "base_main": base_main,
    "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "files": {},
}
for rel in files:
    payload = (repo / rel).read_bytes()
    manifest["files"][rel] = {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
handoff = repo / "handoff" / "nas"
handoff.mkdir(parents=True, exist_ok=True)
text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
(handoff / f"{date}.json").write_text(text, encoding="utf-8")
(handoff / "latest.json").write_text(text, encoding="utf-8")
print(f"交接清单已生成: {len(files)} 个文件")
PY

git -C "$REPO" add -f -- "${FILES[@]}" "handoff/nas/${DATE}.json" "handoff/nas/latest.json"
if ! git -C "$REPO" diff --cached --quiet; then
  if [ "$MODE" = "dryrun" ]; then
    git -C "$REPO" commit -q -m "nas: dry-run handoff ${DATE}"
  else
    git -C "$REPO" commit -q -m "nas: handoff ${DATE}"
  fi
fi
retry git -C "$REPO" push --force origin "HEAD:refs/heads/${BRANCH}"
log "交接已推送: branch=$BRANCH date=$DATE base_main=${MAIN_SHA:0:12}"
if [ "$MODE" = "dryrun" ]; then
  log "干跑下一步（在 Mac）：gh workflow run nas_daily.yml --ref nas-dryrun -f date=$DATE -f dry_run=true"
fi
