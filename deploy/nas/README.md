# NAS 前端 + GHA TTS/发布（混合线）

这套部署只有一条生产发布线：**NAS 只跑 S1–S7，GitHub Actions 只做 TTS 和发布**。不再在 NAS 上跑 CosyVoice，也不让 GHA 再跑 S1–S7；旧 `v3_daily.yml` 的定时触发已移除，只留手动回滚入口。

## 数据流

```
main 分支（唯一状态源：账本、历史 brief、episodes.json）
   │ 运行前回灌 data/coverage、data/briefs、episodes.json 等
   ▼
NAS 08:05（宿主 nas-daily.sh → Docker 只跑 S1–S7）
   │ 产物：brief、文稿、更新后的覆盖账本（+ 可选的雷达/快照）
   │ 打包成 handoff/nas/{date}.json（含 sha256），提交并推送到 nas-inbox
   ▼
GHA nas_daily.yml（push nas-inbox 自动触发）
   ├─ 校验清单与文件哈希；若当天已在 main 的 episodes.json 中则直接跳过
   ├─ S8 CosyVoice TTS（复用 cosyvoice-gha-v7 缓存）
   ├─ S9 发布到 gh-pages（GitHub Pages，公网 HTTPS）
   └─ 把 brief、覆盖账本、episodes.json、feed/digest/playlist 快进提交回 main
```

发布后公开入口是 `https://nicekai-jpg.github.io/ai-news-podcast/`。NAS 上的 `podcast-site`（8899）只保留作本地预览，内容会停在切换前，不再是正式播客。

## 为什么这样定

- **单一发布线**：旧 `v3_daily.yml` 定时已停，`daily_watchdog.yml` 改为只读巡检告警，不再自动重派全链路；否则每天 08:00 会把旧线拉起来和混合线双跑。
- **单一状态源**：main 是跨日账本与历史产品的唯一来源。NAS 每次运行前先从 main 回灌，不再拿自己的 3 天旧账本覆盖 500+ 条主账本。NAS 本地 12-24～12-26 的旧账本未进入生产，切换后以 main 上已发布的 24～26 号为准。
- **幂等**：push `nas-inbox` 的自动生产若发现该日期已在 main 的 `episodes.json`，直接跳过 TTS 与部署。GHA 在部署前还会确认 main 仍以本次交接提交为基准，避免覆盖并发的新提交。
- **最小权限**：NAS 用仅限本仓库、可写的 SSH deploy key 推 `nas-inbox` / `nas-dryrun`，不再保存 GitHub PAT。GHA 内部用自带 `GITHUB_TOKEN` 发布。
- **NAS 上彻底没有 TTS 入口**：`run-daily.sh` 只到 S7；job 容器不再挂载 `./cosyvoice`，也不再有 `ALLOW_TTS`/发布分支。

## NAS 上的目录

根目录 `/vol1/1000/agents/ai-news-podcast`：

- `nas-daily.sh`：主机编排脚本（从仓库 `deploy/nas/nas-daily.sh` 拷来）。
- `git-ops/`：生产 Git 工作副本，origin 走 SSH deploy key；每天在这里生成交接 commit 并推送。
- `.ssh/github_deploy` + `.ssh/github_known_hosts`：单仓库 deploy key 与固定主机指纹（700/600）。
- `docker-compose.yml`：从仓库 `deploy/nas/docker-compose.yml` 拷来，放在根目录。
- `.env`（600）：`MINIMAX_API_KEY`、`RSSHUB_BASE`、`KG_FACTS_ENABLED` 等；旧 `PODCAST_BASE_URL` 已不再使用。
- `app/`：代码与运行数据；`app/data`、`app/site` 由 NAS 前端产生；`app/deploy/nas` 挂进容器只读。
- `logs/`：cron 日志 `cron.log` 与各脚本输出。
- `cosyvoice/`：旧的 NAS TTS 环境，已不挂载、不调用；是否删除由用户决定。

## 定时任务

宿主 crontab（limk）只调用主机脚本，不再直接 `docker compose run`：

```cron
5 8 * * * cd /vol1/1000/agents/ai-news-podcast && /usr/bin/flock -n logs/cron.lock /vol1/1000/agents/ai-news-podcast/nas-daily.sh >> logs/cron.log 2>&1
```

NAS 的 `nas-scheduled-hibernate.timer` 23:00 休眠、约 08:00 唤醒；改休眠时间时 cron 也要跟着改。

## 手动用法

- 正常生产（默认今天）：`/vol1/1000/agents/ai-news-podcast/nas-daily.sh 2026-12-27`
- 指定日期补跑（先确认 main 上该日期未发布）：`.../nas-daily.sh YYYY-MM-DD`
- 干跑打包（不跑 S1–S7、不发布，只把 NAS 现有产物推 `nas-dryrun`）：`.../nas-daily.sh --dryrun 2026-12-26`，然后在 Mac 执行 `gh workflow run nas_daily.yml --ref nas-dryrun -f date=2026-12-26 -f dry_run=true`。
- 干跑只合成与校验：会跑 TTS、上传 artifact，但不部署 gh-pages、不推 main；`nas-dryrun` 分支上的任何 dispatch 都强制干跑。

## 失败与回滚

- NAS 前端失败：`nas-daily.sh` 非零退出，不生成交接 commit，也不推分支；cron 日志有记录。
- GHA 失败：`nas_daily.yml` 的 Notify 会开/评论 `⚠️ hybrid pipeline failed: {date}` issue；main 不前进，第二天 NAS 仍从旧 main 回灌后重跑。
- 中午 12:00 仍无当天节目且混合线没在跑：`daily_watchdog.yml` 开 `⚠️ hybrid daily missing: {date}` issue，只告警不自动补跑。
- 人工回滚到 GHA 全链路：在 Actions 手动 dispatch `v3_daily.yml`（需显式勾选 deploy），并临时停掉 NAS cron；不要恢复它的定时。
- 代码与部署文件回滚：远端 main 上一次提交即旧版本；`git revert` 后同步 `deploy/nas/*` 到 NAS 并恢复原 crontab。

## 已知边界

- 2026-12-26 已由旧 GHA 线在 08:13 发布（main `2f31c48`），NAS 自己的 26 号产物只用于干跑验证，不覆盖已上线节目；混合线从下一期开始正式生产。
- NAS 上项目雷达与 Stage 2.5 事实层仍可能告警不阻断；交接清单按“存在才带”处理雷达/快照/事实文件，缺了不影响当天正片。
- 首次切换前的 NAS 旧 `app/data` 账本只有 12-24～12-26 的 45 条；生产运行前回灌 main 后以 main 的 500+ 条主账本为准。
