# AGENTS.md

Guidance for AI agents working in this repository.

## What this is

AI Daily Pioneer (AI 每日先锋) — a fully automated daily AI-news podcast generator.
A GitHub Actions pipeline runs daily (cron `30 17 * * *` UTC; GitHub's scheduler runs it ~3h late, so it effectively starts ≈05:00 Asia/Shanghai):
fetch RSS/Atom feeds → dedup / DBSCAN-cluster / 5-dimension score → LLM writes a
dual-host dialogue script (MiniMax-M3, two agents: editor outline → writer script) →
CosyVoice 2 zero-shot voice cloning synthesizes MP3 → static player site + Apple
Podcasts-compatible `feed.xml` deployed to GitHub Pages (`gh-pages` branch).

Python 3.11, managed by **uv** (uv.lock is committed; CI runs `uv sync --frozen`).
Src layout, single package `ai_news_podcast` under `src/`.

## Commands

```bash
uv sync                                  # install deps
make lint            # uv run ruff check src/ tests/ scripts/
make format          # uv run ruff format src/ tests/ scripts/
uv run ruff check --fix src/ tests/ scripts/
uv run lint-imports                      # verify import-linter contracts
uv run pytest tests/ -v                  # all tests; single file: pytest tests/test_processor.py -v
uv run pre-commit run --all-files        # ruff (src/tests only) + 2MB cap + audio blocker
make clean                               # remove caches
```

Stage CLIs (console scripts in pyproject):

- `podcast-pipeline --date YYYY-MM-DD` — Stage 1: fetch → brief JSON
- `podcast-writer --date YYYY-MM-DD` — Stage 3: brief → dialogue script `site/episodes/{date}.txt`
- `podcast-report --date YYYY-MM-DD` — Stage 3b: Markdown daily report
- `podcast-tts` — Stage 4: script → MP3 (needs a local CosyVoice2 env)
- `podcast-publish` — Stage 5: rebuild site/feed from `data/episodes.json`
- `podcast-daily --base-url ... [--no-audio] [--with-report] [--force-refresh]` — local full run
- `make daily` / `make report` — local shortcuts

## Architecture boundaries (enforced by `.importlinter`, check with `uv run lint-imports`)

- Three-tier layout (renamed 2026-09-13, order enforced one-way):
  `presentation/cli` + `presentation/site_builder` → `business/pipeline` +
  `business/events` → `data/config` / `data.utils_dao` / `data.prompts_dao` /
  `data.text_utils_dao`. Higher tiers may import lower ones, never the reverse.
- `business/pipeline/runner_service.py:run_pipeline()` is the **only** gateway to Stage 1.
  Never call `fetch_all()` / `process()` from upper tiers.
- All LLM calls go through `business/pipeline/llm_client_service.py:call_llm()`
  (OpenAI-compatible API, tenacity retry). Backends are pluggable via
  `business/pipeline/llm_backends/` and `business/pipeline/tts_backends/` registries.
- Material selection strategies (`business/pipeline/strategies/`): `score_diversity`
  (podcast, MMR-like diversity penalty) vs `pure_score` (daily report); both via
  `business/pipeline/material_service.py:build_material_text()`.
- `business/events/` is an in-process event bus; pipeline stages emit `StageStarted` /
  `StageCompleted` / `StageFailed` — keep stages decoupled through it.
- `src/ai_news_podcast/data/config/` holds the pydantic `AppConfig` and YAML loader.
  All runtime knobs live in `config/config.yaml` (LLM, TTS, dedup/scoring thresholds,
  script style + banned words, audio params) and `config/sources.yaml` (~45 feeds).
- `src/ai_news_podcast/presentation/site_builder/static/*` is packaged via hatchling
  `artifacts`.

## Data flow and dates

- Episode date = **Asia/Shanghai** calendar date (CI sets `TZ=Asia/Shanghai`).
- Stage 1 output: `data/briefs/brief_{date}.json`; reused if present unless
  `--force-refresh`. Cross-episode dedup filters against the last 14 episodes
  (semantic model `paraphrase-multilingual-MiniLM-L12-v2`, TF-IDF fallback).
  sentence-transformers is an optional extra (`uv sync --extra semantic`, pulls torch);
  without it dedup always uses the TF-IDF fallback and logs a warning.
- Stage 1 fetchers (`fetcher_service._FETCHER_REGISTRY`): default `rss`, plus
  `github_api`, `hn_api`, and `deepseek_news`。`deepseek_news` 对应 DeepSeek 官方新闻
  （官网没有 RSS）：每次运行从 `api-docs.deepseek.com/sitemap.xml` **动态发现**
  `/news/newsYYMMDD` 页（每次发布换新地址，代码里不要写死任何一期 URL）、抓 zh-cn 正文；
  另用**稳定地址** `/zh-cn/updates` 更新日志兜底没有单独 news 页的更新
  （`changelog_url` 配置项，按 h3 条目生成、同日期已有 news 页则跳过）。
  `published_at` 取页面日期 + 12:00 UTC 近似（北京时间 20:00）。
  加其他厂商官方源时优先找 RSS，没有再用同类 sitemap/news 抓取器。
- 公众号 RSS：机器之心官网 RSS 已失效、新智元没有站内 RSS，二者改走 wechat2rss 公共服务
  （`config/sources.yaml` 里 `wechat2rss.xlab.app/feed/<id>.xml`；免费名单只覆盖部分媒体号，
  不含厂商官方号）。`_process_single_entry` 优先用 `content:encoded` 全文
  （wechat2rss 的 `summary` 只有十几字），因此不依赖被反爬的 `mp.weixin.qq.com` 页面；
  加新公众号源时确认 feed 的 entry 带 `content`。厂商官方公众号（DeepSeek Harness 等）
  需要自建 WeWe RSS / wechat2rss 私有部署桥接，公共免费服务没有收录。
- **RSSHub 快照缓存**（`rsshub_cache.yml` + `scripts/build_rsshub_cache.py` +
  `config/rsshub_routes.json`）：GHA 里临时起官方 `ghcr.io/diygod/rsshub` 容器，抓没有稳定
  原生 RSS 的少数路由（Anthropic/IT之家/36Kr/极客公园/极术 AI/AIBase/智源/DSH Releases 等），归一化到 `data/cache/*.json`
  并提交 main，供 Stage 1 消费。**不依赖公共 RSSHub 实例、不 fork RSSHub**；单源失败保留旧快照，
  手动测速用 `workflow_dispatch` 的 `dry_run`。设计见 `docs/rsshub_cache_relay.md`。
- 素材时效：`material_service.build_material_text` 给每条素材注入「发布时间（北京时间，
  约 X 小时前）」；`strategies/base_service.py` 的 `effective_score` 对 >24h/>48h 的素材
  扣 1/3 分，选材（播客与日报共用）不会让旧闻挤掉新事件。
- **v3 Stage 1 参数只认 `config/pipeline_v3.yaml` 的 `stage1` 节**（2026-11-28 修）：
  `window_hours` / `max_workers` / `fetch_fulltext` / `http_timeout` / `retries` /
  `request_interval` / `rsshub_workers` / `rsshub_timeout` 全部由
  `v3_runner_service._stage1_options()` 读取，CLI 只在显式传参时覆盖
  （`podcast-pipeline-v3` 的默认值已改成 `None`）。此前这些默认值写死在函数签名和
  argparse 里，配置改了完全不生效。单源条数上限在 `sources_v3.yaml` 的 `limit`。
- **时效基准统一**：推荐链路的 `reference_time` 一律走
  `recommend.base.reference_time_for_day(date)`（= 该日北京时间 20:00 = UTC 12:00），线上与
  所有评测脚本共用；不要再用 `datetime.now()` 或各自拼 `12:00 UTC`。
- **S6 素材条数**由 `editorial.script_material_n` 控制（0 = 跟随 shortlist 全量），
  **不要**复用它旁边的 `report_top_n`——日报只写前几条，文稿要覆盖更多，2026-11-27
  就因为这个复用让 15 条 shortlist 只喂了 8 条给模型。
- Stage 1 过滤（`ingest_filter_service.filter_ingested_items`）：`selection.prefer_recent_hours`
  / `fallback_recent_hours`（窗口内条目 <20 时退化到 96h）、`include_keywords` /
  `exclude_keywords`、`per_feed_cap` 现在真正生效；统计写入 brief `metadata.ingest_filter`。
  聚类后还有一次「相似标题孤立条目合并」（`clustering.merge_title_threshold`，默认 80）。
- 脚本质量：`podcast_writer_service.script_quality()` 产出 `normal|fallback|short|broken`
  （长度/轮次/主持人字符占比/未标记行/思考过程），publish 写入 `episodes.json` 的
  `quality`，digest 透传；站点/feed 目前不展示，供审计与后续降级标记使用。
- Other artifacts: `data/reports/daily_report_{date}.md`,
  `site/episodes/{date}.txt` (script) and `.mp3` (audio),
  `data/episodes.json` (episode index, `keep_last: 30`).
- 项目雷达: `data/gh_radar/radar_{date}.json`(每日一项目主推 + 备选)与
  `data/gh_snapshots/snap_{date}.json`(星数快照,供次日差分算增速)。
  两者都由 stage1 提交到 main。雷达作为独立「项目轨」与新闻管线完全隔离,
  结果挂在 brief 的 `radar` 键上,播客栏目「项目雷达」(只讲主推)与日报章节
  (主推 + 备选)均由此生成。

## 新流水线 v3（2026-11-09 实装，旧管线保留）

设计见 `docs/pipeline_redesign_v2~v5.md`、`docs/source_pipeline_design.md`、
`docs/source_channels.md`（源清单）与 `docs/implementation_status.md`（进度/交接）。

- **入口**：`podcast-pipeline-v3 --date YYYY-MM-DD [--data-dir data] [--config-dir config]
  [--rsshub-base http://127.0.0.1:1200] [--skip-script] [--no-ledger] [--dry-run]
  [--with-audio] [--publish]`。
  `--with-audio` 复用 `tts_engine_service.synthesize`（Stage 8，需 CosyVoice 环境）；
  `--publish` 隐含音频并复用旧 `PublishCommand`（Stage 9）。旧入口 `podcast-pipeline` /
  `podcast-writer` / `podcast-report` / `podcast-tts` / `podcast-publish` 不变，新链默认不接入 GHA，可随时回滚。
- **brief 兼容（供 Stage 8/9）**：S4–S7 会额外写 `data/briefs/brief_{date}.json`（thesis/stories/metadata/radar、report_rows、report_review、podcast_review），
  字段映射自 shortlist/events/items，供旧 `podcast-publish`（依赖 brief）直接消费，无需改 publish。
- **GHA（生产）**：`.github/workflows/v3_daily.yml` 三步 job（pipeline S1–S7 + RSSHub service
  container → tts → publish）。2026-11-10 起 **cron `30 17 * * *` 切到 v3**（定时任务默认**回源全文**
  `fulltext=true`、`max_workers=24`、自动部署 gh-pages 并提交 main）。GHA 半夜跑不赶时间，
  全文用于 Stage 2 标注/Stage 3 推荐更准确，慢可以接受；手动 dispatch 可覆盖参数
  （fulltext/max_workers/deploy 等）。旧 `daily.yml` 保留 `workflow_dispatch` 仅作回滚，不再定时。
  Notify job 汇总各 job 结果，失败时开/评论 `⚠️ v3 pipeline failed: {date}` issue；
  覆盖账本在 pipeline job 结束即提交（TTS/publish 失败也不会丢跨日状态）。
  与旧链共享 `podcast-pipeline` 并发组。
- **历史 artifact（Stage 2 跨日）**：pipeline job 先用 `scripts/fetch_v3_history.py` 通过 gh CLI
  下载最近 30 天成功的 `v3-output-<date>` artifact（权限 `actions: read`），合并 `data/ocean/<date>/`
  到工作区，Stage 2 的跨日去重/连续性在 CI 里可用；artifact 只上传当天 `data/ocean/<date>/`，
  避免把 30 天历史重复打包。历史缺失/下载失败不阻断当天流水线。
- **模块**（都在 `business/` 下，只依赖 `contracts`/`data.*`，不 import `business.pipeline` 内部实现）：
  - `contracts/`：Item / Event / Labels / ShortlistEntry / Commentary + `artifact.py`（gzip JSON）；
  - `coverage/ledger.py`：跨日覆盖账本（已选中事件指纹，长期保留）；
  - `collect/`：C1 RSS、C2 Atom、C3 RSSHub、C4 网页、C5 wechat2rss（132 源（启用 127），见
    `config/sources_v3.yaml`；`contracts.artifact.write_artifact` 落盘）；
  - `ocean/`：四层去重、事件聚类、连续性、多维标注（`config/nlp/*.yaml` 词典）、证据分；
  - `recommend/`：召回→粗排（含淘汰原因）→精排（规则 0.6 + LLM rubric 0.4，只读事实标签，
    不读 lifecycle/evidence_tier/evidence_score）→重排（MMR/去重/时效）→ top 15；
  - `kg/`：**Stage 2.5 零 LLM 事实层**（2026-11-16 实装，取代 V1 模板三元组）：
    noise（选句/噪声/语言/文章主体）→ clause（分句）→ dep（spaCy 依存，中英双模型）→
    fill（关系+槽位）→ grade（A/B/C）→ store（去重/落盘）；产物 `data/facts/facts-{date}.jsonl`
    + `manifest-{date}.json`，**进 git 长期保留**；C 样本写 `data/kg_debug/c-{date}.jsonl`（只进 artifact）。
    配置：`config/nlp/event_schemas.yaml`（21 类）、`noise.yaml`、`negation.yaml`。
    CLI：`uv run python scripts/kg_facts.py build|backfill|report|eval|validate|query|prune|audit|watch|coverage`。
    依赖 `kg` extra + spaCy 模型（zh_core_web_sm / en_core_web_sm，CI/GHA 用 spacy download 装）。
    B 档扩展通道（只进 B、不进 A）：名词性事实（售价/估值/IPO/漏洞等无动词句）、
    同谓词多宾语拆分。主语继承（上一解析主语/标题或导语主体）单列 **A2** 档，不混进 A。
    A 档还有守卫（对象质量/人事角色/合作方实体/金额校验/证据不在标题或虚构引文里），
    命中降 B 不丢卡。B 体积大时可 `prune --keep-b-days 90` 轮转。
    解析器/分词可选：`stage2_5.tokenizer=spacy|custom`（custom 用词典把 01.AI/BYD 之类
    被切碎的词合并）、`stage2_5.parser=spacy|ltp`（LTP 依赖 `kg-ltp` extra，需 torch）；
    CLI eval/build 支持 `--parser`/`--tokenizer`，`kg_facts.py compare` 一次跑三种配置。
    手动演练期用 `KG_FACTS_ENABLED` 控制：GHA 定时任务默认 false 跳过、`workflow_dispatch` 才 true；
    一周验证通过后把 env 改成常开。
    旧 `business/kg/service.py:build_kg()` 与 `data/kg/{date}/kg.json` 只在 `stage2_5.debug_kg=true` 时产出。
    **事实层当前无生产消费者**：`data/facts/` 只被报表/抽查 CLI 读，`editorial` 里的 `facts`
    是 LLM 输出的 JSON、和它无关。S4 的事实注入通道已建好（`editorial.verified_facts` +
    `verified_facts_for_event`），但 `inject_verified_facts` 默认 false——实测 A 档只覆盖
    1.6% 的事件、日报 top5 里 13.3%，远低于 30% 的启用阈值（见 `docs/kg_triple_benchmark_method.md` §9.7e）。
    档位：A（两端在词典、证据可定位、主语不继承）精度 ~83%、~9.5 条/天；A2（只差主语继承）
    约一半可靠，`fact_grades: [A]` 默认不取。沿用 `KG_FACTS_ENABLED`：定时任务跳过、dispatch 才跑。
  - `editorial/`：S4 日报正文（事实/观点分离、evidence_ids、客观性闸门）→ S5 日报点评（对日报）；
    S6 播客文稿（事实底稿来自 S2 全文证据，4000–4800 字、4–6 章、`[CHAPTER]`）→ S7 播客点评
    （对文稿，产出 show notes/章节导语）；
  - `pipeline/v3_runner_service.py`：S1–S7 编排、LLM 按 Stage 选模型（`LLMConfig.stage_models`）、
    覆盖账本写入、`daily_report_{date}.md` 渲染。
- **产物路径**：`data/raw/raw-{date}.json.gz`、`data/ocean/{date}/{events,items,continuity,manifest}.json`、
  `data/facts/{facts-{date}.jsonl,manifest-{date}.json}`（Stage 2.5 事实层，进 git）、`data/selection/{date}/shortlist.json`、`data/editorial/{date}/{report.json,daily_report_{date}.md,report_review.json,podcast_review.json}`、
  `site/episodes/{date}.txt`。全文只走 artifact，不进 git。
- **配置**：`config/pipeline_v3.yaml`（路径/保留期/各 Stage 模型）、`config/sources_v3.yaml`、
  `config/ocean_v3.yaml` + `config/nlp/`、`config/recommend_v3.yaml`、`config/editorial_v3.yaml`。
- **标签体系**：`config/taxonomy/`（labels/entities/industries，受控枚举+有限清单，见 `docs/taxonomy.md`；升级方案见 `docs/labeling_upgrade_plan.md`）；
  **主题词表**：`config/domain_keywords.yaml`（AI/非 AI 类目词，发现即补；`scripts/domain_coverage.py` 出缺口报告）；
  **源健康度**：`business/collect/health.py` + `scripts/source_health.py`（多天 raw artifact 聚合，见 `docs/source_health.md`）；
  **评测**：`business/eval/recommend_eval.py` + `scripts/eval_recommend.py`（推荐分阶段指标，见 `docs/evaluation_system.md`、`docs/recommend_evaluation.md`）；
  **测试**：`tests/test_contracts.py`、`test_coverage_ledger.py`、`test_llm_config.py`、
  `test_collect_*`、`test_ocean_*`、`test_recommend_*`、`test_editorial_*`、
  `test_v3_runner_service.py`、`test_v3_pipeline_integration.py`、`test_v3_cli_controller.py`、
  `test_kg_text.py`、`test_kg_parse.py`、`test_kg_fill.py`、`test_kg_store.py`、`test_kg_facts_integration.py`。
- **已知取舍**：C3 路由已按 2026-11-09 GHA 实跑结果收敛（慢/失败路由改原生 RSS 或禁用，见
  `sources_v3.yaml` 头部）；C4 的智谱/MiniMax/字节 Seed/商汤/工信部/网信办走“锚点+邻近日期”
  启发式，站点改版时在 `sources_v3.yaml` 给该源加 `selectors`；Stage 2 已产出 `ai_relevance`（core/adjacent/none/unknown + 证据词）与 `primary_domain`（ai_core/ai_infra/other/unknown，汽车/金融/消费/社会等归 other）、`source_categories`（official/news/research/community）与 `best_source_tier`（1=一手/研究，2=媒体，3=社区/聚合），推荐召回把 AI 相关性作为**准入前提**（标题必须带 AI 信号；一手/研究来源可用标签等级，unknown 回退标题关键词），粗排同款门槛兜底；重排预留 `max_per_topic/max_per_category` 配额（默认 0=关闭，评测后再开）；精排 LLM rubric 支持 `fine.llm_samples` 多次采样取中位数（默认 1，评测后再开）；全部 Stage 已切换 MiniMax-M3.1-Flash（2026-11-10 用户决定；成本约 M3 五折价的 50%，
  S6 A/B Flash 2/3 vs M3 0/3）。Flash 是推理模型：stage3 需 24k/300s，stage4 8k/240s，
  stage5 16k/300s，stage6 24k/600s，stage7 16k/300s；低 token 预算会空输出（上层有重试/降级）。

## Gotchas

- **Network to GitHub from this machine is hostile to large HTTPS uploads** (HTTP/2
  streams get reset mid-transfer; downloads are fine). Repo config pins
  `http.version=HTTP/1.1` — keep it. For very large pushes (e.g. history rewrites),
  push in ~40-commit chunks to a temp branch, then force-push the real ref.
  `git filter-repo` (via `uvx git-filter-repo`) was used on 2026-09-07 to strip all
  audio blobs from main's history; a full backup bundle
  (`ai-news-podcast-pre-rewrite-2026-09-07.bundle`) sits next to the repo directory.

- **Audio must NOT be committed to `main`**. The CI TTS job passes the episode MP3 +
  `playlist.json` (not the chunk folder) to the publish job via a workflow **artifact**
  (`episode-audio-{date}`); only the publish job's deploy step sends them to `gh-pages`. All historical audio was
  already stripped from main's history by `git filter-repo` (2026-09-07) — don't
  resurrect the old pattern of `git add -f site/episodes/*.mp3`. Locally, pre-commit
  blocks audio outside `assets/` and any file over 2 MB, but those hooks don't exist in CI.
- `podcast-writer` **always regenerates and overwrites** `site/episodes/{date}.txt`.
  There is no "reuse the existing manually edited script" behavior. Don't hand-edit
  scripts expecting them to survive a rerun.
- `config.yaml` `tts.cosyvoice.ref_audio` intentionally maps host_a ↔ host_b sample
  files cross-wise; don't "fix" it without listening to the reference audio.
  `tts.cosyvoice.synth_variants` 支持列表(全体统一)或字典(按 host 指定,
  键接受 host_a/A/host_b/B),空=全部合成;当前为 host_a→lively(青春女声)、
  host_b→professional(专业男声)的组合。播放器对未合成变体逐级回退
  (professional → 任一可用),html_gen_view 按 host 渲染音色按钮。发布主轨/默认
  变体 = 每位主持人**配置列表的第一项**(不是 professional 优先;professional
  优先仅是"列表为空时的回退"),别按 professional-first 误改。
- **CosyVoice2 输出是 24kHz，保存时必须用 24k**：`CosyVoiceConfig.sample_rate` 从
  `tts.audio.sample_rate` 读取（默认 24000），`CosyVoice2Engine.sample_rate` 优先用模型
  自带的采样率。历史上这里默认 22050 导致所有节目慢 8.8%、音调低约 1.5 个半音
  （2026-11 修复），改 TTS 时不要再把 sample_rate 写死成 22050。
- TTS requires a CosyVoice2-0.5B environment: `COSYVOICE_MODEL_DIR` plus
  `PYTHONPATH` into the cloned CosyVoice repo. See `scripts/setup_cosyvoice_env.sh`,
  `scripts/gha_tts_cosyvoice.py`, and `docs/gha_cosyvoice2_deployment_log.md`.
  `setup_cosyvoice_env.sh` picks its own interpreter (≥3.11 guard; `COSYVOICE_PYTHON`
  overrides) — the local venv is aligned at 3.11.9, same as CI.
  GHA caches the venv/models (cache key `cosyvoice-gha-v7`); workflows pin Python to
  exact **3.11.9** — keep that pin when touching CI.
- Ruff: line length 100, mccabe ≤ 15. `T201` (print) is ignored because CLIs print;
  `RUF001-003` are ignored because strings contain Chinese. `scripts/` is excluded
  from pre-commit but still linted by `make lint`.
- Tests mirror modules one-to-one. `tests/conftest.py` provides a `make_raw_item`
  factory and mock fixtures for feedparser/httpx/readability/bs4; e2e tests mock
  LLM and TTS. `tests/test_prune_gh_pages.py` additionally covers
  `scripts/prune_gh_pages.py` (loaded by path via importlib). No pytest ini section
  exists — defaults apply.
- `prune_episodes` (presentation/cli/episode_utils_controller.py) also sweeps "orphan" files for dates that
  are not in episodes.json (e.g. a script committed but TTS failed). It only touches
  date-shaped names and never deletes dates newer than the newest indexed episode,
  so in-flight scripts survive.
- `.github/workflows/daily.yml` job chain: main line is `stage1 → writer → tts → publish`;
  `report` is a fire-and-forget side branch off stage1 — its failure alerts but does not
  block publish. Each job commits `daily: brief|script|report|publish {date} [skip ci]`
  to main. No push trigger, so bot commits don't re-trigger. The writer job appends
  script-quality stats and the tts job a TTS duration line to the Step Summary
  (`if: always()`). The publish job has a job-level env `MIN_MP3_BYTES: '100000'`
  (mp3 truncation guard) shared by pre-publish artifact validation (mp3 exists and size
  above threshold, `feed.xml` enclosure, `episodes.json` entry) and post-deploy gh-pages
  reconciliation (mp3 size + `playlist.json`); it then deletes `.gitignore` and deploys
  `site/` to gh-pages via peaceiris action (`keep_files`), force-adding
  `site/episodes/{date}/playlist.json` — that chunk metadata is the only per-episode site
  content tracked on main, while audio, show notes HTML and full chunk dirs live only on
  gh-pages (prune_gh_pages.py backs them up on rebuild)。**TTS artifact 只传
  `{date}.mp3` + `{date}/playlist.json`**（分块音频新播放器已不用，历史 gh-pages
  上曾囤 341MB 死文件）；prune 也只备份 playlist.json、不再保留 chunk 目录。
  **main 的 `site/` 提交在 gh-pages 部署校验成功之后**（失败不会留下 feed 指向
  不存在音频）。**重试只针对主链**（stage1/writer/tts/publish），report 失败只告警；
  `retry=true` 不会跳过已成功 stage，重跑会重新生成脚本/音频。The trailing `notify` job
  (`if: always()`, job-level `contents: read` + `issues: write` + `actions: write`)
  writes a per-job health
  report to the Step Summary; on failure it opens/comments a GitHub issue
  `⚠️ Daily pipeline failed: {date}` and auto-re-runs the workflow ONCE via
  `-f retry=true` (a failed retry only alerts, no second rerun); on success it
  auto-closes open failure issues. `daily.yml` and `prune_pages.yml` share the
  `podcast-pipeline` concurrency group so manual dispatches queue instead of racing.
  `prune_pages.yml` monthly rebuilds gh-pages as an orphan branch (30-day audio
  retention) and, on failure, alerts via a `gh-pages prune failed` issue (a
  successful prune auto-closes stale ones, mirroring the daily `notify` behavior).
- **项目雷达必须是可失败环节**:`runner` 用 try/except 包裹 `build_radar`,失败只发
  `StageFailed` 事件、正片照常。LLM 禁止自报 stars/增速等数字、禁止改写安装命令——
  全部由 `material_service.build_radar_text` 从结构化数据注入;日报雷达章节完全由代码生成。
  近 30 天已推荐过的仓库由 `_load_recent_picks` 排除,不要绕过。
  无 `GITHUB_TOKEN` 时走匿名限流(每日一次扫描足够),不要在雷达里加需要
  更高限流的调用。
- 站点首页 = 设计稿 v23（`今日AI看点`）骨架 `static/page_template.html` + 内联
  `static/{style.css,app.js}` + 内联 `site-data` JSON。模板里的 `{{...}}` 注入点由 app.js
  的 `hydrate()` 用 `digestToData()` 拉取的 digest 字段填充；切日期时重新 fetch
  `site/data/digest_{date}.json` + `site/episodes/{date}/playlist.json` 后重渲染。
  不要重新内联 `episodes.json.desc`（体积红线 1.5MB）。
- 深浅主题：`<html data-theme>` + localStorage（head 内联脚本先应用，避免闪烁），
  默认跟随系统 `prefers-color-scheme`；主题令牌都在 `static/style.css` 的
  `:root` / `[data-theme="dark"]`，改色只动令牌。
- 播放器用整期 `./episodes/{date}.mp3`（feed 同一份）；音频 404/被拒时自动退化为模拟时钟。
  旧的分片 `player.js` 已删除，不要再按 chunk 播放器改。
- 主持人口径统一为 **林夏（Host A）/ 陈默（Host B）**：digest `_hosts`、writer prompt
  (`prompts_dao.py` / `podcast_writer_service.py`) 与站点 roster 必须一致。
- `site/data/digest_*.json` 由 publish 生成并在 CI `git add -f` 跟踪；**不要**把它挪出
  `site/`，否则月度 prune 后会从 gh-pages 消失（prune 只从 main 的 `site/` 拷贝）。
- 章节标记清洗：`clean_tts_text` 会删掉所有非 Host 中括号，**必须**用
  `clean_tts_text_preserving_chapters`（writer 控制器/publish 都不例外），否则
  `[CHAPTER]` 全被删掉、章节导航退化为 cue 启发式。
- 章节条数据来源：writer prompt 的 `[CHAPTER] 标题` → `parse_dialogue_chunks` 的
  `DialogueChunk.chapter` → playlist chunk 的 `chapter` → digest `chapters`（`source="script"`）。
  `clean_tts_text` / `_normalize_host_tags` / Director 批重建三处都会经过脚本，改动时别把
  `[CHAPTER]` 删掉（会被念出来）或丢掉（章节退化为转场词启发式）。历史 30 期无该字段，回退
  `cue_heuristic` 是预期行为。

## Docs to read before touching sensitive areas

- `docs/architecture.md` and `docs/pipeline_walkthrough.md` — pipeline design
- `docs/source_to_recommendation.md` — L1–L4 分层方案与「还没做什么」的权威清单；
  **L1 采集达成；L4 推荐 2026-11-26 修正口径——真瓶颈是槽位不够，shortlist 已 8→15**
- `docs/editorial_quality.md` — S4–S7 成品质量的检查项与已修缺陷（改日报/文稿/点评前先看）；
  改 `presentation/site_builder/static/` 必须按其中 §7 做浏览器验证，pytest 覆盖不到前端
- `docs/entity_labeling_quality.md` — **S2 实体标注的已确认问题清单**（实体全文兜底抽取误标、
  出现次数在抽取时丢失、事件级合并取并集）。改 `ocean/labels.py` 前先看；末节列了
  已确认**不是**问题的项（confidence 双字段、taxonomy vs actions 两套值域等），别重复排查
- `docs/recommend_evaluation.md` — 推荐评测口径；**P@k 会随 k 变化、不能跨档位比较**，六条调参路已证否；末节「2026-11-26 增补」记了三条规则护栏（不精确≠该改）、标注传导不到排序的三关卡、以及改链路前必看的两处陷阱；
  最新基线见末节「2026-11-29 统一标注口径」——**P@15 = 0.54，唯一可信数字**

- `docs/rsshub_cache_relay.md` — RSSHub 快照缓存中转（GHA 临时实例）设计
- `docs/development.md`, `docs/contributing.md` — dev workflow
- `docs/tts_complete_guide.md`, `docs/gha_cosyvoice2_deployment_log.md` — CosyVoice setup
- `.github/workflows/` holds `ci.yml` (quality gate: ruff check + ruff format check
  + import contracts + pytest; bot commits carry `[skip ci]` so they don't re-trigger
  it), `daily.yml`, and `prune_pages.yml`. READMEs were corrected on 2026-09-08;
  trust the code over the docs when they conflict.

### 通用自检清单（跨项目可迁移，2026-11-29 提炼）

下面的问题与具体工程无关——换任何项目都会犯。左边是症状，右边是唯一有效的做法。
（本仓库特有的检查见 `scripts/verify_daily.py` 与 `scripts/gold_lock.py`。）

```
症状                              做法
------------------------------   ---------------------------------------------
测试绿了就说"改好了"              测试绿只证明没破坏旧行为。要问：新逻辑有测试吗？
                                 改动前先查这个函数有没有测试，没有就先补。
"看着像 bug"就动手改              先写一个能复现的判据。判据不可靠=白改。
                                 今天用标题切片/subjects 三种判法误判了三次，
                                 最后靠人读数据才确认。便宜判据往往不可靠。
只修眼前那一处                    改完 grep 同名模式。同一个缺陷通常不止一处
                                 （截断点、默认值、静默失败、锁只装一个入口）。
数字先写进文档再验证              先跑出可复现输出，再写结论。写不出就是未验证。
拿旧口径解释新现象                指标变了先查是不是自己改错了。把异常解释成
                                 "预期代价"是最危险的一句话。
写完测试就以为守住了              注入 bug 确认它会红。测试本身也会写错
                                 （用例走了另一个分支、断言方式错）。
验证用缓存/旧状态跑               注入后清 __pycache__、重启进程、确认读的是新值。
                                 .pyc 曾让"已恢复"实际没恢复。
测试时直接跑生产脚本              先看这个脚本写不写生产数据。写就造副本或换临时目录。
阈值写死                          检查里的数字若来自配置，配置一改检查就失效。
                                 至少写清楚"改配置时必须同步改这里"。
```

### 改代码的三条硬规矩（2026-11-29 定，来自自己的踩坑记录）

**1. 改一处，先全局搜同名模式。**

修「素材被砍回 8 条」时只改了一个截断点；修「金标锁」时只锁了一个入口，
结果另外 8 个脚本全裸奔。模式是：*同一个缺陷往往不止一处*。
改完用 grep 找同类写法（截断、默认值、静默失败），逐个确认。

**2. 改完自己先找反例，别等别人问。**

2026-11-29 三次自查才发现自己改出问题：时效参考点选错、素材排序把「无时间」
排成「最新」、S7 降级只修一半。共同点是「改完看着对，跑真实数据才发现错」。
所以：**任何改动都要拿真实数据跑一遍，并主动构造一个能让它失败的反例。**

**3. 结论必须附证据，否则写「未验证」。**

曾把「P@15 = 0.65」写进文档，实际混用了三套标注判据，真值 0.54；
曾把「指标掉 0.04」解释成「口径变更的必然代价」，实际是自己选错了时间点；
曾 5 次说「改好了」，每次都被追问出问题。

根因不是「不够仔细」，是**把动作完成当成了结果正确**——文件改了、测试绿了，
就当成对了。测试绿只证明没破坏旧行为，不证明新逻辑对。

所以报告「修好了」必须同时给出两样东西：

- **可复现的命令 + 输出**（不是「测试通过」四个字）
- **构造的反例**：把 bug 注入回去，说清楚哪个测试变红

给不出这两样，就写「未验证」。

**测试本身也要验证。** 写完测试必须注入 bug 确认它会失败——2026-11-29 写的账本
测试一开始没抓住 bug（用例里的标题也相似，走了另一条判重分支），是注入后才发现的。

**注入 bug 后要清 `__pycache__`。** 否则 Python 读到旧字节码，`grep` 显示已恢复、
实际仍在用坏代码，得到假的通过结果（2026-11-29 实际踩到）。

### 评测判据纪律（2026-11-29 定，改推荐/标注前必读）

推荐指标对**判据**极其敏感：同一批推荐，换一套标注 prompt，P 就从 0.65 掉到 0.54。
所以改判据要按规矩来，否则历史数字全部失去可比性。

**改判据前（prompt / 词表 / 打分规则）：**

1. 先用旧数据测「新旧一致率」：拿新判据重判 30~40 条**旧金标**，看一致率与翻转方向。
2. 一致率 < 85%，或翻转方向**单向**（比如全是「旧负→新正」），一律判为新判据太宽/太紧，
   **不得直接采用**——先收紧或放宽再测。2026-11-29 就是靠「10 条翻转全单向」这一条
   才发现第一版 prompt 偏宽。
3. 一致率贴近 LLM 自洽率上限（同 prompt 重跑的一致率，实测约 90%）时，才算口径对齐。

**金标锁（脚本会强制执行）：**

`scripts/eval_17day.py` 启动时校验 `GOLD_FINGERPRINTS` 里登记的 sha256，
金标内容一变就直接退出（退出码 2），不会悄悄算出个不一样的 P。

确实要换金标（扩标/重标/修错）时：

- 加 `--accept-new-gold` 跑一次，把打印出的指纹贴回脚本
- commit 里写明**为什么换、新旧一致率多少**
- 换取后，**旧数字作废**，文档里统一改成新口径的数值，不要新旧混着列

**不要跨判据比较 P**：不同时间点的 P 只有在判据完全相同时才可比。
扩标能增加样本，但**只有用同一套判据重标全量**，扩出来的样本才算数——
2026-11-28 混用三套判据的扩标，让 P 虚高了 0.11。
