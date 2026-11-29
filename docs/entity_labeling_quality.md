# 实体标注质量问题清单（2026-11-29）

> 范围：S2 规则标注（`business/ocean/labels.py`）的实体抽取与事件级合并
> 本文只记录**已实测确认**的问题；每条都附复现口径与数据出处
> 涉及的评测口径见 [recommend_evaluation.md](recommend_evaluation.md)

## 一页速览

```
问题根因链
──────────────────────────────────────────────────────────────
  实体抽取只做一次          全文兜底时无"谁才是主角"的判断
         ↓                        （正文顺带提一次公司名就算主体）
  次数信息在抽取时丢失      labels.py:478 同实体多次命中只取最高置信度
         ↓                        （出现 1 次和 9 次结果完全一样）
  下游想按次数/位置过滤       没有原始数据可用
         ↓
  事件级合并取并集/取最强    一条成员判 core，整条事件就是 core
         ↓
  推荐链路拿到的主体标签不反映真实主角
```

| 编号 | 问题 | 位置 | 状态 |
|---|---|---|---|
| P1 | 全文兜底抽取没有"是否主角"的判断 | `labels.py:616-618` | 待定方案 |
| P2 | 出现次数在抽取阶段被丢弃 | `labels.py:478` | 待定方案 |
| P3 | `_head_or_body` 六维度共用一条正文兜底规则 | `labels.py:619-642` | 待定方案 |
| P4 | 事件级合并取并集/取最强，无一致性校验 | `labels.py:816-859` | 待定方案 |

**P2 是根子**：次数丢了，P1/P3 就没法做精细判断。

---

## P1 全文兜底抽取没有"是否主角"的判断

### 现象

`_head_or_body` 的逻辑是"标题+摘要抽不到，就退回全文抽"。全文抽取只看"这个实体有没有出现"，
不看**出现的位置和次数**，于是正文里顺带提到的公司也被算作事件主体。

### 实测（2026-11-25，627 条 items）

```
实体总数                        1250
  标题/摘要出现了该实体某别名      260  (21%)
  标题完全没有                  990  (79%)
```

但这 990 不能直接当"错误数"——有些新闻标题本来就不写公司名（如「继黎曼猜想后，Claude
给出证明」的真实主体是 Anthropic）。按正文出现次数再分：

```
标题没提、只在正文出现的实体        990
  正文出现 >= 3 次（可能真是主体）    249
  正文只出现 1-2 次（可疑陪衬）      741
```

**741 条是真正可疑的**，占实体总数 59%。

### 具体案例

| 标题 | 被标上的主体 | 全文提及次数 |
|---|---|---|
| 社区速递 167｜迪卡侬折叠车、静电白板贴与跨系统设备协同 | Apple / 华为 / 小米 | 1 / 3 / 2 |
| 释放 AI 与出海强预期，近 1500 人参与…产业互联网年会 | 腾讯 | 1 |
| 文心 5.5 Flash Preview 正式开源，采用 Apache 2.0 协议 | Hugging Face / 月之暗面 | 2 / 0 |

第三条尤其典型：真实主体是**百度**（文心是百度的产品），却被标成了正文里顺带提到的两家。

### 影响

推荐链路精排的 `impact` 维度用 `max_subject_significance(labels)`，即取事件中主体显著度的最大值。
主体抽错会直接改变 `impact` 分数。

---

## P2 出现次数在抽取阶段被丢弃

### 代码

`_extract_entities`（`labels.py:465-482`）里对同一实体多次命中的处理：

```
同一个实体命中多次 → 只保留最高 confidence，次数不记录
```

于是「比亚迪出现 9 次、王传福出现 1 次」和「两个都只出现 1 次」，在数据结构上完全一样。

### 实测（2026-11-25）

事件级看主体出现次数的区分力：

```
有明确主角（最多 >=3 次 且 >= 次高 2 倍）    79 篇
无明确主角（次数接近）                     187 篇
有主角时，最高/次高 中位数                  3.8 倍
```

**结论**：次数是有效判据，能判出 79 篇的主角；但它解决不了 187 篇本来就没主角的情况
（社区周报、大会报道这类合集内容）。

### 为什么这条最该先做

保留下出现次数**不会误杀任何东西**——它只是让下游多一个可用信号，不改变现有判定结果。
拿到次数之后，P1 和 P3 才有办法做精细判断。

---

## P3 `_head_or_body` 六维度共用一条正文兜底规则

### 代码

`label_text`（`labels.py:616-642`）对实体、对象、动作、技术栈、话题、角色这六个维度
统一套用"标题抽不到就看全文"。

### 问题

不同维度的合理行为不同：

| 维度 | 从正文兜底是否合理 |
|---|---|
| 动作（发布/收购/裁员） | 合理，正文里的动词同样有效 |
| 技术栈、话题 | 大体合理 |
| 时间、数字 | 合理 |
| **实体（公司/机构/人）** | **不合理**，正文提到的公司未必是主角 |

只有 `narrative_angle` 单独做了例外（`labels.py:629-632` 注释说明"别名在正文里极常见，
允许正文命中会让几乎所有长文被标成 howto"），其余维度没有按维度区分。

---

## P4 事件级合并取并集/取最强，无一致性校验

### 代码

`_merge_semantic_labels`（`labels.py:816-859`）与 `merge_labels`（`862-909`）：

- `ai_relevance` 用 `stronger_grade` 取**最强**（core > adjacent > none > unknown）
- `primary_domain` 用 `stronger_domain`
- `subjects` 用 `_merge_subjects` 取**并集**

### 问题

一个事件里只要有**一条**成员条目判成 core，整条事件就是 core；
主体则是所有成员主体直接并起来。

### 需要注意

这里的取最强/取并集**是否是缺陷尚未验证**。它可能是社区检测后的合理设计
（事件级应比条目级更宽松），需要对照设计文档确认后再动。**不要贸然改成"多数投票"。**

---

## 附：已确认**不是**问题的项（避免重复排查）

以下各项在 2026-11-29 的排查中一度被怀疑，实测后确认均为有意设计：

| 检查项 | 结论 |
|---|---|
| `confidence` vs `label_confidence` 两个字段 | 用途不同：前者是**规则置信度**（`config/ocean_v3.yaml` 静态配置，如 `actions: 0.85`），后者是**本条目判定置信度**。不是重复 |
| taxonomy 13 个动作值 vs `actions.yaml` 48 个 id | 两套体系：taxonomy 供 `semantic.py`（LLM 语义标注）用；`actions.yaml` 供规则标注与 KG 三元组抽取用。推荐链路不读 taxonomy |
| `layoff` / `hiring` 未被「重大事项」门槛拦截 | 门槛配置 `("personnel","funding","acquisition","ipo","lawsuit")` 针对人事任免/融资/收购，`layoff`（裁员）与 `hiring`（招聘）是词典里的独立动作，本就不在设计范围内 |
| `narrative_angle` 只看标题 | 有代码注释与实测依据（正文命中会让长文都被标 howto） |
| `primary_action` 是否都在 `actions` 列表内 | 10748 个事件 0 违例 |
| `ai_relevance=core` 是否都有 `ai_evidence` | 0 违例 |
| `primary_topic` 是否都在 `topics` 内 | 0 违例 |
| 11-09/10/11 缺 10 个标注字段 | 这些字段 2026-11-12 才引入（commit `b29d6348`），那三天是旧代码产物，**不是缺陷**。但注意 11-09 在 17 天评测口径里，口径不纯 |

---

## 附：三元组 / KG 的现状（不要重复投入）

KG 事实层（`business/kg/`，Stage 2.5）**已实现但主动搁置**，原因是实测效果不足以接入：

- A 档每天 ~7 条，覆盖 1.5% 的事件（7/470），严格 F1 0.02
- 2026-11-23 做过注入 A/B：日报 facts 从 4 条降到 3 条，正文少 370 字
- 原因：抽出的三元组（如「Anthropic—发布→Claude」）LLM 从正文证据里本来就能读到，属于冗余

**要让三元组产生正收益，前提是先解决它自身的召回问题**，而不是改接入方式。
详细数据见 [kg_triple_benchmark_method.md](kg_triple_benchmark_method.md) §7。

---

## 复现方式

```bash
# 统计标题未提、只在正文出现的实体（P1）
uv run python - <<'EOF'
import json, sys
sys.path.insert(0, "src")
from pathlib import Path
from ai_news_podcast.business.ocean.labels import load_lexicon, _extract_entities
from ai_news_podcast.business.ocean.config import load_ocean_config

cfg = load_ocean_config(Path("config/ocean_v3.yaml"))
lex = load_lexicon(Path("config/nlp"))
items = json.loads(Path("data/ocean/2026-11-25/items.json").read_text())

many = once = 0
for m in items:
    title = (m.get("title") or "").lower()
    if not title:
        continue
    head = f"{m.get('title')}。{m.get('summary') or ''}。".lower()
    full = f"{m.get('title')}。{m.get('summary') or ''}。{(m.get('full_text') or '')[:4000]}".lower()
    for ent, _ in _extract_entities(full, lex, cfg):
        if any(alias.lower() in title for alias in ent.aliases):
            continue
        hits = max(full.count(alias.lower()) for alias in ent.aliases)
        many += hits >= 3
        once += hits < 3
print(f"正文 >=3 次: {many} / 1-2 次: {once}")
EOF
```

本地需有 `data/ocean/2026-11-25/`（该日期在 git 内）。
