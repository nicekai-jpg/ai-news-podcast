"""verify_daily.py 的阈值必须跟配置对得上。

为什么要这个测试：`verify_daily.py` 里的 15 / 8 / 11~13 分钟都是**绑当前配置**的
常量，不是普适值。有人把 `shortlist_size` 从 15 改成 20，而没同步改核对脚本时：

- 检查会一直报「shortlist 20 条（预期 15）」——假警报让人开始无视它
- 或者反过来，配置变小了检查还在等大值——真问题被漏掉

这个测试把「配置 ↔ 核对阈值」的耦合写死，改配置忘了改核对就先红一次。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_verify_daily():
    spec = importlib.util.spec_from_file_location(
        "verify_daily", ROOT / "scripts" / "verify_daily.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_yaml(name: str) -> dict:
    import yaml

    return yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8")) or {}


def test_shortlist_threshold_matches_config() -> None:
    v = _load_verify_daily()
    cfg = _load_yaml("recommend_v3.yaml")

    assert cfg["rerank"]["shortlist_size"] == v.EXPECTED_SHORTLIST, (
        "recommend_v3.yaml 的 rerank.shortlist_size 改了，"
        "scripts/verify_daily.py 的 EXPECTED_SHORTLIST 没跟着改"
    )


def test_report_max_matches_config() -> None:
    v = _load_verify_daily()
    cfg = _load_yaml("editorial_v3.yaml")

    assert cfg["report_top_n"] == v.EXPECTED_REPORT_MAX, (
        "editorial_v3.yaml 的 report_top_n 改了，"
        "scripts/verify_daily.py 的 EXPECTED_REPORT_MAX 没跟着改"
    )


def test_duration_range_matches_char_budget() -> None:
    """音频时长区间必须与字数区间 ÷ 实测语速一致。

    实测语速见配置注释（2026-11-28 四期生产数据，318~339 字/分，取 330）。
    这条同时守住「target_minutes 与字数区间自洽」——两者不一致时这里会先红。
    """
    v = _load_verify_daily()
    cfg = _load_yaml("editorial_v3.yaml")

    chars_per_minute = 330
    lo = cfg["min_chars"] / chars_per_minute
    hi = cfg["max_chars"] / chars_per_minute

    assert v.DURATION_RANGE[0] <= lo and hi <= v.DURATION_RANGE[1], (
        f"字数区间 {cfg['min_chars']}–{cfg['max_chars']} 按 {chars_per_minute} 字/分"
        f"约为 {lo:.1f}–{hi:.1f} 分钟，超出核对区间 {v.DURATION_RANGE}"
    )


def test_ledger_threshold_matches_script_material() -> None:
    """账本记「播报过」的事件，条数应等于文稿素材上限。

    editorial.script_material_n=0 表示跟随 shortlist，所以等于 shortlist_size；
    非 0 时账本条数应等于该值。
    """
    v = _load_verify_daily()
    reco = _load_yaml("recommend_v3.yaml")
    editorial = _load_yaml("editorial_v3.yaml")

    material_n = editorial.get("script_material_n", 0) or reco["rerank"]["shortlist_size"]

    assert material_n == v.EXPECTED_LEDGER, (
        "账本记账条数应等于文稿素材上限（script_material_n 或 shortlist_size），"
        f"当前核对常量 {v.EXPECTED_LEDGER}，配置算出 {material_n}"
    )
