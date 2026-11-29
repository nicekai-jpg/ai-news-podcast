"""金标锁回归测试（scripts/gold_lock.py）。

为什么要有这个测试：推荐指标对标注判据极其敏感——同一批推荐，换一套标注 prompt，
P 就从 0.65 掉到 0.54（2026-11-29 实测）。金标锁就是为了让「悄悄换了标注」变成
一次显式失败，所以锁本身必须可靠：既不能漏放（改了就放过），也不能误拦（没改却拦住）。

这里的测试不碰真实金标文件（只在 tmp 目录里造副本），避免测试污染仓库。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_gold_lock():
    """按路径加载 scripts/gold_lock.py（它不是包内模块，也不在 sys.path 上）。"""
    spec = importlib.util.spec_from_file_location("gold_lock", ROOT / "scripts" / "gold_lock.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def lock():
    return _load_gold_lock()


class TestProblems:
    def test_real_gold_files_pass(self, lock) -> None:
        """仓库里的金标与登记的指纹一致（否则说明有人改了金标没更新指纹）。"""
        assert lock.problems() == []

    def test_modified_file_is_reported(self, lock, tmp_path: Path) -> None:
        target = tmp_path / "gold_v1_llm.jsonl"
        target.write_text('{"tampered": true}\n', encoding="utf-8")

        found = lock.problems([target])

        assert len(found) == 1
        assert "内容已变更" in found[0]

    def test_missing_file_is_reported(self, lock, tmp_path: Path) -> None:
        found = lock.problems([tmp_path / "not_there.jsonl"])

        assert len(found) == 1
        assert "缺少金标文件" in found[0]

    def test_unregistered_file_is_reported(self, lock, tmp_path: Path) -> None:
        target = tmp_path / "brand_new_gold.jsonl"
        target.write_text("{}\n", encoding="utf-8")

        found = lock.problems([target])

        assert len(found) == 1
        assert "未登记指纹" in found[0]

    def test_untouched_copy_passes(self, lock, tmp_path: Path) -> None:
        """内容相同的副本应通过——校验看的是内容，不是路径。"""
        source = ROOT / "data/eval/recommend/gold_v1_llm.jsonl"
        copy = tmp_path / source.name
        copy.write_bytes(source.read_bytes())

        assert lock.problems([copy]) == []


class TestGuard:
    def test_guard_raises_systemexit_2_when_modified(
        self, lock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tampered = tmp_path / "gold_v1_llm.jsonl"
        tampered.write_text('{"tampered": true}\n', encoding="utf-8")
        monkeypatch.setattr(lock, "GOLD_FILES", [tampered])

        with pytest.raises(SystemExit) as exc:
            lock.guard()

        assert exc.value.code == 2

    def test_guard_accept_new_prints_fingerprints(
        self, lock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        """--accept-new-gold 的闭环：不退出，并把指纹打出来供贴回。"""
        tampered = tmp_path / "gold_v1_llm.jsonl"
        tampered.write_text('{"tampered": true}\n', encoding="utf-8")
        monkeypatch.setattr(lock, "GOLD_FILES", [tampered])

        lock.guard(accept_new=True)  # 不抛异常

        out = capsys.readouterr().out
        assert "gold_v1_llm.jsonl" in out
        assert lock.fingerprint(tampered) in out

    def test_guard_passes_silently_when_unchanged(
        self, lock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        source = ROOT / "data/eval/recommend/gold_v1_llm.jsonl"
        copy = tmp_path / source.name
        copy.write_bytes(source.read_bytes())
        monkeypatch.setattr(lock, "GOLD_FILES", [copy])

        lock.guard()

        assert capsys.readouterr().err == ""


class TestWiring:
    """锁必须真的接在评测入口上，否则只是一份没人调用的代码。"""

    def test_eval_entry_points_call_guard(self) -> None:
        expected = [
            "eval_17day.py",
            "eval_howto_scope.py",
            "recommend_p8.py",
            "recommend_coarse_ablation.py",
            "recommend_gate_ab.py",
            "recommend_llm_vs_rules.py",
            "recommend_coarse_grid.py",
            "recommend_coarse_score_ab.py",
        ]
        for name in expected:
            text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            assert "gold_lock" in text, f"{name} 没有接金标锁"

    def test_gold_producers_are_not_locked(self) -> None:
        """生成/回写金标的工具不能加锁，否则它一改金标就把自己锁在门外。"""
        for name in ("kg_recommend_gold.py", "kg_gold_spotcheck.py", "expand_gold_shortlist.py"):
            text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            assert "gold_lock" not in text, f"{name} 不应加金标锁"
