"""Unit tests for the GitHub Actions Gemini Bugbot PR review script."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from src.common import REPO_ROOT


def _load_bot_module():
    path = REPO_ROOT / ".github" / "scripts" / "gemini_pr_review.py"
    if not path.exists():
        pytest.skip(".github/scripts/gemini_pr_review.py not copied into container image")
    spec = importlib.util.spec_from_file_location("gemini_pr_review", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_filter_files_respects_ignore_patterns():
    bot = _load_bot_module()
    files = [
        {"filename": "src/models/seq_model.py"},
        {"filename": "data/raw/5.+Battery+Data+Set.zip"},
        {"filename": "artifacts/model.onnx"},
        {"filename": "artifacts/baselines/soh_xgboost.joblib"},
        {"filename": "mlruns/mlflow.db"},
        {"filename": "README.md"},
    ]
    kept, ignored = bot.filter_files(
        files,
        ["data/**", "artifacts/**", "mlruns/**", "*.onnx", "*.joblib", "*.zip"],
    )
    assert [f["filename"] for f in kept] == ["src/models/seq_model.py", "README.md"]
    assert len(ignored) == 4


def test_build_prompt_includes_styleguide_and_metadata():
    bot = _load_bot_module()
    pr = {
        "title": "Phase 3: GRU/LSTM & ONNX",
        "body": "Adds LSTM support.",
        "head": {"ref": "phase-3"},
        "base": {"ref": "main"},
    }
    files = [
        {
            "filename": "src/models/export_onnx.py",
            "status": "modified",
            "additions": 10,
            "deletions": 2,
            "patch": "+onnx.checker.check_model(...)",
        }
    ]
    prompt = bot.build_prompt(
        pr,
        files,
        ignored=["data/raw/x.zip"],
        styleguide="Check zero data leakage.",
        severity_threshold="MEDIUM",
        mode="review",
    )
    assert "Check zero data leakage." in prompt
    assert "Phase 3: GRU/LSTM & ONNX" in prompt
    assert "data/raw/x.zip" in prompt
    assert "onnx.checker.check_model" in prompt
    assert "MEDIUM" in prompt


def test_resolve_trigger_for_draft_pr_and_slash_commands():
    bot = _load_bot_module()
    assert bot.resolve_trigger("pull_request", {"pull_request": {"number": 7, "draft": True}}) == (
        7,
        "review",
        None,
    )
    assert bot.resolve_trigger(
        "issue_comment",
        {
            "issue": {"number": 7, "pull_request": {}},
            "comment": {"id": 99, "body": "/gemini summary", "author_association": "OWNER"},
        },
    ) == (7, "summary", 99)
    # Non-collaborator comment must be ignored.
    assert bot.resolve_trigger(
        "issue_comment",
        {
            "issue": {"number": 7, "pull_request": {}},
            "comment": {"id": 100, "body": "/gemini review", "author_association": "NONE"},
        },
    ) == (None, "", None)


def test_call_gemini_and_upsert_sticky_comment():
    bot = _load_bot_module()
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_http(url, method="GET", headers=None, body=None, timeout=60):
        calls.append((method, url, headers))
        if "generativelanguage.googleapis.com" in url:
            assert headers is not None and headers["x-goog-api-key"] == "test-key"
            assert "test-key" not in url
            return {"candidates": [{"content": {"parts": [{"text": "LGTM, no bugs found."}]}}]}
        if method == "GET" and url.endswith("/comments?per_page=100"):
            return [{"id": 55, "body": f"{bot.STICKY_MARKER}\nold review"}]
        if method == "PATCH" and url.endswith("/comments/55"):
            return {"id": 55, "body": body["body"]}
        raise AssertionError(f"Unexpected call: {method} {url}")

    text, model = bot.call_gemini("hi", api_key="test-key", http_fn=fake_http)
    assert text == "LGTM, no bugs found."
    assert model == bot.DEFAULT_MODELS[0]

    res = bot.upsert_sticky_comment("owner/repo", 3, "tok", f"{bot.STICKY_MARKER}\nnew", fake_http)
    assert res["id"] == 55
    assert any(m == "PATCH" for m, _, _ in calls)


def test_missing_api_key_posts_setup_instructions(tmp_path, monkeypatch):
    bot = _load_bot_module()
    event_file = tmp_path / "event.json"
    event_file.write_text('{"pull_request": {"number": 12}}', encoding="utf-8")

    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_TOKEN", "fake-token")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_file))

    posted: list[str] = []

    def fake_upsert(repo, pr_number, token, body, http_fn=None):
        assert repo == "owner/repo"
        assert pr_number == 12
        posted.append(body)
        return {"id": 1}

    monkeypatch.setattr(bot, "upsert_sticky_comment", fake_upsert)
    assert bot.main() == 0
    assert len(posted) == 1
    assert "GEMINI_API_KEY" in posted[0]
    assert bot.STICKY_MARKER in posted[0]
    assert Path(event_file).exists()


def test_call_gemini_falls_back_to_discovered_models_on_404():
    import urllib.error

    bot = _load_bot_module()

    def fake_http(url, method="GET", headers=None, body=None, timeout=60):
        if method == "GET" and "/v1beta/models?" in url:
            return {
                "models": [
                    {
                        "name": "models/gemini-embedding-001",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                    {
                        "name": "models/gemini-9.9-flash",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                ]
            }
        if "gemini-9.9-flash:generateContent" in url:
            return {"candidates": [{"content": {"parts": [{"text": "Discovered model ok"}]}}]}
        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    text, model = bot.call_gemini("hi", api_key="k", models=("gemini-old",), http_fn=fake_http)
    assert text == "Discovered model ok"
    assert model == "gemini-9.9-flash"
