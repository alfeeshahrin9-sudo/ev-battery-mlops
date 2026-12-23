"""Automated Gemini Bugbot PR overview and code review script for GitHub Actions.

Reads `.gemini/config.yaml` and `.gemini/styleguide.md`, fetches changed PR files from the
GitHub REST API, calls the Gemini REST API (`x-goog-api-key` header), and creates or updates
a sticky PR comment marked with `<!-- gemini-bugbot-review -->`.

Uses only Python standard library + optional PyYAML so it runs fast with zero extra installs.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

STICKY_MARKER = "<!-- gemini-bugbot-review -->"
DEFAULT_MODELS = (
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
)
SKIP_MODEL_SUBSTRINGS = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "audio",
    "live",
    "robotics",
    "computer-use",
    "aqa",
)
MAX_DIFF_CHARS = 40_000
MAX_PATCH_PER_FILE = 8_000
ALLOWED_COMMENT_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}


def _load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        return {}


def should_ignore(filename: str, ignore_patterns: list[str]) -> bool:
    """Return True if filename matches any glob pattern in ignore_patterns."""
    normalized = filename.replace("\\", "/").lstrip("./")
    for pattern in ignore_patterns:
        pat = pattern.replace("\\", "/").lstrip("./")
        if fnmatch.fnmatch(normalized, pat):
            return True
        if pat.endswith("/**") and normalized.startswith(pat[:-2]):
            return True
    return False


def filter_files(
    files: list[dict[str, Any]], ignore_patterns: list[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Split PR files into (kept, ignored_names)."""
    kept: list[dict[str, Any]] = []
    ignored: list[str] = []
    for entry in files:
        name = str(entry.get("filename", ""))
        if should_ignore(name, ignore_patterns):
            ignored.append(name)
        else:
            kept.append(entry)
    return kept, ignored


def build_prompt(
    pr: dict[str, Any],
    files: list[dict[str, Any]],
    ignored: list[str],
    styleguide: str,
    severity_threshold: str,
    mode: str = "review",
) -> str:
    """Construct the Gemini review prompt from PR metadata, styleguide, and patches."""
    title = pr.get("title", "(untitled)")
    body = (pr.get("body") or "").strip() or "(no description provided)"
    head_ref = pr.get("head", {}).get("ref", "?")
    base_ref = pr.get("base", {}).get("ref", "?")

    diff_parts: list[str] = []
    total_chars = 0
    truncated_files: list[str] = []
    for f in files:
        name = f.get("filename", "")
        status = f.get("status", "modified")
        adds = f.get("additions", 0)
        dels = f.get("deletions", 0)
        patch = f.get("patch") or "(binary or patch omitted by GitHub)"
        if len(patch) > MAX_PATCH_PER_FILE:
            patch = patch[:MAX_PATCH_PER_FILE] + "\n... [patch truncated]"
        chunk = f"### File: {name} ({status}, +{adds}/-{dels})\n```diff\n{patch}\n```\n"
        if total_chars + len(chunk) > MAX_DIFF_CHARS:
            truncated_files.append(name)
            continue
        diff_parts.append(chunk)
        total_chars += len(chunk)

    if mode == "summary":
        task_instruction = (
            "Write a crisp **PR Overview & Summary** covering: (1) High-level purpose, "
            "(2) Key changes grouped by area, and (3) Any obvious risks or follow-ups."
        )
    else:
        task_instruction = (
            "Write a thorough **Gemini Bugbot PR Overview & Code Review** with:\n"
            "1. **PR Overview**: concise summary of what changed and why.\n"
            "2. **Styleguide Audit Table**: Pass / Warning / Fail for each rule "
            "in the styleguide.\n"
            "3. **Findings**: concrete bugs, edge cases, data leakage risks, physics bugs, "
            f"or test gaps at severity >= `{severity_threshold}` with file names and line cues. "
            "If no issues meet the threshold, state that explicitly.\n"
            "4. **Verdict**: `Ready after user review` or `Changes recommended`."
        )

    ignored_note = ", ".join(ignored) if ignored else "none"
    trunc_note = ", ".join(truncated_files) if truncated_files else "none"
    return (
        f"You are Gemini Bugbot reviewing a GitHub Pull Request (`{head_ref}` -> `{base_ref}`).\n"
        f"{task_instruction}\n\n"
        f"## Repository Styleguide\n{styleguide.strip() or '(none)'}\n\n"
        f"## Pull Request Metadata\n- **Title:** {title}\n- **Description:** {body}\n"
        f"- **Ignored files:** {ignored_note}\n"
        f"- **Truncated due to diff limit:** {trunc_note}\n\n"
        f"## Changed Files\n{''.join(diff_parts)}"
    )


def missing_key_comment(pr_number: int) -> str:
    return (
        f"{STICKY_MARKER}\n"
        "## Gemini Bugbot Review — Setup Required\n\n"
        "The automated Gemini Bugbot workflow ran on this PR, but the **`GEMINI_API_KEY`** "
        "repository secret is not configured yet.\n\n"
        "### Enable automated PR overviews & code reviews (free tier)\n"
        "1. Create a Gemini API key at https://aistudio.google.com/apikey\n"
        "2. Add it in GitHub under **Settings → Secrets and variables → Actions → "
        "New repository secret** with name **`GEMINI_API_KEY`**.\n"
        f"3. Comment `/gemini review` on PR #{pr_number} (or re-run the **gemini-review** "
        "workflow from the **Actions** tab).\n"
    )


def extract_gemini_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    for cand in candidates:
        parts = cand.get("content", {}).get("parts") or []
        texts = [str(p["text"]) for p in parts if isinstance(p, dict) and p.get("text")]
        if texts:
            return "\n".join(texts).strip()
    raise ValueError("Gemini API response contained no text candidates")


def _http_json(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: int = 60,
) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else None


def discover_gemini_models(api_key: str, http_fn: Any = _http_json) -> list[str]:
    """Query /v1beta/models and return text-generation Gemini model IDs, preferring Flash."""
    url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"
    headers = {"x-goog-api-key": api_key}
    data = http_fn(url, method="GET", headers=headers, timeout=30) or {}
    candidates: list[str] = []
    for entry in data.get("models") or []:
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        name = str(entry.get("name", "")).removeprefix("models/")
        lower = name.lower()
        if not lower.startswith("gemini-"):
            continue
        if any(bad in lower for bad in SKIP_MODEL_SUBSTRINGS):
            continue
        candidates.append(name)

    def _rank(model_name: str) -> tuple[int, str]:
        lower = model_name.lower()
        if "flash-latest" in lower:
            return (0, model_name)
        if "flash" in lower and "lite" not in lower:
            return (1, model_name)
        if "flash-lite" in lower:
            return (2, model_name)
        if "pro" in lower:
            return (3, model_name)
        return (4, model_name)

    return sorted(set(candidates), key=lambda m: (_rank(m)[0], m))


def call_gemini(
    prompt: str,
    api_key: str,
    models: tuple[str, ...] = DEFAULT_MODELS,
    http_fn: Any = _http_json,
) -> tuple[str, str]:
    """Call Gemini REST API with x-goog-api-key header; returns (text, model_used)."""
    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    queue: list[str] = []
    if env_model:
        queue.append(env_model)
    queue.extend(m for m in models if m not in queue)

    tried: list[str] = []
    last_err: Exception | None = None

    def _try_model(model: str) -> tuple[str, str] | None:
        nonlocal last_err
        tried.append(model)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 16384},
        }
        print(f"Trying Gemini model: {model}", flush=True)
        try:
            resp = http_fn(url, method="POST", headers=headers, body=payload, timeout=180)
            return extract_gemini_text(resp), model
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            print(f"Model {model} failed: {type(exc).__name__}: {exc}", flush=True)
            last_err = exc
            return None

    for model in queue:
        result = _try_model(model)
        if result is not None:
            return result

    # Fallback: dynamically discover available generateContent Gemini models for this API key.
    try:
        discovered = discover_gemini_models(api_key, http_fn=http_fn)
    except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
        discovered = []
    for model in discovered:
        if model in tried:
            continue
        result = _try_model(model)
        if result is not None:
            return result

    raise RuntimeError(f"All Gemini models failed ({tuple(tried)}): {last_err}") from last_err


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
    }


def fetch_pr_files(
    repo: str, pr_number: int, token: str, http_fn: Any = _http_json
) -> list[dict[str, Any]]:
    headers = _gh_headers(token)
    files: list[dict[str, Any]] = []
    page = 1
    while True:
        url = (
            f"https://api.github.com/repos/{repo}/pulls/{pr_number}/files?per_page=100&page={page}"
        )
        batch = http_fn(url, method="GET", headers=headers)
        if not batch:
            break
        files.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return files


def upsert_sticky_comment(
    repo: str,
    pr_number: int,
    token: str,
    body: str,
    http_fn: Any = _http_json,
) -> dict[str, Any]:
    """Update existing sticky Gemini Bugbot comment if present, else create a new one."""
    headers = _gh_headers(token)
    list_url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments?per_page=100"
    comments = http_fn(list_url, method="GET", headers=headers) or []
    existing = next(
        (c for c in comments if STICKY_MARKER in str(c.get("body", ""))),
        None,
    )
    if existing:
        update_url = f"https://api.github.com/repos/{repo}/issues/comments/{existing['id']}"
        return http_fn(update_url, method="PATCH", headers=headers, body={"body": body})
    create_url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    return http_fn(create_url, method="POST", headers=headers, body={"body": body})


def add_eyes_reaction(repo: str, comment_id: int, token: str, http_fn: Any = _http_json) -> None:
    url = f"https://api.github.com/repos/{repo}/issues/comments/{comment_id}/reactions"
    with contextlib.suppress(urllib.error.HTTPError, urllib.error.URLError):
        http_fn(url, method="POST", headers=_gh_headers(token), body={"content": "eyes"})


def resolve_trigger(event_name: str, event: dict[str, Any]) -> tuple[int | None, str, int | None]:
    """Return (pr_number, mode, comment_id_for_reaction) or (None, '', None) to skip."""
    if event_name == "pull_request":
        pr = event.get("pull_request") or {}
        return int(pr["number"]), "review", None
    if event_name == "workflow_dispatch":
        raw = event.get("inputs", {}).get("pr_number")
        return (int(raw), "review", None) if raw else (None, "", None)
    if event_name == "issue_comment":
        issue = event.get("issue") or {}
        if "pull_request" not in issue:
            return None, "", None
        comment = event.get("comment") or {}
        assoc = str(comment.get("author_association", "")).upper()
        if assoc not in ALLOWED_COMMENT_ASSOCIATIONS:
            return None, "", None
        text = str(comment.get("body", "")).strip().lower()
        if text.startswith("/gemini summary"):
            return int(issue["number"]), "summary", int(comment["id"])
        if text.startswith("/gemini review"):
            return int(issue["number"]), "review", int(comment["id"])
    return None, "", None


def main() -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    event_path = os.environ.get("GITHUB_EVENT_PATH", "")

    if not repo or not token or not event_path:
        print("Missing GITHUB_REPOSITORY, GITHUB_TOKEN, or GITHUB_EVENT_PATH", file=sys.stderr)
        return 1

    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    pr_number, mode, comment_id = resolve_trigger(event_name, event)
    if pr_number is None:
        print(f"Skipping event {event_name!r} (no matching PR trigger).")
        return 0

    if comment_id is not None:
        add_eyes_reaction(repo, comment_id, token)

    if not api_key:
        upsert_sticky_comment(repo, pr_number, token, missing_key_comment(pr_number))
        print("GEMINI_API_KEY not configured; posted setup instructions comment.")
        return 0

    cfg = _load_yaml_config(Path(".gemini/config.yaml"))
    ignore_patterns = list(cfg.get("ignore_patterns") or [])
    severity = str(cfg.get("code_review", {}).get("comment_severity_threshold", "MEDIUM"))
    styleguide_path = Path(".gemini/styleguide.md")
    styleguide = styleguide_path.read_text(encoding="utf-8") if styleguide_path.exists() else ""

    headers = _gh_headers(token)
    pr = _http_json(
        f"https://api.github.com/repos/{repo}/pulls/{pr_number}",
        method="GET",
        headers=headers,
    )
    files = fetch_pr_files(repo, pr_number, token)
    kept, ignored = filter_files(files, ignore_patterns)
    if not kept:
        body = (
            f"{STICKY_MARKER}\n"
            "## Gemini Bugbot Review\n\n"
            "All changed files matched `ignore_patterns`; nothing to review."
        )
        upsert_sticky_comment(repo, pr_number, token, body)
        return 0

    prompt = build_prompt(pr, kept, ignored, styleguide, severity, mode=mode)
    review_text, model_used = call_gemini(prompt, api_key)
    head_sha = str(pr.get("head", {}).get("sha", ""))[:7]
    body = (
        f"{STICKY_MARKER}\n"
        f"{review_text}\n\n"
        "---\n"
        f"_Automated Gemini Bugbot ({model_used}) on `{head_sha}` · "
        "Comment `/gemini review` or `/gemini summary` to re-run._"
    )
    upsert_sticky_comment(repo, pr_number, token, body)
    print(f"Posted Gemini Bugbot {mode} on PR #{pr_number} using {model_used}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
