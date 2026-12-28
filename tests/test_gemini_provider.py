"""Tests for GeminiProvider config + truncation guards (no API key needed)."""
import types as pytypes
from typing import Optional

import pytest

from google.genai import errors as genai_errors

from src.llm_providers.gemini_provider import GeminiProvider


def _bare_provider(model: str) -> GeminiProvider:
    # Bypass __init__ so we don't need an API key or a live client.
    p = GeminiProvider.__new__(GeminiProvider)
    p.model = model
    return p


def _api_error(code: int) -> genai_errors.APIError:
    # Build an APIError with a .code without going through its response-parsing
    # __init__ (which needs a live HTTP response object).
    e = genai_errors.APIError.__new__(genai_errors.APIError)
    e.code = code
    e.message = f"status {code}"
    return e


def _fake_response(finish_reason_name: Optional[str]):
    """Minimal stand-in for a google-genai response with one candidate."""
    finish = pytypes.SimpleNamespace(name=finish_reason_name) if finish_reason_name else None
    candidate = pytypes.SimpleNamespace(finish_reason=finish)
    return pytypes.SimpleNamespace(candidates=[candidate], text="partial")


def test_build_config_disables_thinking_on_flash_lite():
    p = _bare_provider("gemini-2.5-flash-lite")
    cfg = p._build_config(16000, 1.0, p.model)
    assert cfg.thinking_config is not None
    assert cfg.thinking_config.thinking_budget == 0
    assert cfg.max_output_tokens == 16000


def test_build_config_relaxes_safety_settings():
    p = _bare_provider("gemini-2.5-flash-lite")
    cfg = p._build_config(16000, 1.0, p.model)
    assert cfg.safety_settings
    assert len(cfg.safety_settings) == 4
    assert all(s.threshold.name == "BLOCK_ONLY_HIGH" for s in cfg.safety_settings)


def test_build_config_leaves_pro_thinking_untouched():
    p = _bare_provider("gemini-2.5-pro")
    cfg = p._build_config(16000, 1.0, p.model)
    assert cfg.thinking_config is None


def test_build_config_disables_thinking_on_flash_fallback():
    # The flash fallback (a 2.5 non-pro model) must also get thinking disabled,
    # even when the provider's primary model differs.
    p = _bare_provider("gemini-2.5-flash-lite")
    cfg = p._build_config(16000, 1.0, "gemini-2.5-flash")
    assert cfg.thinking_config is not None
    assert cfg.thinking_config.thinking_budget == 0


def test_raise_if_truncated_raises_on_max_tokens():
    with pytest.raises(Exception, match="truncated"):
        GeminiProvider._raise_if_truncated(_fake_response("MAX_TOKENS"))


def test_raise_if_truncated_passes_on_normal_stop():
    # STOP / no candidates must not raise.
    GeminiProvider._raise_if_truncated(_fake_response("STOP"))
    GeminiProvider._raise_if_truncated(pytypes.SimpleNamespace(candidates=[]))


def test_describe_empty_response_reports_safety_block():
    feedback = pytypes.SimpleNamespace(
        block_reason="SAFETY", block_reason_message="blocked terms"
    )
    response = pytypes.SimpleNamespace(prompt_feedback=feedback, candidates=[])
    desc = GeminiProvider._describe_empty_response(response)
    assert "prompt blocked: SAFETY" in desc
    assert "blocked terms" in desc


def test_describe_empty_response_reports_candidate_finish_reason():
    candidate = pytypes.SimpleNamespace(finish_reason="RECITATION", safety_ratings=[])
    response = pytypes.SimpleNamespace(prompt_feedback=None, candidates=[candidate])
    desc = GeminiProvider._describe_empty_response(response)
    assert "finish_reason=RECITATION" in desc


def test_describe_empty_response_handles_no_candidates():
    response = pytypes.SimpleNamespace(prompt_feedback=None, candidates=[])
    desc = GeminiProvider._describe_empty_response(response)
    assert "no candidates returned" in desc


def test_generate_falls_back_to_flash_on_persistent_503(monkeypatch):
    # flash-lite exhausts retries on 503 -> generate() should retry on flash.
    p = _bare_provider("gemini-2.5-flash-lite")
    calls = []

    def fake(prompt, config, model):
        calls.append(model)
        if model == "gemini-2.5-flash-lite":
            raise _api_error(503)
        return "ok from flash"

    monkeypatch.setattr(p, "_generate_with_retries", fake)
    out = p.generate([{"role": "user", "content": "hi"}], max_tokens=100)
    assert out == "ok from flash"
    assert calls == ["gemini-2.5-flash-lite", "gemini-2.5-flash"]


def test_generate_does_not_fall_back_on_non_transient_error(monkeypatch):
    # A 400 is not retryable and must not trigger the fallback model.
    p = _bare_provider("gemini-2.5-flash-lite")
    calls = []

    def fake(prompt, config, model):
        calls.append(model)
        raise _api_error(400)

    monkeypatch.setattr(p, "_generate_with_retries", fake)
    with pytest.raises(genai_errors.APIError):
        p.generate([{"role": "user", "content": "hi"}], max_tokens=100)
    assert calls == ["gemini-2.5-flash-lite"]


def test_default_model_is_gemini_4_hydrogen():
    assert GeminiProvider.default_model.fget(None) == "gemini-4-hydrogen"


def test_generate_falls_back_from_hydrogen_to_3_5_flash_lite(monkeypatch):
    p = _bare_provider("gemini-4-hydrogen")
    calls = []

    def fake(prompt, config, model):
        calls.append(model)
        if model == "gemini-4-hydrogen":
            raise _api_error(503)
        return "ok from flash-lite"

    monkeypatch.setattr(p, "_generate_with_retries", fake)
    out = p.generate([{"role": "user", "content": "hi"}], max_tokens=100)
    assert out == "ok from flash-lite"
    assert calls == ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-4-hydrogen"])
def test_build_config_sends_no_thinking_config_to_3x_and_later(model):
    # 3.5 Flash-Lite rejects thinking_budget=0 with 400 INVALID_ARGUMENT.
    p = _bare_provider(model)
    cfg = p._build_config(16000, 1.0, model)
    assert cfg.thinking_config is None


def test_generate_falls_back_from_3_5_flash_lite_to_3_6_flash(monkeypatch):
    p = _bare_provider("gemini-3.5-flash-lite")
    calls = []

    def fake(prompt, config, model):
        calls.append(model)
        if model == "gemini-3.5-flash-lite":
            raise _api_error(503)
        return "ok from 3.6 flash"

    monkeypatch.setattr(p, "_generate_with_retries", fake)
    out = p.generate([{"role": "user", "content": "hi"}], max_tokens=100)
    assert out == "ok from 3.6 flash"
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.6-flash"]


def test_generate_falls_back_on_request_timeout(monkeypatch):
    # A stalled request (no timeout) hung the 2026-12-16 run for hours; a
    # timeout must move straight to the fallback model. Use whichever HTTP
    # library the installed SDK raises from (httpx2 on new SDKs, httpx on old).
    from src.llm_providers import gemini_provider

    timeout_cls = gemini_provider._TIMEOUT_ERRORS[-1]
    p = _bare_provider("gemini-4-hydrogen")
    calls = []

    def fake(prompt, config, model):
        calls.append(model)
        if model == "gemini-4-hydrogen":
            raise timeout_cls("timed out")
        return "ok from flash-lite"

    monkeypatch.setattr(p, "_generate_with_retries", fake)
    out = p.generate([{"role": "user", "content": "hi"}], max_tokens=100)
    assert out == "ok from flash-lite"
    assert calls == ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]


def test_generate_falls_back_on_504_without_retrying():
    # The server reports our own request timeout as 504 DEADLINE_EXCEEDED, which
    # failed the 2026-12-28 run. Goes through the real _generate_with_retries:
    # one call to the stalled model, then the fallback.
    p = _bare_provider("gemini-4-hydrogen")
    calls = []

    def generate_content(model, contents, config):
        calls.append(model)
        if model == "gemini-4-hydrogen":
            raise _api_error(504)
        response = _fake_response("STOP")
        response.text = "ok from flash-lite"
        return response

    p.client = pytypes.SimpleNamespace(
        models=pytypes.SimpleNamespace(generate_content=generate_content)
    )
    out = p.generate([{"role": "user", "content": "hi"}], max_tokens=100)
    assert out == "ok from flash-lite"
    assert calls == ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]


def test_client_has_request_timeout():
    from src.llm_providers import gemini_provider

    p = GeminiProvider(api_key="test-key")
    assert p.client._api_client._http_options.timeout == gemini_provider._REQUEST_TIMEOUT_MS


def test_timeout_errors_cover_the_sdk_http_library():
    # The installed SDK's HTTP library timeout (httpx2 on google-genai 3.x,
    # httpx on older) must be caught, not just the builtin TimeoutError.
    from src.llm_providers import gemini_provider

    assert len(gemini_provider._TIMEOUT_ERRORS) >= 2
