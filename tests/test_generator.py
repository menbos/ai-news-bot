"""Tests for NewsGenerator pure helpers (provider not constructed)."""
import json

import pytest

from src.news.generator import NewsGenerator, CATEGORY_ORDER


def _bare_generator() -> NewsGenerator:
    # Bypass __init__ so we don't need an API key / provider.
    return NewsGenerator.__new__(NewsGenerator)


def test_match_category_exact_and_partial():
    g = _bare_generator()
    assert g._match_category("Policy & Regulation") == "Policy & Regulation"
    assert g._match_category("large language models") == "Large Language Models & Foundation Models"
    # Unknown category falls back to the raw string
    assert g._match_category("Quantum Widgets") == "Quantum Widgets"


def test_extract_json_array_handles_code_fences():
    g = _bare_generator()
    assert g._extract_json_array('```json\n["A", "B"]\n```') == ["A", "B"]
    assert g._extract_json_array('noise before ["X"] noise after') == ["X"]
    assert g._extract_json_array("not json at all") is None


def test_parse_stage2_items_returns_parsed_array():
    g = _bare_generator()
    items = g._parse_stage2_items('[{"headline": "A"}, {"headline": "B"}]')
    assert [i["headline"] for i in items] == ["A", "B"]


def test_parse_stage2_items_raises_on_truncated_json():
    g = _bare_generator()
    # Truncated array (no closing ']') must NOT fall back to raw text — it must
    # raise so the run fails instead of emailing a raw JSON dict.
    truncated = '[{"headline": "A", "summary": "incomplete'
    with pytest.raises(ValueError):
        g._parse_stage2_items(truncated)


_GOOD = "A full analytical summary sentence. Another sentence about why it matters."


def test_check_summaries_rejects_mostly_headline_only_response():
    g = _bare_generator()
    # 2026-12-14 failure: Gemini returned 19 items, only one with a summary.
    items = [{"headline": f"Story {i}", "summary": ""} for i in range(18)]
    items.append({"headline": "Story 18", "summary": _GOOD})
    with pytest.raises(ValueError, match="18/19 items without a summary"):
        g._check_summaries(items)


def test_check_summaries_drops_a_few_missing_and_keeps_the_rest():
    g = _bare_generator()
    items = [{"headline": f"Story {i}", "summary": _GOOD} for i in range(9)]
    items.append({"headline": "Bare", "summary": "  "})  # 1/10 is within tolerance
    kept = g._check_summaries(items)
    assert [i["headline"] for i in kept] == [f"Story {i}" for i in range(9)]


def test_check_summaries_treats_missing_key_and_stub_as_missing():
    g = _bare_generator()
    items = [{"headline": "No key"}, {"headline": "Stub", "summary": "TBD"}]
    with pytest.raises(ValueError):
        g._check_summaries(items)


class _ScriptedProvider:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, messages, max_tokens):
        self.calls += 1
        return self.responses.pop(0)


_BAD = json.dumps([{"headline": "A", "summary": ""}, {"headline": "B"}])
_OK = json.dumps([{"headline": "A", "summary": _GOOD}, {"headline": "B", "summary": _GOOD}])


def test_stage2_retries_once_when_summaries_missing():
    g = _bare_generator()
    g.provider = _ScriptedProvider(_BAD, _OK)
    items = g._generate_stage2_items([], 1000)
    assert g.provider.calls == 2
    assert [i["headline"] for i in items] == ["A", "B"]


def test_stage2_fails_after_repeated_missing_summaries():
    g = _bare_generator()
    g.provider = _ScriptedProvider(_BAD, _BAD)
    with pytest.raises(ValueError, match="without a summary"):
        g._generate_stage2_items([], 1000)
    assert g.provider.calls == 2


def test_deduplicate_items_keeps_longer_summary():
    g = _bare_generator()
    items = [
        {"headline": "OpenAI ships GPT-6 model", "summary": "short"},
        {"headline": "OpenAI ships GPT-6 model today", "summary": "a much longer and richer summary"},
        {"headline": "Unrelated robotics breakthrough story", "summary": "x"},
    ]
    kept = g._deduplicate_items(items)
    assert len(kept) == 2
    gpt = [k for k in kept if "GPT-6" in k["headline"]][0]
    assert gpt["summary"] == "a much longer and richer summary"


def test_format_news_with_ids_marks_covered_and_tier():
    g = _bare_generator()
    news = [
        {"title": "Primary scoop", "source": "OpenAI Blog", "tier": 1,
         "description": "d", "link": "u1", "published": "", "already_covered": True},
        {"title": "Media take", "source": "TechCrunch AI", "tier": 4,
         "description": "d", "link": "u2", "published": ""},
    ]
    text, items = g._format_news_with_ids(news)
    assert set(items) == {"INT-1", "INT-2"}
    assert "[COVERED]" in text
    assert "Primary/Official" in text and "Tech Media" in text


def test_category_order_is_unique():
    assert len(CATEGORY_ORDER) == len(set(CATEGORY_ORDER))


def test_is_headline_only_detects_google_news_title_echo():
    # Real Google News shape: description is the headline plus the outlet name.
    item = {
        "title": "Trump, Xi agreed that military AI decisions should involve humans, Bessent says - Reuters",
        "description": "Trump, Xi agreed that military AI decisions should involve humans, Bessent says  Reuters",
        "publisher": "Reuters",
        "source": "Reuters (via Google News)",
    }
    assert NewsGenerator._is_headline_only(item)
    assert NewsGenerator._is_headline_only({"title": "Some headline", "description": ""})


def test_is_headline_only_false_for_real_article_text():
    item = {
        "title": "OpenAI ships GPT-6",
        "description": "The new model doubles context length to two million tokens, cuts "
                       "API prices by forty percent, and is rolling out to enterprise customers first.",
        "source": "OpenAI Blog",
    }
    assert not NewsGenerator._is_headline_only(item)


def test_format_selected_news_tags_headline_only_items():
    g = _bare_generator()
    news_items = {
        "INT-1": {"title": "Big headline - CNN", "description": "Big headline  CNN",
                  "publisher": "CNN", "source": "CNN (via Google News)", "link": "u1", "published": ""},
        "INT-2": {"title": "Model launch", "source": "Vendor Blog", "link": "u2", "published": "",
                  "description": "A detailed paragraph describing benchmarks, pricing, availability "
                                 "regions, and the release timeline for developers."},
    }
    text = g._format_selected_news(["INT-1", "INT-2"], news_items)
    assert "### [INT-1] [HEADLINE ONLY] Big headline - CNN" in text
    assert "only the headline above is known" in text
    assert "### [INT-2] Model launch" in text
    assert "A detailed paragraph" in text


def test_build_stage2_prompt_fills_date_and_facts():
    template = "Date: {today}\nFacts:\n{current_facts}\n{count} items:\n{selected_news}\n[{\"k\": 1}]"
    prompt = NewsGenerator._build_stage2_prompt(
        template, count=2, selected_news="NEWS", current_facts=["Fact A", "Fact B"],
        today="November 21, 2026",
    )
    assert "Date: November 21, 2026" in prompt
    assert "- Fact A\n- Fact B" in prompt
    assert "2 items:\nNEWS" in prompt
    assert '[{"k": 1}]' in prompt  # literal JSON braces survive


def test_build_stage2_prompt_prepends_context_when_template_lacks_today():
    prompt = NewsGenerator._build_stage2_prompt(
        "Summarize {count}: {selected_news}", count=1, selected_news="NEWS",
        current_facts=[], today="November 21, 2026",
    )
    assert prompt.startswith("Today's date is November 21, 2026.")
    assert "- (none provided)" in prompt
    assert prompt.endswith("Summarize 1: NEWS")
    assert "{" not in prompt


def test_shipped_stage2_template_uses_date_and_facts_placeholders():
    from src.config import Config
    config = Config("config.yaml")
    assert "{today}" in config.stage2_prompt_template
    assert "{current_facts}" in config.stage2_prompt_template
    assert any("President" in fact for fact in config.current_facts)
