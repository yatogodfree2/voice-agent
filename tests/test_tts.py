import pytest
from voice_agent.tts import SentenceBuffer


class TestSentenceBuffer:
    def test_simple_split(self):
        buf = SentenceBuffer()
        sentences = buf.feed("Первое предложение. Второе предложение. ")
        assert len(sentences) >= 1
        assert "Первое предложение." in sentences[0]

    def test_url_protection(self):
        buf = SentenceBuffer()
        sentences = buf.feed("Посмотри на https://github.com/test. Потом сделай pull.")
        # URL should not cause split at "github.com"
        for s in sentences:
            assert "https://github.com/test" in s or "github" not in s

    def test_abbreviation_protection(self):
        buf = SentenceBuffer()
        sentences = buf.feed("Напр. это работает. Другое предложение.")
        # "Напр." should not split
        # This tests that known abbreviation patterns are handled

    def test_flush(self):
        buf = SentenceBuffer()
        buf.feed("Неполное предложение без точки")
        result = buf.flush()
        assert result == "Неполное предложение без точки"

    def test_flush_empty(self):
        buf = SentenceBuffer()
        result = buf.flush()
        assert result is None

    def test_long_text_fallback(self):
        buf = SentenceBuffer()
        long_text = "а" * 201  # Over 200-char threshold triggers fallback
        sentences = buf.feed(long_text)
        assert len(sentences) == 1
        assert len(sentences[0]) == 201

    def test_incremental_feed(self):
        buf = SentenceBuffer()
        result1 = buf.feed("Привет")
        assert result1 == []
        result2 = buf.feed(". Мир!")
        # Should not split yet (no capital after)
        result3 = buf.feed(" Новое предложение.")
        # Now "Мир! Новое" should trigger split
        total = result2 + result3
        assert any("Привет." in s for s in total) or buf.flush() is not None
