"""Unit tests for Article class."""

from dataclasses import FrozenInstanceError
from datetime import datetime, UTC

import pytest

from tgedr.simplepipe.news.article import Article


@pytest.fixture
def valid_article() -> Article:
    """Provide a valid Article instance with all fields."""
    return Article(
        title="Apple Stock Surges",
        description="AAPL rises on strong quarterly results",
        url="https://example.com/news/apple-surge",
        timestamp=1701388800,
        source="Financial Times",
        ticker="AAPL",
    )


def test_article_id_different_timestamp(valid_article: Article) -> None:
    """Test Article.id differs with different timestamp."""
    article2 = Article(
        title="Apple Stock Surges",
        description="AAPL rises on strong quarterly results",
        url="https://example.com/news/apple-surge",
        timestamp=1701388801,  # Different timestamp
        source="Financial Times",
        ticker="AAPL"
    )
    assert article2.id != valid_article.id


def test_article_id_is_deterministic() -> None:
    """Test Article.id is deterministic and produces same ID for same ticker and timestamp."""
    # Create multiple instances with same ticker and timestamp
    article1 = Article(
        title="Title 1",
        description="Description 1",
        url="https://example1.com",
        timestamp=1701388800,
        source="Source 1",
        ticker="AAPL",
    )
    article2 = Article(
        title="Title 2",
        description="Description 2",
        url="https://example2.com",
        timestamp=1701388800,
        source="Source 2",
        ticker="AAPL",
    )
    article3 = Article(
        title="Title 3",
        description="Description 3",
        url="https://example3.com",
        timestamp=1701388800,
        source="Source 3",
        ticker="AAPL",
    )
    
    # All should have the same ID
    assert article1.id == article2.id
    assert article2.id == article3.id
    assert article1.id == article3.id
    
    # Create article with different ticker
    article4 = Article(
        title="Title 4",
        description="Description 4",
        url="https://example4.com",
        timestamp=1701388800,
        source="Source 4",
        ticker="GOOGL",
    )
    
    # Different ticker should produce different ID
    assert article4.id != article1.id


def test_article_to_pd_df_row(valid_article: Article) -> None:
    """Test converting Article to pandas DataFrame row dictionary."""
    row = valid_article.to_pd_df_row()

    # Verify all fields are present
    assert "id" in row
    assert "ticker" in row
    assert "timestamp" in row
    assert "title" in row
    assert "description" in row
    assert "url" in row
    assert "source" in row

    # Verify values
    assert row["ticker"] == "AAPL"
    assert row["timestamp"] == 1701388800
    assert row["title"] == "Apple Stock Surges"
    assert row["description"] == "AAPL rises on strong quarterly results"
    assert row["url"] == "https://example.com/news/apple-surge"
    assert row["source"] == "Financial Times"
    assert row["id"] == valid_article.id


def test_article_str_representation(valid_article: Article) -> None:
    """Test Article string representation."""
    article_str = str(valid_article)

    # Check key components are present
    assert "Article:" in article_str
    assert valid_article.title in article_str
    assert "ticker: AAPL" in article_str
    assert valid_article.description in article_str
    assert "Financial Times" in article_str


def test_article_str_representation_with_timestamp() -> None:
    """Test Article string representation includes formatted timestamp."""
    # Use a known timestamp: 2023-12-01 00:00:00 UTC
    article = Article(
        title="Test Article",
        description="Test description",
        url="https://example.com",
        timestamp=1701388800,
        source="TestSource",
        ticker="TEST",
    )
    article_str = str(article)

    # Formatted date should appear in string
    assert "2023-12-01" in article_str
    assert "UTC" in article_str


def test_article_equality() -> None:
    """Test Article equality comparison."""
    article1 = Article(
        title="Test",
        description="Desc",
        url="https://example.com",
        timestamp=1701388800,
        source="Test",
        ticker="AAPL",
    )
    article2 = Article(
        title="Test",
        description="Desc",
        url="https://example.com",
        timestamp=1701388800,
        source="Test",
        ticker="AAPL",
    )
    assert article1 == article2


def test_article_inequality_title() -> None:
    """Test Article inequality with different title."""
    article1 = Article(
        title="Title 1",
        description="Desc",
        url="https://example.com",
        timestamp=1701388800,
        source="Test",
        ticker="AAPL",
    )
    article2 = Article(
        title="Title 2",
        description="Desc",
        url="https://example.com",
        timestamp=1701388800,
        source="Test",
        ticker="AAPL",
    )
    assert article1 != article2


def test_article_immutability() -> None:
    """Test Article fields can be modified (not frozen)."""
    article = Article(
        title="Original",
        description="Desc",
        url="https://example.com",
        timestamp=1701388800,
        source="Test",
        ticker="AAPL",
    )

    with pytest.raises(FrozenInstanceError) as exc_info:
        article.title = "Modified"

    assert str(exc_info.value) == "cannot assign to field 'title'"
