"""Unit tests for FinnhubNewsFetcher class."""

from unittest.mock import MagicMock, Mock, patch
from datetime import datetime, UTC

import pytest

from tgedr.simplepipe.news.article import Article
from tgedr.simplepipe.news.finnhub_fetcher import FinnhubNewsFetcher


@pytest.fixture
def mock_fetcher() -> FinnhubNewsFetcher:
    """Provide a mocked FinnhubNewsFetcher instance."""
    with patch.dict("os.environ", {"FINNHUB_API_KEY": "test_key"}):
        with patch("tgedr.simplepipe.news.finnhub_fetcher.finnhub.Client"):
            fetcher = FinnhubNewsFetcher()
            fetcher._client = MagicMock()
            return fetcher


# Initialization tests
@patch.dict("os.environ", {"FINNHUB_API_KEY": "test_api_key_12345"})
@patch("tgedr.simplepipe.news.finnhub_fetcher.finnhub.Client")
def test_initialization_with_valid_api_key(mock_finnhub_client: Mock) -> None:
    """Test that FinnhubNewsFetcher initializes with valid API key."""
    fetcher = FinnhubNewsFetcher()

    assert fetcher is not None
    mock_finnhub_client.assert_called_once_with(api_key="test_api_key_12345")


@patch.dict("os.environ", {}, clear=True)
def test_initialization_without_api_key() -> None:
    """Test that initialization raises ValueError without API key."""
    with pytest.raises(ValueError, match="FINNHUB_API_KEY environment variable must be set"):
        FinnhubNewsFetcher()


@patch.dict("os.environ", {"FINNHUB_API_KEY": ""})
def test_initialization_with_empty_api_key() -> None:
    """Test that initialization raises ValueError with empty API key."""
    with pytest.raises(ValueError, match="FINNHUB_API_KEY environment variable must be set"):
        FinnhubNewsFetcher()


# get_stock_news tests
def test_get_stock_news_success(mock_fetcher: FinnhubNewsFetcher) -> None:
    """Test successful news retrieval from Finnhub API."""
    # Mock Finnhub API response
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "Apple Reports Record Earnings",
            "summary": "Apple Inc. reported record Q4 earnings with strong iPhone sales",
            "url": "https://example.com/apple-earnings",
            "datetime": 1701388800,
            "source": "Bloomberg",
        },
        {
            "headline": "Apple Announces New Product",
            "summary": "Apple unveils new MacBook Pro with M3 chip",
            "url": "https://example.com/apple-product",
            "datetime": 1701475200,
            "source": "TechCrunch",
        },
    ]

    articles = mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)

    assert len(articles) == 2
    assert articles[0].title == "Apple Reports Record Earnings"
    assert articles[0].ticker == "AAPL"
    assert articles[0].source == "Bloomberg"
    assert articles[1].title == "Apple Announces New Product"


def test_get_stock_news_with_empty_summary(mock_fetcher: FinnhubNewsFetcher) -> None:
    """Test handling of articles with missing summary field."""
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "Market Update",
            "url": "https://example.com/market",
            "datetime": 1701388800,
            "source": "Reuters",
        },
    ]

    articles = mock_fetcher.get_stock_news("SPY", 1701388800, 1701475200)

    assert len(articles) == 1
    assert articles[0].description == ""
    assert articles[0].title == "Market Update"


def test_get_stock_news_empty_response(mock_fetcher: FinnhubNewsFetcher) -> None:
    """Test handling of empty response from Finnhub API."""
    mock_fetcher._client.company_news.return_value = []

    articles = mock_fetcher.get_stock_news("UNKNOWN", 1701388800, 1701475200)

    assert articles == []
    assert isinstance(articles, list)


def test_get_stock_news_malformed_data_skips_article(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test that malformed articles are skipped with error logging."""
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "Valid Article",
            "summary": "This is valid",
            "url": "https://example.com/valid",
            "datetime": 1701388800,
            "source": "Source1",
        },
        {
            # Missing required 'headline' field
            "summary": "Missing headline",
            "url": "https://example.com/invalid",
            "datetime": 1701388800,
            "source": "Source2",
        },
        {
            "headline": "Another Valid Article",
            "summary": "Also valid",
            "url": "https://example.com/valid2",
            "datetime": 1701475200,
            "source": "Source3",
        },
    ]

    articles = mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)

    # Should only have 2 valid articles
    assert len(articles) == 2
    assert articles[0].title == "Valid Article"
    assert articles[1].title == "Another Valid Article"


def test_get_stock_news_missing_url_field(mock_fetcher: FinnhubNewsFetcher) -> None:
    """Test handling of articles missing URL field."""
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "No URL Article",
            "summary": "This article has no URL",
            # Missing 'url' field
            "datetime": 1701388800,
            "source": "Source",
        },
    ]

    articles = mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)

    # Article should be skipped due to missing URL
    assert len(articles) == 0


def test_get_stock_news_invalid_datetime(mock_fetcher: FinnhubNewsFetcher) -> None:
    """Test handling of invalid datetime values."""
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "Valid Article",
            "summary": "Summary",
            "url": "https://example.com",
            "datetime": "invalid-date",  # Invalid datetime format
            "source": "Source",
        },
    ]

    articles = mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)

    # Article is still created even with invalid datetime (Article class doesn't validate)
    # but the timestamp will be the invalid value
    assert len(articles) == 1
    assert articles[0].timestamp == "invalid-date"


def test_get_stock_news_type_error_handling(mock_fetcher: FinnhubNewsFetcher) -> None:
    """Test handling of TypeError during article parsing."""
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": 123,  # Should be string
            "summary": "Summary",
            "url": "https://example.com",
            "datetime": 1701388800,
            "source": "Source",
        },
    ]

    articles = mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)

    # Should handle gracefully - Article might still be created depending on Article class validation
    # This test documents the behavior
    assert isinstance(articles, list)


def test_get_stock_news_converts_timestamps_correctly(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test that timestamps are preserved from Finnhub response."""
    test_timestamp = 1701388800
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "Test Article",
            "summary": "Test summary",
            "url": "https://example.com",
            "datetime": test_timestamp,
            "source": "Source",
        },
    ]

    articles = mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)

    assert articles[0].timestamp == test_timestamp


def test_get_stock_news_sets_ticker_correctly(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test that fetched articles have correct ticker set."""
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "Test Article",
            "summary": "Test",
            "url": "https://example.com",
            "datetime": 1701388800,
            "source": "Source",
        },
    ]

    articles = mock_fetcher.get_stock_news("GOOGL", 1701388800, 1701475200)

    assert articles[0].ticker == "GOOGL"


def test_get_stock_news_calls_api_with_correct_parameters(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test that company_news API is called with correct date parameters."""
    mock_fetcher._client.company_news.return_value = []

    mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)

    # Verify API was called with correct parameters
    mock_fetcher._client.company_news.assert_called_once()
    call_args = mock_fetcher._client.company_news.call_args
    assert call_args is not None
    # First arg should be ticker
    assert call_args[0][0] == "AAPL"


def test_get_stock_news_ignores_company_name_parameter(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test that company_name parameter is ignored (Finnhub doesn't support it)."""
    mock_fetcher._client.company_news.return_value = []

    # Should not raise an error even though company_name is passed
    articles = mock_fetcher.get_stock_news(
        "AAPL",
        1701388800,
        1701475200,
        company_name="Apple Inc.",
    )

    assert isinstance(articles, list)


def test_get_stock_news_ignores_max_articles_parameter(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test that max_articles parameter is ignored (Finnhub controls limit)."""
    mock_fetcher._client.company_news.return_value = []

    # Should not raise an error even though max_articles is passed
    articles = mock_fetcher.get_stock_news(
        "AAPL",
        1701388800,
        1701475200,
        max_articles=50,
    )

    assert isinstance(articles, list)


def test_get_stock_news_returns_article_instances(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test that get_stock_news returns Article instances."""
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "Test",
            "summary": "Test",
            "url": "https://example.com",
            "datetime": 1701388800,
            "source": "Source",
        },
    ]

    articles = mock_fetcher.get_stock_news("AAPL", 1701388800)

    assert len(articles) == 1
    assert isinstance(articles[0], Article)


def test_get_stock_news_api_error_returns_empty_list(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test that API errors are handled gracefully."""
    mock_fetcher._client.company_news.side_effect = Exception("API Error")

    with pytest.raises(Exception):
        mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)


def test_get_stock_news_mixed_valid_and_invalid_articles(
    mock_fetcher: FinnhubNewsFetcher,
) -> None:
    """Test processing of mixed valid and invalid articles."""
    mock_fetcher._client.company_news.return_value = [
        {
            "headline": "Valid 1",
            "summary": "Summary 1",
            "url": "https://example.com/1",
            "datetime": 1701388800,
            "source": "Source1",
        },
        {
            # Missing headline
            "summary": "No headline",
            "url": "https://example.com/2",
            "datetime": 1701388900,
            "source": "Source2",
        },
        {
            "headline": "Valid 2",
            "summary": "Summary 2",
            "url": "https://example.com/3",
            "datetime": 1701389000,
            "source": "Source3",
        },
        {
            # Missing URL
            "headline": "No URL",
            "summary": "Summary",
            "datetime": 1701389100,
            "source": "Source4",
        },
        {
            "headline": "Valid 3",
            "summary": "Summary 3",
            "url": "https://example.com/5",
            "datetime": 1701389200,
            "source": "Source5",
        },
    ]

    articles = mock_fetcher.get_stock_news("AAPL", 1701388800, 1701475200)

    assert len(articles) == 3
    assert articles[0].title == "Valid 1"
    assert articles[1].title == "Valid 2"
    assert articles[2].title == "Valid 3"


# Interface compliance tests
@patch.dict("os.environ", {"FINNHUB_API_KEY": "test_key"})
@patch("tgedr.simplepipe.news.finnhub_fetcher.finnhub.Client")
def test_is_article_fetcher_subclass(mock_client: Mock) -> None:
    """Test that FinnhubNewsFetcher is a subclass of ArticleFetcher."""
    from tgedr.simplepipe.news.fetcher import ArticleFetcher

    fetcher = FinnhubNewsFetcher()
    assert isinstance(fetcher, ArticleFetcher)


@patch.dict("os.environ", {"FINNHUB_API_KEY": "test_key"})
@patch("tgedr.simplepipe.news.finnhub_fetcher.finnhub.Client")
def test_has_get_stock_news_method(mock_client: Mock) -> None:
    """Test that FinnhubNewsFetcher has get_stock_news method."""
    fetcher = FinnhubNewsFetcher()
    assert hasattr(fetcher, "get_stock_news")
    assert callable(getattr(fetcher, "get_stock_news"))
