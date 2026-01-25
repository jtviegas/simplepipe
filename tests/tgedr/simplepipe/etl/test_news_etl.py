"""Unit tests for NewsEtl class."""

from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, UTC
import pandas as pd
import pytest

from tgedr.simplepipe.news.article import Article
from tgedr.simplepipe.etl.news_etl import NewsEtl


@pytest.fixture
def sample_articles() -> list[Article]:
    """Provide sample articles for testing."""
    return [
        Article(
            title="Apple Reports Strong Q4",
            description="Apple Inc. reported record earnings",
            url="https://example.com/apple-earnings",
            timestamp=1701388800,
            source="Bloomberg",
            ticker="AAPL",
        ),
        Article(
            title="Apple Launches New Product",
            description="Apple unveils new MacBook Pro",
            url="https://example.com/apple-product",
            timestamp=1701475200,
            source="TechCrunch",
            ticker="AAPL",
        ),
        Article(
            title="Google AI Breakthrough",
            description="Google announces new AI technology",
            url="https://example.com/google-ai",
            timestamp=1701388900,
            source="Reuters",
            ticker="GOOGL",
        ),
    ]


@pytest.fixture
def mock_fetcher(sample_articles: list[Article]) -> Mock:
    """Provide a mocked ArticleFetcher."""
    fetcher = Mock()
    # Return articles based on ticker
    def get_news_side_effect(ticker, start_date, end_date):
        return [a for a in sample_articles if a.ticker == ticker]
    
    fetcher.get_stock_news.side_effect = get_news_side_effect
    return fetcher


@pytest.fixture
def mock_store() -> Mock:
    """Provide a mocked ParquetStore."""
    store = Mock()
    store.save.return_value = None
    return store


# Extract tests
@patch("tgedr.simplepipe.etl.news_etl.datetime")
@patch("tgedr.simplepipe.etl.news_etl.ArticleFetcher.get_default_instance")
def test_extract_single_ticker(
    mock_fetcher_class: Mock,
    mock_datetime: Mock,
    sample_articles: list[Article],
) -> None:
    """Test extracting news for a single ticker."""
    # Setup mocks
    mock_now = Mock()
    mock_now.timestamp.return_value = 1701475200
    mock_datetime.now.return_value = mock_now
    mock_datetime.UTC = UTC
    
    mock_fetcher_instance = Mock()
    mock_fetcher_instance.get_stock_news.return_value = [a for a in sample_articles if a.ticker == "AAPL"]
    mock_fetcher_class.return_value = mock_fetcher_instance
    
    # Execute
    etl = NewsEtl({"tickers": "AAPL"})
    etl.extract()
    
    # Verify
    assert len(etl._data) == 2
    assert all(article.ticker == "AAPL" for article in etl._data)
    mock_fetcher_instance.get_stock_news.assert_called_once_with(
        "AAPL",
        1701475200 - 86400,
        1701475200
    )


@patch("tgedr.simplepipe.etl.news_etl.datetime")
@patch("tgedr.simplepipe.etl.news_etl.ArticleFetcher.get_default_instance")
def test_extract_multiple_tickers(
    mock_fetcher_class: Mock,
    mock_datetime: Mock,
    sample_articles: list[Article],
) -> None:
    """Test extracting news for multiple tickers."""
    # Setup mocks
    mock_now = Mock()
    mock_now.timestamp.return_value = 1701475200
    mock_datetime.now.return_value = mock_now
    mock_datetime.UTC = UTC
    
    mock_fetcher_instance = Mock()
    def get_news_side_effect(ticker, start_date, end_date):
        return [a for a in sample_articles if a.ticker == ticker]
    mock_fetcher_instance.get_stock_news.side_effect = get_news_side_effect
    mock_fetcher_class.return_value = mock_fetcher_instance
    
    # Execute
    etl = NewsEtl({"tickers": "AAPL,GOOGL"})
    etl.extract()
    
    # Verify
    assert len(etl._data) == 3
    assert mock_fetcher_instance.get_stock_news.call_count == 2
    tickers_called = [call[0][0] for call in mock_fetcher_instance.get_stock_news.call_args_list]
    assert "AAPL" in tickers_called
    assert "GOOGL" in tickers_called


@patch("tgedr.simplepipe.etl.news_etl.datetime")
@patch("tgedr.simplepipe.etl.news_etl.ArticleFetcher.get_default_instance")
def test_extract_with_whitespace_in_tickers(
    mock_fetcher_class: Mock,
    mock_datetime: Mock,
) -> None:
    """Test that ticker list handles whitespace properly."""
    # Setup mocks
    mock_now = Mock()
    mock_now.timestamp.return_value = 1701475200
    mock_datetime.now.return_value = mock_now
    mock_datetime.UTC = UTC
    
    mock_fetcher_instance = Mock()
    mock_fetcher_instance.get_stock_news.return_value = []
    mock_fetcher_class.return_value = mock_fetcher_instance
    
    # Execute
    etl = NewsEtl({"tickers": " AAPL , GOOGL , MSFT "})
    etl.extract()
    
    # Verify - whitespace should be stripped
    calls = mock_fetcher_instance.get_stock_news.call_args_list
    assert len(calls) == 3
    assert calls[0][0][0] == "AAPL"
    assert calls[1][0][0] == "GOOGL"
    assert calls[2][0][0] == "MSFT"


@patch("tgedr.simplepipe.etl.news_etl.datetime")
@patch("tgedr.simplepipe.etl.news_etl.ArticleFetcher.get_default_instance")
def test_extract_uses_24_hour_time_window(
    mock_fetcher_class: Mock,
    mock_datetime: Mock,
) -> None:
    """Test that extract uses 24-hour (86400 seconds) time window."""
    # Setup mocks
    mock_now = Mock()
    current_timestamp = 1701475200
    mock_now.timestamp.return_value = current_timestamp
    mock_datetime.now.return_value = mock_now
    mock_datetime.UTC = UTC
    
    mock_fetcher_instance = Mock()
    mock_fetcher_instance.get_stock_news.return_value = []
    mock_fetcher_class.return_value = mock_fetcher_instance
    
    # Execute
    etl = NewsEtl({"tickers": "AAPL"})
    etl.extract()
    
    # Verify time window is exactly 24 hours (86400 seconds)
    call_args = mock_fetcher_instance.get_stock_news.call_args[0]
    assert call_args[1] == current_timestamp - 86400  # start_date
    assert call_args[2] == current_timestamp  # end_date


@patch("tgedr.simplepipe.etl.news_etl.datetime")
@patch("tgedr.simplepipe.etl.news_etl.ArticleFetcher.get_default_instance")
def test_extract_with_empty_ticker(
    mock_fetcher_class: Mock,
    mock_datetime: Mock,
) -> None:
    """Test extracting with empty ticker string."""
    # Setup mocks
    mock_now = Mock()
    mock_now.timestamp.return_value = 1701475200
    mock_datetime.now.return_value = mock_now
    mock_datetime.UTC = UTC
    
    mock_fetcher_instance = Mock()
    mock_fetcher_instance.get_stock_news.return_value = []
    mock_fetcher_class.return_value = mock_fetcher_instance
    
    # Execute
    etl = NewsEtl({"tickers": ""})
    etl.extract()
    
    # Verify - should attempt to fetch with empty string
    assert mock_fetcher_instance.get_stock_news.call_count == 1
    assert mock_fetcher_instance.get_stock_news.call_args[0][0] == ""


# Transform tests
def test_transform_converts_articles_to_dataframe(sample_articles: list[Article]) -> None:
    """Test that transform converts Article objects to DataFrame."""
    etl = NewsEtl()
    etl._data = sample_articles
    
    # Execute
    etl.transform()
    
    # Verify
    assert isinstance(etl._result, pd.DataFrame)
    assert len(etl._result) == 3
    assert list(etl._result.columns) == ["id", "ticker", "timestamp", "title", "description", "url", "source"]


def test_transform_preserves_article_data(sample_articles: list[Article]) -> None:
    """Test that transform preserves all article data correctly."""
    etl = NewsEtl()
    etl._data = sample_articles[:1]  # Use first article
    
    # Execute
    etl.transform()
    
    # Verify article data
    row = etl._result.iloc[0]
    article = sample_articles[0]
    assert row["title"] == article.title
    assert row["description"] == article.description
    assert row["url"] == article.url
    assert row["timestamp"] == article.timestamp
    assert row["source"] == article.source
    assert row["ticker"] == article.ticker


def test_transform_with_empty_data() -> None:
    """Test transform with no articles extracted."""
    etl = NewsEtl()
    etl._data = []
    
    # Execute
    etl.transform()
    
    # Verify empty DataFrame
    assert isinstance(etl._result, pd.DataFrame)
    assert len(etl._result) == 0


def test_transform_includes_article_ids(sample_articles: list[Article]) -> None:
    """Test that transform includes generated article IDs."""
    etl = NewsEtl()
    etl._data = sample_articles
    
    # Execute
    etl.transform()
    
    # Verify IDs are present and match
    for i, article in enumerate(sample_articles):
        assert etl._result.iloc[i]["id"] == article.id


# Load tests
@patch("tgedr.simplepipe.etl.news_etl.Store.get_default_instance")
def test_load_saves_to_parquet_store(mock_get_store: Mock) -> None:
    """Test that load saves DataFrame to ParquetStore and returns temp path."""
    mock_store = Mock()
    mock_get_store.return_value = mock_store
    
    etl = NewsEtl()
    etl._result = pd.DataFrame({
        "id": [1, 2],
        "ticker": ["AAPL", "GOOGL"],
        "timestamp": [1701388800, 1701388900],
        "title": ["Title 1", "Title 2"],
        "description": ["Desc 1", "Desc 2"],
        "url": ["http://url1.com", "http://url2.com"],
        "source": ["Source1", "Source2"],
    })
    
    # Execute
    result_path = etl.load()
    
    # Verify return value
    assert isinstance(result_path, str)
    assert result_path.startswith("/tmp/news_etl_")
    
    # Verify store.save was called
    mock_store.save.assert_called_once()
    call_args = mock_store.save.call_args
    
    # Verify DataFrame was passed
    pd.testing.assert_frame_equal(call_args[0][0], etl._result)
    
    # Verify output path matches returned path
    assert call_args[0][1] == result_path
    
    # Verify partition fields
    assert call_args[1]["partition_fields"] == ["ticker"]
    
    # Verify append mode
    assert call_args[1]["append"] is True


@patch("tgedr.simplepipe.store.store.Store.get_default_instance")
def test_load_partitions_by_ticker(mock_get_store: Mock) -> None:
    """Test that load uses ticker as partition field."""
    mock_store = Mock()
    mock_get_store.return_value = mock_store
    
    etl = NewsEtl()
    etl._result = pd.DataFrame({"ticker": ["AAPL"]})
    
    # Execute
    result_path = etl.load()
    
    # Verify partitioning
    assert mock_store.save.call_args[1]["partition_fields"] == ["ticker"]
    # Verify return value
    assert isinstance(result_path, str)


@patch("tgedr.simplepipe.store.store.Store.get_default_instance")
def test_load_uses_append_mode(mock_get_store: Mock) -> None:
    """Test that load uses append mode for incremental updates."""
    mock_store = Mock()
    mock_get_store.return_value = mock_store
    
    etl = NewsEtl()
    etl._result = pd.DataFrame({"ticker": ["AAPL"]})
    
    # Execute
    result_path = etl.load()
    
    # Verify append mode
    assert mock_store.save.call_args[1]["append"] is True
    # Verify return value
    assert isinstance(result_path, str)


# Integration tests
@patch("tgedr.simplepipe.store.store.Store.get_default_instance")
@patch("tgedr.simplepipe.etl.news_etl.datetime")
@patch("tgedr.simplepipe.etl.news_etl.ArticleFetcher.get_default_instance")
def test_newseetl_run_workflow(
    mock_fetcher_class: Mock,
    mock_datetime: Mock,
    mock_get_store: Mock,
    sample_articles: list[Article],
) -> None:
    """Test complete ETL workflow via run method."""
    # Setup mocks
    mock_now = Mock()
    mock_now.timestamp.return_value = 1701475200
    mock_datetime.now.return_value = mock_now
    mock_datetime.UTC = UTC
    
    mock_fetcher_instance = Mock()
    mock_fetcher_instance.get_stock_news.return_value = sample_articles[:2]  # AAPL articles
    mock_fetcher_class.return_value = mock_fetcher_instance
    
    mock_store = Mock()
    mock_get_store.return_value = mock_store
    
    # Execute full ETL via run (inherited from Etl base class)
    etl = NewsEtl({"tickers": "AAPL"})
    etl.extract()
    etl.transform()
    result_path = etl.load()
    
    # Verify workflow
    assert len(etl._data) == 2
    assert isinstance(etl._result, pd.DataFrame)
    assert len(etl._result) == 2
    assert isinstance(result_path, str)
    assert result_path.startswith("/tmp/news_etl_")
    mock_store.save.assert_called_once()


# Configuration tests
def test_newseetl_initialization_with_config() -> None:
    """Test NewsEtl can be initialized with configuration."""
    config = {"log_level": "DEBUG", "some_param": "value"}
    etl = NewsEtl(configuration=config)
    
    assert etl._configuration == config


def test_newseetl_initialization_without_config() -> None:
    """Test NewsEtl can be initialized without configuration."""
    etl = NewsEtl()
    
    assert etl._configuration is None
    assert etl._data == []
    assert etl._result is None


# Inheritance tests
def test_newseetl_inherits_from_etl() -> None:
    """Test that NewsEtl properly inherits from Etl base class."""
    from tgedr.simplepipe.etl.etl import Etl
    
    etl = NewsEtl()
    assert isinstance(etl, Etl)


def test_newseetl_has_required_etl_methods() -> None:
    """Test that NewsEtl implements required ETL methods."""
    etl = NewsEtl()
    
    assert hasattr(etl, "extract")
    assert callable(etl.extract)
    assert hasattr(etl, "transform")
    assert callable(etl.transform)
    assert hasattr(etl, "load")
    assert callable(etl.load)
    assert hasattr(etl, "run")
    assert callable(etl.run)
