"""Unit tests for ArticleFetcher abstract base class."""

from unittest.mock import Mock, patch
import pytest

from tgedr.simplepipe.news.article import Article
from tgedr.simplepipe.news.fetcher import ArticleFetcher


class ConcreteArticleFetcher(ArticleFetcher):
    """Concrete implementation of ArticleFetcher for testing purposes."""

    def get_stock_news(
        self,
        ticker: str,
        start_date: int,
        end_date: int | None = None,
        company_name: str | None = None,
        max_articles: int = 100,
    ) -> list[Article]:
        """Simple mock implementation returning a list of articles."""
        return []


# Abstract base class tests
def test_article_fetcher_cannot_be_instantiated() -> None:
    """Test that ArticleFetcher cannot be instantiated directly."""
    with pytest.raises(TypeError):
        ArticleFetcher()  # type: ignore


def test_concrete_fetcher_can_be_instantiated() -> None:
    """Test that concrete implementation of ArticleFetcher can be instantiated."""
    fetcher = ConcreteArticleFetcher()
    assert isinstance(fetcher, ArticleFetcher)


def test_get_stock_news_not_implemented_on_abstract_base() -> None:
    """Test that get_stock_news raises NotImplementedError when called on abstract base."""
    with pytest.raises(NotImplementedError):
        ArticleFetcher.get_stock_news(None, "AAPL", 1701388800)  # type: ignore
