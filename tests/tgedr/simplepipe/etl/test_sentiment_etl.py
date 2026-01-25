"""Unit tests for SentimentEtl class."""

from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import pytest

from tgedr.simplepipe.etl.sentiment_etl import SentimentEtl


@pytest.fixture
def sample_input_data() -> pd.DataFrame:
    """Provide sample input DataFrame for testing."""
    return pd.DataFrame({
        "ticker": ["AAPL", "AAPL", "GOOGL"],
        "title": ["Apple Reports Strong Q4", "Apple Launches New Product", "Google AI Breakthrough"],
        "description": [
            "Apple Inc. reported record earnings",
            "Apple unveils new MacBook Pro",
            "Google announces new AI technology"
        ],
        "url": [
            "https://example.com/apple-earnings",
            "https://example.com/apple-product",
            "https://example.com/google-ai"
        ],
        "timestamp": [1701388800, 1701475200, 1701388900],
        "source": ["Bloomberg", "TechCrunch", "Reuters"]
    })


@pytest.fixture
def sample_sentiment_results() -> list[dict]:
    """Provide sample sentiment analysis results."""
    return [
        {"label": "POSITIVE", "score": 0.9998},
        {"label": "POSITIVE", "score": 0.9995},
        {"label": "POSITIVE", "score": 0.9992}
    ]


# Extract tests
@patch("tgedr.simplepipe.etl.sentiment_etl.Store.get_default_instance")
def test_extract_loads_data_from_store(mock_get_store: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test that extract loads data from Store."""
    mock_store = Mock()
    mock_store.get.return_value = sample_input_data
    mock_get_store.return_value = mock_store
    
    # Execute
    etl = SentimentEtl({"new_data_url": "/path/to/news_data"})
    etl.extract()
    
    # Verify
    mock_store.get.assert_called_once_with("/path/to/news_data")
    pd.testing.assert_frame_equal(etl._data, sample_input_data)


@patch("tgedr.simplepipe.etl.sentiment_etl.Store.get_default_instance")
def test_extract_with_different_paths(mock_get_store: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test extract with different data paths."""
    mock_store = Mock()
    mock_store.get.return_value = sample_input_data
    mock_get_store.return_value = mock_store
    
    # Execute
    etl = SentimentEtl({"new_data_url": "/custom/path/to/data"})
    etl.extract()
    
    # Verify
    mock_store.get.assert_called_once_with("/custom/path/to/data")


@patch("tgedr.simplepipe.etl.sentiment_etl.Store.get_default_instance")
def test_extract_with_empty_dataframe(mock_get_store: Mock) -> None:
    """Test extract with empty DataFrame."""
    mock_store = Mock()
    empty_df = pd.DataFrame()
    mock_store.get.return_value = empty_df
    mock_get_store.return_value = mock_store
    
    # Execute
    etl = SentimentEtl({"new_data_url": "/path/to/empty_data"})
    etl.extract()
    
    # Verify
    assert len(etl._data) == 0


# Transform tests
@patch("tgedr.simplepipe.etl.sentiment_etl.pipeline")
def test_transform_applies_sentiment_analysis(mock_pipeline: Mock, sample_input_data: pd.DataFrame, sample_sentiment_results: list[dict]) -> None:
    """Test that transform applies sentiment analysis to descriptions."""
    mock_classifier = Mock()
    mock_classifier.return_value = sample_sentiment_results
    mock_pipeline.return_value = mock_classifier
    
    # Execute
    etl = SentimentEtl()
    etl._data = sample_input_data
    etl.transform()
    
    # Verify pipeline was created with correct model
    mock_pipeline.assert_called_once_with(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        tokenizer="distilbert-base-uncased-finetuned-sst-2-english"
    )
    
    # Verify classifier was called with descriptions
    mock_classifier.assert_called_once_with(sample_input_data["description"].tolist())


@patch("tgedr.simplepipe.etl.sentiment_etl.pipeline")
def test_transform_concatenates_sentiment_results(mock_pipeline: Mock, sample_input_data: pd.DataFrame, sample_sentiment_results: list[dict]) -> None:
    """Test that transform concatenates sentiment results with original data."""
    mock_classifier = Mock()
    mock_classifier.return_value = sample_sentiment_results
    mock_pipeline.return_value = mock_classifier
    
    # Execute
    etl = SentimentEtl()
    etl._data = sample_input_data
    etl.transform()
    
    # Verify result contains original columns
    assert all(col in etl._result.columns for col in sample_input_data.columns)
    
    # Verify result contains sentiment columns
    assert "label" in etl._result.columns
    assert "score" in etl._result.columns
    
    # Verify data is preserved
    assert len(etl._result) == len(sample_input_data)


@patch("tgedr.simplepipe.etl.sentiment_etl.pipeline")
def test_transform_preserves_original_data(mock_pipeline: Mock, sample_input_data: pd.DataFrame, sample_sentiment_results: list[dict]) -> None:
    """Test that transform preserves all original data fields."""
    mock_classifier = Mock()
    mock_classifier.return_value = sample_sentiment_results
    mock_pipeline.return_value = mock_classifier
    
    # Execute
    etl = SentimentEtl()
    etl._data = sample_input_data.copy()
    etl.transform()
    
    # Verify original columns are preserved
    for col in sample_input_data.columns:
        pd.testing.assert_series_equal(
            etl._result[col],
            sample_input_data[col],
            check_names=True
        )


@patch("tgedr.simplepipe.etl.sentiment_etl.pipeline")
def test_transform_adds_sentiment_scores(mock_pipeline: Mock, sample_input_data: pd.DataFrame, sample_sentiment_results: list[dict]) -> None:
    """Test that transform adds sentiment labels and scores."""
    mock_classifier = Mock()
    mock_classifier.return_value = sample_sentiment_results
    mock_pipeline.return_value = mock_classifier
    
    # Execute
    etl = SentimentEtl()
    etl._data = sample_input_data
    etl.transform()
    
    # Verify sentiment data
    assert etl._result.iloc[0]["label"] == "POSITIVE"
    assert etl._result.iloc[0]["score"] == 0.9998
    assert etl._result.iloc[1]["label"] == "POSITIVE"
    assert etl._result.iloc[1]["score"] == 0.9995


@patch("tgedr.simplepipe.etl.sentiment_etl.pipeline")
def test_transform_with_empty_dataframe(mock_pipeline: Mock) -> None:
    """Test transform with empty DataFrame."""
    mock_classifier = Mock()
    mock_classifier.return_value = []
    mock_pipeline.return_value = mock_classifier
    
    # Execute
    etl = SentimentEtl()
    etl._data = pd.DataFrame(columns=["description"])
    etl.transform()
    
    # Verify
    assert isinstance(etl._result, pd.DataFrame)
    assert len(etl._result) == 0


# Load tests
@patch("tgedr.simplepipe.etl.sentiment_etl.Store.get_default_instance")
def test_load_saves_to_store(mock_get_store: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test that load saves transformed data to Store."""
    mock_store = Mock()
    mock_get_store.return_value = mock_store
    
    result_df = sample_input_data.copy()
    result_df["label"] = ["POSITIVE", "POSITIVE", "POSITIVE"]
    result_df["score"] = [0.9998, 0.9995, 0.9992]
    
    # Execute
    etl = SentimentEtl({"data_url": "/path/to/sentiment_data"})
    etl._result = result_df
    etl.load()
    
    # Verify
    mock_store.save.assert_called_once()
    call_args = mock_store.save.call_args
    
    # Verify DataFrame was passed
    pd.testing.assert_frame_equal(call_args[0][0], result_df)
    
    # Verify output path
    assert call_args[0][1] == "/path/to/sentiment_data"


@patch("tgedr.simplepipe.etl.sentiment_etl.Store.get_default_instance")
def test_load_partitions_by_ticker(mock_get_store: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test that load partitions data by ticker."""
    mock_store = Mock()
    mock_get_store.return_value = mock_store
    
    # Execute
    etl = SentimentEtl({"data_url": "/path/to/sentiment_data"})
    etl._result = sample_input_data
    etl.load()
    
    # Verify partition fields
    assert mock_store.save.call_args[1]["partition_fields"] == ["ticker"]


@patch("tgedr.simplepipe.etl.sentiment_etl.Store.get_default_instance")
def test_load_uses_append_mode(mock_get_store: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test that load uses append mode for incremental updates."""
    mock_store = Mock()
    mock_get_store.return_value = mock_store
    
    # Execute
    etl = SentimentEtl({"data_url": "/path/to/sentiment_data"})
    etl._result = sample_input_data
    etl.load()
    
    # Verify append mode
    assert mock_store.save.call_args[1]["append"] is True


@patch("tgedr.simplepipe.etl.sentiment_etl.Store.get_default_instance")
def test_load_with_different_paths(mock_get_store: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test load with different output paths."""
    mock_store = Mock()
    mock_get_store.return_value = mock_store
    
    # Execute
    etl = SentimentEtl({"data_url": "/custom/output/path"})
    etl._result = sample_input_data
    etl.load()
    
    # Verify
    assert mock_store.save.call_args[0][1] == "/custom/output/path"


# Integration tests
@patch("tgedr.simplepipe.etl.sentiment_etl.Store.get_default_instance")
@patch("tgedr.simplepipe.etl.sentiment_etl.pipeline")
def test_sentiment_etl_complete_workflow(
    mock_pipeline: Mock,
    mock_get_store: Mock,
    sample_input_data: pd.DataFrame,
    sample_sentiment_results: list[dict]
) -> None:
    """Test complete ETL workflow."""
    # Setup mocks
    mock_store = Mock()
    mock_store.get.return_value = sample_input_data
    mock_get_store.return_value = mock_store
    
    mock_classifier = Mock()
    mock_classifier.return_value = sample_sentiment_results
    mock_pipeline.return_value = mock_classifier
    
    # Execute full ETL
    etl = SentimentEtl({"new_data_url": "/path/to/news_data", "data_url": "/path/to/sentiment_data"})
    etl.extract()
    etl.transform()
    etl.load()
    
    # Verify workflow
    assert len(etl._data) == 3
    assert isinstance(etl._result, pd.DataFrame)
    assert len(etl._result) == 3
    assert "label" in etl._result.columns
    assert "score" in etl._result.columns
    mock_store.save.assert_called_once()


# Configuration tests
def test_sentiment_etl_initialization_with_config() -> None:
    """Test SentimentEtl can be initialized with configuration."""
    config = {"log_level": "DEBUG", "model_id": "custom-model"}
    etl = SentimentEtl(configuration=config)
    
    assert etl._configuration == config


def test_sentiment_etl_initialization_without_config() -> None:
    """Test SentimentEtl can be initialized without configuration."""
    etl = SentimentEtl()
    
    assert etl._configuration is None
    assert etl._data is None
    assert etl._result is None


# Inheritance tests
def test_sentiment_etl_inherits_from_etl() -> None:
    """Test that SentimentEtl properly inherits from Etl base class."""
    from tgedr.simplepipe.etl.etl import Etl
    
    etl = SentimentEtl()
    assert isinstance(etl, Etl)


def test_sentiment_etl_has_required_etl_methods() -> None:
    """Test that SentimentEtl implements required ETL methods."""
    etl = SentimentEtl()
    
    assert hasattr(etl, "extract")
    assert callable(etl.extract)
    assert hasattr(etl, "transform")
    assert callable(etl.transform)
    assert hasattr(etl, "load")
    assert callable(etl.load)
    assert hasattr(etl, "run")
    assert callable(etl.run)


# Model tests
def test_sentiment_etl_uses_correct_model_id() -> None:
    """Test that SentimentEtl uses the correct transformer model."""
    etl = SentimentEtl()
    # Access private class attribute through name mangling
    assert etl._SentimentEtl__MODEL_ID == "distilbert-base-uncased-finetuned-sst-2-english"


# Validation tests
@patch("tgedr.simplepipe.etl.sentiment_etl.DataValidation.get_default_instance")
def test_validate_transform_success(mock_get_validation: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test validate_transform with successful validation."""
    from tgedr.simplepipe.utils.validation.data_validation import DataValidationException
    
    # Setup mocks
    mock_validation = Mock()
    mock_validation.validate.return_value = {
        "success": True,
        "results": []
    }
    mock_get_validation.return_value = mock_validation
    
    # Setup etl with result data
    etl = SentimentEtl({"data_spec_url": "/path/to/spec.json"})
    etl._result = sample_input_data
    
    # Mock _load_data_expectations
    with patch.object(etl, "_load_data_expectations") as mock_load:
        mock_load.return_value = {
            "sentiment": {
                "columns": ["ticker", "title", "description"],
                "required": True
            }
        }
        
        # Execute - should not raise
        etl.validate_transform()
        
        # Verify
        mock_load.assert_called_once_with("/path/to/spec.json")
        mock_validation.validate.assert_called_once()
        call_kwargs = mock_validation.validate.call_args[1]
        pd.testing.assert_frame_equal(call_kwargs["df"], sample_input_data)


@patch("tgedr.simplepipe.etl.sentiment_etl.DataValidation.get_default_instance")
def test_validate_transform_failure(mock_get_validation: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test validate_transform with failed validation."""
    from tgedr.simplepipe.utils.validation.data_validation import DataValidationException
    
    # Setup mocks
    mock_validation = Mock()
    mock_validation.validate.return_value = {
        "success": False,
        "results": ["Missing required column: sentiment"]
    }
    mock_get_validation.return_value = mock_validation
    
    # Setup etl
    etl = SentimentEtl({"data_spec_url": "/path/to/spec.json"})
    etl._result = sample_input_data
    
    # Mock _load_data_expectations
    with patch.object(etl, "_load_data_expectations") as mock_load:
        mock_load.return_value = {
            "sentiment": {
                "columns": ["ticker", "title", "description", "sentiment"],
                "required": True
            }
        }
        
        # Execute and verify exception
        with pytest.raises(DataValidationException) as exc_info:
            etl.validate_transform()
        
        assert "expectations validation failed" in str(exc_info.value)
        assert "Missing required column: sentiment" in str(exc_info.value)


@patch("tgedr.simplepipe.etl.sentiment_etl.DataValidation.get_default_instance")
def test_validate_transform_with_different_expectations(mock_get_validation: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test validate_transform with different expectation specifications."""
    # Setup mocks
    mock_validation = Mock()
    mock_validation.validate.return_value = {
        "success": True,
        "results": []
    }
    mock_get_validation.return_value = mock_validation
    
    # Setup etl
    etl = SentimentEtl({"data_spec_url": "/custom/spec.json"})
    etl._result = sample_input_data
    
    custom_expectations = {
        "min_rows": 1,
        "max_rows": 1000,
        "columns": ["ticker", "description"]
    }
    
    # Mock _load_data_expectations
    with patch.object(etl, "_load_data_expectations") as mock_load:
        mock_load.return_value = {"sentiment": custom_expectations}
        
        # Execute
        etl.validate_transform()
        
        # Verify custom expectations were used
        mock_load.assert_called_once_with("/custom/spec.json")
        call_kwargs = mock_validation.validate.call_args[1]
        assert call_kwargs["expectations"] == custom_expectations


def test_validate_transform_load_expectations_error(sample_input_data: pd.DataFrame) -> None:
    """Test validate_transform when loading expectations fails."""
    # Setup etl
    etl = SentimentEtl({"data_spec_url": "/invalid/spec.json"})
    etl._result = sample_input_data
    
    # Mock _load_data_expectations to raise ValueError
    with patch.object(etl, "_load_data_expectations") as mock_load:
        mock_load.side_effect = ValueError("Could not load data expectations from JSON")
        
        # Execute and verify exception propagates
        with pytest.raises(ValueError) as exc_info:
            etl.validate_transform()
        
        assert "Could not load data expectations from JSON" in str(exc_info.value)


@patch("tgedr.simplepipe.etl.sentiment_etl.DataValidation.get_default_instance")
def test_validate_transform_missing_sentiment_key(mock_get_validation: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test validate_transform when 'sentiment' key is missing from expectations."""
    # Setup etl
    etl = SentimentEtl({"data_spec_url": "/path/to/spec.json"})
    etl._result = sample_input_data
    
    # Mock _load_data_expectations to return dict without 'sentiment' key
    with patch.object(etl, "_load_data_expectations") as mock_load:
        mock_load.return_value = {"news": {"columns": []}}  # Missing 'sentiment' key
        
        # Execute and verify KeyError is raised
        with pytest.raises(KeyError):
            etl.validate_transform()


@patch("tgedr.simplepipe.etl.sentiment_etl.DataValidation.get_default_instance")
def test_validate_transform_uses_configuration_injection(mock_get_validation: Mock, sample_input_data: pd.DataFrame) -> None:
    """Test that validate_transform uses inject_configuration decorator."""
    # Setup mocks
    mock_validation = Mock()
    mock_validation.validate.return_value = {
        "success": True,
        "results": []
    }
    mock_get_validation.return_value = mock_validation
    
    # Setup etl with config
    spec_url = "/config/spec.json"
    etl = SentimentEtl({"data_spec_url": spec_url})
    etl._result = sample_input_data
    
    # Mock _load_data_expectations
    with patch.object(etl, "_load_data_expectations") as mock_load:
        mock_load.return_value = {"sentiment": {"columns": []}}
        
        # Execute without passing parameter (should use config)
        etl.validate_transform()
        
        # Verify config value was used
        mock_load.assert_called_once_with(spec_url)


def test_load_data_expectations_success() -> None:
    """Test _load_data_expectations with valid JSON file."""
    import tempfile
    import json
    
    # Create a temporary JSON file
    expectations_data = {
        "sentiment": {
            "columns": ["ticker", "description", "label", "score"],
            "required": True
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(expectations_data, f)
        temp_path = f.name
    
    try:
        # Execute
        etl = SentimentEtl()
        result = etl._load_data_expectations(temp_path)
        
        # Verify
        assert result == expectations_data
        assert "sentiment" in result
    finally:
        # Cleanup
        import os
        os.unlink(temp_path)


def test_load_data_expectations_file_not_found() -> None:
    """Test _load_data_expectations with non-existent file."""
    etl = SentimentEtl()
    
    # Execute and verify exception
    with pytest.raises(ValueError) as exc_info:
        etl._load_data_expectations("/non/existent/file.json")
    
    assert "could not load data expectations from json" in str(exc_info.value).lower()


def test_load_data_expectations_invalid_json() -> None:
    """Test _load_data_expectations with invalid JSON content."""
    import tempfile
    
    # Create a temporary file with invalid JSON
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        f.write("{ invalid json content }")
        temp_path = f.name
    
    try:
        # Execute and verify exception
        etl = SentimentEtl()
        with pytest.raises(ValueError) as exc_info:
            etl._load_data_expectations(temp_path)
        
        assert "could not load data expectations from json" in str(exc_info.value).lower()
    finally:
        # Cleanup
        import os
        os.unlink(temp_path)
