import pandas as pd
import pytest

from olist_customer_comeback import dataset


def test_read_customers_returns_dataframe(monkeypatch):
    """Check that read_customers returns a DataFrame."""

    sample_data = pd.DataFrame({
        "customer_id": ["C001", "C002"],
        "customer_unique_id": ["U001", "U002"],
    })

    monkeypatch.setattr(
        pd,
        "read_csv",
        lambda *args, **kwargs: sample_data
    )

    result = dataset.read_customers()

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert "customer_id" in result.columns


def test_read_orders_returns_dataframe(monkeypatch):
    """Check that read_orders returns a DataFrame."""

    sample_data = pd.DataFrame({
        "order_id": ["O001", "O002"],
        "customer_id": ["C001", "C002"],
    })

    monkeypatch.setattr(
        pd,
        "read_csv",
        lambda *args, **kwargs: sample_data
    )

    result = dataset.read_orders()

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert "order_id" in result.columns


def test_read_ml_dataset_returns_dataframe(monkeypatch):
    """Check that read_ml_dataset returns a DataFrame."""

    sample_data = pd.DataFrame({
        "customer_unique_id": ["U001", "U002"],
        "target": [1, 0],
    })

    monkeypatch.setattr(
        pd,
        "read_csv",
        lambda *args, **kwargs: sample_data
    )

    result = dataset.read_ml_dataset()

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert "target" in result.columns


def test_read_customers_raises_error_when_file_missing(monkeypatch):
    """Check that missing files raise an error."""

    def raise_file_not_found(*args, **kwargs):
        raise FileNotFoundError("File not found")

    monkeypatch.setattr(
        pd,
        "read_csv",
        raise_file_not_found
    )

    with pytest.raises(FileNotFoundError):
        dataset.read_customers()
    