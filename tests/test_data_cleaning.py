
import pandas as pd

from olist_customer_comeback.data_cleaning import (
    fix_types,
    remove_duplicates,
    handle_missing,
    remove_invalid_values,
    clean_ml_dataset,
)


def test_fix_types(sample_ml_data):
    result = fix_types(sample_ml_data)

    assert pd.api.types.is_datetime64_any_dtype(
        result["first_purchase"]
    )
    assert pd.api.types.is_datetime64_any_dtype(
        result["last_purchase"]
    )


def test_remove_duplicates(sample_ml_data):
    duplicated = pd.concat(
        [sample_ml_data, sample_ml_data.iloc[[0]]],
        ignore_index=True
    )

    result = remove_duplicates(duplicated)

    assert result["customer_unique_id"].is_unique
    assert len(result) == 2


def test_handle_missing(sample_ml_data):
    sample_ml_data.loc[0, "target"] = None

    result = handle_missing(sample_ml_data)

    assert result["target"].notna().all()
    assert len(result) == 1


def test_remove_invalid_values(sample_ml_data):
    sample_ml_data = fix_types(sample_ml_data)

    sample_ml_data.loc[0, "total_spending"] = -100

    result = remove_invalid_values(sample_ml_data)

    assert (result["total_spending"] >= 0).all()
    assert len(result) == 1


def test_clean_ml_dataset(sample_ml_data):
    result = clean_ml_dataset(sample_ml_data)

    assert not result.empty
    assert result["customer_unique_id"].is_unique
    assert result["customer_unique_id"].notna().all()
    assert result["target"].notna().all()
    assert (result["total_spending"] >= 0).all()
