
"""Unit tests for the customer churn machine learning pipeline."""

import pandas as pd

from model_pipeline import charger, prepare_data, train_model, evaluate_model


def test_charger():
    """Test dataset loading."""
    data = charger()
    assert isinstance(data, pd.DataFrame)
    assert not data.empty


def test_prepare_data():
    """Test data preparation."""
    x_train, x_test, y_train, y_test = prepare_data()

    assert len(x_train) > 0
    assert len(x_test) > 0
    assert len(y_train) > 0
    assert len(y_test) > 0


def test_train_model():
    """Test model training."""
    x_train, x_test, y_train, y_test = prepare_data()

    model = train_model(x_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")


def test_evaluate_model():
    """Test model evaluation."""
    x_train, x_test, y_train, y_test = prepare_data()

    model = train_model(x_train, y_train)
    accuracy = evaluate_model(model, x_test, y_test)

    assert 0 <= accuracy <= 1
