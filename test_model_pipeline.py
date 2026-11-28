
"""Unit tests for the customer churn machine learning pipeline."""

import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    charger,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


# =====================================
# FIXTURE : DATASET DE TEST
# =====================================

@pytest.fixture
def dataset_path(tmp_path):
    """Create a temporary customer churn dataset."""

    data = pd.DataFrame({
        "RowNumber": range(1, 21),
        "CustomerId": range(1001, 1021),
        "Surname": [f"Client{i}" for i in range(20)],
        "Geography": ["France", "Spain"] * 10,
        "Gender": ["Male", "Female"] * 10,
        "CreditScore": [600 + i for i in range(20)],
        "Age": [25 + i for i in range(20)],
        "Tenure": [i % 10 for i in range(20)],
        "Balance": [1000.0 + i * 100 for i in range(20)],
        "NumOfProducts": [1 + i % 3 for i in range(20)],
        "HasCrCard": [i % 2 for i in range(20)],
        "IsActiveMember": [(i + 1) % 2 for i in range(20)],
        "EstimatedSalary": [30000.0 + i * 1000 for i in range(20)],
        "Exited": [i % 2 for i in range(20)],
    })

    path = tmp_path / "test_churn.csv"
    data.to_csv(path, index=False)

    return str(path)


# =====================================
# FIXTURE : DONNEES PREPAREES
# =====================================

@pytest.fixture
def prepared_data(dataset_path):
    """Return prepared training and testing data."""
    return prepare_data(dataset_path)


# =====================================
# FIXTURE : MODELE ENTRAINE
# =====================================

@pytest.fixture
def trained_model(prepared_data):
    """Return a trained Random Forest model."""
    x_train, _, y_train, _ = prepared_data
    return train_model(x_train, y_train)


# =====================================
# TESTS : CHARGER
# =====================================

def test_charger_normal(dataset_path):
    """Test loading an existing CSV file."""
    data = charger(dataset_path)

    assert isinstance(data, pd.DataFrame)
    assert not data.empty
    assert len(data) == 20


def test_charger_missing_file():
    """Test loading a nonexistent CSV file."""
    with pytest.raises(FileNotFoundError):
        charger("fichier_inexistant.csv")


# =====================================
# TESTS : PREPARE DATA
# =====================================

def test_prepare_data_normal(prepared_data):
    """Test normal data preparation."""
    x_train, x_test, y_train, y_test = prepared_data

    assert len(x_train) > 0
    assert len(x_test) > 0
    assert len(y_train) > 0
    assert len(y_test) > 0


def test_prepare_data_missing_file():
    """Test preparation with a nonexistent dataset."""
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


# =====================================
# TESTS : TRAIN MODEL
# =====================================

def test_train_model_normal(trained_model):
    """Test normal model training."""
    assert trained_model is not None
    assert hasattr(trained_model, "predict")


def test_train_model_empty_data():
    """Test model training with empty data."""
    x_train = np.empty((0, 9))
    y_train = np.array([])

    with pytest.raises(ValueError):
        train_model(x_train, y_train)


# =====================================
# TESTS : EVALUATE MODEL
# =====================================

def test_evaluate_model_normal(prepared_data, trained_model):
    """Test normal model evaluation."""
    _, x_test, _, y_test = prepared_data

    accuracy = evaluate_model(trained_model, x_test, y_test)

    assert 0 <= accuracy <= 1


def test_evaluate_model_incompatible_data(prepared_data, trained_model):
    """Test evaluation with incompatible data lengths."""
    _, x_test, _, y_test = prepared_data

    with pytest.raises(ValueError):
        evaluate_model(trained_model, x_test, y_test[:-1])


# =====================================
# TESTS : SAVE MODEL
# =====================================

def test_save_model_normal(tmp_path, trained_model):
    """Test saving a trained model."""
    model_path = tmp_path / "test_model.joblib"

    save_model(trained_model, str(model_path))

    assert model_path.exists()


def test_save_model_invalid_path(trained_model):
    """Test saving a model into a nonexistent directory."""
    with pytest.raises(FileNotFoundError):
        save_model(trained_model, "dossier_inexistant/model.joblib")


# =====================================
# TESTS : LOAD MODEL
# =====================================

def test_load_model_normal(tmp_path, trained_model):
    """Test loading an existing model."""
    model_path = tmp_path / "test_model.joblib"

    save_model(trained_model, str(model_path))
    loaded_model = load_model(str(model_path))

    assert loaded_model is not None
    assert hasattr(loaded_model, "predict")


def test_load_model_missing_file():
    """Test loading a nonexistent model."""
    with pytest.raises(FileNotFoundError):
        load_model("modele_inexistant.joblib")
