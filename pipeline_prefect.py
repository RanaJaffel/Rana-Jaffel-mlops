"""Prefect workflows for the customer churn machine learning project."""

import argparse
import subprocess  # nosec B404
import sys

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# =====================================
# TASK 1 : INSTALL DEPENDENCIES
# =====================================


@task(name="Installer les dependances")
def install_dependencies():
    """Install project dependencies."""
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


# =====================================
# TASK 2 : PREPARE DATA
# =====================================


@task(name="Preparation des donnees")
def prepare_data_task():
    """Prepare the dataset."""
    return prepare_data()


# =====================================
# TASK 3 : TRAIN MODEL
# =====================================


@task(name="Entrainement du modele")
def train_model_task(data):
    """Train the machine learning model."""
    x_train, _, y_train, _ = data
    return train_model(x_train, y_train)


# =====================================
# TASK 4 : SAVE MODEL
# =====================================


@task(name="Sauvegarder le modele")
def save_model_task(model):
    """Save the trained model."""
    save_model(model)


# =====================================
# TASK 5 : LOAD MODEL
# =====================================


@task(name="Charger le modele")
def load_model_task():
    """Load the saved model."""
    return load_model()


# =====================================
# TASK 6 : EVALUATE MODEL
# =====================================


@task(name="Evaluer le modele")
def evaluate_model_task(data, model):
    """Evaluate the trained machine learning model."""
    _, x_test, _, y_test = data
    return evaluate_model(model, x_test, y_test)


# =====================================
# TASK 7 : FORMAT CODE - BLACK
# =====================================


@task(name="Formatage du code")
def format_code():
    """Format Python files using Black."""
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "black",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


# =====================================
# TASK 8 : CODE QUALITY - PYLINT
# =====================================


@task(name="Qualite du code")
def check_quality():
    """Check code quality using Pylint."""
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pylint",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


# =====================================
# TASK 9 : CODE SECURITY - BANDIT
# =====================================


@task(name="Securite du code")
def check_security():
    """Check code security using Bandit."""
    result = subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "bandit",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=False,
    )

    if result.returncode != 0:
        print("Bandit reported security warnings. Review them above.")


# =====================================
# TASK 10 : UNIT TESTS - PYTEST
# =====================================


@task(name="Tests unitaires")
def run_tests():
    """Run unit tests using Pytest."""
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pytest", "-v"],
        check=True,
    )


# =====================================
# TASK 11 : RUN FASTAPI
# =====================================


@task(name="Lancer API FastAPI")
def run_api():
    """Start the FastAPI server using Uvicorn."""
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        check=True,
    )


# =====================================
# FLOW 1 : CODE
# =====================================


@flow(name="code")
def code_flow():
    """Run formatting, quality, security and test tasks."""
    format_code()
    check_quality()
    check_security()
    run_tests()


# =====================================
# FLOW 2 : ALL
# =====================================


@flow(name="all")
def all_flow():
    """Run the complete machine learning workflow."""
    install_dependencies()
    code_flow()

    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    evaluate_model_task(data, model)


# =====================================
# FLOW 3 : TRAIN
# =====================================


@flow(name="train")
def train_flow():
    """Run the model training workflow."""
    install_dependencies()

    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)


# =====================================
# FLOW 4 : EVALUATE
# =====================================


@flow(name="evaluate")
def evaluate_flow():
    """Run the model evaluation workflow."""
    data = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(data, model)


# =====================================
# FLOW 5 : API
# =====================================


@flow(name="api")
def api_flow():
    """Start the FastAPI application."""
    run_api()


# =====================================
# EXECUTION
# =====================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Customer Churn Prefect Workflows"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "code",
            "entrainement",
            "train",
            "evaluate",
            "api",
        ],
        required=True,
        help="Select the workflow to execute",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow in ["train", "entrainement"]:
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "api":
        api_flow()
