"""Main entry point for the customer churn application."""

import argparse

from model_pipeline import (
    charger,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    """Execute the selected pipeline operations."""

    # Creation du parser
    parser = argparse.ArgumentParser(description="Customer Churn ML Pipeline")

    # Definition des arguments
    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument("--charger", action="store_true", help="Load the dataset")
    group.add_argument("--prepare", action="store_true", help="Prepare the data")
    group.add_argument("--train", action="store_true", help="Train the model")
    group.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    group.add_argument("--save", action="store_true", help="Train and save the model")
    group.add_argument("--load", action="store_true", help="Load the saved model")
    group.add_argument(
        "--all",
        action="store_true",
        help="Execute the complete lifecycle",
    )

    args = parser.parse_args()

    # Chargement des donnees
    if args.charger:
        data = charger()
        print(data.head())

    # Preparation des donnees
    elif args.prepare:
        prepare_data()
        print("Data prepared successfully.")

    # Entrainement du modele
    elif args.train:
        data = prepare_data()
        model = train_model(data[0], data[2])
        save_model(model)
        print("Model trained successfully.")

    # Evaluation du modele
    elif args.evaluate:
        data = prepare_data()
        model = load_model()
        evaluate_model(model, data[1], data[3])

    # Sauvegarde du modele
    elif args.save:
        data = prepare_data()
        model = train_model(data[0], data[2])
        save_model(model)

    # Chargement du modele
    elif args.load:
        load_model()

    # Cycle de vie complet
    elif args.all:
        print("\n===== 1. DATA PREPARATION =====")
        data = prepare_data()

        print("\n===== 2. MODEL TRAINING =====")
        model = train_model(data[0], data[2])

        print("\n===== 3. MODEL SAVING =====")
        save_model(model)

        print("\n===== 4. MODEL LOADING =====")
        model = load_model()

        print("\n===== 5. MODEL EVALUATION =====")
        accuracy = evaluate_model(model, data[1], data[3])

        print("\n===== COMPLETE LIFECYCLE FINISHED =====")
        print(f"Final Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
