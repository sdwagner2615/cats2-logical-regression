#!/usr/bin/env python3

"""
Train a Logistic Regression classifier on DINOv2 embeddings.

Input:
    embeddings.npz

Output:
    cat_classifier.joblib

Usage:
    python train.py embeddings.npz
"""

from pathlib import Path
import argparse

import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "embeddings",
        type=Path,
        help="Embedding .npz file",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="cat_classifier.joblib",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to reserve for validation",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    print(f"Loading {args.embeddings}")

    data = np.load(args.embeddings, allow_pickle=True)

    X = data["embeddings"]
    y = data["labels"]

    class_names = list(data["class_names"])

    print(f"Samples:    {len(X)}")
    print(f"Embedding:  {X.shape[1]}")
    print(f"Classes:    {class_names}")
    print()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.random_state,
    )

    print(f"Training samples:   {len(X_train)}")
    print(f"Validation samples: {len(X_test)}")
    print()

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=5000,
                    random_state=args.random_state,
                ),
            ),
        ]
    )

    print("Training...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print()
    print(f"Validation Accuracy: {accuracy:.4f}")
    print()

    print("Classification Report")
    print("---------------------")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=class_names,
        )
    )

    print("Confusion Matrix")
    print("----------------")
    print(confusion_matrix(y_test, predictions))
    print()

    bundle = {
        "pipeline": pipeline,
        "class_names": class_names,
        "embedding_model": "vit_base_patch14_dinov2",
        "embedding_dimension": X.shape[1],
        "normalize_embeddings": True,
    }

    joblib.dump(bundle, args.output)

    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
