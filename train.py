"""Train an SVM classifier on HOG features from the CEDAR dataset and save the model."""

import numpy as np
import joblib
from sklearn.svm import SVC

from features import build_dataset

MODEL_PATH = "model.pkl"


def main():
    # 1. Build the full HOG dataset.
    X, y, user_ids = build_dataset("data/CEDAR/")

    # 2. Split by USER so the test users are completely unseen during training.
    unique_users = np.sort(np.unique(user_ids))
    test_users = unique_users[-10:]
    test_mask = np.isin(user_ids, test_users)
    train_mask = ~test_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print(f"Train users: {len(unique_users) - 10}, samples: {len(X_train)}")
    print(f"Test  users: {len(test_users)}, samples: {len(X_test)}")

    # 3. Train an RBF-kernel SVM with balanced class weights.
    clf = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        probability=True,
    )
    clf.fit(X_train, y_train)

    # 4. Evaluate on held-out users.
    preds = clf.predict(X_test)
    accuracy = (preds == y_test).mean()

    # FAR (False Acceptance Rate): a forged signature was accepted as genuine.
    #   Low FAR means the system rarely lets forgeries through.
    forged = y_test == 0
    far = (preds[forged] == 1).mean() if forged.any() else 0.0

    # FRR (False Rejection Rate): a genuine signature was rejected as forged.
    #   Low FRR means the system rarely annoys real users.
    genuine = y_test == 1
    frr = (preds[genuine] == 0).mean() if genuine.any() else 0.0

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"FAR      : {far:.4f}  (forged accepted as genuine)")
    print(f"FRR      : {frr:.4f}  (genuine rejected as forged)")

    # 5. Persist the trained model for verify.py / app.py to load.
    joblib.dump(clf, MODEL_PATH)

    # 6. Wrap up.
    print(f"\nDone! Model saved to {MODEL_PATH}.")


if __name__ == "__main__":
    main()
