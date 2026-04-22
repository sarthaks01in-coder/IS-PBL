"""Load the trained SVM and classify a single signature image as genuine or forged."""

import sys
import joblib
import numpy as np

from preprocess import preprocess
from features import extract_hog


def verify(image_path, model_path="model.pkl"):
    """Returns a dict: {'verdict': 'GENUINE' or 'FORGED',
                        'confidence': float between 0 and 1}"""
    clf = joblib.load(model_path)

    image = preprocess(image_path)
    feats = extract_hog(image).reshape(1, -1)

    probs = clf.predict_proba(feats)[0]
    best_idx = int(np.argmax(probs))
    best_label = clf.classes_[best_idx]
    confidence = float(probs[best_idx])

    verdict = "GENUINE" if best_label == 1 else "FORGED"
    return {"verdict": verdict, "confidence": confidence}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python verify.py path/to/signature.png")
        sys.exit(1)

    result = verify(sys.argv[1])
    print(f"Verdict    : {result['verdict']}")
    print(f"Confidence : {result['confidence']:.2%}")
