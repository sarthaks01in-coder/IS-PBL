# Signature Verification System

A small offline handwritten signature verification system that decides whether
a signature image is **genuine** or **forged**. It uses classical computer
vision (HOG features) together with a Support Vector Machine classifier
trained on the CEDAR signature dataset, and ships with a Streamlit demo UI.

## How it works

- **Preprocessing** — each image is read as grayscale, binarized with Otsu's
  threshold (signature pixels become white on black), cropped to the bounding
  box of the signature, and resized to a fixed `150 x 220` canvas.
- **HOG feature extraction** — Histogram of Oriented Gradients describes an
  image by the distribution of local edge directions in small cells, giving a
  compact shape-aware vector that is robust to small shifts in pen stroke.
- **SVM classifier** — a Support Vector Machine with an RBF kernel learns a
  non-linear boundary between genuine and forged feature vectors.
- **Honest evaluation** — the dataset is split **by user**: the last 10 users
  are held out entirely for testing, so the model is scored on writers it has
  never seen during training.
- **Metrics** — in addition to accuracy, we report FAR (forged accepted as
  genuine) and FRR (genuine rejected as forged), which matter more than raw
  accuracy for real-world verification.

## Results

Evaluated on the 10 held-out users of the CEDAR dataset:

| Metric   | Value |
|----------|-------|
| Accuracy | TBD   |
| FAR      | TBD   |
| FRR      | TBD   |

*(Values will be filled in after running `train.py`.)*

## How to run

1. **Install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Download the CEDAR dataset** from Kaggle:
   <https://www.kaggle.com/datasets/shreelakshmigp/cedardataset>
   Extract it so the folders are at:
   ```
   data/CEDAR/full_org/      # genuine signatures
   data/CEDAR/full_forg/     # forged signatures
   ```
3. **Train the model** (produces `model.pkl`):
   ```bash
   python train.py
   ```
4. **Launch the demo app**:
   ```bash
   streamlit run app.py
   ```
   Or verify a single image from the CLI:
   ```bash
   python verify.py path/to/signature.png
   ```

## Limitations

- **Skilled forgeries are hard** — a practiced forger can match stroke shape
  closely enough to fool HOG+SVM.
- **Small dataset** — CEDAR has only 55 users, so the model may not generalize
  well to very different writing styles or languages.
- **Requires clean scanned images** — performance degrades on noisy phone
  photos, uneven lighting, or signatures over printed text.

## Future improvements

- **Siamese CNN** — learn a distance metric end-to-end instead of using
  hand-crafted HOG features.
- **More datasets** — combine CEDAR with GPDS / BHSig to cover more writers
  and scripts.
- **User-specific thresholds** — tune the accept/reject threshold per enrolled
  user instead of sharing a single global one.
