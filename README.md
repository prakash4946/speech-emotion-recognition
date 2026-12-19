# Speech Emotion Recognition — MFCCs from scratch (synthetic audio)

## Problem
Build the classic SER pipeline — waveform → mel filterbank → MFCC →
classifier — and evaluate it, with every feature step implemented
from scratch.

## Approach
- `src/ser/data.py`: **synthetic** 1 s / 8 kHz waveforms. Each emotion
  (neutral/happy/sad/angry) is a recipe over pitch, pitch contour,
  vibrato, formant emphasis, energy envelope and noise. This is not
  recorded speech and accuracy here does not transfer to real voices.
- `src/ser/features.py`: framing + Hamming window, power spectrum,
  26-band mel filterbank, log, DCT-II → 13 MFCCs; mean/std of MFCCs
  and deltas, log-energy, autocorrelation pitch, zero-crossing rate.
- `src/ser/model.py`: softmax regression, full-batch gradient descent.

## How to run
```bash
pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

## Actual results (from `python demo.py`, synthetic data)
```json
{
  "dataset": "SYNTHETIC emotion-like waveforms (formant/pitch/energy recipes), not recorded speech",
  "classes": [
    "neutral",
    "happy",
    "sad",
    "angry"
  ],
  "n_train": 280,
  "n_test": 80,
  "feature_dim": 56,
  "features": "13 MFCC mean/std + delta mean/std + energy/pitch/ZCR, from-scratch mel+DCT",
  "train_loss_first_last": [
    1.397,
    0.0015
  ],
  "test_accuracy": 1.0,
  "per_class_recall": {
    "neutral": 1.0,
    "happy": 1.0,
    "sad": 1.0,
    "angry": 1.0
  },
  "confusion_matrix_rows_true": [
    [
      20,
      0,
      0,
      0
    ],
    [
      0,
      17,
      0,
      0
    ],
    [
      0,
      0,
      17,
      0
    ],
    [
      0,
      0,
      0,
      26
    ]
  ],
  "chance_accuracy": 0.25,
  "augmented_test_accuracy": 0.9,
  "per_class_metrics": {
    "neutral": {
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0,
      "support": 20
    },
    "happy": {
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0,
      "support": 17
    },
    "sad": {
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0,
      "support": 17
    },
    "angry": {
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0,
      "support": 26
    }
  },
  "prosody_by_class_synthetic_recipes": {
    "neutral": {
      "mean_pitch_hz": 120.3,
      "mean_rms": 0.2225,
      "mean_spectral_centroid_hz": 324.4
    },
    "happy": {
      "mean_pitch_hz": 238.5,
      "mean_rms": 0.2372,
      "mean_spectral_centroid_hz": 624.8
    },
    "sad": {
      "mean_pitch_hz": 87.2,
      "mean_rms": 0.2145,
      "mean_spectral_centroid_hz": 228.8
    },
    "angry": {
      "mean_pitch_hz": 171.0,
      "mean_rms": 0.2626,
      "mean_spectral_centroid_hz": 464.3
    }
  }
}
```

## Limitations
- Synthetic recipes are separable by construction; real SER is far
  harder (speaker variation, language, recording conditions, label
  subjectivity) and state of the art uses pretrained speech models.
- Utterance-level summary features discard temporal dynamics.

## Scale-up requirements
A labelled corpus (e.g. RAVDESS/IEMOCAP-style), speaker-independent
splits, augmentation, and typically a pretrained audio encoder
(wav2vec2/HuBERT) fine-tuned with PyTorch.
