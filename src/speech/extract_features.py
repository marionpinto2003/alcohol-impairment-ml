import numpy as np
import librosa


def extract_speech_features(file_path: str, n_mfcc: int = 13) -> dict:
    """
    Extract 52 speech features from a WAV file:
    - 13 MFCC means
    - 13 MFCC stds
    - 13 delta-MFCC means
    - 13 delta-MFCC stds
    """

    y, sr = librosa.load(file_path, sr=None)

    if y is None or len(y) == 0:
        raise ValueError(f"Empty or unreadable audio file: {file_path}")

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta_mfcc = librosa.feature.delta(mfcc)

    features = {}

    for i in range(n_mfcc):
        idx = i + 1
        features[f"mfcc_{idx}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{idx}_std"] = float(np.std(mfcc[i]))
        features[f"delta_{idx}_mean"] = float(np.mean(delta_mfcc[i]))
        features[f"delta_{idx}_std"] = float(np.std(delta_mfcc[i]))

    return features
