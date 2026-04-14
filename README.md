# Alcohol Impairment ML

Machine learning pipelines for classifying alcohol intoxication from speech and gait data.

## Project Structure

```text
alcohol-impairment/
├── data/
├── models/
├── reports/
├── src/
│   ├── gait/
│   ├── speech/
│   └── experiments/
└── requirements.txt

Final Speech Pipeline
The final speech pipeline uses utterance-level acoustic features and Logistic Regression with speaker-independent evaluation.

Scripts
    1    src/speech/build_manifest.py
    ◦    Scans the ALC dataset and creates a manifest file with file paths, labels, session IDs, and file metadata.
    2    src/speech/extract_features.py
    ◦    Extracts 52 acoustic features from each audio file:
    ▪    13 MFCC means
    ▪    13 MFCC standard deviations
    ▪    13 delta-MFCC means
    ▪    13 delta-MFCC standard deviations
    3    src/speech/extract_mfcc_features.py
    ◦    Applies feature extraction to all files in the manifest and saves:
    ◦    data/processed/all_mfcc_features_v2.csv
    4    src/speech/train_speech_model.py
    ◦    Trains and evaluates the final speech model using:
    ▪    StandardScaler
    ▪    Logistic Regression
    ▪    GroupKFold speaker-independent cross-validation
    ◦    Saves:
    ▪    models/speech_model.joblib
    ▪    models/speech_scaler.joblib
    ▪    models/speech_feature_columns.json

Final Gait Pipeline
The final gait pipeline uses windowed accelerometer features and Random Forest with participant-independent evaluation.

Scripts
    1    src/gait/build_all.py
    ◦    Aligns accelerometer data with TAC readings for each participant.
    ◦    Creates labeled aligned datasets using:
    ▪    nearest timestamp matching
    ▪    TAC threshold of 0.08
    2    src/gait/build_all_window_features.py
    ◦    Segments aligned data into 10-second windows
    ◦    Keeps windows with at least 20 samples
    ◦    Extracts 8 gait features:
    ▪    mean_x
    ▪    mean_y
    ▪    mean_z
    ▪    std_x
    ▪    std_y
    ▪    std_z
    ▪    mean_magnitude
    ▪    std_magnitude
    ◦    Saves:
    ▪    data/processed/all_window_features.csv
    3    src/gait/train_random_forest.py
    ◦    Trains and evaluates the gait model using:
    ▪    RandomForestClassifier
    ▪    GroupKFold participant-independent cross-validation
    4    src/gait/save_gait_model.py
    ◦    Trains the final gait model on the full dataset
    ◦    Saves:
    ▪    models/gait_model.joblib

Archived Scripts
Older experiments, debugging scripts, and non-final versions are stored in:
    •    src/experiments/
These are not part of the final submission pipeline.

Models Output
Saved model artifacts are stored in:
    •    models/speech_model.joblib
    •    models/speech_scaler.joblib
    •    models/speech_feature_columns.json
    •    models/gait_model.joblib

