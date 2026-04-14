import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

speech = pd.read_csv("reports/speech_probs.csv")
gait = pd.read_csv("reports/gait_probs_clean_rf.csv")

# align by min length
n = min(len(speech), len(gait))
speech = speech.iloc[:n]
gait = gait.iloc[:n]

true = speech["true_label"]

# simple average fusion
fusion_prob = (0.7 * speech["speech_prob"]) + (0.3 * gait["gait_prob"])
fusion_pred = (fusion_prob > 0.5).astype(int)

acc = accuracy_score(true, fusion_pred)
prec = precision_score(true, fusion_pred, zero_division=0)
rec = recall_score(true, fusion_pred, zero_division=0)
f1 = f1_score(true, fusion_pred, zero_division=0)
cm = confusion_matrix(true, fusion_pred)

print("Fusion Results:")
print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1:", f1)
print("Confusion Matrix:")
print(cm)
