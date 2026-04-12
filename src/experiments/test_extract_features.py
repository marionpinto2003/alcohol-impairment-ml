from extract_features import extract_speech_features

file_path = "/Users/tessapinto/Downloads/ALC/ses1048/0471048014_h_00.wav"

features = extract_speech_features(file_path)

print("Number of features:", len(features))
print()

for key, value in list(features.items())[:10]:
    print(f"{key}: {value}")
