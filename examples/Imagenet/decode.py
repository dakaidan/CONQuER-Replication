import sys
import numpy as np
import urllib.request
import json
import os

# 1. Fetch ImageNet Class Labels
label_file = "imagenet_class_index.json"
if not os.path.exists(label_file):
    print(f"[Decoder] Downloading ImageNet labels to {label_file}...")
    url = "https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json"
    urllib.request.urlretrieve(url, label_file)

with open(label_file, "r") as f:
    class_idx = json.load(f)
    # Map index (int) to human-readable label (string)
    labels = {int(key): value[1] for key, value in class_idx.items()}

print("[Decoder] Ready. Waiting for data from stdout...")
print("-" * 50)

# 2. Read lines from stdin in real-time
for line in sys.stdin:
    # Print the raw line so you don't lose your original tool's output
    print(line, end="")

    # Intercept the lines starting with "Output:"
    if line.startswith("Output:"):
        try:
            # Parse the string into a list of floats
            raw_floats = line.replace("Output:", "").strip().split()
            predictions = np.array([float(x) for x in raw_floats])

            if len(predictions) == 1000:
                # Get indices of the top 3 highest values
                top3_idx = np.argsort(predictions)[-3:][::-1]

                print("\n  >>> ImageNet Top 3 Predictions <<<")
                for i, idx in enumerate(top3_idx):
                    score = predictions[idx]
                    print(f"      {i+1}. {labels[idx]} (Confidence: {score:.4f})")
                print("-" * 50)
            else:
                print(f"  [Decoder Warning] Expected 1000 values, got {len(predictions)}")

        except Exception as e:
            print(f"  [Decoder Error] Could not parse line: {e}")