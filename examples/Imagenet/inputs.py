import numpy as np
import os
import argparse
import random
from PIL import Image

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False

def process_and_normalize(img, shape=(1, 3, 224, 224)):
    """Resizes, formats, and applies standard ImageNet normalization."""
    width, height = shape[3], shape[2]
    img = img.convert('RGB')
    img = img.resize((width, height), Image.Resampling.BILINEAR)
    img_data = np.array(img).astype(np.float32) / 255.0
    img_data = np.transpose(img_data, (2, 0, 1))

    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    img_data = (img_data - mean) / std

    return np.expand_dims(img_data, axis=0)

def generate_splits(base_folder="dataset_splits", num_calib=256, num_eval=512, num_test=5000, shape=(1, 3, 224, 224)):
    if not HAS_DATASETS:
        print("[!] ERROR: 'datasets' library is not installed.")
        return

    splits = {
        "calib": {"count": num_calib, "dir": os.path.join(base_folder, "calib")},
        "ga_eval": {"count": num_eval, "dir": os.path.join(base_folder, "ga_eval")},
        "final_test": {"count": num_test, "dir": os.path.join(base_folder, "final_test")}
    }

    # Setup directories and label files
    labels_files = {}
    for name, info in splits.items():
        os.makedirs(info["dir"], exist_ok=True)
        labels_files[name] = open(os.path.join(info["dir"], "ground_truth.txt"), "w")

    total_needed = num_calib + num_eval + num_test

    print(f"[*] Downloading/Loading Hugging Face 'imagenet-1k' validation set (This is a one-time ~6GB download)...")
    # Load ONLY the validation split directly into memory (no streaming)
    # The validation set has exactly 50,000 images, which is plenty for our splits.
    dataset = load_dataset(
        "parquet",
        data_files={"validation": "hf://datasets/imagenet-1k/data/validation-*.parquet"},
        split="validation"
    )

    print(f"[*] Total validation images loaded: {len(dataset)}")
    if len(dataset) < total_needed:
        print(f"[!] Warning: You requested {total_needed} images, but validation set only has {len(dataset)}.")
        return

    print("[*] Shuffling dataset indices...")
    # Generate a list of random unique indices
    all_indices = list(range(len(dataset)))
    random.seed(42) # Fixed seed for reproducible splits
    random.shuffle(all_indices)

    # Slice the indices for each split
    split_indices = {
        "calib": all_indices[0 : num_calib],
        "ga_eval": all_indices[num_calib : num_calib + num_eval],
        "final_test": all_indices[num_calib + num_eval : num_calib + num_eval + num_test]
    }

    print(f"[*] Dispatching unique images to splits...")

    for split_name, info in splits.items():
        indices_to_fetch = split_indices[split_name]
        out_dir = info["dir"]
        lf = labels_files[split_name]

        print(f"\n--- Generating {split_name} ({len(indices_to_fetch)} images) ---")

        for i, idx in enumerate(indices_to_fetch):
            try:
                # Fetch directly by index
                item = dataset[idx]
                img = item['image']
                label = item['label']

                data = process_and_normalize(img, shape)

                file_path = os.path.join(out_dir, f"input_{i:04d}.npy")
                np.save(file_path, data)
                lf.write(f"input_{i:04d}.npy,{label}\n")

                if (i + 1) % 100 == 0 or (i + 1) == len(indices_to_fetch):
                    print(f"    -> Saved {i + 1}/{len(indices_to_fetch)} images.")

            except Exception as e:
                print(f"    [!] Failed to process index {idx}: {e}")

    # Cleanup
    for lf in labels_files.values():
        lf.close()

    print(f"\n[*] Complete! Mutually exclusive datasets created in '{base_folder}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate non-overlapping ImageNet splits.")
    parser.add_argument("--base_folder", type=str, default="imagenet-1k_inputs", help="Root folder for splits")
    parser.add_argument("--num_calib", type=int, default=256, help="Images for PTQ calibration")
    parser.add_argument("--num_eval", type=int, default=512, help="Images for GA fitness evaluation")
    parser.add_argument("--num_test", type=int, default=5000, help="Images for final paper graphs")

    args = parser.parse_args()

    generate_splits(
        base_folder=args.base_folder,
        num_calib=args.num_calib,
        num_eval=args.num_eval,
        num_test=args.num_test
    )