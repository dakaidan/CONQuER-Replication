import os
import io
import glob
import argparse
import random
import shutil

import numpy as np
from PIL import Image

try:
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


def coerce_to_pil_image(img):
    """
    Depending on how the parquet is decoded, image may be:
      - PIL.Image.Image
      - {"bytes": ..., "path": ...}
      - bytes
      - path string
    """
    if isinstance(img, Image.Image):
        return img

    if isinstance(img, dict):
        if img.get("bytes") is not None:
            with Image.open(io.BytesIO(img["bytes"])) as im:
                return im.copy()

        if img.get("path") is not None:
            with Image.open(img["path"]) as im:
                return im.copy()

    if isinstance(img, (bytes, bytearray)):
        with Image.open(io.BytesIO(img)) as im:
            return im.copy()

    if isinstance(img, str):
        with Image.open(img) as im:
            return im.copy()

    raise TypeError(f"Unsupported image type: {type(img)}")


def process_and_normalize(img, shape=(1, 3, 224, 224)):
    """Resizes, formats, and applies standard ImageNet normalization."""
    width, height = shape[3], shape[2]

    try:
        resample = Image.Resampling.BILINEAR
    except AttributeError:
        resample = Image.BILINEAR

    img = coerce_to_pil_image(img)
    img = img.convert("RGB")
    img = img.resize((width, height), resample)

    img_data = np.array(img).astype(np.float32) / 255.0
    img_data = np.transpose(img_data, (2, 0, 1))

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    img_data = (img_data - mean) / std

    return np.expand_dims(img_data, axis=0)


def get_token_arg(hf_token=None, use_auth_token=False):
    if hf_token is not None:
        return hf_token

    if use_auth_token:
        return True

    return None


def download_validation_parquets_only(
    parquet_dir,
    hf_token=None,
    use_auth_token=False,
):
    """
    Download/cache ONLY:
        data/validation-*.parquet

    This should not download the ImageNet train shards.
    """
    os.makedirs(parquet_dir, exist_ok=True)

    token = get_token_arg(
        hf_token=hf_token,
        use_auth_token=use_auth_token,
    )

    print("[*] Downloading/caching ImageNet validation parquet shards only.")
    print(f"[*] Local validation parquet folder: {parquet_dir}")
    print("[*] Pattern: data/validation-*.parquet")

    snapshot_dir = snapshot_download(
        repo_id="ILSVRC/imagenet-1k",
        repo_type="dataset",
        allow_patterns=["data/validation-*.parquet"],
        local_dir=parquet_dir,
        token=token,
    )

    parquet_files = sorted(
        glob.glob(os.path.join(snapshot_dir, "data", "validation-*.parquet"))
    )

    if not parquet_files:
        parquet_files = sorted(
            glob.glob(
                os.path.join(parquet_dir, "**", "validation-*.parquet"),
                recursive=True,
            )
        )

    if not parquet_files:
        raise RuntimeError(
            "No validation parquet files found. "
            "The Hugging Face repo layout may have changed."
        )

    print(f"[*] Found {len(parquet_files)} validation parquet files.")

    return parquet_files


def load_local_validation_dataset(parquet_files, arrow_cache_dir=None):
    """
    Load local validation parquets as an indexable map-style dataset.

    This enables true random-access shuffling by index.
    """
    kwargs = {}

    if arrow_cache_dir is not None:
        os.makedirs(arrow_cache_dir, exist_ok=True)
        kwargs["cache_dir"] = arrow_cache_dir

    print("[*] Loading local validation parquet files as an indexable dataset.")
    print("[*] This may build an Arrow cache the first time.")

    dataset = load_dataset(
        "parquet",
        data_files={"validation": parquet_files},
        split="validation",
        **kwargs,
    )

    return dataset


def generate_splits(
    base_folder="imagenet-1k_inputs",
    num_calib=256,
    num_eval=512,
    num_test=5000,
    shape=(1, 3, 224, 224),
    parquet_dir="imagenet_validation_parquet",
    arrow_cache_dir="imagenet_arrow_cache",
    seed=42,
    hf_token=None,
    use_auth_token=False,
    clean=False,
    skip_download=False,
):
    if not HAS_DEPS:
        print("[!] ERROR: required libraries are missing.")
        print("    Try: pip install datasets huggingface_hub")
        return

    if clean and os.path.isdir(base_folder):
        print(f"[*] Removing existing output folder: {base_folder}")
        shutil.rmtree(base_folder)

    splits = {
        "calib": {
            "count": num_calib,
            "dir": os.path.join(base_folder, "calib"),
        },
        "ga_eval": {
            "count": num_eval,
            "dir": os.path.join(base_folder, "ga_eval"),
        },
        "final_test": {
            "count": num_test,
            "dir": os.path.join(base_folder, "final_test"),
        },
    }

    split_order = ["calib", "ga_eval", "final_test"]

    targets = {
        "calib": num_calib,
        "ga_eval": num_eval,
        "final_test": num_test,
    }

    counts = {
        "calib": 0,
        "ga_eval": 0,
        "final_test": 0,
    }

    total_needed = num_calib + num_eval + num_test

    os.makedirs(base_folder, exist_ok=True)

    labels_files = {}

    try:
        for name, info in splits.items():
            os.makedirs(info["dir"], exist_ok=True)

            label_path = os.path.join(base_folder, f"ground_truth.{name}.txt")
            labels_files[name] = open(label_path, "w")

        if skip_download:
            print("[*] Skipping download and using existing local parquet files.")
            parquet_files = sorted(
                glob.glob(
                    os.path.join(parquet_dir, "**", "validation-*.parquet"),
                    recursive=True,
                )
            )

            if not parquet_files:
                raise RuntimeError(
                    f"--skip_download was set, but no validation parquet files "
                    f"were found under: {parquet_dir}"
                )
        else:
            parquet_files = download_validation_parquets_only(
                parquet_dir=parquet_dir,
                hf_token=hf_token,
                use_auth_token=use_auth_token,
            )

        dataset = load_local_validation_dataset(
            parquet_files=parquet_files,
            arrow_cache_dir=arrow_cache_dir,
        )

        validation_size = len(dataset)

        print(f"[*] Validation images available: {validation_size}")
        print(f"[*] Requested successfully processed images: {total_needed}")

        if total_needed > validation_size:
            raise RuntimeError(
                f"Requested {total_needed} images, but validation split only has "
                f"{validation_size} images."
            )

        print(f"[*] Creating true shuffled permutation with seed={seed}.")
        all_indices = list(range(validation_size))
        rng = random.Random(seed)
        rng.shuffle(all_indices)

        pool_pos = 0

        print("[*] Dispatching shuffled validation images to splits.")

        for split_name in split_order:
            target = targets[split_name]
            out_dir = splits[split_name]["dir"]
            lf = labels_files[split_name]

            print(f"\n--- Generating {split_name} ({target} images) ---")

            while counts[split_name] < target:
                if pool_pos >= len(all_indices):
                    raise RuntimeError(
                        "Ran out of validation images before filling all splits."
                    )

                idx = all_indices[pool_pos]
                pool_pos += 1

                try:
                    item = dataset[idx]
                    img = item["image"]
                    label = item["label"]

                    data = process_and_normalize(img, shape)

                    local_i = counts[split_name]
                    filename = f"input_{local_i:04d}.npy"
                    file_path = os.path.join(out_dir, filename)

                    np.save(file_path, data)

                    lf.write(f"{split_name}/{filename},{label}\n")

                    counts[split_name] += 1

                    if counts[split_name] % 100 == 0 or counts[split_name] == target:
                        print(
                            f"    -> Saved "
                            f"{counts[split_name]}/{target} images."
                        )

                except Exception as e:
                    print(f"    [!] Failed to process validation index {idx}: {e}")
                    print("    [!] Skipping this image and using the next shuffled one.")

    finally:
        for lf in labels_files.values():
            try:
                lf.close()
            except Exception:
                pass

    print("\n[*] Finished.")
    print(f"[*] Shuffled validation indices consumed: {pool_pos}")

    all_ok = True

    for name in split_order:
        wanted = targets[name]
        got = counts[name]

        if got != wanted:
            all_ok = False
            print(f"[!] {name}: saved {got}/{wanted}")
        else:
            print(f"[*] {name}: saved {got}/{wanted}")

    if all_ok:
        print(f"\n[*] Complete! Mutually exclusive datasets created in '{base_folder}'.")
    else:
        print(f"\n[!] Incomplete datasets created in '{base_folder}'.")

    print("[*] Ground truth files:")
    print(f"    {os.path.join(base_folder, 'ground_truth.calib.txt')}")
    print(f"    {os.path.join(base_folder, 'ground_truth.ga_eval.txt')}")
    print(f"    {os.path.join(base_folder, 'ground_truth.final_test.txt')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Generate non-overlapping ImageNet validation splits using "
            "validation-only parquet download plus true index shuffle."
        )
    )

    parser.add_argument(
        "--base_folder",
        type=str,
        default="imagenet-1k_inputs",
        help="Root folder for generated splits.",
    )

    parser.add_argument(
        "--num_calib",
        type=int,
        default=256,
        help="Images for PTQ calibration.",
    )

    parser.add_argument(
        "--num_eval",
        type=int,
        default=512,
        help="Images for GA fitness evaluation.",
    )

    parser.add_argument(
        "--num_test",
        type=int,
        default=5000,
        help="Images for final paper graphs.",
    )

    parser.add_argument(
        "--parquet_dir",
        type=str,
        default="imagenet_validation_parquet",
        help=(
            "Folder where validation parquet shards are downloaded/cached. "
            "Only data/validation-*.parquet is downloaded."
        ),
    )

    parser.add_argument(
        "--arrow_cache_dir",
        type=str,
        default="imagenet_arrow_cache",
        help="Folder for Hugging Face datasets Arrow cache.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for true validation index shuffle.",
    )

    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="Optional Hugging Face token string for gated ImageNet access.",
    )

    parser.add_argument(
        "--use_auth_token",
        action="store_true",
        help=(
            "Use locally cached Hugging Face token. "
            "Run `hf auth login` first."
        ),
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing output base_folder before generating.",
    )

    parser.add_argument(
        "--skip_download",
        action="store_true",
        help=(
            "Do not call snapshot_download. Use existing validation parquet files "
            "under --parquet_dir."
        ),
    )

    args = parser.parse_args()

    generate_splits(
        base_folder=args.base_folder,
        num_calib=args.num_calib,
        num_eval=args.num_eval,
        num_test=args.num_test,
        parquet_dir=args.parquet_dir,
        arrow_cache_dir=args.arrow_cache_dir,
        seed=args.seed,
        hf_token=args.hf_token,
        use_auth_token=args.use_auth_token,
        clean=args.clean,
        skip_download=args.skip_download,
    )

