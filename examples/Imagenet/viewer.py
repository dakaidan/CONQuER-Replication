import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import argparse
import os
import glob
import sys

def is_headless():
    """Detects if the script is running in a headless environment (no GUI)."""
    # If on Linux/Mac and no DISPLAY variable is set, it's headless (WSL, SSH, Docker)
    if sys.platform.startswith('linux') or sys.platform == 'darwin':
        if not os.environ.get('DISPLAY'):
            return True

    # If matplotlib is actively using the non-interactive Agg backend
    if matplotlib.get_backend().lower() == 'agg':
        return True

    return False

# Set the backend to Agg immediately if we are headless to prevent warnings entirely
HEADLESS = is_headless()
if HEADLESS:
    matplotlib.use('Agg')

def unnormalize_and_format(img_data):
    """
    Reverses the ImageNet normalization and channel swapping applied during generation.
    Expected input shape: (3, 224, 224)
    """
    # ImageNet Mean & Std
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)

    # Reverse normalization: (data * std) + mean
    img_data = (img_data * std) + mean

    # CHW to HWC (Channels Last) for Matplotlib
    img_data = np.transpose(img_data, (1, 2, 0))

    # Clip values to [0, 1] to handle floating point inaccuracies
    img_data = np.clip(img_data, 0.0, 1.0)

    return img_data

def view_single(filepath):
    """Loads and plots a single .npy file."""
    data = np.load(filepath)

    # Remove the batch dimension: (1, 3, 224, 224) -> (3, 224, 224)
    img_data = data[0]

    display_img = unnormalize_and_format(img_data)

    plt.figure(figsize=(5, 5))
    plt.imshow(display_img)
    plt.title(os.path.basename(filepath))
    plt.axis('off')

    if HEADLESS:
        save_path = f"preview_{os.path.basename(filepath)}.png"
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Headless mode: Saved preview to '{save_path}'")
    else:
        print("Interactive mode: Opening viewer window...")
        plt.show()

def view_directory(dirpath):
    """Loads all .npy files in a directory and plots them in a grid."""
    file_paths = glob.glob(os.path.join(dirpath, "*.npy"))

    if not file_paths:
        print(f"No .npy files found in '{dirpath}'.")
        return

    num_files = len(file_paths)
    print(f"Found {num_files} files. Generating grid...")

    # Calculate grid dimensions (roughly square)
    cols = int(np.ceil(np.sqrt(num_files)))
    rows = int(np.ceil(num_files / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))

    # Handle the case where there's only 1 row/col to keep axes iterable
    if num_files == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, filepath in enumerate(file_paths):
        data = np.load(filepath)
        display_img = unnormalize_and_format(data[0])

        axes[i].imshow(display_img)
        axes[i].set_title(os.path.basename(filepath))
        axes[i].axis('off')

    # Hide any unused subplots if the grid is larger than the number of files
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()

    if HEADLESS:
        save_path = "preview_grid.png"
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Headless mode: Saved preview grid to '{save_path}'")
    else:
        print("Interactive mode: Opening viewer window...")
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize .npy image tensors.")
    parser.add_argument("path", type=str, help="Path to a single .npy file or a directory of .npy files")

    args = parser.parse_args()

    if os.path.isfile(args.path) and args.path.endswith('.npy'):
        view_single(args.path)
    elif os.path.isdir(args.path):
        view_directory(args.path)
    else:
        print("Error: Path must be a valid .npy file or a directory.")