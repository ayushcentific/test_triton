import os
import cv2
import numpy as np
import math
from tqdm import tqdm
import tempfile
import subprocess
import shutil
import re

def compute_tight_grid(num_folders):
    sqrt_x = math.sqrt(num_folders)
    floor_x = math.floor(sqrt_x)
    ceil_x = math.ceil(sqrt_x)
    
    if floor_x == ceil_x:
        return floor_x, ceil_x
    floor_diff = abs(num_folders - (floor_x * floor_x))
    ceil_diff = abs(num_folders - (ceil_x * ceil_x))
    if floor_diff <= ceil_diff:
        n, m = floor_x, floor_x + 1
    else:
        n, m = ceil_x, ceil_x
    while n * m < num_folders:
        m += 1
    return n, m


def combine_frames_to_grid_video(root_dir, output_path="output_grid.mp4", fps=30):
    subfolders = sorted(
    [f.path for f in os.scandir(root_dir) if f.is_dir()],
    key=lambda x: int(re.search(r'\d+', os.path.basename(x)).group())
)
    num_folders = len(subfolders)
    if num_folders == 0:
        raise ValueError("No subfolders found in the given path.")

    n, m = compute_tight_grid(num_folders)
    print(f"Detected {num_folders} folders → Grid layout: {n} rows × {m} cols")

    frame_names = sorted(os.listdir(subfolders[0]))
    frame_names = [f for f in frame_names if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not frame_names:
        raise ValueError("No frames found in subfolders.")

    sample_img = cv2.imread(os.path.join(subfolders[0], frame_names[0]))
    if sample_img is None:
        raise ValueError("Unable to read sample image.")
    h, w, _ = sample_img.shape

    grid_height = h * n
    grid_width = w * m

    tmp_dir = tempfile.mkdtemp()
    print(f"Temporary directory: {tmp_dir}")

    # Write combined frames as JPEGs (compressed)
    for idx, frame_name in enumerate(tqdm(frame_names, desc="Processing frames")):
        images = []
        for folder in subfolders:
            frame_path = os.path.join(folder, frame_name)
            img = cv2.imread(frame_path)
            if img is None:
                raise FileNotFoundError(f"Missing frame: {frame_path}")

            folder_name = os.path.basename(folder)
            cv2.putText(img, folder_name, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3, cv2.LINE_AA)
            images.append(img)

        grid_rows = []
        for i in range(0, num_folders, m):
            row_imgs = images[i:min(i + m, num_folders)]
            if len(row_imgs) < m:
                pad_count = m - len(row_imgs)
                row_imgs += [np.zeros_like(sample_img) for _ in range(pad_count)]
            grid_rows.append(np.hstack(row_imgs))

        combined_frame = np.vstack(grid_rows)

        combined_frame = cv2.resize(combined_frame, (grid_width // m, grid_height // n))

        frame_out = os.path.join(tmp_dir, f"frame_{idx:05d}.jpg")
        cv2.imwrite(frame_out, combined_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    # Compress with FFmpeg
    print("Encoding video with FFmpeg (GPU if available)...")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", os.path.join(tmp_dir, "frame_%05d.jpg"),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "28",
        "-movflags", "+faststart",
        output_path
    ]
    subprocess.run(cmd, check=True)
    print(f"Video created: {output_path}")
        

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("Temporary frames removed.")

    
if __name__ == "__main__":
    # Example usage:
    combine_frames_to_grid_video("./api_stream_output", "combined_grid.mp4", fps=30)
