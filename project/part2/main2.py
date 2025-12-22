import os
import cv2
import numpy as np
import scipy.io as sio
from part2 import part2


def get_keypoints(input_folder, fname, output_folder):
    # Prepare filenames
    print(f"Extracting keypoints from {fname}")
    impath = os.path.join(input_folder, fname)
    base_name = os.path.splitext(fname)[0]
    outim_path = os.path.join(output_folder, fname)
    outkp_path = os.path.join(output_folder, f"{base_name}.mat")

    # Load image
    im = cv2.imread(impath)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    imrgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    # Initiate SIFT detector
    sift = cv2.SIFT_create()

    # Find the keypoints and descriptors with SIFT
    kp, des = sift.detectAndCompute(gray, None)
    for k in kp:
        cx, cy = int(k.pt[0]), int(k.pt[1])
        cv2.circle(im, (cx, cy), 2, (0, 0, 255), -1)
    cv2.imwrite(outim_path, im)

    combined = np.concatenate((np.array([k.pt for k in kp], dtype=np.float32).T, des.T), axis=0) 
    sio.savemat(outkp_path, {'kp': combined})


def process_folder(input_folder, output_folder='features'):
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Supported image extensions
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

    # Iterate over all images in folder
    for fname in os.listdir(input_folder):
        if fname.lower().endswith(exts):
            try:
                combined = get_keypoints(input_folder, fname, output_folder)
            except Exception as e:
                print(f"Failed to process {fname}: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run SIFT keypoint extraction on all images in a folder."
    )

    parser.add_argument("ref_img_dir", help="Path to reference image")           # path_to_refimg
    parser.add_argument("images_dir", help="Path to folder containing images")  # path_images_dir
    parser.add_argument("output_dir", help="Path to output folder")             # path_output_dir
    parser.add_argument(
        "--feature_dir",
        default="features",  
        help="Path to folder for feature files (default: features)"
    )

    args = parser.parse_args()

    process_folder(args.ref_img_dir, args.feature_dir)
    process_folder(args.images_dir, args.feature_dir)

    part2(args.ref_img_dir, args.images_dir, args.output_dir,  args.feature_dir,)