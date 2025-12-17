import numpy as np
import os
import scipy.io as sio
from pyflann import FLANN
import random
import math
from PIL import Image


import cv2 as cv            #TODO REMOVE LATER
COMPARE = True             #TODO REMOVE LATER

def part1(path_to_refimg, path_images_dir, path_feature_dir, path_output_dir):

    # load reference image and its keypoints
    ref_base_name = os.path.splitext(path_to_refimg)[0].split("/")[-1]
    
    ref_keypoints_xy, ref_descriptors = retrieve_keypoints(ref_base_name, path_feature_dir)
    if COMPARE:
        im_ref = cv.imread(path_to_refimg)
    

    # Supported image extensions
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')


    for fname in os.listdir(path_images_dir):
        if fname.lower().endswith(exts):
            try:
                
                # for each image retrieve the extract keypoints 
                img_keypoints_xy, img_descriptors = retrieve_keypoints(fname, path_feature_dir)


                idx1, idx2, distances = find_matches_flann(ref_descriptors, img_descriptors, 0.50)

                # Get matched keypoint coordinates
                matched_ref_kp = ref_keypoints_xy[idx1]
                matched_img_kp = img_keypoints_xy[idx2]

                k = math.ceil((math.log(1-0.999)) / math.log(1- 0.5**4))     #4 points minimum, 99,9% chance of finding correct solution
                im1 = np.array(Image.open(path_images_dir + fname))

                h1, w1 = im1.shape[:2]
                best_inliers = ransac_homography(matched_img_kp, matched_ref_kp, iterations=k, threshold=0.01*h1) # thresold = 1% of the image size

                #TODO decidir se é possivel homografia pelo numero de inliers? poucos inliners -> provalvelmente a referencia não aparece na imagem 

                inlier_mask = np.zeros(len(matched_ref_kp), dtype=bool)
                inlier_mask[best_inliers] = True

                pts_ref_inliers = matched_ref_kp[inlier_mask]
                pts_img_inliers = matched_img_kp[inlier_mask]
                
                print("\nNumber of inliers: ", len(pts_ref_inliers))

                H = compute_homography(pts_img_inliers, pts_ref_inliers)

                print(f"{fname} - Homography: \n {H}")

                #store homography
                
                # Create output folder if it doesn't exist
                os.makedirs(path_output_dir, exist_ok=True)

                base_name = os.path.splitext(fname)[0]
                homography_filename = f"homography_{base_name}.mat"
                homography_path = os.path.join(path_output_dir, homography_filename)
                sio.savemat(homography_path, {"H": H})
                print(f"Saved homography to {homography_filename}")
                print("---")

                if COMPARE:
                    im = cv.imread(path_images_dir + fname)
                    height, width = im_ref.shape[:2]
                    warped = cv.warpPerspective(im, H, (width, height))                            
                    side = np.hstack((warped, cv.resize(im_ref, (int(im_ref.shape[1]*warped.shape[0]/im_ref.shape[0]), warped.shape[0]))))
                    compare_filename = f"compare_{base_name}.jpg"
                    compare_path = os.path.join(path_output_dir, compare_filename)
                    cv.imwrite(compare_path, side)
                
            except Exception as e:
                print(f"Failed to process {fname}: {e}")



def retrieve_keypoints(fname, path_feature_dir):
    base_name = os.path.splitext(fname)[0]

    features_path = os.path.join(path_feature_dir, f"{base_name}.mat")

    # Load the .mat file
    mat_data = sio.loadmat(features_path)
    combined = mat_data['kp']

    

    # Split back into keypoints and descriptors
    keypoints_xy = combined[:2, :].T  # First 2 rows -> (N, 2)
    descriptors = combined[2:, :].T   # Remaining 128 rows -> (N, 128)
    
    return keypoints_xy, descriptors

#TODO experimentar com brute force
def find_matches_flann(des1, des2, ratio_threshold=0.75):

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        raise RuntimeError("Insufficient descriptors")
    
    # Initialize FLANN
    flann = FLANN()

    # Build index on des2 and find 2 nearest neighbors for each descriptor in des1
    indices, distances = flann.nn(des2, des1, 2, algorithm='kdtree', trees=30, checks=500)
    
    # Apply Lowe's ratio test
    mask = distances[:, 0] < ratio_threshold * distances[:, 1]
    
    idx1 = np.where(mask)[0]
    idx2 = indices[mask, 0]
    dists = distances[mask, 0]
    
    # Sort by distance
    sort_order = np.argsort(dists)
    idx1 = idx1[sort_order]
    idx2 = idx2[sort_order]
    dists = dists[sort_order]

    
    return idx1, idx2, dists


def ransac_homography(pts1, pts2, threshold = 1.0, iterations = 1000):

    best_inliers = []

    for i in range(iterations):

        #select random set of 4 points
        idx =  random.sample(range(0, len(pts1)), 4)
        pts1_sample = pts1[idx]
        pts2_sample = pts2[idx]

        H = compute_homography(pts1_sample, pts2_sample)

        pts1_projected = apply_homography(pts1, H)

        errors = np.linalg.norm(pts2 - pts1_projected, axis=1)

        inliers = np.where(errors < threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            


    return best_inliers

def apply_homography(pts, H):

    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])     # (N, 3)

    projected = (H @ pts_h.T).T                               # (N, 3)

    projected /= projected[:, 2:3]                            # divide by w

    return projected[:, :2]                                   # (N, 2)



def compute_homography(points_src, points_dst):

    assert points_src.shape == points_dst.shape and points_src.shape[0] >= 4, "At least 4 point correspondences are required."

    N = points_src.shape[0]
    A = []

    for i in range(N):
        x_src, y_src = points_src[i]
        x_dst, y_dst = points_dst[i]
        A.append([-x_src, -y_src, -1, 0, 0, 0, x_dst * x_src, x_dst * y_src, x_dst])
        A.append([0, 0, 0, -x_src, -y_src, -1, y_dst * x_src, y_dst * y_src, y_dst])

    A = np.array(A)
    U, S, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)

    return H