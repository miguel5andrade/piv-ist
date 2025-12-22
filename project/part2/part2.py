
import numpy as np
import os
import scipy.io as sio
from pyflann import FLANN
import random
import math





def part2(path_to_refimg_dir, path_images_dir, path_output_dir, path_feature_dir='features'):
    
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

    # Load reference image, keypoints, depth, and intrinsics
    for fname in os.listdir(path_to_refimg_dir):
        if fname.lower().endswith(exts):
            ref_fname = fname
            ref_keypoints_xy, ref_descriptors = retrieve_keypoints(fname, path_feature_dir)
            break
    
    # Load reference depth and camera intrinsics
    ref_base_name = os.path.splitext(ref_fname)[0]
    ref_depth_path = os.path.join(path_to_refimg_dir, f"templatedepth.mat")
    ref_depth_data = sio.loadmat(ref_depth_path)
    ref_depth = ref_depth_data['depth']
    K = ref_depth_data['K']


    # Backproject keypoints to 3D for matching
    ref_keypoints_3d, ref_valid_mask = backproject_to_3d(ref_keypoints_xy, ref_depth, K)


    for fname in os.listdir(path_images_dir):
        if fname.lower().endswith(exts):
            try:
                print(f"--------Processing {fname}-------------")
                # Extract keypoints for current image
                img_keypoints_xy, img_descriptors = retrieve_keypoints(fname, path_feature_dir)
                
                # Load depth map for current image
                base_name = os.path.splitext(fname)[0]
                seq_number = base_name.split("_")[1] #base_name is frame_NNNN, seq_number will have NNNN
                depth_path = os.path.join(path_images_dir, f"{base_name}.mat")
                depth_data = sio.loadmat(depth_path)
                img_depth = depth_data['depth']
                K = depth_data['K']

                
                
                # Backproject keypoints to 3D for matching
                img_keypoints_3d, img_valid_mask = backproject_to_3d(img_keypoints_xy, img_depth, K)

                # Find matches

                idx1, idx2, distances = find_matches_flann(ref_descriptors, img_descriptors, 0.50)
                
                print(f"Number of matches by SIFT: {len(idx1)}")
                # Filter matches to only include those with valid 3D coordinates
                valid_matches = ref_valid_mask[idx1] & img_valid_mask[idx2]
                idx1 = idx1[valid_matches]
                idx2 = idx2[valid_matches]
                
                print(f"Number of 3d matches: {len(idx1)}")

                if len(idx1) < 6:
                    print(f"Insufficient valid 3D matches for {fname}: {len(idx1)}")
                    continue

                # Get matched 3D points
                matched_ref_3d = ref_keypoints_3d[idx1]
                matched_img_3d = img_keypoints_3d[idx2]

                # RANSAC with 3D points
                k = math.ceil((math.log(1-0.999)) / math.log(1- 0.5**6))


                best_inliers = ransac_procrustes(matched_img_3d, matched_ref_3d, 
                                                 iterations=k, threshold=0.15) #15cm of threshold

                inlier_mask = np.zeros(len(matched_ref_3d), dtype=bool)
                inlier_mask[best_inliers] = True

                pts_ref_inliers = matched_ref_3d[inlier_mask]
                pts_img_inliers = matched_img_3d[inlier_mask]

                print(f"\n{fname} - Number of RANSAC inliers: {len(pts_ref_inliers)}")

                
            
                # Compute final Procrustes with inliers
                R, t = compute_procrustes(pts_img_inliers, pts_ref_inliers)

                print(f"R:\n{R}\nt:\n{t}")

                # Save transformation
                os.makedirs(path_output_dir, exist_ok=True)
                transform_filename = f"transform_{seq_number}.mat"
                transform_path = os.path.join(path_output_dir, transform_filename)
                sio.savemat(transform_path, {"R": R, "T": t})
                print(f"Saved transform to {transform_filename}")
                
               
                
                ransac_plane_image, inliers_plane = ransac_plane(pts_img_inliers, threshold=0.01, iterations=100)

                dominant_plane = compute_plane(pts_img_inliers[inliers_plane]) # normal, d     

                print("Dominant plane: " + str(dominant_plane))           

               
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


def ransac_procrustes(pts1, pts2, threshold = 1.0, iterations = 1000):

    best_inliers = []

    for i in range(iterations):

        #select random set of 6 points
        idx =  random.sample(range(0, len(pts1)), 6)
        pts1_sample = pts1[idx]
        pts2_sample = pts2[idx]

        R, t = compute_procrustes(pts1_sample, pts2_sample)

        pts1_projected = apply_transformation(pts1, R, t)

        errors = np.linalg.norm(pts2 - pts1_projected, axis=1)

        inliers = np.where(errors < threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            


    return best_inliers



def apply_transformation(pts, R, t):

    transformed = (R @ pts.T + t).T  # (N, 3)

    return transformed                                # (N, 3)


# points_img and points_ref are (N, 3)
#
def compute_procrustes(points_img, points_ref):

    assert points_img.shape == points_ref.shape and points_img.shape[0] >= 6, "At least 6 point correspondences are required."

    #points_img and points_ref are (N, 3), first lets convert them to (3,N) to use the professor's notation
    points_img = points_img.T #(3,N) 
    points_ref = points_ref.T # (3,N) 

    # Center the points
    
    # compute mean  
    # Points are (3, N), compute centroids
    mean_img = np.mean(points_img, axis=1, keepdims=True)  # (3, 1)
    mean_ref = np.mean(points_ref, axis=1, keepdims=True)  # (3, 1)
    
    # Center the points
    points_img_centered = points_img - mean_img  # (3, N)
    points_ref_centered = points_ref - mean_ref  # (3, N)

  
    U, S, Vt = np.linalg.svd(points_ref_centered.dot(points_img_centered.T))

    normalizer = np.array([[1, 0, 0], 
                          [0, 1, 0],
                          [0, 0, np.linalg.det(U.dot(Vt))]])

    # R = U normalizer Vt
    R = (U.dot(normalizer)).dot(Vt) # (3,3)


    # Compute translation
    t = mean_ref - R.dot(mean_img)  # (3, 1)

    return R, t


def backproject_to_3d(keypoints_2d, depth_map, K):
    
    N = keypoints_2d.shape[0]
    points_3d = np.zeros((N, 3))
    valid_mask = np.zeros(N, dtype=bool)
    
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    for i, (x, y) in enumerate(keypoints_2d):
        # Get integer pixel coordinates
        u = int(round(x))
        v = int(round(y))
        
        # Check bounds
        if 0 <= u < depth_map.shape[1] and 0 <= v < depth_map.shape[0]:
            Z = depth_map[v, u]
            
            # Check if depth is valid
            if Z > 0 and not np.isnan(Z):
                # Backproject to 3D
                X = (x - cx) * Z / fx
                Y = (y - cy) * Z / fy
                points_3d[i] = [X, Y, Z]
                valid_mask[i] = True
    
    return points_3d, valid_mask


def compute_plane(points):
    
    # Fit plane ax + by + cz + d = 0 to points using SVD
    centroid = np.mean(points, axis=0)
    centered_points = points - centroid
    _, _, vh = np.linalg.svd(centered_points)
    normal = vh[-1, :]  # Normal vector is last row of V^T
    d = -normal.dot(centroid)
    return normal, d # d is the offset


def ransac_plane(points, threshold=0.01, iterations=1000):
    best_inliers = []
    best_plane = None

    for _ in range(iterations):
        # Randomly sample 3 points to define a plane
        sample_indices = random.sample(range(points.shape[0]), 3)
        sample_points = points[sample_indices]
        
        normal, d = compute_plane(sample_points)
        
        # Compute distances of all points to the plane
        distances = np.abs(points.dot(normal) + d) / np.linalg.norm(normal)
        
        # Identify inliers
        inliers = np.where(distances < threshold)[0]
        
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_plane = (normal, d)
    
    return best_plane, best_inliers

