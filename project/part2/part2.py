import numpy as np
import os
import scipy.io as sio
from pyflann import FLANN
import random
import math
from PIL import Image



COMPARE = True             #TODO REMOVE LATER



def part2(path_to_refimg_dir, path_images_dir, path_output_dir, path_feature_dir='features'):
    
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

    # Load reference image, keypoints, depth, and intrinsics
    for fname in os.listdir(path_to_refimg_dir):
        if fname.lower().endswith(exts):
            ref_fname = fname
            ref_keypoints_xy, ref_descriptors = retrieve_keypoints(fname, path_feature_dir)
            break
    
    # Load reference depth and camera intrinsics
    ref_depth_path = os.path.join(path_to_refimg_dir, f"templatedepth.mat")
    ref_depth_data = sio.loadmat(ref_depth_path)
    ref_depth = ref_depth_data['depth']
    K = ref_depth_data['K']


    # Backproject keypoints to 3D for matching
    ref_keypoints_3d, ref_valid_mask = backproject_to_3d(ref_keypoints_xy, ref_depth, K)

    # Load reference RGB image
    if COMPARE: #TODO REMOVE LATER
        ref_rgb_path = os.path.join(path_to_refimg_dir, ref_fname)
        ref_rgb = np.array(Image.open(ref_rgb_path))
        
        # Backproject ALL reference pixels to 3D (full point cloud with colors)
        ref_full_cloud, ref_colors = depth_to_point_cloud_with_color(ref_depth, ref_rgb, K)

    T_ref = 10   # require at least this many inliers for direct-to-ref

    prev_keypoints_xy = None
    prev_descriptors = None
    prev_keypoints_3d = None
    prev_valid_mask = None
    R_prev_ref = None
    t_prev_ref = None

   

    for fname in os.listdir(path_images_dir):
        if fname.lower().endswith(exts):
            try:
                print(f"--------Processing {fname}-------------")
                # Extract keypoints for current image
                img_keypoints_xy, img_descriptors = retrieve_keypoints(fname, path_feature_dir)
                
                # Load depth map for current image
                base_name = os.path.splitext(fname)[0]
                seq_num = base_name.split("_")[1] #base_name is frame_NNNN, seq_num is NNNN
                depth_path = os.path.join(path_images_dir, f"{base_name}.mat")
                depth_data = sio.loadmat(depth_path)
                img_depth = depth_data['depth']
                K = depth_data['K']

                

                if COMPARE:
                    # Load current RGB image
                    img_rgb_path = os.path.join(path_images_dir, fname)
                    img_rgb = np.array(Image.open(img_rgb_path))
                    
                    # Backproject ALL current image pixels to 3D (full point cloud with colors)
                    img_full_cloud, img_colors = depth_to_point_cloud_with_color(img_depth, img_rgb, K)
                
                # Backproject keypoints to 3D for matching
                img_keypoints_3d, img_valid_mask = backproject_to_3d(img_keypoints_xy, img_depth, K)

                # Find matches with reference
                idx1, idx2, distances = find_matches_flann(ref_descriptors, img_descriptors, 0.50)
                
                print(f"Number of matches by SIFT: {len(idx1)}")
                # Filter matches to only include those with valid 3D coordinates
                valid_matches = ref_valid_mask[idx1] & img_valid_mask[idx2]
                idx1 = idx1[valid_matches]
                idx2 = idx2[valid_matches]
                
                print(f"Number of 3d matches: {len(idx1)}")


                # Get matched 3D points
                matched_ref_3d = ref_keypoints_3d[idx1]
                matched_img_3d = img_keypoints_3d[idx2]

                # RANSAC with 3D points
                k = math.ceil((math.log(1-0.999)) / math.log(1- 0.5**6))

                best_inliers = ransac_procrustes(matched_img_3d, matched_ref_3d, 
                                                 iterations=k, threshold=0.15)

                inlier_mask = np.zeros(len(matched_ref_3d), dtype=bool)
                inlier_mask[best_inliers] = True

                pts_ref_inliers = matched_ref_3d[inlier_mask]
                pts_img_inliers = matched_img_3d[inlier_mask]

                print(f"\n{fname} - Number of RANSAC inliers: {len(pts_ref_inliers)}")

                n_inliers_ref = len(pts_ref_inliers)

                # There are enough inliers for direct transform or no previous transform exists
                if n_inliers_ref >= T_ref or R_prev_ref is None:
                    R, t = compute_procrustes(pts_img_inliers, pts_ref_inliers)
                    print(f"{fname} - Direct to reference")
    
                else:
                    print(f"{fname} - Trying to compose with previous image")
                    # Compute transformation ( composed with previous)
                    R, t = compute_transform_with_composition(
                        prev_descriptors, prev_keypoints_3d, prev_valid_mask,
                        img_descriptors, img_keypoints_3d, img_valid_mask,
                        R_prev_ref, t_prev_ref,
                        T_ref, k, fname
                    )

               
                

                print(f"{fname} - Transformation:\nR:\n{R}\nt:\n{t}")

                # update previous
                prev_descriptors = img_descriptors
                prev_keypoints_3d = img_keypoints_3d
                prev_valid_mask = img_valid_mask
                R_prev_ref = R
                t_prev_ref = t

                if COMPARE:
                    # ref_rgb and img_rgb already loaded when COMPARE is True
                    draw_image_matches(
                        ref_rgb, img_rgb,
                        ref_keypoints_xy, img_keypoints_xy,
                        idx1, idx2,
                        inlier_mask=inlier_mask
                    )

                # Save transformation
                os.makedirs(path_output_dir, exist_ok=True)
                transform_filename = f"transform_{seq_num}.mat"
                transform_path = os.path.join(path_output_dir, transform_filename)
                sio.savemat(transform_path, {"R": R, "T": t})
                print(f"Saved transform to {transform_filename}")
                
               
                
                if len(pts_img_inliers) >= 3:
                    ransac_plane_image, inliers_plane = ransac_plane(pts_img_inliers, threshold=0.01, iterations=100)

                    dominant_plane = compute_plane(pts_img_inliers[inliers_plane]) # normal, d     

                    print("Dominant plane: " + str(dominant_plane))           

                    if COMPARE:
                        show_two_clouds(ref_full_cloud, ref_colors, img_full_cloud, img_colors, R, t, plane_params=dominant_plane)
                else:
                    print(f"Insufficient inliers for plane fitting: {len(pts_img_inliers)}")
                    if COMPARE:
                        show_two_clouds(ref_full_cloud, ref_colors, img_full_cloud, img_colors, R, t, plane_params=None)

                print("---")
               
            except Exception as e:
                print(f"Failed to process {fname}: {e}")


def compute_transform_with_composition(
    prev_descriptors, prev_keypoints_3d, prev_valid_mask,
    img_descriptors, img_keypoints_3d, img_valid_mask,
    R_prev_ref, t_prev_ref,
    T_ref, k, fname
):
    
    
    
    # Try composing with previous frame
    if prev_descriptors is None or prev_keypoints_3d is None or prev_valid_mask is None:
        # First image, cannot do transition to previous
        return R_prev_ref, t_prev_ref
    
    # Find matches to previous image
    idxp1, idxp2, distp = find_matches_flann(prev_descriptors, img_descriptors, 0.50)
    
    # Filter matches to only include those with valid 3D coordinates
    valid_matches_prev = prev_valid_mask[idxp1] & img_valid_mask[idxp2]
    idxp1 = idxp1[valid_matches_prev]
    idxp2 = idxp2[valid_matches_prev]
    
    if len(idxp1) < 6:
        return R_prev_ref, t_prev_ref
    
    matched_prev_3d = prev_keypoints_3d[idxp1]
    matched_img2_3d = img_keypoints_3d[idxp2]
    
    # RANSAC for img->prev transform
    best_inliers2 = ransac_procrustes(
        matched_img2_3d, matched_prev_3d,
        iterations=k,
        threshold=0.15
    )
    
    inlier_mask2 = np.zeros(len(matched_prev_3d), dtype=bool)
    inlier_mask2[best_inliers2] = True
    
    pts_prev_inliers = matched_prev_3d[inlier_mask2]
    pts_img2_inliers = matched_img2_3d[inlier_mask2]
    
    n_inliers_step = len(pts_prev_inliers)
    print(f"Number of inliers (img->prev): {n_inliers_step}")
    
    if n_inliers_step >= T_ref:
        R_img_prev, t_img_prev = compute_procrustes(pts_img2_inliers, pts_prev_inliers)
        
        # Chain: (prev->ref) @ (img->prev) = img->ref
        R = R_prev_ref @ R_img_prev
        t = R_prev_ref @ t_img_prev + t_prev_ref
        print(f"{fname} - Composed from previous")
        return R, t
    else:
        return R_prev_ref, t_prev_ref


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

    if len(pts1) < 6:
        print("Number of matches is lower than 6, ransac wont continue") 
        return []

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


#TODO REMOVE LATER
import open3d as o3d
import numpy as np

def show_two_clouds(pts_ref, colors_ref, pts_img, colors_img, R, t, plane_params=None):
    geometries = []
    
    # Reference Cloud
    pcd_ref = o3d.geometry.PointCloud()
    pcd_ref.points = o3d.utility.Vector3dVector(pts_ref)
    pcd_ref.colors = o3d.utility.Vector3dVector(colors_ref / 255.0)
    geometries.append(pcd_ref)

    # Image Cloud (Transformed)
    pts_img_transformed = apply_transformation(pts_img, R, t)
    pcd_img = o3d.geometry.PointCloud()
    pcd_img.points = o3d.utility.Vector3dVector(pts_img_transformed)
    pcd_img.colors = o3d.utility.Vector3dVector(colors_img / 255.0)
    geometries.append(pcd_img)

    # Plane Visualization (Optional)
    if plane_params is not None:
        normal, d = plane_params
        # Create plane in original Image frame
        plane_mesh = create_plane_mesh(normal, d, size=2.5, color=[1, 0, 0]) # Red Plane
        
        # Transform plane to match the aligned Image cloud
        # Construct 4x4 transform matrix
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.flatten()
        plane_mesh.transform(T)
        
        geometries.append(plane_mesh)

    o3d.visualization.draw_geometries(geometries)



#TODO REMOVE LATER
def depth_to_point_cloud_with_color(depth_map, rgb_image, K):
    """
    Convert entire depth map to 3D point cloud with RGB colors.
    
    Args:
        depth_map: (H, W) depth image
        rgb_image: (H, W, 3) RGB image
        K: (3, 3) camera intrinsic matrix
    
    Returns:
        points_3d: (N, 3) array of 3D points with valid depth
        colors: (N, 3) array of RGB colors (values 0-255)
    """
    h, w = depth_map.shape
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    # Create meshgrid of pixel coordinates
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    
    # Flatten
    u = u.flatten()
    v = v.flatten()
    z = depth_map.flatten()
    
    # Get RGB colors
    colors = rgb_image.reshape(-1, 3)
    
    # Filter valid depth values
    valid = (z > 0) & (~np.isnan(z))
    u = u[valid]
    v = v[valid]
    z = z[valid]
    colors = colors[valid]
    
    # Backproject to 3D
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    
    points_3d = np.stack([x, y, z], axis=1)
    
    return points_3d, colors




#TODO REMOVE LATER
import cv2 as cv
import numpy as np

def draw_image_matches(ref_img_rgb, img_rgb, ref_kp_xy, img_kp_xy, idx1, idx2, inlier_mask=None):
    ref_img = ref_img_rgb.copy()
    img = img_rgb.copy()
    
    # Convert to BGR for OpenCV display
    if ref_img.shape[2] == 3:
        ref_img = cv.cvtColor(ref_img, cv.COLOR_RGB2BGR)
        img = cv.cvtColor(img, cv.COLOR_RGB2BGR)

    h1, w1 = ref_img.shape[:2]
    h2, w2 = img.shape[:2]
    H = max(h1, h2)
    canvas = np.zeros((H, w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = ref_img
    canvas[:h2, w1:w1 + w2] = img

    # Default: all matches are green; inliers (if provided) red
    for i, (i1, i2) in enumerate(zip(idx1, idx2)):
       
        if inlier_mask is not None and inlier_mask[i]:
            color = (0, 255, 0)

            x1, y1 = ref_kp_xy[i1]
            x2, y2 = img_kp_xy[i2]
            pt1 = (int(round(x1)), int(round(y1)))
            pt2 = (int(round(x2)) + w1, int(round(y2)))

            cv.circle(canvas, pt1, 3, color, -1)
            cv.circle(canvas, pt2, 3, color, -1)
            cv.line(canvas, pt1, pt2, color, 1)

    cv.imshow("Inliers in Green", canvas)
    cv.waitKey(0)
    cv.destroyAllWindows()

def create_plane_mesh(normal, d, size=1.0, color=[1, 0, 0]):
    """Creates a flat square mesh representing the plane equation ax+by+cz+d=0"""
    # 1. Create a flat quad (box with negligible thickness)
    mesh = o3d.geometry.TriangleMesh.create_box(width=size, height=size, depth=0.00005)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    
    # 2. Center the mesh at the origin
    mesh.translate(np.array([-size/2, -size/2, 0]))
    
    # 3. Compute rotation to align Z-axis (0,0,1) with the plane normal
    z_axis = np.array([0, 0, 1])
    n_norm = normal / np.linalg.norm(normal)
    
    # Axis-Angle rotation
    axis = np.cross(z_axis, n_norm)
    angle = np.arccos(np.dot(z_axis, n_norm))
    
    if np.linalg.norm(axis) > 1e-6:
        axis = axis / np.linalg.norm(axis)
        # Create rotation matrix (Rodrigues formula equivalent in Open3D)
        R_plane = mesh.get_rotation_matrix_from_axis_angle(axis * angle)
        mesh.rotate(R_plane, center=(0,0,0))
    elif np.dot(z_axis, n_norm) < 0:
        # Normal is pointing down (0,0,-1), flip 180
        mesh.rotate(np.diag([1, -1, -1]), center=(0,0,0))

    # 4. Translate to the plane's position (closest point to origin is -d * n)
    offset = -d * n_norm
    mesh.translate(offset)
    
    return mesh