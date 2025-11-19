import numpy as np
import cv2
from scipy.io import loadmat
import open3d as o3d
import matplotlib.pyplot as plt


# ============== NORMALIZATION (Hartley-style) ===================

def normalize_points_2d(x):
    """Normalize 2D points for numerical stability in DLT."""
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    x_centered = x - mean
    dist = np.sqrt(np.sum(x_centered ** 2, axis=1))
    mean_dist = np.mean(dist) if dist.size > 0 else 1.0

    if mean_dist < 1e-9:
        s = 1.0
    else:
        s = np.sqrt(2) / mean_dist

    T = np.array([
        [s, 0, -s * mean[0]],
        [0, s, -s * mean[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    x_h = np.hstack([x, np.ones((x.shape[0], 1))])
    x_h_norm = (T @ x_h.T).T
    return x_h_norm[:, :2], T


def normalize_points_3d(X):
    """Normalize 3D points for numerical stability in DLT."""
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    X_centered = X - mean
    dist = np.sqrt(np.sum(X_centered ** 2, axis=1))
    mean_dist = np.mean(dist) if dist.size > 0 else 1.0

    if mean_dist < 1e-9:
        s = 1.0
    else:
        s = np.sqrt(3) / mean_dist

    T = np.array([
        [s, 0, 0, -s * mean[0]],
        [0, s, 0, -s * mean[1]],
        [0, 0, s, -s * mean[2]],
        [0, 0, 0, 1]
    ], dtype=np.float64)

    X_h = np.hstack([X, np.ones((X.shape[0], 1))])
    X_h_norm = (T @ X_h.T).T
    return X_h_norm[:, :3], T


# ============== DLT: P from 3D–2D (with normalization) =========

def dlt_calibration(world_points, image_points):
    """Direct Linear Transform for camera calibration."""
    N = world_points.shape[0]
    
    if N < 6:
        raise ValueError(f"Need at least 6 points for DLT, got {N}")

    # Normalize points
    Xn, T_X = normalize_points_3d(world_points)
    xn, T_x = normalize_points_2d(image_points)

    # Build matrix A
    A = np.zeros((2 * N, 12), dtype=np.float64)

    for i in range(N):
        X, Y, Z = Xn[i]
        u, v = xn[i]
        A[2 * i] = [X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u]
        A[2 * i + 1] = [0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v]

    # Solve using SVD
    _, _, Vt = np.linalg.svd(A)
    p = Vt[-1, :]
    Pn = p.reshape(3, 4)

    # Denormalize
    T_x_inv = np.linalg.inv(T_x)
    P = T_x_inv @ Pn @ T_X

    return P


# ============== Decompose P = K [R | t] via QR ================

def decompose_P(P):
    """Decompose projection matrix using QR decomposition."""
    M = P[:, :3]
    p4 = P[:, 3]

    Minv = np.linalg.inv(M)
    Q, Rq = np.linalg.qr(Minv)
    
    K = np.linalg.inv(Rq)
    R = np.linalg.inv(Q)

    # Ensure positive diagonal in K
    diag_sign = np.sign(np.diag(K))
    diag_sign[diag_sign == 0] = 1.0
    D = np.diag(diag_sign)
    K = K @ D
    R = np.linalg.inv(D) @ R

    # Normalize K
    K = K / K[2, 2]

    # Ensure det(R) = 1
    if np.linalg.det(R) < 0:
        R = -R
        p4 = -p4

    t = np.linalg.solve(K, p4)

    return K, R, t


# ============== Utility Functions ===============================

def to_uint8_image(im):
    """Convert image to uint8 [0,255]"""
    im = np.asarray(im)
    if im.dtype == np.uint8:
        return im

    im_min = im.min()
    im_max = im.max()

    if im_max <= 1.0:
        im_norm = (im - im_min) / (im_max - im_min + 1e-8)
        im_u8 = (im_norm * 255.0).clip(0, 255).astype(np.uint8)
    else:
        im_u8 = im.clip(0, 255).astype(np.uint8)

    return im_u8


def get_matches_sift(gray1, gray2, max_matches=1000, ratio_threshold=0.75):
    """Find SIFT matches using Lowe's ratio test"""
    sift = cv2.SIFT_create(nfeatures=5000)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        raise RuntimeError("SIFT failed to detect sufficient features")

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    matches = flann.knnMatch(des1, des2, k=2)

    good = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < ratio_threshold * n.distance:
                good.append(m)

    good = sorted(good, key=lambda m: m.distance)
    if len(good) > max_matches:
        good = good[:max_matches]

    print(f"SIFT keypoints: img1={len(kp1)}, img2={len(kp2)}")
    print(f"Matches: total={len(matches)}, after ratio test={len(good)}")
    return kp1, kp2, good


def visualize_matches(img1, img2, kp1, kp2, matches, inlier_mask=None, filename='matches.png'):
    """Visualize feature matches between two images"""
    if img1.ndim == 2:
        img1_rgb = cv2.cvtColor(img1, cv2.COLOR_GRAY2RGB)
    else:
        img1_rgb = img1.copy()
    
    if img2.ndim == 2:
        img2_rgb = cv2.cvtColor(img2, cv2.COLOR_GRAY2RGB)
    else:
        img2_rgb = img2.copy()
    
    if inlier_mask is not None:
        inlier_matches = [m for i, m in enumerate(matches) if inlier_mask[i]]
        outlier_matches = [m for i, m in enumerate(matches) if not inlier_mask[i]]
        
        img_matches = cv2.drawMatches(
            img1_rgb, kp1, img2_rgb, kp2, outlier_matches, None,
            matchColor=(255, 0, 0), singlePointColor=(255, 0, 0),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        
        img_matches = cv2.drawMatches(
            img1_rgb, kp1, img2_rgb, kp2, inlier_matches, img_matches,
            matchColor=(0, 255, 0), singlePointColor=(0, 255, 0),
            flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG
        )
        
        title = f'Matches: {len(inlier_matches)} inliers (green) + {len(outlier_matches)} outliers (red)'
    else:
        img_matches = cv2.drawMatches(
            img1_rgb, kp1, img2_rgb, kp2, matches, None,
            matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        title = f'All {len(matches)} matches'
    
    plt.figure(figsize=(20, 10))
    plt.imshow(img_matches)
    plt.title(title, fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Saved match visualization to {filename}")
    plt.close()


def create_camera_frustum(K, R, t, scale=0.3, color=[1, 0, 0]):
    """Create camera frustum for visualization"""
    C = -R.T @ t
    
    w, h = 2.0, 2.0
    corners_img = np.array([
        [0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]
    ]).T
    
    corners_cam = scale * np.linalg.inv(K) @ corners_img
    corners_world = (R.T @ (corners_cam - t.reshape(3, 1))).T
    
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
    ]
    
    points = np.vstack([
        corners_world,
        corners_world + scale * (corners_world - C),
    ])
    
    for i in range(4):
        lines.append([8, i])
    
    points = np.vstack([points, C.reshape(1, 3)])
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color for _ in range(len(lines))])
    
    return line_set



def main():
    
    # 1) LOAD DATA
    print("\n[1] Loading data...")
    data = loadmat('cams_info.mat', squeeze_me=True, struct_as_record=False)
    cams = data['cams_info']

    cam1 = cams[0]
    cam2 = cams[1]

    img1 = np.asarray(cam1.rgb)
    depth1 = np.asarray(cam1.depth, dtype=np.float64)
    img2 = np.asarray(cam2.rgb)

    f1 = float(cam1.focal_lenght)
    f2 = float(cam2.focal_lenght)

    img1_u8 = to_uint8_image(img1)
    img2_u8 = to_uint8_image(img2)

    H1, W1 = depth1.shape
    H2, W2 = img2_u8.shape[:2]

    print(f"  Image 1: {img1.shape}, Depth: {depth1.shape}")
    print(f"  Image 2: {img2.shape}")

    # 2) BUILD INTRINSIC MATRICES
    print("\n[2] Building intrinsic matrices...")
    fx1, fy1 = f1, f1
    cx1 = (W1 - 1) / 2.0
    cy1 = (H1 - 1) / 2.0

    fx2, fy2 = f2, f2
    cx2 = (W2 - 1) / 2.0
    cy2 = (H2 - 1) / 2.0

    K1 = np.array([[fx1, 0, cx1], [0, fy1, cy1], [0, 0, 1]], dtype=np.float64)
    K2 = np.array([[fx2, 0, cx2], [0, fy2, cy2], [0, 0, 1]], dtype=np.float64)

    # 3) FEATURE MATCHING
    print("\n[3] Finding SIFT matches...")
    gray1 = cv2.cvtColor(img1_u8, cv2.COLOR_RGB2GRAY) if img1_u8.ndim == 3 else img1_u8.copy()
    gray2 = cv2.cvtColor(img2_u8, cv2.COLOR_RGB2GRAY) if img2_u8.ndim == 3 else img2_u8.copy()

    kp1, kp2, good_matches = get_matches_sift(gray1, gray2)

    # 4) BUILD 3D-2D CORRESPONDENCES
    print("\n[4] Building 3D-2D correspondences...")
    world_points = []
    image_points2 = []

    for m in good_matches:
        u1_pt, v1_pt = kp1[m.queryIdx].pt
        u2_pt, v2_pt = kp2[m.trainIdx].pt

        col = int(round(u1_pt))
        row = int(round(v1_pt))

        if col < 0 or col >= W1 or row < 0 or row >= H1:
            continue

        z = float(depth1[row, col])
        if not np.isfinite(z) or z <= 0:
            continue

        X = (u1_pt - cx1) * z / fx1
        Y = (v1_pt - cy1) * z / fy1
        Z = z

        world_points.append([X, Y, Z])
        image_points2.append([u2_pt, v2_pt])

    world_points = np.array(world_points, dtype=np.float64)
    image_points2 = np.array(image_points2, dtype=np.float64)

    print(f"  Valid 3D-2D correspondences: {world_points.shape[0]}")

    if world_points.shape[0] < 6:
        raise RuntimeError(f"Insufficient correspondences")

    # 5) RANSAC TO IDENTIFY INLIERS
    print("\n[5] Running RANSAC...")
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        world_points, image_points2, K2, None,
        iterationsCount=1000, reprojectionError=8.0, confidence=0.99
    )

    if not success or inliers is None:
        raise RuntimeError("RANSAC failed")

    inlier_mask = np.zeros(len(world_points), dtype=bool)
    inlier_mask[inliers.flatten()] = True
    
    print(f"  RANSAC inliers: {len(inliers)}/{len(world_points)}")

    visualize_matches(img1_u8, img2_u8, kp1, kp2, 
                      [good_matches[i] for i in range(len(good_matches)) if i < len(inlier_mask)],
                      inlier_mask, 'matches_with_inliers.png')

    # 6) DLT ON INLIERS
    print("\n[6] Running DLT calibration on inliers...")
    world_points_inliers = world_points[inlier_mask]
    image_points2_inliers = image_points2[inlier_mask]

    P2 = dlt_calibration(world_points_inliers, image_points2_inliers)

    # 7) QR DECOMPOSITION
    print("\n[7] Decomposing P2 with QR...")
    K2_est, R, t = decompose_P(P2)

    print("  Estimated K2:")
    print(f"    {K2_est}")
    print("\n  Rotation R:")
    print(f"    {R}")
    print("\n  Translation t:")
    print(f"    {t}")
    print(f"\n  det(R) = {np.linalg.det(R):.6f}")

    

    # 8) REPROJECTION ERROR
    print("\n[8] Computing reprojection error...")
    ones_col = np.ones((world_points_inliers.shape[0], 1))
    WP_h = np.hstack([world_points_inliers, ones_col])
    proj = (P2 @ WP_h.T).T
    proj = proj / proj[:, 2:3]
    reproj2D = proj[:, :2]

    errors = np.linalg.norm(reproj2D - image_points2_inliers, axis=1)
    print(f"  Mean: {errors.mean():.3f} px, Median: {np.median(errors):.3f} px")

    # 9) BUILD POINT CLOUD - COLOR BY MATCHING CAM2 3D POINTS
    print("\n[9] Building point cloud with depth-based coloring...")

    # Get depth for camera 2
    depth2 = np.asarray(cam2.depth, dtype=np.float64)
    print(f"  Depth 2: {depth2.shape}")

    img2_rgb = img2_u8.copy()
    if img2_rgb.ndim == 2:
        img2_rgb = cv2.cvtColor(img2_rgb, cv2.COLOR_GRAY2RGB)

    img1_gray = cv2.cvtColor(img1_u8, cv2.COLOR_RGB2GRAY) if img1_u8.ndim == 3 else img1_u8.copy()

    # Step 1: Build dense point cloud from camera 1 (grayscale)
    print("  Building grayscale point cloud from camera 1...")
    step = 1
    xGrid, yGrid = np.meshgrid(np.arange(0, W1, step), np.arange(0, H1, step))
    u_all = xGrid.ravel().astype(np.int32)
    v_all = yGrid.ravel().astype(np.int32)
    z_all = depth1[::step, ::step].ravel().astype(np.float64)

    mask3d = np.isfinite(z_all) & (z_all > 0)
    u1_all = u_all[mask3d]
    v1_all = v_all[mask3d]
    z_all = z_all[mask3d]

    # Compute 3D points in camera 1 coordinate system
    X_all = (u1_all - cx1) * z_all / fx1
    Y_all = (v1_all - cy1) * z_all / fy1
    Z_all = z_all
    pts_world = np.stack([X_all, Y_all, Z_all], axis=1)

    # Initialize with grayscale colors
    colors = np.zeros((len(pts_world), 3), dtype=np.uint8)
    for i in range(len(pts_world)):
        g = img1_gray[v1_all[i], u1_all[i]]
        colors[i] = [g, g, g]

    print(f"  Total 3D points from camera 1: {len(pts_world)}")

    # Step 2: Build spatial index (KD-tree) for efficient nearest-neighbor queries
    from scipy.spatial import cKDTree
    tree = cKDTree(pts_world)

    # Step 3: For each pixel in camera 2 with valid depth, compute 3D position and find matches
    print("  Processing camera 2 pixels with depth...")
    THRESHOLD = 0.05  # Distance threshold in 3D space (meters) - adjust based on scene

    colored_count = 0
    step2 = 1  # Sample every N pixels (use 1 for all pixels)

    for v2 in range(0, H2, step2):
        for u2 in range(0, W2, step2):
            # Get depth for this pixel
            z2 = depth2[v2, u2]
            
            # Skip invalid depth
            if not np.isfinite(z2) or z2 <= 0:
                continue
            
            # Compute 3D point in camera 2's coordinate system
            X2 = (u2 - cx2) * z2 / fx2
            Y2 = (v2 - cy2) * z2 / fy2
            Z2 = z2
            pt_cam2 = np.array([X2, Y2, Z2])
            
            # Transform to camera 1's coordinate system
            pt_cam1 = R.T @ (pt_cam2 - t)
            
            # Find closest point in point cloud
            dist, idx = tree.query(pt_cam1, k=1)
            
            if dist < THRESHOLD:
                # Color this point with camera 2's color
                colors[idx] = img2_rgb[v2, u2]
                colored_count += 1

    print(f"  Points colored from camera 2: {colored_count} ({100*colored_count/len(pts_world):.1f}%)")
    print(f"  Points remaining grayscale: {len(pts_world) - colored_count}")

    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_world)
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float32) / 255.0)

    # Camera visualizations
    cam1_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=[0, 0, 0])
    C2 = -R.T @ t
    cam2_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=C2)
    cam2_frame.rotate(R.T, center=C2)

    frustum1 = create_camera_frustum(K1, np.eye(3), np.zeros(3), scale=0.3, color=[1, 0, 0])
    frustum2 = create_camera_frustum(K2, R, t, scale=0.3, color=[0, 0, 1])

    o3d.io.write_point_cloud("point_cloud_office.ply", pcd)
    print(f"\n  Saved to point_cloud_office.ply")

    print("\n[10] Visualizing...")
    print("  Red = Camera 1")
    print("  Blue = Camera 2")
    print("  Gray regions = Only camera 1")
    print("  Color regions = Visible in both (matched)")
    o3d.visualization.draw_geometries(
        [pcd, cam1_frame, cam2_frame, frustum1, frustum2],
        window_name="Point Cloud with Camera Poses",
        width=1024, height=768
    )

if __name__ == "__main__":
    main()