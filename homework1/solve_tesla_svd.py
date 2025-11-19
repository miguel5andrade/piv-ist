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

    P = P / P[-1, -1]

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


# ============== Robust DLT with outlier rejection ==============

def robust_dlt(world_points, image_points, reproj_thresh=5.0, max_iters=3):
    """Execute DLT, remove outliers based on reprojection error and re-estimate."""
    wp = world_points.copy()
    ip = image_points.copy()

    for it in range(max_iters):
        P = dlt_calibration(wp, ip)

        # Reprojection
        ones = np.ones((wp.shape[0], 1))
        WP_h = np.hstack([wp, ones])
        proj = (P @ WP_h.T).T
        proj = proj / proj[:, 2:3]
        reproj2D = proj[:, :2]

        err = np.linalg.norm(reproj2D - ip, axis=1)
        inliers = err < reproj_thresh

        print(f"[robust_dlt] iter {it}, mean err = {err.mean():.2f}, kept {inliers.sum()}/{len(err)}")

        if inliers.sum() < 6:
            print("[robust_dlt] too few inliers, stop.")
            break

        if inliers.sum() == len(err):
            break

        wp = wp[inliers]
        ip = ip[inliers]

    P_final = dlt_calibration(wp, ip)
    return P_final, wp, ip


# ============== Utility Functions ===============================

def get_matches_sift(gray1, gray2, max_matches=200, ratio_threshold=0.75):
    """Find SIFT matches using Lowe's ratio test"""
    sift = cv2.SIFT_create(nfeatures=5000)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        raise RuntimeError("SIFT failed to detect sufficient features")

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(des1, des2, k=2)

    good = []
    for match_pair in knn:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < ratio_threshold * n.distance:
                good.append(m)

    good = sorted(good, key=lambda m: m.distance)
    if len(good) > max_matches:
        good = good[:max_matches]

    print(f"SIFT keypoints: img1={len(kp1)}, img2={len(kp2)}")
    print(f"Matches: total={len(knn)}, after ratio test={len(good)}")
    return kp1, kp2, good


def visualize_matches(img1, img2, kp1, kp2, matches, inlier_mask=None, filename='matches.png'):
    """Visualize feature matches between two images"""
    if img1.ndim == 2:
        img1_rgb = cv2.cvtColor(img1, cv2.COLOR_GRAY2RGB)
    else:
        img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    
    if img2.ndim == 2:
        img2_rgb = cv2.cvtColor(img2, cv2.COLOR_GRAY2RGB)
    else:
        img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    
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


# ============== MAIN ===========================================

def main():
    print("="*60)
    print("CAMERA CALIBRATION WITH DLT + QR DECOMPOSITION")
    print("="*60)
    
    # 1) LOAD DATA
    print("\n[1] Loading data...")
    img1 = cv2.imread('MA_output_0_all_img.png', cv2.IMREAD_COLOR)
    img2 = cv2.imread('MA_output_1_all_img.png', cv2.IMREAD_COLOR)

    if img1 is None or img2 is None:
        raise FileNotFoundError("Could not load img1 or img2. Check paths.")

    p = loadmat('MA_output_0_all_pts3d_cam.mat')
    pts3d_cam = p['pts3d_cam']  # H x W x 3

    H1, W1, _ = pts3d_cam.shape
    print(f"  pts3d_cam size: {H1} x {W1} x 3")
    print(f"  Image 1: {img1.shape}")
    print(f"  Image 2: {img2.shape}")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 2) FEATURE MATCHING
    print("\n[2] Finding SIFT matches...")
    kp1, kp2, good_matches = get_matches_sift(gray1, gray2, max_matches=800)

    # 3) BUILD 3D-2D CORRESPONDENCES
    print("\n[3] Building 3D-2D correspondences...")
    world_points = []
    image_points2 = []

    for m in good_matches:
        u1_pt, v1_pt = kp1[m.queryIdx].pt
        u2_pt, v2_pt = kp2[m.trainIdx].pt

        col = int(round(u1_pt))
        row = int(round(v1_pt))

        if col < 0 or col >= W1 or row < 0 or row >= H1:
            continue

        Xw = pts3d_cam[row, col, 0]
        Yw = pts3d_cam[row, col, 1]
        Zw = pts3d_cam[row, col, 2]

        if not np.isfinite(Zw) or Zw <= 0:
            continue

        world_points.append([Xw, Yw, Zw])
        image_points2.append([u2_pt, v2_pt])

    world_points = np.array(world_points, dtype=np.float64)
    image_points2 = np.array(image_points2, dtype=np.float64)

    print(f"  Valid 3D-2D correspondences: {world_points.shape[0]}")

    if world_points.shape[0] < 6:
        raise RuntimeError(f"Insufficient correspondences (need >= 6)")

    # 4) ROBUST DLT
    print("\n[4] Running robust DLT calibration...")
    P2, world_inliers, image_inliers = robust_dlt(
        world_points, image_points2,
        reproj_thresh=5.0,
        max_iters=5
    )

    print("\nP2 (cam2) from robust DLT:")
    print(P2)

    # 5) QR DECOMPOSITION
    print("\n[5] Decomposing P2 with QR...")
    K2_est, R, t = decompose_P(P2)

    print("  Estimated K2:")
    print(f"    {K2_est}")
    print("\n  Rotation R:")
    print(f"    {R}")
    print("\n  Translation t:")
    print(f"    {t}")
    print(f"\n  det(R) = {np.linalg.det(R):.6f}")
    print(f"  R^T @ R (should be ~I):")
    print(R.T @ R)

    # 6) REPROJECTION ERROR
    print("\n[6] Computing reprojection error...")
    ones_col = np.ones((world_inliers.shape[0], 1))
    WP_h = np.hstack([world_inliers, ones_col])
    proj = (P2 @ WP_h.T).T
    proj = proj / proj[:, 2:3]
    reproj2D = proj[:, :2]

    errors = np.linalg.norm(reproj2D - image_inliers, axis=1)
    print(f"  Mean reprojection error: {errors.mean():.3f} px")
    print(f"  Median reprojection error: {np.median(errors):.3f} px")

    # 7) BUILD COLORED POINT CLOUD
    print("\n[7] Building colored point cloud...")

    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    img1_gray = gray1
    H2, W2, _ = img2_rgb.shape

    fx2, fy2 = K2_est[0, 0], K2_est[1, 1]
    cx2, cy2 = K2_est[0, 2], K2_est[1, 2]

    step = 1

    # Create mesh grid
    u_all, v_all = np.meshgrid(np.arange(0, W1, step), np.arange(0, H1, step))
    u_all = u_all.ravel()
    v_all = v_all.ravel()

    # Extract 3D coordinates
    X_all = pts3d_cam[::step, ::step, 0].ravel()
    Y_all = pts3d_cam[::step, ::step, 1].ravel()
    Z_all = pts3d_cam[::step, ::step, 2].ravel()

    # Filter valid 3D points
    mask3d = np.isfinite(Z_all) & (Z_all > 0)
    u1_valid = u_all[mask3d].astype(np.int32)
    v1_valid = v_all[mask3d].astype(np.int32)
    Xw = X_all[mask3d]
    Yw = Y_all[mask3d]
    Zw = Z_all[mask3d]

    pts_world_valid = np.stack([Xw, Yw, Zw], axis=1)
    N_pts = pts_world_valid.shape[0]
    print(f"  Total valid 3D points: {N_pts}")

    # Initialize with grayscale colors from image 1
    colors = np.zeros((N_pts, 3), dtype=np.uint8)
    for i in range(N_pts):
        g = img1_gray[v1_valid[i], u1_valid[i]]
        colors[i, :] = (g, g, g)

    # Transform points to camera 2 coordinate system
    print("  Projecting points to camera 2...")
    pts_cam2 = (R @ pts_world_valid.T + t.reshape(3, 1)).T
    X2c = pts_cam2[:, 0]
    Y2c = pts_cam2[:, 1]
    Z2c = pts_cam2[:, 2]

    # Project to image 2
    u2 = fx2 * (X2c / Z2c) + cx2
    v2 = fy2 * (Y2c / Z2c) + cy2

    # Check which points are in front and inside image 2
    front = Z2c > 0
    inside = (u2 >= 0) & (u2 < W2) & (v2 >= 0) & (v2 < H2)
    valid_color = front & inside

    # Convert to integer pixel coordinates
    u2i = np.round(u2[valid_color]).astype(np.int32)
    v2i = np.round(v2[valid_color]).astype(np.int32)
    idxs = np.where(valid_color)[0]

    # Clip indices to avoid out-of-bounds
    u2i = np.clip(u2i, 0, W2 - 1)
    v2i = np.clip(v2i, 0, H2 - 1)

    # Color points with camera 2 colors
    for k, idx in enumerate(idxs):
        uu = u2i[k]
        vv = v2i[k]
        colors[idx, :] = img2_rgb[vv, uu, :]

    print(f"  Points colored from camera 2: {len(idxs)} ({100*len(idxs)/N_pts:.1f}%)")
    print(f"  Points remaining grayscale: {N_pts - len(idxs)}")

    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_world_valid.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float32) / 255.0)

    # Camera visualizations
    cam1_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=[0, 0, 0])
    C2 = -R.T @ t
    cam2_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=C2)
    cam2_frame.rotate(R.T, center=C2)

    # Estimate K1 (assuming square pixels and centered principal point)
    K1 = np.eye(3)
    K1[0, 0] = K1[1, 1] = (K2_est[0, 0] + K2_est[1, 1]) / 2  # Use average focal length
    K1[0, 2] = (W1 - 1) / 2.0
    K1[1, 2] = (H1 - 1) / 2.0

    frustum1 = create_camera_frustum(K1, np.eye(3), np.zeros(3), scale=0.3, color=[1, 0, 0])
    frustum2 = create_camera_frustum(K2_est, R, t, scale=0.3, color=[0, 0, 1])

    o3d.io.write_point_cloud("point_cloud_dlt.ply", pcd)
    print(f"\n  Saved to point_cloud_dlt.ply")

    print("\n[8] Visualizing...")
    print("  🔴 Red = Camera 1")
    print("  🔵 Blue = Camera 2")
    print("  Gray regions = Only camera 1")
    print("  Color regions = Visible in both cameras")
    o3d.visualization.draw_geometries(
        [pcd, cam1_frame, cam2_frame, frustum1, frustum2],
        window_name="Point Cloud with Camera Poses",
        width=1024, height=768
    )

    print("\n" + "="*60)
    print("DONE!")
    print("="*60)


if __name__ == "__main__":
    main()