import numpy as np
import cv2
from scipy.io import loadmat
import open3d as o3d


# ============== NORMALIZATION (Hartley-style) ===================

def normalize_points_2d(x):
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

    x_h = np.hstack([x, np.ones((x.shape[0], 1))])  # N x 3
    x_h_norm = (T @ x_h.T).T
    return x_h_norm[:, :2], T


def normalize_points_3d(X):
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

    X_h = np.hstack([X, np.ones((X.shape[0], 1))])  # N x 4
    X_h_norm = (T @ X_h.T).T
    return X_h_norm[:, :3], T


# ============== DLT: P from 3D–2D (with normalization) =========

def dlt_calibration(world_points, image_points):
    N = world_points.shape[0]

    Xn, T_X = normalize_points_3d(world_points)
    xn, T_x = normalize_points_2d(image_points)

    A = np.zeros((2 * N, 12), dtype=np.float64)

    for i in range(N):
        X, Y, Z = Xn[i]
        u, v = xn[i]

        A[2 * i] = [X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u]
        A[2 * i + 1] = [0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v]

    # Solve A p = 0 with SVD: p is last row of V^T
    _, _, Vt = np.linalg.svd(A)
    p = Vt[-1, :]
    Pn = p.reshape(3, 4)  # normalized P

    # Undo normalization: x = T_x^{-1} Pn T_X
    T_x_inv = np.linalg.inv(T_x)
    P = T_x_inv @ Pn @ T_X

    return P


# ============== Decompose P = K [R | t] via RQ decomposition =========

def decompose_P(P):
    """
    Decompose P = K[R|t] using RQ decomposition.
    More stable than QR of inverse.
    """
    M = P[:, :3]
    p4 = P[:, 3]

    # RQ decomposition: M = K * R
    K, R = np.linalg.qr(np.flipud(M).T)
    K = np.flipud(K.T)
    R = np.flipud(R.T)
    
    # Ensure positive diagonal in K
    T = np.diag(np.sign(np.diag(K)))
    if np.linalg.det(T) < 0:
        T[1, 1] *= -1
    
    K = K @ T
    R = T @ R
    
    # Normalize K
    K = K / K[2, 2]
    
    # Ensure det(R) = 1
    if np.linalg.det(R) < 0:
        R = -R
        p4 = -p4
    
    # Compute t
    t = np.linalg.solve(K, p4)
    
    return K, R, t


# ============== Utility: robust conversion to uint8 ============

def to_uint8_image(im):
    """
    Convert a MATLAB-like image (float64 or other) to uint8 [0,255].
    Handles both [0,1] and [0,255] ranges.
    """
    im = np.asarray(im)
    if im.dtype == np.uint8:
        return im

    im_min = im.min()
    im_max = im.max()

    if im_max <= 1.0:  # assume [0,1]
        im_norm = (im - im_min) / (im_max - im_min + 1e-8)
        im_u8 = (im_norm * 255.0).clip(0, 255).astype(np.uint8)
    else:  # assume already in [0,255] but float
        im_u8 = im.clip(0, 255).astype(np.uint8)

    return im_u8


# ============== Matching with SIFT + Lowe ratio =================

def get_matches_sift(gray1, gray2, ratio_thresh=0.75, max_matches=500):
    """
    gray1, gray2 must be uint8, 2D.
    ratio_thresh: Lowe's ratio test threshold (typically 0.7-0.8)
    """
   
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        raise RuntimeError("SIFT failed to detect features/descriptors.")

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(des1, des2, k=2)

    good = []
    for pair in knn:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

    good = sorted(good, key=lambda m: m.distance)
    if len(good) > max_matches:
        good = good[:max_matches]

    print(f"Total raw matches: {len(knn)}, good (ratio={ratio_thresh}) matches: {len(good)}")
    return kp1, kp2, good


# ============== MAIN ===========================================

def main():
    # 1) LOAD DATA
    data = loadmat('cams_info.mat', squeeze_me=True, struct_as_record=False)
    cams = data['cams_info']

    cam1 = cams[0]
    cam2 = cams[1]

    img1 = cam1.rgb
    depth1 = cam1.depth
    img2 = cam2.rgb

    f1 = float(cam1.focal_lenght)
    f2 = float(cam2.focal_lenght)

    # Convert to numpy arrays
    img1 = np.asarray(img1)
    img2 = np.asarray(img2)
    depth1 = np.asarray(depth1, dtype=np.float64)

    # Convert images to uint8 properly
    img1_u8 = to_uint8_image(img1)
    img2_u8 = to_uint8_image(img2)

    print("img1 shape:", img1.shape)
    print("img2 shape:", img2.shape)
    print("depth1 shape:", depth1.shape)
    print("dtype img1_u8:", img1_u8.dtype, "dtype img2_u8:", img2_u8.dtype)
    print("f1, f2:", f1, f2)

    # 2) BUILD K1, K2 
    H1, W1 = depth1.shape
    H2, W2 = img2_u8.shape[:2]

    fx1 = f1
    fy1 = f1
    cx1 = (W1 - 1) / 2.0
    cy1 = (H1 - 1) / 2.0

    fx2 = f2
    fy2 = f2
    cx2 = (W2 - 1) / 2.0
    cy2 = (H2 - 1) / 2.0

    K1 = np.array([[fx1, 0,   cx1],
                   [0,   fy1, cy1],
                   [0,   0,   1]], dtype=np.float64)

    K2 = np.array([[fx2, 0,   cx2],
                   [0,   fy2, cy2],
                   [0,   0,   1]], dtype=np.float64)

    print("K1 (camera 1 intrinsics):\n", K1)
    print("K2 (camera 2 intrinsics):\n", K2)

    # 3) FEATURE MATCHING (img1 vs img2) 
    if img1_u8.ndim == 3:
        gray1 = cv2.cvtColor(img1_u8, cv2.COLOR_RGB2GRAY)
    else:
        gray1 = img1_u8.copy()

    if img2_u8.ndim == 3:
        gray2 = cv2.cvtColor(img2_u8, cv2.COLOR_RGB2GRAY)
    else:
        gray2 = img2_u8.copy()

    print("gray1 shape:", gray1.shape)
    print("gray2 shape:", gray2.shape)

    # Use standard Lowe ratio (0.75)
    kp1, kp2, good_matches = get_matches_sift(gray1, gray2, ratio_thresh=0.75, max_matches=500)

    # 4) BUILD 3D–2D CORRESPONDENCES ==========================
    world_points = []
    image_points2 = []

    for m in good_matches:
        u1_pt, v1_pt = kp1[m.queryIdx].pt  # float (u,v) in img1
        u2_pt, v2_pt = kp2[m.trainIdx].pt  # float (u,v) in img2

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

    print(f"\nNumber of valid 3D–2D correspondences: {world_points.shape[0]}")
    if world_points.shape[0] < 6:
        raise RuntimeError("Not enough correspondences for DLT (need >= 6).")

    # 5a) ROBUST POSE ESTIMATION WITH RANSAC
    print("\nUsing cv2.solvePnPRansac ")
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        world_points,
        image_points2,
        K2,
        None,  # no distortion
        reprojectionError=8.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if success and inliers is not None:
        print(f"RANSAC inliers: {len(inliers)} / {len(world_points)}")
        R_ransac, _ = cv2.Rodrigues(rvec)
        t_ransac = tvec.ravel()
        
        print("R (RANSAC):\n", R_ransac)
        print("t (RANSAC):\n", t_ransac)
        print("R^T R (should be ~I):\n", R_ransac.T @ R_ransac)
        print("det(R) (should be ~1):", np.linalg.det(R_ransac))
        
        # Compute reprojection error on inliers
        world_inliers = world_points[inliers.ravel()]
        image_inliers = image_points2[inliers.ravel()]
        
        proj_pts, _ = cv2.projectPoints(world_inliers, rvec, tvec, K2, None)
        proj_pts = proj_pts.reshape(-1, 2)
        err_ransac = np.linalg.norm(proj_pts - image_inliers, axis=1)
        print(f"Mean reprojection error (RANSAC inliers): {err_ransac.mean():.3f} px")
        print(f"Median reprojection error (RANSAC inliers): {np.median(err_ransac):.3f} px")
        
        # Use RANSAC results
        R = R_ransac
        t = t_ransac
    else:
        print("RANSAC failed, falling back to DLT")
        R = None
        t = None

   
   
    # 6) BUILD COLOURED POINT CLOUD ===========================
    fx2e, fy2e = K2[0, 0], K2[1, 1]
    cx2e, cy2e = K2[0, 2], K2[1, 2]

    # Grayscale version of img1 for default colour
    if img1_u8.ndim == 3:
        img1_gray = cv2.cvtColor(img1_u8, cv2.COLOR_RGB2GRAY)
    else:
        img1_gray = img1_u8.copy()

    H1, W1 = depth1.shape
    H2, W2 = img2_u8.shape[:2]

    # Ensure img2 is RGB
    img2_rgb = img2_u8.copy()
    if img2_rgb.ndim == 2:
        img2_rgb = cv2.cvtColor(img2_rgb, cv2.COLOR_GRAY2RGB)

    # Subsampling step
    step = 1  # increase to 2,4,8 if too dense

    # Pixel grid in img1
    xGrid, yGrid = np.meshgrid(np.arange(0, W1, step),
                            np.arange(0, H1, step))
    u_all = xGrid.ravel().astype(np.int32)
    v_all = yGrid.ravel().astype(np.int32)

    # Depth values sampled with same step
    z_all = depth1[::step, ::step].ravel().astype(np.float64)

    # Valid depth mask
    mask3d = np.isfinite(z_all) & (z_all > 0)

    u1_valid = u_all[mask3d]
    v1_valid = v_all[mask3d]
    z = z_all[mask3d]

    # 3D points in world = cam1 frame
    X = (u1_valid - cx1) * z / fx1
    Y = (v1_valid - cy1) * z / fy1
    Z = z
    pts_world_valid = np.stack([X, Y, Z], axis=1)   # N x 3

    # Transform to camera 2 frame
    pts_cam2 = (R @ pts_world_valid.T + t.reshape(3, 1)).T
    X2c = pts_cam2[:, 0]
    Y2c = pts_cam2[:, 1]
    Z2c = pts_cam2[:, 2]

    # Project into img2
    u2 = fx2e * (X2c / Z2c) + cx2e
    v2 = fy2e * (Y2c / Z2c) + cy2e

    # Visibility in cam2 + inside img2
    front = Z2c > 0
    inside = (u2 >= 0) & (u2 < W2) & (v2 >= 0) & (v2 < H2)
    valid_color = front & inside

    # ---- COLORS ----
    N_pts = pts_world_valid.shape[0]
    colors = np.zeros((N_pts, 3), dtype=np.uint8)

    # 1) default colour: GREY from img1 for all 3D points
    for i in range(N_pts):
        g = img1_gray[v1_valid[i], u1_valid[i]]
        colors[i, :] = (g, g, g)

    # 2) override colour with img2 where projection is valid
    u2i = np.round(u2[valid_color]).astype(np.int32)
    v2i = np.round(v2[valid_color]).astype(np.int32)
    u2i = np.clip(u2i, 0, W2 - 1)
    v2i = np.clip(v2i, 0, H2 - 1)

    idxs = np.where(valid_color)[0]
    for k, idx in enumerate(idxs):
        uu = u2i[k]
        vv = v2i[k]
        colors[idx, :] = img2_rgb[vv, uu, :]

    # ---- POINT CLOUD ----
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_world_valid.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float32) / 255.0)

    o3d.io.write_point_cloud("point_cloud_office.ply", pcd)
    print("\nSaved point cloud to point_cloud_office.ply")


if __name__ == "__main__":
    main()