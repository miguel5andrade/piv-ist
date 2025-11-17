import numpy as np
import cv2
from scipy.io import loadmat
import open3d as o3d


# ============== NORMALIZATION (Hartley-style) ===================

def normalize_points_2d(x):
    """
    x: (N,2) array of 2D points [u,v]
    returns: x_norm (N,2), T (3,3) such that x_h_norm = T @ x_h
    """
    x = np.asarray(x)
    mean = x.mean(axis=0)
    x_centered = x - mean
    mean_dist = np.mean(np.sqrt(np.sum(x_centered**2, axis=1)))
    if mean_dist < 1e-9:
        s = 1.0
    else:
        s = np.sqrt(2) / mean_dist

    T = np.array([
        [s, 0, -s * mean[0]],
        [0, s, -s * mean[1]],
        [0, 0, 1]
    ])

    x_h = np.hstack([x, np.ones((x.shape[0], 1))])  # N x 3
    x_h_norm = (T @ x_h.T).T
    return x_h_norm[:, :2], T


def normalize_points_3d(X):
    """
    X: (N,3) array of 3D points [X,Y,Z]
    returns: X_norm (N,3), T (4,4) such that X_h_norm = T @ X_h
    """
    X = np.asarray(X)
    mean = X.mean(axis=0)
    X_centered = X - mean
    mean_dist = np.mean(np.sqrt(np.sum(X_centered**2, axis=1)))
    if mean_dist < 1e-9:
        s = 1.0
    else:
        s = np.sqrt(3) / mean_dist

    T = np.array([
        [s, 0, 0, -s * mean[0]],
        [0, s, 0, -s * mean[1]],
        [0, 0, s, -s * mean[2]],
        [0, 0, 0, 1]
    ])

    X_h = np.hstack([X, np.ones((X.shape[0], 1))])  # N x 4
    X_h_norm = (T @ X_h.T).T
    return X_h_norm[:, :3], T

def dlt_calibration(world_points, image_points):
    """
    world_points: (N, 3) -> [X, Y, Z]
    image_points: (N, 2) -> [u, v]
    returns P: (3, 4)
    """
    N = world_points.shape[0]

    # --- Normalizar 3D e 2D ---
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

    # normalize so that P[2,3] = 1 (or any non-zero)
    P = P / P[-1, -1]

    return P

def decompose_P(P):
    """
    P: (3,4)
    returns:
      K: (3,3) intrinsic (upper triangular, K[2,2]=1)
      R: (3,3) rotation (det ~ 1)
      t: (3,) translation
    """
    M = P[:, :3]
    p4 = P[:, 3]

    Minv = np.linalg.inv(M)
    Q, Rq = np.linalg.qr(Minv)  # Minv = Q Rq
    K = np.linalg.inv(Rq)
    R = np.linalg.inv(Q)

    # Fix sign of diagonal of K (focals positive)
    diag_sign = np.sign(np.diag(K))
    D = np.diag(diag_sign)
    K = K @ D
    R = np.linalg.inv(D) @ R

    # Normalize K so K[2,2] = 1
    K = K / K[2, 2]

    # Ensure det(R) > 0
    if np.linalg.det(R) < 0:
        R = -R
        p4 = -p4

    t = np.linalg.solve(K, p4)

    return K, R, t


# ============== Robust DLT with simple outlier rejection =======

def robust_dlt(world_points, image_points, reproj_thresh=3.0, max_iters=2):
    """
    Executa DLT, retira os outliers com base no erro de reprojeção e re-estima.
   
    """
    wp = world_points.copy()
    ip = image_points.copy()

    for it in range(max_iters):
        P = dlt_calibration(wp, ip)

        # reprojection
        ones = np.ones((wp.shape[0], 1))
        WP_h = np.hstack([wp, ones])  # Nx4
        proj = (P @ WP_h.T).T
        proj = proj / proj[:, 2:3]
        reproj2D = proj[:, :2]

        err = np.linalg.norm(reproj2D - ip, axis=1)
        inliers = err < reproj_thresh

        print(f"[robust_dlt] iter {it}, mean err = {err.mean():.2f}, kept {inliers.sum()}/{len(err)}")

        if inliers.sum() < 6:
            print("[robust_dlt] too few inliers, stop.")
            break

        # if inliers dont change, break
        if inliers.sum() == len(err):
            break

        wp = wp[inliers]
        ip = ip[inliers]

    # final P using inliers
    P_final = dlt_calibration(wp, ip)
    return P_final, wp, ip


# ============== Matching com Lowe ratio test ===================

def get_matches_sift(gray1, gray2, max_matches=200):
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in knn:
        if m.distance < 0.75 * n.distance:  # Lowe ratio
            good.append(m)

    # keep best by distance
    good = sorted(good, key=lambda m: m.distance)
    if len(good) > max_matches:
        good = good[:max_matches]

    print(f"Total raw matches: {len(knn)}, good (ratio) matches: {len(good)}")
    return kp1, kp2, good


# ============== MAIN ===========================================

def main():
    img1 = cv2.imread('MA_output_0_all_img.png', cv2.IMREAD_COLOR)
    img2 = cv2.imread('MA_output_1_all_img.png', cv2.IMREAD_COLOR)

    if img1 is None or img2 is None:
        raise FileNotFoundError("Could not load img1 or img2. Check paths.")

    p = loadmat('MA_output_0_all_pts3d_cam.mat')
    pts3d_cam = p['pts3d_cam']  # H x W x 3

    H1, W1, _ = pts3d_cam.shape
    print(f"pts3d_cam size: {H1} x {W1} x 3")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    
    kp1, kp2, matches = get_matches_sift(gray1, gray2, max_matches=200)

    world_points = []
    image_points2 = []

    for m in matches:
        u1_pt, v1_pt = kp1[m.queryIdx].pt  # float (u,v) in img1
        u2_pt, v2_pt = kp2[m.trainIdx].pt  # float (u,v) in img2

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

    print(f"Number of valid 3D–2D correspondences: {world_points.shape[0]}")
    if world_points.shape[0] < 6:
        raise RuntimeError("Not enough correspondences for DLT (need >= 6).")

    # robust DLT: SVD + outlier rejection 
    P2, world_inliers, image_inliers = robust_dlt(world_points, image_points2,
                                                  reproj_thresh=5.0,
                                                  max_iters=3)

    print("P2 (cam2) from robust DLT:")
    print(P2)

    K2_est, R2_est, t2_est = decompose_P(P2)

    print("K2_est (intrinsics from cam2, via DLT):")
    print(K2_est)
    print("R2_est (cam2 wrt cam1/world):")
    print(R2_est)
    print("t2_est (cam2 wrt cam1/world):")
    print(t2_est)
    print("R2_est^T R2_est (should be ~I):")
    print(R2_est.T @ R2_est)
    print("det(R2_est) (should be ~1):", np.linalg.det(R2_est))

    # Reprojection error on inliers with final P2
    ones_col = np.ones((world_inliers.shape[0], 1))
    WP_h = np.hstack([world_inliers, ones_col])
    proj = (P2 @ WP_h.T).T
    proj = proj / proj[:, 2:3]
    reproj2D = proj[:, :2]
    err = np.linalg.norm(reproj2D - image_inliers, axis=1)
    print(f"Mean reprojection error (inliers, cam2): {err.mean():.3f} px")
    print(f"Median reprojection error (inliers, cam2): {np.median(err):.3f} px")

    #  Point cloud 
    
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    H2, W2, _ = img2_rgb.shape

    fx2, fy2 = K2_est[0, 0], K2_est[1, 1]
    cx2, cy2 = K2_est[0, 2], K2_est[1, 2]

    step = 1

    u_all, v_all = np.meshgrid(np.arange(0, W1, step),
                               np.arange(0, H1, step))
    u_all = u_all.ravel()
    v_all = v_all.ravel()

    X_all = pts3d_cam[::step, ::step, 0].ravel()
    Y_all = pts3d_cam[::step, ::step, 1].ravel()
    Z_all = pts3d_cam[::step, ::step, 2].ravel()

    mask3d = np.isfinite(Z_all) & (Z_all > 0)
    u1_valid = u_all[mask3d].astype(np.int32)
    v1_valid = v_all[mask3d].astype(np.int32)
    Xw = X_all[mask3d]
    Yw = Y_all[mask3d]
    Zw = Z_all[mask3d]

    pts_world_valid = np.stack([Xw, Yw, Zw], axis=1)

    R = R2_est
    t = t2_est

    pts_cam2 = (R @ pts_world_valid.T + t.reshape(3, 1)).T
    X2c = pts_cam2[:, 0]
    Y2c = pts_cam2[:, 1]
    Z2c = pts_cam2[:, 2]

    u2 = fx2 * (X2c / Z2c) + cx2
    v2 = fy2 * (Y2c / Z2c) + cy2

    front = Z2c > 0
    inside = (u2 >= 0) & (u2 < W2) & (v2 >= 0) & (v2 < H2)
    valid_color = front & inside

    N_pts = pts_world_valid.shape[0]
    colors = np.zeros((N_pts, 3), dtype=np.uint8)

    # default grey from img1
    for i in range(N_pts):
        g = img1_gray[v1_valid[i], u1_valid[i]]
        colors[i, :] = (g, g, g)

    u2i = np.round(u2[valid_color]).astype(np.int32)
    v2i = np.round(v2[valid_color]).astype(np.int32)
    idxs = np.where(valid_color)[0]

    # clip indices to avoid out-of-bounds
    u2i = np.clip(u2i, 0, W2 - 1)
    v2i = np.clip(v2i, 0, H2 - 1)

    for k, idx in enumerate(idxs):
        uu = u2i[k]
        vv = v2i[k]
        colors[idx, :] = img2_rgb[vv, uu, :]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_world_valid.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float32) / 255.0)

    o3d.io.write_point_cloud("point_cloud_dlt.ply", pcd)
    print("Saved point cloud to point_cloud_dlt.ply")


if __name__ == "__main__":
    main()
