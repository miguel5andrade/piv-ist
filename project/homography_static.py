import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import math 
import random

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

def get_matches_sift(gray1, gray2, max_matches=10000, ratio_threshold=0.70):
    """Find SIFT matches using Lowe's ratio test"""
    sift = cv.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        raise RuntimeError("SIFT failed to detect sufficient features")

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv.FlannBasedMatcher(index_params, search_params)
    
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

    img_kp = cv.drawKeypoints(gray1, kp1, None)
    img_kp2 = cv.drawKeypoints(gray2, kp2, None)

    cv.imwrite('output/sift_keypoints.jpg', img_kp)
    cv.imwrite('output/sift_keypoints2.jpg', img_kp2)


    print(f"SIFT keypoints: img1={len(kp1)}, img2={len(kp2)}")
    print(f"Matches: total={len(matches)}, after ratio test={len(good)}")
    return kp1, kp2, good

def ransac_homography(pts1, pts2, threshold = 1.0, iterations = 1000):

    best_inliers = []

    for i in range(iterations):

        #select random set of 4 points
        idx =  random.sample(range(0, len(pts1)), 6)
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

def generate_overlay(im1, im2, H):

    # Get image sizes
    h1, w1 = im1.shape[:2]
    h2, w2 = im2.shape[:2]

    # Compute the corners of im1 after warping
    corners = np.array([[0,0],[w1,0],[w1,h1],[0,h1]], dtype=np.float32).reshape(-1,1,2)
    warped_corners = cv.perspectiveTransform(corners, H)

    # Find bounding box of warped im1
    all_corners = np.vstack((warped_corners, np.array([[0,0],[w2,0],[w2,h2],[0,h2]], dtype=np.float32).reshape(-1,1,2)))
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    # Translation matrix to move everything into positive coordinates
    translation = np.array([[1,0,-x_min],
                            [0,1,-y_min],
                            [0,0,1]], dtype=np.float32)

    # Warp im1 into the big canvas
    canvas_width  = x_max - x_min
    canvas_height = y_max - y_min
    warped_im1 = cv.warpPerspective(im1, translation @ H, (canvas_width, canvas_height))

    # Paste im2 into the same canvas
    canvas = warped_im1.copy()
    x_offset = -x_min
    y_offset = -y_min
    canvas[y_offset:y_offset+h2, x_offset:x_offset+w2] = cv.addWeighted(canvas[y_offset:y_offset+h2, x_offset:x_offset+w2],
                                                                    0.5, im2, 0.5, 0)

    # Save
    return canvas

def warpPerspective1(src, H, dst_size):

    width, height = dst_size
    channel = src.shape[2] if src.ndim > 2 else 1
    dst = np.zeros((height, width, channel), dtype=src.dtype)


    # Copy a pixel from src to dst
    for py in range(src.shape[0]):
        for px in range(src.shape[1]):
            p_src = np.array([px, py, 1])
            p_dst = H @ p_src
            p_dst /= p_dst[2]
            p_dst += 0.5  # for rounding

            qx, qy = int(p_dst[0]), int(p_dst[1])

            if qx >= 0 and qx < width and qy >= 0 and qy < height:
                dst[qy, qx] = src[py, px]
    return dst


def visualize_matches(img1_rgb, img2_rgb, kp1, kp2, matches, inlier_mask=None, filename='matches.png'):
    """Visualize feature matches between two images"""
    
    if inlier_mask is not None:
        inlier_matches = [m for i, m in enumerate(matches) if inlier_mask[i]]
        outlier_matches = [m for i, m in enumerate(matches) if not inlier_mask[i]]
        
        img_matches = cv.drawMatches(
            img1_rgb, kp1, img2_rgb, kp2, outlier_matches, None,
            matchColor=(255, 0, 0), singlePointColor=(255, 0, 0),
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        
        img_matches = cv.drawMatches(
            img1_rgb, kp1, img2_rgb, kp2, inlier_matches, img_matches,
            matchColor=(0, 255, 0), singlePointColor=(0, 255, 0),
            flags=cv.DrawMatchesFlags_DRAW_OVER_OUTIMG
        )
        
        title = f'Matches: {len(inlier_matches)} inliers (green) + {len(outlier_matches)} outliers (red)'
    else:
        img_matches = cv.drawMatches(
            img1_rgb, kp1, img2_rgb, kp2, matches, None,
            matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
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





def main():
    im1 = cv.imread('dataset/aviao/20251028_165814.jpg')
    im2 = cv.imread('dataset/aviao/ref.jpg') # referencia

    gray1 = cv.cvtColor(im1, cv.COLOR_BGR2GRAY)
    gray2 = cv.cvtColor(im2, cv.COLOR_BGR2GRAY)

    img1_rgb = cv.cvtColor(im1, cv.COLOR_BGR2RGB)
    img2_rgb = cv.cvtColor(im2, cv.COLOR_BGR2RGB)



    kp1, kp2, good_matches = get_matches_sift(gray1, gray2)


    good_pts1 = []
    good_pts2 = []

    for m in good_matches:
        pt1 = kp1[m.queryIdx].pt
        pt2 = kp2[m.trainIdx].pt

        good_pts1.append(pt1)
        good_pts2.append(pt2)


    good_pts1 = np.array(good_pts1)
    good_pts2 = np.array(good_pts2)

    k = math.ceil((math.log(1-0.99)) / math.log(1- 0.5**4))     #4 points minimum
    print("Number of RANSAC iterations needed: ", k)

    h1, w1 = im1.shape[:2]
    best_inliers = ransac_homography(good_pts1, good_pts2, iterations=k, threshold=0.01*h1) # thresold = 1% of the image size


    inlier_mask = np.zeros(len(good_pts2), dtype=bool)
    inlier_mask[best_inliers] = True

    pts1_inliers = good_pts1[inlier_mask]
    pts2_inliers = good_pts2[inlier_mask]
    
    print("\nNumber of inliers: ", len(pts1_inliers))


    visualize_matches(img1_rgb, img2_rgb, kp1, kp2,  good_matches, inlier_mask, 'output/matches_with_inliers.png')

    #Refine the homography using all inliers

    H = compute_homography(pts1_inliers, pts2_inliers)

    print("Homography:\n", H)

    #PRINT IMAGE 1 WARPED TO IMAGE 2'S PLANE

    warped = cv.warpPerspective(im1, H, (im1.shape[1], im1.shape[0]))
    cv.imwrite("output/warped.jpg", warped)

    

    height, width = im2.shape[:2]
    warped = cv.warpPerspective(im1, H, (width, height))                            
    side = np.hstack((warped, cv.resize(im2, (int(im2.shape[1]*warped.shape[0]/im2.shape[0]), warped.shape[0]))))
    cv.imwrite("output/compare.jpg", side)

    #OVERLAY THE TWO IMAGES

    overlay = generate_overlay(im1, im2, H)
    cv.imwrite("output/overlay.jpg", overlay)



if __name__ == "__main__":
    main()