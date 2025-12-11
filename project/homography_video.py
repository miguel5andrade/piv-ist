import numpy as np
import cv2 as cv
import math
import random

def compute_homography(points_src, points_dst):
    
    assert points_src.shape == points_dst.shape and points_src.shape[0] >= 4, \
        "At least 4 point correspondences are required."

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
    H /= H[2, 2]  # Normalize

    return H

def get_matches_sift(gray1, gray2, max_matches=500, ratio_threshold=0.70):
    #Find SIFT matches using Lowe's ratio test
    sift = cv.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
        return None, None, []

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

    return kp1, kp2, good

def ransac_homography(pts1, pts2, threshold=3.0, iterations=1000):
    #RANSAC for robust homography estimation
    if len(pts1) < 4:
        return []
    
    best_inliers = []
    best_H = None

    for i in range(iterations):
        
            
        idx = random.sample(range(len(pts1)), 4)
        pts1_sample = pts1[idx]
        pts2_sample = pts2[idx]

        try:
            H = compute_homography(pts1_sample, pts2_sample)
            
            # Project points
            pts1_projected = apply_homography(pts1, H)
            
            # Compute errors
            errors = np.linalg.norm(pts2 - pts1_projected, axis=1)
            
            # Find inliers
            inliers = np.where(errors < threshold)[0]
            
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_H = H
        except:
            continue

    return best_inliers 

def apply_homography(pts, H):
    #Apply homography transformation to points
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
    projected = (H @ pts_h.T).T
    projected /= projected[:, 2:3]
    return projected[:, :2]



def compute_cosine_similarity(vec1, vec2):
    #Compute cosine similarity between two vectors
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)

class VideoHomographyTracker:
    
    
    def __init__(self, reference_img, output_size=None):
        self.reference_img = reference_img
        self.ref_gray = cv.cvtColor(reference_img, cv.COLOR_BGR2GRAY)
        
        if output_size is None:
            h, w = reference_img.shape[:2]
            self.output_size = (w, h)
        else:
            self.output_size = output_size
            
        # Tracking state
        self.tracking_lost = False
        self.frame_count = 0
        
    def process_frame(self, frame):
        #Process a single frame and return warped result
        self.frame_count += 1
        
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        
        # Feature matching
        kp1, kp2, matches = get_matches_sift(gray, self.ref_gray, max_matches=200, ratio_threshold=0.70)
        
        if kp1 is None or len(matches) < 40:
            print(f"Frame {self.frame_count}: Tracking lost - insufficient matches")
            self.tracking_lost = True
            return None
        
        # Extract point correspondences
        pts_frame = np.array([kp1[m.queryIdx].pt for m in matches], dtype=np.float32)
        pts_ref = np.array([kp2[m.trainIdx].pt for m in matches], dtype=np.float32)
        
        # RANSAC
        h_frame, w_frame = frame.shape[:2]
        threshold = 0.01 * max(h_frame, w_frame)  # 1% of image dimension
        
        k = int(math.ceil((math.log(1-0.99)) / math.log(1 - 0.5**4)))
        
        inliers = ransac_homography(pts_frame, pts_ref, threshold=threshold, iterations=k)
        
        if len(inliers) < 4:
            print(f"Frame {self.frame_count}: Tracking lost - insufficient inliers")
            self.tracking_lost = True
            return None
        
        # Compute refined homography with all inliers
        H = compute_homography(pts_frame[inliers], pts_ref[inliers])
        
        
        self.tracking_lost = False
        
        # Warp frame to reference view
        warped = cv.warpPerspective(frame, H, self.output_size)   
        similarity_to_template = self.compute_similarity_to_template(warped)

        if similarity_to_template < 0.8:
            print(f"Frame {self.frame_count}: Tracking lost - too different from the template, cossim: {similarity_to_template}")
            self.tracking_lost = True
            return None

        
        print(f"Frame {self.frame_count}: {len(matches)} matches, "
              f"{len(inliers)} inliers ({100*len(inliers)/len(matches):.1f}%)")
        
        return warped
    
    def compute_similarity_to_template(self, frame):

        #convert to gray
        if len(frame.shape) == 3:
            warped_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        else:
            warped_gray = frame
            
        if len(self.reference_img.shape) == 3:
            template_gray = cv.cvtColor(self.reference_img, cv.COLOR_BGR2GRAY)
        else:
            template_gray = self.reference_img

        #normalize pixel brightness
        template_norm = template_gray.astype(np.float32) / 255.0
        warped_norm = warped_gray.astype(np.float32) / 255.0
        
        template_flat = template_norm.flatten()
        warped_flat = warped_norm.flatten()
        return compute_cosine_similarity(template_flat, warped_flat)



def process_video(video_path, reference_img_path, output_path='output_video.mp4'):
    """Process entire video and track homography"""
    
    # Load reference image
    ref_img = cv.imread(reference_img_path)
    if ref_img is None:
        raise ValueError(f"Could not load reference image: {reference_img_path}")
    
    # Open video
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    # Get video properties
    fps = cap.get(cv.CAP_PROP_FPS)
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing video: {total_frames} frames at {fps} FPS")
    
    # Initialize tracker
    tracker = VideoHomographyTracker(ref_img)
    
    # Setup video writer
    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out = cv.VideoWriter(output_path, fourcc, fps, tracker.output_size)
  
    frame_idx = 0
    successful_frames = 0
    last_successful_warped = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        
        # Process frame
        warped = tracker.process_frame(frame)
       
        if warped is not None:
            out.write(warped)
            last_successful_warped = warped
            successful_frames += 1
           
        else:
            # If tracking lost, write the last known good frame
            black_frame = np.zeros((tracker.output_size[1], tracker.output_size[0], 3), dtype=np.uint8)
            out.write(black_frame)
    
    # Cleanup
    cap.release()
    out.release()
  
    
    print(f"\nProcessing complete:")
    print(f"  Total frames: {frame_idx}")
    print(f"  Successful: {successful_frames} ({100*successful_frames/frame_idx:.1f}%)")
    print(f"  Output saved to: {output_path}")
  



def main():
    
    # Process video file
    video_path = 'dataset/exam/20251109_172857.mp4'
    reference_path = 'dataset/exam/template2.jpg'
    
    try:
        process_video(video_path, reference_path, output_path='output/2_output_tracked.mp4')
    except Exception as e:
        print(f"Error: {e}")
    
   

if __name__ == "__main__":
    main()