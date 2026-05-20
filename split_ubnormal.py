import os
import glob
import shutil
import cv2
import numpy as np
from tqdm import tqdm

def main():
    base_dir = "/home/udlap/Desktop/Video Anomaly Detection/aed-mae/datasets/UBnormal"
    train_frames_dir = os.path.join(base_dir, "train", "frames")
    test_frames_dir = os.path.join(base_dir, "test", "frames")
    train_ann_dir = os.path.join(base_dir, "train", "annotations")
    test_gt_dir = os.path.join(base_dir, "test", "test_frame_mask")

    os.makedirs(test_frames_dir, exist_ok=True)
    os.makedirs(test_gt_dir, exist_ok=True)

    # Find all abnormal videos currently in the train directory
    abnormal_videos = glob.glob(os.path.join(train_frames_dir, "abnormal_*"))
    
    print(f"Found {len(abnormal_videos)} abnormal videos to move to test/frames.")

    for video_path in tqdm(abnormal_videos, desc="Processing Test (Abnormal) Videos"):
        video_name = os.path.basename(video_path)
        
        # 1. Structure the Split: Move to test/frames
        dst_video_path = os.path.join(test_frames_dir, video_name)
        shutil.move(video_path, dst_video_path)
        
        # 2. Process annotations to generate the 1D .npy frame-level labels
        ann_folder_name = f"{video_name}_annotations"
        src_ann_folder = os.path.join(train_ann_dir, ann_folder_name)
        
        if os.path.exists(src_ann_folder):
            labels = []
            # Gather all frame paths to ensure length perfectly aligns with extracted video frames
            frames = sorted(glob.glob(os.path.join(dst_video_path, "*.jpg")))
            for frame_path in frames:
                frame_id = os.path.basename(frame_path).split('.')[0] # e.g., '00000'
                
                # Check the corresponding ground truth mask PNG file
                gt_img_path = os.path.join(src_ann_folder, f"{video_name}_{frame_id}_gt.png")
                
                if os.path.exists(gt_img_path):
                    img = cv2.imread(gt_img_path, cv2.IMREAD_GRAYSCALE)
                    # If any pixel is greater than 0, it indicates an anomaly
                    if img is not None and np.max(img) > 0:
                        labels.append(1)
                    else:
                        labels.append(0)
                else:
                    # If annotation is completely missing for a frame, assume it's normal
                    labels.append(0)
            
            # Save the sequence as a 1D binary numpy array
            np.save(os.path.join(test_gt_dir, f"{video_name}.npy"), np.array(labels, dtype=np.uint8))
            
            # Clean up the processed annotation directory to free storage
            shutil.rmtree(src_ann_folder)

    # 3. Clean up the normal annotations
    # Training usually doesn't require these raw normal annotations, so wiping them frees up a lot of inodes and storage.
    normal_anns = glob.glob(os.path.join(train_ann_dir, "normal_*_annotations"))
    if len(normal_anns) > 0:
        print("Cleaning up unnecessary normal video annotations...")
        for ann in tqdm(normal_anns, desc="Deleting normal annotations"):
            shutil.rmtree(ann)
            
    # Remove the annotations root folder entirely as we're done generating labels
    if os.path.exists(train_ann_dir) and len(os.listdir(train_ann_dir)) == 0:
        os.rmdir(train_ann_dir)
        
    print("\nUBnormal dataset structured successfully!")
    print(f"Normal Train Videos: {len(glob.glob(os.path.join(train_frames_dir, '*')))}")
    print(f"Abnormal Test Videos: {len(glob.glob(os.path.join(test_frames_dir, '*')))}")
    print(f"Test GT Labels: {len(glob.glob(os.path.join(test_gt_dir, '*.npy')))}")

if __name__ == "__main__":
    main()
