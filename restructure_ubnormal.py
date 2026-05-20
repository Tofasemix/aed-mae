import os
import glob
import shutil
import cv2
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def process_video(video_path, frames_out_dir, annotations_out_dir):
    try:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_dir = os.path.dirname(video_path)
        
        # 1. Extract frames
        out_frames = os.path.join(frames_out_dir, video_name)
        os.makedirs(out_frames, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False, f"Failed to open {video_path}"
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Guardamos con formato 00000.jpg para mantener el orden (el código hace int(split('.')[0]))
            cv2.imwrite(os.path.join(out_frames, f"{frame_count:05d}.jpg"), frame)
            frame_count += 1
        cap.release()
        
        # 2. Move annotations folder if it exists
        ann_folder_name = f"{video_name}_annotations"
        src_ann_folder = os.path.join(video_dir, ann_folder_name)
        dst_ann_folder = os.path.join(annotations_out_dir, ann_folder_name)
        
        if os.path.exists(src_ann_folder):
            if not os.path.exists(dst_ann_folder):
                shutil.move(src_ann_folder, dst_ann_folder)
        
        return True, f"Extracted {frame_count} frames and moved annotations for {video_name}"
    except Exception as e:
        return False, f"Error processing {video_path}: {e}"

if __name__ == "__main__":
    base_dir = "/home/udlap/Desktop/Video Anomaly Detection/aed-mae/datasets/UBnormal"
    train_frames_dir = os.path.join(base_dir, "train", "frames")
    train_annotations_dir = os.path.join(base_dir, "train", "annotations")
    
    os.makedirs(train_frames_dir, exist_ok=True)
    os.makedirs(train_annotations_dir, exist_ok=True)
    
    video_files = []
    # Escenas 1 a 29
    for i in range(1, 30):
        scene_dir = os.path.join(base_dir, f"Scene{i}")
        if os.path.exists(scene_dir):
            videos = glob.glob(os.path.join(scene_dir, "*.mp4"))
            video_files.extend(videos)
            
    print(f"Found {len(video_files)} .mp4 videos to process.")
    
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(process_video, v, train_frames_dir, train_annotations_dir) for v in video_files]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing UBnormal"):
            success, msg = future.result()
            if not success:
                print(msg)
                
    print("UBnormal restructuring completed successfully!")
