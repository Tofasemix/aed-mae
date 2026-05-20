import os

def audit_shanghaitech(path):
    print(f"--- Auditing ShanghaiTech at {path} ---")
    
    # main.py/integrate_abnormal_objects expects "train/frames"
    expected_train_frames = os.path.join(path, "train", "frames")
    actual_training_frames = os.path.join(path, "training", "frames")
    
    if os.path.exists(expected_train_frames):
        videos = os.listdir(expected_train_frames)
        print(f"[OK] Found expected structure 'train/frames' with {len(videos)} videos.")
        if len(videos) > 0:
            sample_video = os.path.join(expected_train_frames, videos[0])
            frames = os.listdir(sample_video)
            print(f"     -> Sample video '{videos[0]}' has {len(frames)} frames. Checking format...")
            try:
                # Expects frames to be sortable by int(x.split(".")[0])
                int(frames[0].split(".")[0])
                print("     [OK] Frame names are integer parsable.")
            except Exception as e:
                print(f"     [ERROR] Frame names are NOT integer parsable: {frames[0]} -> {e}")
    else:
        print(f"[ERROR] Expected structure 'train/frames' NOT FOUND at {expected_train_frames}")
        if os.path.exists(actual_training_frames):
            print(f"        [WARNING] However, 'training/frames' was found. You might need to rename 'training' to 'train' or change the code.")

def audit_ubnormal(path):
    print(f"\n--- Auditing UBnormal at {path} ---")
    
    if not os.path.exists(path):
        print(f"[ERROR] UBnormal directory not found: {path}")
        return
        
    frames_path = os.path.join(path, "train", "frames")
    annotations_path = os.path.join(path, "train", "annotations")
    
    if os.path.exists(frames_path):
        videos = [v for v in os.listdir(frames_path) if "abnormal" in v]
        print(f"[OK] Found 'train/frames' with {len(videos)} 'abnormal' videos.")
    else:
        print(f"[ERROR] Expected structure 'train/frames' NOT FOUND at {frames_path}")
        videos = []
        
    if os.path.exists(annotations_path):
        print(f"[OK] Found 'train/annotations' directory.")
        
        # Check specific structure for the first abnormal video
        missing_tracks = 0
        for video in videos:
            ann_folder = os.path.join(annotations_path, video + "_annotations")
            if not os.path.exists(ann_folder):
                print(f"     [ERROR] Missing annotation folder: {ann_folder}")
                continue
                
            tracks_file = os.path.join(ann_folder, video + "_tracks.txt")
            if not os.path.exists(tracks_file):
                missing_tracks += 1
                
        if len(videos) > 0:
            if missing_tracks == 0:
                print("     [OK] All abnormal videos have their corresponding '_tracks.txt' files.")
            else:
                print(f"     [ERROR] {missing_tracks} videos are missing '_tracks.txt'.")
    else:
        print(f"[ERROR] Expected structure 'train/annotations' NOT FOUND at {annotations_path}")

    abnormal_seq_path = os.path.join(path, "abnormal_sequences")
    if os.path.exists(abnormal_seq_path) and len(os.listdir(abnormal_seq_path)) > 0:
        print(f"[OK] Found previously generated 'abnormal_sequences' ready for use.")
    else:
        print(f"[WARNING] 'abnormal_sequences' is EMPTY or missing (Phase 1 needs to be run).")

if __name__ == "__main__":
    shanghaitech = "/home/udlap/Desktop/Video Anomaly Detection/aed-mae/datasets/shanghaitech"
    ubnormal = "/home/udlap/Desktop/Video Anomaly Detection/aed-mae/datasets/UBnormal"
    
    audit_shanghaitech(shanghaitech)
    audit_ubnormal(ubnormal)
    
