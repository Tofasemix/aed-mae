import os
import glob
import cv2
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def extract_frames(video_path, output_dir_base):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(output_dir_base, video_name)
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, f"Could not open {video_path}"
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Formato de imagen: frame_00000.jpg, frame_00001.jpg, etc.
        out_path = os.path.join(output_dir, f"{frame_count:05d}.jpg")
        cv2.imwrite(out_path, frame)
        frame_count += 1
        
    cap.release()
    return True, f"Extracted {frame_count} frames from {video_name}"

if __name__ == "__main__":
    dataset_dir = "/home/udlap/Desktop/Video Anomaly Detection/aed-mae/datasets/shanghaitech/training"
    videos_dir = os.path.join(dataset_dir, "videos")
    frames_dir = os.path.join(dataset_dir, "frames")
    
    os.makedirs(frames_dir, exist_ok=True)
    
    video_files = glob.glob(os.path.join(videos_dir, "*.avi"))
    
    if not video_files:
        print(f"No .avi files found in {videos_dir}")
        exit(0)
        
    print(f"Found {len(video_files)} videos to process.")
    
    # Usar ProcessPoolExecutor para procesar cada video en paralelo
    with ProcessPoolExecutor() as executor:
        # Enviar todas las tareas (cada tarea es extraer un video entero)
        futures = [executor.submit(extract_frames, v, frames_dir) for v in video_files]
        
        # Usar tqdm para seguimiento global
        for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting Videos"):
            success, msg = future.result()
            # Opcional: imprimir msg si hay error
            if not success:
                print(msg)
                
    print("All frames extracted successfully!")
