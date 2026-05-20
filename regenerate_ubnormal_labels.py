import os
import glob
import cv2
import numpy as np
from tqdm import tqdm

def main():
    base_dir = "/home/udlap/Desktop/Video Anomaly Detection/aed-mae/datasets/UBnormal"
    test_frames_dir = os.path.join(base_dir, "test", "frames")
    test_gt_dir = os.path.join(base_dir, "test", "test_frame_mask")
    abnormal_seq_dir = os.path.join(base_dir, "abnormal_sequences")
    
    os.makedirs(test_gt_dir, exist_ok=True)
    
    video_dirs = sorted(glob.glob(os.path.join(test_frames_dir, "*")))
    print(f"Encontrados {len(video_dirs)} videos en test/frames.")
    
    for video_path in tqdm(video_dirs, desc="Regenerando máscaras 1D"):
        video_name = os.path.basename(video_path)
        
        # GUARDRAIL 1: Contar cuántos frames tiene el video original en test/frames/
        # Garantiza que el arreglo siempre tenga la longitud exacta incluso si es 100% normal.
        frames = glob.glob(os.path.join(video_path, "*.jpg"))
        num_frames = len(frames)
        
        # Array inicializado 100% con ceros por defecto
        labels = np.zeros(num_frames, dtype=np.uint8)
        
        # Buscar las carpetas masks/ en abnormal_sequences
        seq_pattern = os.path.join(abnormal_seq_dir, video_name, "sequence_*", "masks")
        mask_dirs = glob.glob(seq_pattern)
        
        if mask_dirs:
            # GUARDRAIL 3: Ordenamiento numérico estricto simulado por acceso directo por índice.
            # Iteramos en orden temporal estricto (0 a num_frames - 1).
            for frame_idx in range(num_frames):
                is_anomaly = False
                
                # Revisar cada subsecuencia de ese video buscando el frame
                for m_dir in mask_dirs:
                    png_path = os.path.join(m_dir, f"{frame_idx}.png")
                    
                    if os.path.exists(png_path):
                        img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            # GUARDRAIL 2: Umbral de Binarización Seguro
                            if np.max(img) > 127:
                                is_anomaly = True
                                break # Optimización: si ya sabemos que es anómalo, pasamos al siguiente frame
                
                if is_anomaly:
                    labels[frame_idx] = 1
                    
        # Sobrescribir el .npy en test_frame_mask
        np.save(os.path.join(test_gt_dir, f"{video_name}.npy"), labels)
        
    print("\nRegeneración de máscaras UBnormal completada.")
    print("Por favor, ejecuta eval_ubnormal.py para obtener los resultados finales.")

if __name__ == "__main__":
    main()
