import cv2
from pathlib import Path

OUTPUT_DIR = Path("dataset/images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture("videos/test.mp4")
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

desired_count = 60
stride = max(total_frames // desired_count, 1)

frame_index = 0
saved_count = 0

while True:
    success, frame = cap.read()
    if not success:
        break
    
    if frame_index % stride == 0:
        filename = OUTPUT_DIR / f"frame_{saved_count:04d}.jpg"
        cv2.imwrite(str(filename), frame)
        saved_count += 1
    
    frame_index += 1

cap.release()
print("Сохранено кадров:", saved_count)