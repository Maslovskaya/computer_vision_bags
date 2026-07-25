import cv2
from ultralytics import YOLO

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from pathlib import Path
import shutil


model = YOLO("models/bag_detector.pt")
LINE_Y_RATIO = 0.55


# обработка полученного видео. 
# На данном этане мы просто копируем исходное видео во второе и возвращаем его 
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

BOX_COLOR = (200, 200, 0)
LINE_COLOR = (0, 165, 255)
PANEL_BG_COLOR = (20, 20, 20)
TEXT_COLOR = (255, 255, 255)


def draw_counter_panel(frame, bag_count):
    panel_x, panel_y = 20, 20
    panel_w, panel_h = 140, 55

    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), PANEL_BG_COLOR, -1)

    cv2.putText(frame, "MEШКОВ ПРОШЛО", (panel_x + 10, panel_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, str(bag_count), (panel_x + 10, panel_y + 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, TEXT_COLOR, 2, cv2.LINE_AA)


def draw_bag_box(frame, x1, y1, x2, y2, track_id):
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2, cv2.LINE_AA)

    label = f"bag #{track_id}"
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - text_h - 12), (x1 + text_w + 12, y1), BOX_COLOR, -1)
    cv2.putText(frame, label, (x1 + 6, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)



def process_video(input_path: Path, output_path: Path):
    cap = cv2.VideoCapture(str(input_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    line_y = int(height * LINE_Y_RATIO)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    track_last_y = {}
    counted_ids = set()
    bag_count = 0
    frame_index = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model.track(frame, persist=True, verbose=False)
        boxes = results[0].boxes

        if boxes.id is not None:
            for box in boxes:
                track_id = int(box.id[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                center_y = (y1 + y2) / 2

                previous_y = track_last_y.get(track_id)
                if previous_y is not None and previous_y > line_y >= center_y and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    bag_count += 1

                track_last_y[track_id] = center_y
                draw_bag_box(frame, x1, y1, x2, y2, track_id)

        cv2.line(frame, (0, line_y), (width, line_y), LINE_COLOR, 2, cv2.LINE_AA)
        draw_counter_panel(frame, bag_count)

        writer.write(frame)

        frame_index += 1
        if frame_index % 30 == 0:
            print(f"Обработано кадров: {frame_index}/{total_frames}", flush=True)

    cap.release()
    writer.release()

# страничка сайта
app = FastAPI()

UPLOAD_DIR = Path("videos")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.get("/")
def read_root():
    return FileResponse("static/index.html")


@app.post("/upload")
def upload_video(file: UploadFile = File(...)):
    input_path = UPLOAD_DIR / "uploaded.mp4"
    with input_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    output_path = OUTPUT_DIR / "processed.mp4"
    process_video(input_path, output_path)
    
    return {"status": "ok", "filename": file.filename}

@app.get("/download")
def download_video():
    output_path = OUTPUT_DIR / "processed.mp4"
    return FileResponse(output_path, media_type="video/mp4", filename="processed.mp4")


