import cv2
import numpy as np
import tempfile
import base64
import json
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response, FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from app.config import SNAPSHOT_DIR
from app.database import Base, engine
from app.core.detector import VehicleDetector
from app.core.plate_detector import PlateDetector
from app.core.ocr_reader import OCRReader
from app.core.tracker import SimplePlateTracker
from app.core.recognition_service import VehicleRecognitionService
from app.models import VehicleLog

app = FastAPI(title="Vehicle Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service = None


def initialize_service():
    global service
    if service is not None:
        return service

    Base.metadata.create_all(bind=engine)
    detector = VehicleDetector("models/yolov8n.pt")
    plate_detector = PlateDetector("models/license_plate_detector.pt")
    ocr_reader = OCRReader(["en"])
    tracker = SimplePlateTracker(cooldown_seconds=10)
    service = VehicleRecognitionService(
        detector=detector,
        plate_detector=plate_detector,
        ocr_reader=ocr_reader,
        tracker=tracker,
        camera_id="API_CAMERA"
    )
    return service


@app.on_event("startup")
def startup_event():
    initialize_service()
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def root():
    return {
        "message": "Vehicle Recognition API is running.",
        "endpoints": {
            "POST /process/image": "Upload image, returns annotated image",
            "POST /process/video": "Upload video, returns full processed video",
            "POST /process/video/stream": "Upload video, streams frames live (SSE)",
            "GET  /logs": "Get last 200 detection logs",
        }
    }


# ── Image ──────────────────────────────────────────────────────────────────────

@app.post("/process/image")
def process_image(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Only JPEG/PNG images are supported.")

    data = file.file.read()
    nparr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Unable to decode image.")

    svc = initialize_service()
    processed = svc.process_frame(frame)

    success, encoded = cv2.imencode('.jpg', processed)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode output image.")

    return Response(content=encoded.tobytes(), media_type="image/jpeg")


# ── Video (full, blocking) ─────────────────────────────────────────────────────

@app.post("/process/video")
def process_video(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
        raise HTTPException(status_code=400, detail="Unsupported video format. Use mp4/avi/mov/mkv/webm.")

    with tempfile.NamedTemporaryFile(suffix=Path(file.filename).suffix, delete=False) as src_tmp:
        src_tmp.write(file.file.read())
        src_path = Path(src_tmp.name)

    out_path = Path(tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name)
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Cannot open uploaded video.")

    writer = None
    svc = initialize_service()
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            processed = svc.process_frame(frame)
            if writer is None:
                h, w = processed.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, 20.0, (w, h))
                if not writer.isOpened():
                    raise HTTPException(status_code=500, detail="Cannot open video writer.")
            writer.write(processed)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return FileResponse(
        path=str(out_path),
        filename="processed_video.mp4",
        media_type="video/mp4"
    )


# ── Video (streaming, live frame-by-frame) ─────────────────────────────────────

@app.post("/process/video/stream")
def process_video_stream(file: UploadFile = File(...)):
    """
    Streams processed frames back as Server-Sent Events (SSE).
    Each event is a JSON object:
      { "frame": "<base64 JPEG>", "progress": 0-100, "frame_num": N }
    Final event:
      { "done": true, "total_frames": N }
    """
    if not file.filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    with tempfile.NamedTemporaryFile(suffix=Path(file.filename).suffix, delete=False) as src_tmp:
        src_tmp.write(file.file.read())
        src_path = Path(src_tmp.name)

    def generate():
        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            yield f"data: {json.dumps({'error': 'Cannot open video'})}\n\n"
            return

        svc = initialize_service()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps   = cap.get(cv2.CAP_PROP_FPS) or 20.0
        frame_num = 0

        # Send video metadata first so the frontend knows what to expect
        meta = json.dumps({"meta": True, "total_frames": total, "fps": round(fps, 2)})
        yield f"data: {meta}\n\n"

        try:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                processed = svc.process_frame(frame)
                frame_num += 1

                # Encode as JPEG (quality 75 = good balance of speed vs clarity)
                _, encoded = cv2.imencode(
                    '.jpg', processed,
                    [cv2.IMWRITE_JPEG_QUALITY, 75]
                )
                b64 = base64.b64encode(encoded.tobytes()).decode()
                progress = round((frame_num / total) * 100) if total > 0 else 0

                payload = json.dumps({
                    "frame": b64,
                    "progress": progress,
                    "frame_num": frame_num,
                })
                yield f"data: {payload}\n\n"

        finally:
            cap.release()
            src_path.unlink(missing_ok=True)

        yield f"data: {json.dumps({'done': True, 'total_frames': frame_num})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # important for nginx proxies
        }
    )


# ── Logs ───────────────────────────────────────────────────────────────────────

@app.get("/logs")
def get_logs():
    from app.database import SessionLocal
    session = SessionLocal()
    try:
        logs = session.query(VehicleLog).order_by(VehicleLog.timestamp.desc()).limit(200).all()
        return [
            {
                "id": l.id,
                "plate_number": l.plate_number,
                "vehicle_type": l.vehicle_type,
                "camera_id": l.camera_id,
                "timestamp": l.timestamp.isoformat(),
                "snapshot_path": l.snapshot_path,
            }
            for l in logs
        ]
    finally:
        session.close()