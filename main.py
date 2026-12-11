from fastapi import FastAPI, UploadFile, File, WebSocket
from starlette.websockets import WebSocketDisconnect
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from deepface import DeepFace
import numpy as np
import json
import os
import shutil
import cv2
import mediapipe as mp
import base64
import time
import asyncio

app = FastAPI()

DB_FILE = "database.json"
FACES_DIR = "faces"

db_lock = asyncio.Lock()

os.makedirs(FACES_DIR, exist_ok=True)

# MediaPipe Setup
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

base_options = BaseOptions(model_asset_path="face_landmarker.task")

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)

face_mesh = vision.FaceLandmarker.create_from_options(options)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

#= UTILS=

def load_db():
    if not os.path.exists(DB_FILE):
        return []
    with open(DB_FILE, "r") as f:
        return json.load(f)

def save_db(data):
    with open(DB_FILE, "w") as f:
        json.dump(data, f)

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def decode_base64_image(base64_string):
    try:
        if "," not in base64_string:
            return None

        img_data = base64.b64decode(base64_string.split(",")[1])
        np_arr = np.frombuffer(img_data, np.uint8)

        if len(np_arr) == 0:
            return None

        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print("ERROR:", e)
        return None

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]

    v1 = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    v2 = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    h1 = np.linalg.norm(np.array(points[0]) - np.array(points[3]))

    return (v1 + v2) / (2.0 * h1)

def get_head_pose(landmarks, w, h):
    nose_x = landmarks[1].x
    left_eye_x = landmarks[33].x
    right_eye_x = landmarks[263].x

    eye_mid_x = (left_eye_x + right_eye_x) / 2.0
    eye_dist = abs(right_eye_x - left_eye_x)

    if eye_dist == 0:
        return 0.0

    # Lurus ≈ 0 | Kiri < -20 | Kanan > 20
    yaw = ((nose_x - eye_mid_x) / eye_dist) * 100
    return yaw
    
def extract_iris_signature(frame, landmarks, iris_indices, w, h):
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in iris_indices]

    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]

    x_min, x_max = max(0, min(x_coords)), min(w, max(x_coords))
    y_min, y_max = max(0, min(y_coords)), min(h, max(y_coords))

    roi = frame[y_min:y_max, x_min:x_max]

    if roi.size == 0:
        return None

    roi = cv2.resize(roi, (32, 32))

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # histogram (16 bins)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256])

    # normalize
    hist_h = (hist_h / np.sum(hist_h)).flatten()
    hist_s = (hist_s / np.sum(hist_s)).flatten()
    hist_v = (hist_v / np.sum(hist_v)).flatten()

    # texture (edge)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    texture = float(np.mean(edges))

    return {
        "hist_h": hist_h.tolist(),
        "hist_s": hist_s.tolist(),
        "hist_v": hist_v.tolist(),
        "texture": texture
    }

#=REGISTER=

@app.post("/register")
async def register(name: str, file: UploadFile = File(...)):
    t_start = time.time()
    print(f"\n[REGISTER] Mulai registrasi untuk: {name}", flush=True)

    file_path = f"{FACES_DIR}/{name}.jpg"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    print(f"[REGISTER] 1/4 Gambar tersimpan ({time.time() - t_start:.2f}s)", flush=True)

    t_iris = time.time()
    frame = cv2.imread(file_path)
    if frame is None:
        print("[REGISTER] ERROR: File gambar tidak valid", flush=True)
        return {"status": "error", "detail": "File gambar tidak bisa dibaca"}

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = face_mesh.detect(mp_image)

    iris_signature = None
    if result.face_landmarks:
        landmarks = result.face_landmarks[0]
        h, w, _ = frame.shape

        sig_left = extract_iris_signature(frame, landmarks, LEFT_IRIS, w, h)
        sig_right = extract_iris_signature(frame, landmarks, RIGHT_IRIS, w, h)
        sigs = [s for s in [sig_left, sig_right] if s]

        if sigs:
            iris_signature = {
                "hist_h": np.mean([s["hist_h"] for s in sigs], axis=0).tolist(),
                "hist_s": np.mean([s["hist_s"] for s in sigs], axis=0).tolist(),
                "hist_v": np.mean([s["hist_v"] for s in sigs], axis=0).tolist(),
                "texture": float(np.mean([s["texture"] for s in sigs]))
            }
    print(f"[REGISTER] 2/4 Ekstraksi iris selesai ({time.time() - t_iris:.2f}s) | iris={'OK' if iris_signature else 'NONE'}", flush=True)

    t_df = time.time()
    print("[REGISTER] 3/4 Memproses DeepFace (Facenet512)...", flush=True)
    try:
        embedding_res = await asyncio.to_thread(
            DeepFace.represent,
            img_path=file_path,
            model_name="Facenet512",
            detector_backend="retinaface"
        )
        embedding = [float(x) for x in embedding_res[0]["embedding"]]
    except Exception as e:
        print(f"[REGISTER] ERROR DeepFace: {e}", flush=True)
        return {"status": "error", "detail": str(e)}
    print(f"[REGISTER] 3/4 DeepFace selesai ({time.time() - t_df:.2f}s)", flush=True)

    async with db_lock:
        db = load_db()
        db.append({
            "name": name,
            "embedding": embedding,
            "iris_signature": iris_signature
        })
        save_db(db)

    total_time = round(time.time() - t_start, 2)
    print(f"[REGISTER] 4/4 Tersimpan ke {DB_FILE} | Total waktu: {total_time}s\n", flush=True)

    return {
        "status": "registered",
        "name": name,
        "iris_detected": iris_signature is not None,
        "process_time_sec": total_time
    }

def compare_iris(sig1, sig2):
    if not sig1 or not sig2:
        return 0

    h1 = np.array(sig1["hist_h"])
    h2 = np.array(sig2["hist_h"])

    s1 = np.array(sig1["hist_s"])
    s2 = np.array(sig2["hist_s"])

    v1 = np.array(sig1["hist_v"])
    v2 = np.array(sig2["hist_v"])

    # cosine similarity tiap channel
    sim_h = cosine_similarity(h1, h2)
    sim_s = cosine_similarity(s1, s2)
    sim_v = cosine_similarity(v1, v2)

    # texture similarity (simple)
    t1 = sig1["texture"]
    t2 = sig2["texture"]
    sim_t = 1 - abs(t1 - t2) / max(t1, t2, 1)

    return (sim_h + sim_s + sim_v + sim_t) / 4

#= WEBSOCKET=

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):

    await websocket.accept()

    step = 0
    blink_state = "OPEN"
    blink_detected = False
    look_left = False
    look_right = False
    blink_start_time = 0
    last_scan_time = 0
    locked = False
    lock_time = 0
    stable_start = 0
    left_start = 0
    right_start = 0
    EAR_CLOSED = 0.18
    EAR_OPEN = 0.27
    last_blink_time = 0

    try:
        while True:
            # LOCK
            if locked:
                if time.time() - lock_time > 5:
                    locked = False
                    blink_detected = False
                    blink_state = "OPEN"
                else:
                    await websocket.send_json({"status": "locked"})
                    await asyncio.sleep(0.05)
                    continue

            # RECEIVE
            data = await websocket.receive_text()

            frame = decode_base64_image(data)
            if frame is None:
                await websocket.send_json({"status": "invalid_frame"})
                await asyncio.sleep(0.05)
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = face_mesh.detect(mp_image)

            if not result.face_landmarks:
                await websocket.send_json({"status": "no_face"})
                await asyncio.sleep(0.05)
                continue

            landmarks = result.face_landmarks[0]
            h, w, _ = frame.shape

            # IRIS EXTRACTION
            iris_signature = None

            sig_left = extract_iris_signature(frame, landmarks, LEFT_IRIS, w, h)
            sig_right = extract_iris_signature(frame, landmarks, RIGHT_IRIS, w, h)

            sigs = [s for s in [sig_left, sig_right] if s]

            if sigs:
                iris_signature = {
                    "hist_h": np.mean([s["hist_h"] for s in sigs], axis=0).tolist(),
                    "hist_s": np.mean([s["hist_s"] for s in sigs], axis=0).tolist(),
                    "hist_v": np.mean([s["hist_v"] for s in sigs], axis=0).tolist(),
                    "texture": float(np.mean([s["texture"] for s in sigs]))
                }

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2
            print(f"[EAR] {ear:.3f} | state={blink_state} | step={step}")

            # HEAD DIRECTION
            yaw = get_head_pose(landmarks, w, h)
            print(f"[HEAD] yaw={yaw:.2f}")

            # STEP 1 → lihat kiri
            if step == 1:
                if yaw < -20 and ear > EAR_OPEN:
                    if left_start == 0:
                        left_start = time.time()

                    if time.time() - left_start > 0.5:
                        look_left = True
                else:
                    left_start = 0

            # STEP 2 → lihat kanan
            elif step == 2:
                if yaw > 20 and ear > EAR_OPEN:
                    if right_start == 0:
                        right_start = time.time()

                    if time.time() - right_start > 0.5:
                        look_right = True
                else:
                    right_start = 0

            # BLINK
            if ear < EAR_CLOSED:
                if blink_state == "OPEN":
                    blink_start_time = time.time()
                blink_state = "CLOSED"

            elif ear > EAR_OPEN:
                if blink_state == "CLOSED":
                    duration = time.time() - blink_start_time

                    print(f"[BLINK] duration={duration:.3f}s")

                    if 0.1 < duration < 0.8:
                        if time.time() - last_blink_time > 1:
                            blink_detected = True
                            last_blink_time = time.time()
                            print("BLINK VALID")
                    else:
                        print("BLINK INVALID")
                blink_state = "OPEN"

            # COOLDOWN
            if time.time() - last_scan_time < 2:
                await websocket.send_json({
                    "status": "cooldown",
                    "ear": float(ear)
                })
                await asyncio.sleep(0.05)
                continue

            # SCAN
            # STEP 0 → tunggu kedip
            if step == 0 and blink_detected:
                step = 1
                print("[FLOW] Blink detected → step 1")
                blink_detected = False
                await asyncio.sleep(0.3)

            # STEP 1 → tunggu kiri
            elif step == 1 and look_left:
                step = 2
                print("[FLOW] Look left → step 2")
                look_left = False
                left_start = 0
                await asyncio.sleep(0.3)

            # STEP 2 → tunggu kanan
            elif step == 2 and look_right:
                step = 3
                print("[FLOW] Look right → step 3")
                look_right = False
                right_start = 0
                stable_start = 0

            # HOLD STILL
            if step == 3:

                # harus lurus + mata kebuka
                if abs(yaw) > 10 or ear < EAR_OPEN:
                    stable_start = 0
                    await websocket.send_json({
                        "status": "hold_still",
                        "step": step
                    })
                    continue

                # mulai hitung stabil
                if stable_start == 0:
                    stable_start = time.time()

                if time.time() - stable_start < 0.7:
                    await websocket.send_json({
                        "status": "hold_still",
                        "step": step
                    })
                    continue
                step = 4
                print("[FLOW] Stable → step 4")

            # PROCESSING + SCAN
            if step == 4:
                await asyncio.sleep(0.2)

                await websocket.send_json({
                    "status": "processing",
                    "step": step
                })

                if abs(yaw) > 10 or ear < EAR_OPEN:
                    await websocket.send_json({
                        "status": "hold_still",
                        "step": step
                    })
                    continue

                try:
                    result = await asyncio.to_thread(
                        DeepFace.represent,
                        img_path=frame,
                        model_name="Facenet512",
                        detector_backend="retinaface"
                    )

                    embedding = result[0]["embedding"]

                except Exception as e:
                    print("ERROR:", e)
                    await websocket.send_json({"status": "face_error"})
                    continue

                async with db_lock:
                    db = load_db()

                best_match = None
                best_score = 0

                for user in db:
                    face_sim = cosine_similarity(embedding, user["embedding"])

                    iris_sim = 0
                    if iris_signature and user.get("iris_signature"):
                        iris_sim = compare_iris(iris_signature, user["iris_signature"])

                    # fusion
                    final_score = (face_sim * 0.7) + (iris_sim * 0.3)
                    print(f"[MATCH] user={user['name']} | face={face_sim:.3f} | iris={iris_sim:.3f} | final={final_score:.3f}")
                    if final_score > best_score:
                        best_score = final_score
                        best_match = user["name"]

                print(f"[RESULT] best={best_match} | score={best_score:.3f}")

                # RESET semua
                step = 0
                blink_detected = False
                look_left = False
                look_right = False
                last_scan_time = time.time()

                if best_score > 0.6:
                    locked = True
                    lock_time = time.time()

                    await websocket.send_json({
                        "status": "match",
                        "name": best_match,
                        "step": step,
                        "face_score": float(face_sim),
                        "iris_score": float(iris_sim),
                        "final_score": float(final_score)
                    })
                else:
                    await websocket.send_json({
                        "status": "not_match",
                        "step": step,
                        "face_score": float(face_sim),
                        "iris_score": float(iris_sim),
                        "final_score": float(final_score)
                    })

                await asyncio.sleep(0.05)
                continue

            # WAIT
            if step == 0:
                status = "waiting_blink"
            elif step == 1:
                status = "look_left"
            elif step == 2:
                status = "look_right"
            elif step == 3:
                status = "hold_still"
            elif step == 4:
                status = "processing"

            await websocket.send_json({
                "status": status,
                "step": step,
                "ear": float(ear)
            })

            await asyncio.sleep(0.05)

    except WebSocketDisconnect:
        print("Client disconnected")