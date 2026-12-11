# Liveness Detection Authentication System

A real-time biometric authentication system using face recognition, iris signature analysis, and liveness detection.

## Features

- Face recognition using DeepFace (Facenet512)
- Iris signature extraction (HSV histogram + texture)
- Liveness detection:
  - Blink detection (EAR method)
  - Head movement detection (look left & right)
- Real-time processing using WebSocket
- Multi-step verification (blink → left → right → scan)
- Anti-spoofing mechanism

## Tech Stack

- FastAPI (Backend)
- OpenCV (Image processing)
- DeepFace (Face embedding)
- MediaPipe (Face landmarks & iris detection)
- WebSocket (Real-time communication)
- NumPy

## Project Structure

```

.
├── main.py
├── database.json
├── faces/
├── face_landmarker.task
├── requirements.txt
└── index.html

```

## Installation

```bash
git clone https://github.com/ahr-ahr/Liveness-Detection-Authentication-System.git
cd Liveness-Detection-Authentication-System

pip install -r requirement.txt
```

## Run

```bash
uvicorn main:app --reload --port 5000
```

_(If `uvicorn` is not recognized on Windows, run `python -m uvicorn main:app --reload --port 5000`.)_

### 1. Register a Face

Before running live verification, register at least one user face into `database.json`.

**Option A — Via Swagger UI (Recommended):**

1. Open `http://localhost:5000/docs` in your browser.
2. Expand **`POST /register`** and click **Try it out**.
3. Enter a `name` and upload a clear frontal face image in `file`.
4. Click **Execute**.

**Option B — Via cURL (CLI):**

```bash
curl -X POST "http://localhost:5000/register?name=Haikal" \
  -F "file=@path/to/photo.jpg"

```

### 2. Run Live Authentication

Open `index.html` via a local web server (e.g., VS Code Live Server or XAMPP at `http://localhost/Liveness-Detection-Authentication-System/`), allow camera access, and follow the on-screen liveness prompts.

## Example `database.json`

`database.json` is automatically generated after the first successful `/register` request. Each entry stores a 512-dimensional FaceNet embedding and an averaged HSV + edge-texture iris signature:

```json
[
  {
    "name": "Haikal",
    "embedding": [0.0124, -0.0481, 0.0892, "... (512 float values)"],
    "iris_signature": {
      "hist_h": [0.12, 0.08, 0.05, "... (16 bins)"],
      "hist_s": [0.04, 0.19, 0.11, "... (16 bins)"],
      "hist_v": [0.02, 0.15, 0.21, "... (16 bins)"],
      "texture": 42.75
    }
  }
]
```

## How It Works

1. Blink detection
2. Look left
3. Look right
4. Hold still
5. Face & iris recognition

## Requirements

- deepface
- opencv-python
- fastapi
- uvicorn[standard]
- numpy
- tf-keras
- python-multipart
- mediapipe

## Notes

- This project is built for learning and experimentation purposes.
- Performance may vary depending on lighting conditions and camera quality.

## Author

Ahmad Haikal Rizal
GitHub: [https://github.com/ahr-ahr](https://github.com/ahr-ahr)
