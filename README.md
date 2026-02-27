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

````

## Installation

```bash
git clone https://github.com/username/liveness-detection-auth-system.git
cd liveness-detection-auth-system

pip install -r requirements.txt
````

## Run

```bash
uvicorn main:app --reload --port 5000
```

Open:

```
http://localhost:5000
```

## How It Works

1. Blink detection
2. Look left
3. Look right
4. Hold still
5. Face & iris recognition

## Requirements

* deepface
* opencv-python
* fastapi
* uvicorn[standard]
* numpy
* tf-keras
* python-multipart
* mediapipe

## Notes

* This project is built for learning and experimentation purposes.
* Performance may vary depending on lighting conditions and camera quality.

## Author

Ahmad Haikal Rizal
GitHub: [https://github.com/ahr-ahr](https://github.com/ahr-ahr)

````

---

## requirements.txt

```txt
fastapi
uvicorn[standard]
deepface
opencv-python
numpy
tf-keras
python-multipart
mediapipe
````

---