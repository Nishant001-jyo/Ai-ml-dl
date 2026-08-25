# 🧑‍💼 Face Recognition Attendance System

**Level:** 🟡 Intermediate | **Topic:** Face Recognition | **Roadmap section:** 6. CNN / Computer Vision → Face Recognition

## What it does
Enrolls known people, detects faces with a Haar Cascade (real, bundled with
OpenCV — no download needed), trains an **LBPH face recognizer**, then
simulates camera captures at an entrance and marks attendance in a CSV
(once per person per day).

For privacy, this ships with a **procedural synthetic face generator**
(simple drawn ovals/eyes/nose/mouth per person) instead of real photos, so
it runs without needing anyone's real picture.

## Use real photos
Put 3–5 clear frontal photos per person into:
```
known_faces/<PersonName>/photo1.jpg, photo2.jpg, ...
```
Auto-detected — no code changes needed.

## Concepts practiced
- Haar cascade face detection (`cv2.CascadeClassifier`)
- LBPH face recognition (`cv2.face.LBPHFaceRecognizer_create`)
- Confidence thresholding (LBPH: **lower** distance = more confident)
- Idempotent daily attendance logging (won't double-mark the same day)

## How to run
```bash
pip install -r requirements.txt
python main.py
```

## Honest limitation
LBPH on simple synthetic faces isn't very discriminative (you'll see some
mis-recognitions in the demo output) — this is realistic: **threshold
tuning on real photos matters a lot** in production face recognition. With
real, well-lit frontal photos and `CONFIDENCE_THRESHOLD` tuned per-camera,
accuracy is much higher.

## Next steps to extend it
- Swap LBPH for a modern embedding model (e.g. `face_recognition`/dlib or a
  FaceNet-style CNN) for much better accuracy
- Add live webcam capture with `cv2.VideoCapture(0)`
- Add a simple Streamlit dashboard over `attendance_logs/attendance.csv`
