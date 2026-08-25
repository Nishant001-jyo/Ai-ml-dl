"""
Face Recognition Attendance System — Level 2 (Intermediate)
Topic   : Face Recognition -> Haar Cascade detection + LBPH recognition
Data note:
  For privacy reasons this ships with a synthetic face-sketch generator
  (simple procedurally-drawn faces: oval outline, eyes, nose, mouth, with
  per-person variation) rather than real photographs, so the pipeline runs
  end-to-end without needing anyone's real photo.

  To use REAL photos: put 3-5 clear frontal photos per person into
  known_faces/<PersonName>/*.jpg — auto-detected, no code changes needed.

Pipeline: enroll known faces -> detect faces (Haar cascade, real & bundled
          with opencv) -> train LBPH recognizer -> "camera capture" -> predict
          identity -> log attendance (once per person per day) to CSV
Run     : python main.py
"""
import csv
import datetime
import os

import cv2
import numpy as np

BASE_DIR = os.path.dirname(__file__)
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
LOG_PATH = os.path.join(BASE_DIR, "attendance_logs", "attendance.csv")
FACE_SIZE = (100, 100)

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

DEMO_NAMES = ["Aditi", "Rohan", "Priya"]


def draw_synthetic_face(seed: int, size=200) -> np.ndarray:
    """Procedurally draw a simple face so this demo runs without real photos."""
    rng = np.random.RandomState(seed)
    img = np.full((size, size, 3), 235, dtype=np.uint8)   # light background
    skin = (int(rng.randint(150, 220)),) * 3
    cx, cy = size // 2, size // 2
    axes = (size // 3, int(size // 2.4))
    cv2.ellipse(img, (cx, cy), axes, 0, 0, 360, skin, -1)   # face oval

    eye_dx = rng.randint(28, 38)
    eye_y = cy - rng.randint(10, 25)
    for dx in (-eye_dx, eye_dx):
        cv2.circle(img, (cx + dx, eye_y), 8, (255, 255, 255), -1)
        cv2.circle(img, (cx + dx, eye_y), 3, (30, 30, 30), -1)

    cv2.line(img, (cx, eye_y + 15), (cx - 5, eye_y + 35), (120, 90, 90), 2)  # nose
    mouth_curve = rng.choice([-1, 1])
    cv2.ellipse(img, (cx, cy + 45), (22, 10), 0, 0, 180 if mouth_curve > 0 else 180,
                (120, 60, 60), 2)
    return img


def enroll_synthetic_dataset():
    print("No known_faces photos found -> generating a synthetic demo dataset.")
    for i, name in enumerate(DEMO_NAMES):
        person_dir = os.path.join(KNOWN_FACES_DIR, name)
        os.makedirs(person_dir, exist_ok=True)
        for j in range(5):
            img = draw_synthetic_face(seed=i * 100 + j)
            cv2.imwrite(os.path.join(person_dir, f"{j}.jpg"), img)


def has_enrolled_photos():
    if not os.path.isdir(KNOWN_FACES_DIR):
        return False
    for name in os.listdir(KNOWN_FACES_DIR):
        person_dir = os.path.join(KNOWN_FACES_DIR, name)
        if os.path.isdir(person_dir) and any(f.lower().endswith((".jpg", ".jpeg", ".png")) for f in os.listdir(person_dir)):
            return True
    return False


def detect_largest_face(gray_img):
    faces = FACE_CASCADE.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return gray_img[y:y + h, x:x + w]


def build_training_set():
    faces, labels, label_names = [], [], {}
    for idx, name in enumerate(sorted(os.listdir(KNOWN_FACES_DIR))):
        person_dir = os.path.join(KNOWN_FACES_DIR, name)
        if not os.path.isdir(person_dir):
            continue
        label_names[idx] = name
        for fname in os.listdir(person_dir):
            path = os.path.join(person_dir, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            face = detect_largest_face(gray)
            face = face if face is not None else gray   # synthetic faces fill the frame
            face = cv2.resize(face, FACE_SIZE)
            faces.append(face)
            labels.append(idx)
    return faces, np.array(labels), label_names


def mark_attendance(name):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    today = datetime.date.today().isoformat()
    now = datetime.datetime.now().strftime("%H:%M:%S")

    existing = set()
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH) as f:
            for row in csv.DictReader(f):
                existing.add((row["name"], row["date"]))

    if (name, today) in existing:
        print(f"  {name}: already marked present today.")
        return False

    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["name", "date", "time"])
        writer.writerow([name, today, now])
    print(f"  {name}: attendance marked at {now}.")
    return True


def main():
    if not has_enrolled_photos():
        enroll_synthetic_dataset()

    faces, labels, label_names = build_training_set()
    print(f"Enrolled {len(label_names)} people, {len(faces)} training images: {list(label_names.values())}")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, labels)

    # Simulate "camera captures" walking in: a mix of known people (regenerated
    # with a new random seed, i.e. a "different photo" of the same person) and
    # an unknown person, to show both recognition and rejection.
    print("\nSimulating camera captures at the entrance...")
    test_cases = [(name, i * 100 + 99) for i, name in enumerate(DEMO_NAMES)]
    test_cases.append(("Unknown Visitor", 9999))

    CONFIDENCE_THRESHOLD = 70.0   # LBPH: LOWER distance = more confident match
    for true_name, seed in test_cases:
        img = draw_synthetic_face(seed=seed)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face = detect_largest_face(gray)
        face = cv2.resize(face if face is not None else gray, FACE_SIZE)

        label_id, confidence = recognizer.predict(face)
        predicted_name = label_names.get(label_id, "Unknown")
        print(f"\nCaptured face (actually {true_name}) -> predicted '{predicted_name}' "
              f"(distance={confidence:.1f}, threshold={CONFIDENCE_THRESHOLD})")

        if confidence <= CONFIDENCE_THRESHOLD:
            mark_attendance(predicted_name)
        else:
            print(f"  Confidence too low -> treated as unrecognized, NOT marked present.")

    print(f"\nAttendance log -> {LOG_PATH}")


if __name__ == "__main__":
    main()
