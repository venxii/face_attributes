import cv2
import numpy as np
import mediapipe as mp

mp_face = mp.solutions.face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.6
)

def extract_valid_face(img_path, min_face_ratio=0.04):
    img = cv2.imread(img_path)
    if img is None:
        return None, "READ_FAIL"

    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = mp_face.process(rgb)
    if not results.detections:
        return None, "NO_FACE"

    det = max(
        results.detections,
        key=lambda d: d.location_data.relative_bounding_box.width
    )

    box = det.location_data.relative_bounding_box
    x1 = int(box.xmin * w)
    y1 = int(box.ymin * h)
    bw = int(box.width * w)
    bh = int(box.height * h)

    face_area = bw * bh
    img_area = w * h

    if face_area / img_area < min_face_ratio:
        return None, "TOO_SMALL"

    face = img[y1:y1+bh, x1:x1+bw]
    if face.shape[0] < 40 or face.shape[1] < 40:
        return None, "LOW_RES"

    return face, "ACCEPT"