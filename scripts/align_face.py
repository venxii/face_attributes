import cv2
import numpy as np
import mediapipe as mp

mp_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True
)

def align_and_crop_face(img_path, output_size=224):
    img = cv2.imread(img_path)
    if img is None:
        return None

    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = mp_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return None

    lm = results.multi_face_landmarks[0].landmark

    # Left & right eye centers
    left_eye = np.mean([(lm[i].x * w, lm[i].y * h) for i in [33, 133]], axis=0)
    right_eye = np.mean([(lm[i].x * w, lm[i].y * h) for i in [362, 263]], axis=0)

    dx, dy = right_eye - left_eye
    angle = np.degrees(np.arctan2(dy, dx))

    center = tuple(np.mean([left_eye, right_eye], axis=0).astype(int))

    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    aligned = cv2.warpAffine(img, rot_mat, (w, h))

    # Bounding box from landmarks
    xs = [int(p.x * w) for p in lm]
    ys = [int(p.y * h) for p in lm]

    x1, x2 = max(min(xs) - 20, 0), min(max(xs) + 20, w)
    y1, y2 = max(min(ys) - 20, 0), min(max(ys) + 20, h)

    face = aligned[y1:y2, x1:x2]

    if face.size == 0:
        return None

    face = cv2.resize(face, (output_size, output_size))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    return face
