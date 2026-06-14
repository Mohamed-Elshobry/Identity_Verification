import numpy as np
import cv2

from src import face_detection

def is_face_straight(face, max_angle=10):
    landmarks = face["landmarks"]
    left_eye, right_eye = landmarks["left_eye"], landmarks["right_eye"]
    dy = left_eye[1] - right_eye[1]
    dx = left_eye[0] - right_eye[0]
    angle = abs(np.degrees(np.arctan2(dy, dx)))
    return angle <= max_angle


def crop_face_with_margin(img, face, margin=0.2732):  # 0.2732
    h, w = img.shape[:2]
    x1, y1, x2, y2 = face["facial_area"]

    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)

    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(w, x2 + mx)
    y2 = min(h, y2 + my)

    return img[y1:y2, x1:x2]

def face_alignment(img, face):
  x1, y1, x2, y2 = face["facial_area"]
  landmarks = face["landmarks"]

  left_eye = landmarks["left_eye"]
  right_eye = landmarks["right_eye"]

  dy = left_eye[1] - right_eye[1]
  dx = left_eye[0] - right_eye[0]

  angle = np.degrees(np.arctan2(dy, dx))
  (h, w) = img.shape[:2]
  eye_center = (
    int((left_eye[0] + right_eye[0]) / 2),
    int((left_eye[1] + right_eye[1]) / 2)
  )

  M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
  aligned_img = cv2.warpAffine(img, M, (w, h))
  return aligned_img


def img_preprocessing(img_path):
  img = cv2.imread(img_path)
  if img is None:
    raise ValueError("Failed to read image")

  face = face_detection.detect(img)

  aligned_img = face_alignment(img, face)
  face = face_detection.detect(aligned_img)
  face_crop = crop_face_with_margin(aligned_img, face, 0.5)

  if face_crop.size == 0:
    raise ValueError("Face crop failed")

  face_img = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
  face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)

  return face_img