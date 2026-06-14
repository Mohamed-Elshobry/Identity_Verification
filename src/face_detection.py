from retinaface import RetinaFace 

def detect(img_path):
  faces = RetinaFace.detect_faces(img_path)
  if not faces:
    raise ValueError("No face detected in the image")
  valid_faces = [f for f in faces.values()]
  if len(valid_faces) > 1:
    raise ValueError("More than one face detected")
  return valid_faces[0]