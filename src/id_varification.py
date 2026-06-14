import numpy as np
from deepface import DeepFace

from src import preprocessing

def extract_embedding(img_path):
    x = preprocessing.img_preprocessing(img_path)
    embedding_obj = DeepFace.represent(
                img_path=x,
                model_name= "ArcFace",
                detector_backend= "retinaface",
                enforce_detection=True
            )
    embedding = embedding_obj[0]["embedding"]
    return  embedding / np.linalg.norm(embedding)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def is_same_person(img1_path, img2_path, threshold= 0.45):
    img1 = extract_embedding(img1_path)
    img2 = extract_embedding(img2_path)
    sim = cosine_similarity(img1, img2)
    
    result = sim >= threshold
    return result , sim