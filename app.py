from src import id_varification
from deepface import DeepFace
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import shutil
import os
import traceback


app = FastAPI()
arcface_model = DeepFace.build_model("ArcFace")

@app.post("/verify-face")
async def verify_face(
    id_image: UploadFile = File(...),
    id_image_back: UploadFile = File(...),
    selfie_image: UploadFile = File(...),
    threshold: float = Form(0.45)
):

    id_temp_path = f"img/temp_{id_image.filename}"
    selfie_temp_path = f"img/temp_{selfie_image.filename}"

    try:
        with open(id_temp_path, "wb") as buffer:
            shutil.copyfileobj(id_image.file, buffer)

        with open(selfie_temp_path, "wb") as buffer:
            shutil.copyfileobj(selfie_image.file, buffer)


        result, sim = id_varification.is_same_person(
            selfie_temp_path,
            id_temp_path,
            threshold
        )
        return JSONResponse({
            "result": bool(result),
            "similarity": sim
        })

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

    finally:
        if os.path.exists(id_temp_path):
            os.remove(id_temp_path)

        if os.path.exists(selfie_temp_path):
            os.remove(selfie_temp_path)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8888)