import io
import pickle

import face_recognition
import numpy as np
from anyio.to_thread import run_sync
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

router = APIRouter(prefix="/ai/rickroll", tags=["Face Recognition"])

try:
    with open("ai_models/rick_images.pkl", "rb") as f:
        TARGET_ENCODING = pickle.load(f)
except FileNotFoundError:
    TARGET_ENCODING = None
    print("Warning: ai_models/rick_images.pkl が見つかりません。")

MAX_FILE_SIZE = 5 * 1024 * 1024


def _process_face_recognition(unknown_image):
    unknown_face_locations = face_recognition.face_locations(unknown_image)
    if not unknown_face_locations:
        return {"detected": False, "match": False}

    unknown_face_encodings = face_recognition.face_encodings(
        unknown_image, unknown_face_locations
    )

    for unknown_encoding in unknown_face_encodings:
        results = face_recognition.compare_faces(
            [TARGET_ENCODING], unknown_encoding, tolerance=0.6
        )
        if results[0]:
            return {"detected": True, "match": True}

    return {"detected": True, "match": False}


@router.post("/verify")
async def verify_rickroll(file: UploadFile = File(...)):
    if TARGET_ENCODING is None:
        raise HTTPException(
            status_code=500, detail="Target encoding file is missing on server."
        )

    if file.content_type != "image/png" and file.content_type != "image/jpeg":
        raise HTTPException(status_code=400, detail="pngとjpgのみ使用できます。")

    if not file.size:
        raise HTTPException(status_code=400, detail="有効なサイズが必要です。")

    if file.size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="5MB以下のファイルのみ指定できます。")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        unknown_image = np.array(image)
    except Exception:
        raise HTTPException(status_code=400, detail="無効な画像ファイルです。")

    res = await run_sync(_process_face_recognition, unknown_image)

    if not res["detected"]:
        return {"match": False, "success": True}

    return {"match": res["match"], "success": True}
