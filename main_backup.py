import os
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(BASE_DIR, "templates", "cat_outline.png")

outline = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_COLOR)
if outline is None:
    raise RuntimeError(f"No se pudo cargar {TEMPLATE_PATH}")

h, w = outline.shape[:2]
gray = cv2.cvtColor(outline, cv2.COLOR_BGR2GRAY)

# 1. Binarizar: líneas negras
_, bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

# 2. Copia para flood fill
h, w = bw.shape
flood = bw.copy()

# 3. Flood fill desde el fondo (esquina)
mask_ff = np.zeros((h + 2, w + 2), np.uint8)
cv2.floodFill(flood, mask_ff, (0, 0), 255)

# 4. Invertir flood fill
flood_inv = cv2.bitwise_not(flood)

# 5. Interior = líneas + interior
filled = bw | flood_inv

animal_mask = (filled > 0).astype(np.uint8)

# DEBUG
cv2.imwrite("debug/debug_mask.png", animal_mask * 255)


@app.post("/colorize")
async def colorize(image: UploadFile = File(...)):
    data = await image.read()
    photo = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        return Response("Imagen inválida", status_code=400)

    photo = cv2.resize(photo, (w, h))

    result = np.zeros((h, w, 4), dtype=np.uint8)

    for c in range(3):
        result[:, :, c] = np.where(
            animal_mask == 1,
            photo[:, :, c],
            0
        )

    result[:, :, 3] = np.where(animal_mask == 1, 255, 0)

    contour = gray < 50
    result[contour] = [0, 0, 0, 255]

    _, png = cv2.imencode(".png", result)
    return Response(png.tobytes(), media_type="image/png")
