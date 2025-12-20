import os
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response

app = FastAPI()
SERVICE_READY = False

# ----------------------------
# PATHS
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

MIN_MATCHES = 20

# ----------------------------
# CREATE MASK (SIN CAMBIOS)
# ----------------------------
def create_mask(outline):
    gray = cv2.cvtColor(outline, cv2.COLOR_BGR2GRAY)

    _, bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    flood = bw.copy()
    h, w = bw.shape
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask_ff, (0, 0), 255)

    flood_inv = cv2.bitwise_not(flood)
    filled = bw | flood_inv

    animal_mask = (filled > 0).astype(np.uint8)
    return animal_mask

# ----------------------------
# LOAD ALL TEMPLATES
# ----------------------------
orb = cv2.ORB_create(2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

templates = []

for filename in os.listdir(TEMPLATES_DIR):
    if not filename.lower().endswith(".png"):
        continue

    name = os.path.splitext(filename)[0]
    path = os.path.join(TEMPLATES_DIR, filename)

    outline = cv2.imread(path, cv2.IMREAD_COLOR)
    if outline is None:
        continue

    gray = cv2.cvtColor(outline, cv2.COLOR_BGR2GRAY)
    mask = create_mask(outline)

    kp, des = orb.detectAndCompute(gray, None)
    if des is None:
        continue

    h, w = gray.shape

    templates.append({
        "name": name,
        "gray": gray,
        "mask": mask,
        "kp": kp,
        "des": des,
        "size": (w, h)
    })

if not templates:
    raise RuntimeError("No se cargaron templates válidos")

SERVICE_READY = True

# ----------------------------
# ENDPOINTS
# ----------------------------

@app.get("/ping")
async def ping():
    if not SERVICE_READY:
        return Response(
            "Service not ready",
            status_code=503
        )

    return {
        "ready": True
    }

@app.post("/colorize")
async def colorize(image: UploadFile = File(...)):
    data = await image.read()
    photo = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    if photo is None:
        return Response("Imagen inválida", status_code=400)

    photo_gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    kp_p, des_p = orb.detectAndCompute(photo_gray, None)

    if des_p is None:
        return Response("No se detectaron features", status_code=400)

    best = None

    # ----------------------------
    # TRY EACH TEMPLATE
    # ----------------------------
    for tpl in templates:
        matches = bf.knnMatch(tpl["des"], des_p, k=2)

        good = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append(m)

        if len(good) < MIN_MATCHES:
            continue

        src_pts = np.float32(
            [tpl["kp"][m.queryIdx].pt for m in good]
        ).reshape(-1, 1, 2)

        dst_pts = np.float32(
            [kp_p[m.trainIdx].pt for m in good]
        ).reshape(-1, 1, 2)

        H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC)
        if H is None:
            continue

        score = len(good)

        if best is None or score > best["score"]:
            best = {
                "tpl": tpl,
                "H": H,
                "score": score
            }

    if best is None:
        return Response("No se detectó ningún template", status_code=400)

    tpl = best["tpl"]
    w, h = tpl["size"]

    # ----------------------------
    # ALIGN PHOTO
    # ----------------------------
    aligned = cv2.warpPerspective(photo, best["H"], (w, h))

    # ----------------------------
    # BUILD RESULT
    # ----------------------------
    result = np.zeros((h, w, 4), dtype=np.uint8)

    mask = tpl["mask"]

    for c in range(3):
        result[:, :, c] = np.where(mask == 1, aligned[:, :, c], 0)

    result[:, :, 3] = np.where(mask == 1, 255, 0)

    contour = tpl["gray"] < 50
    result[contour] = [0, 0, 0, 255]

    _, png = cv2.imencode(".png", result)
    headers = {
        "X-Detected-Animal": tpl["name"]
    }
    
    return Response(
        png.tobytes(),
        media_type="image/png",
        headers=headers
    )
