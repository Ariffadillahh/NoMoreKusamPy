from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import base64

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def hybrid_super_enhancement(image, gamma: float, clip_limit: float, denoise_strength: int):
    # ---------------------------------------------------
    # STEP 0: DENOISING (Pengurangan Noise)
    # ---------------------------------------------------
    # Hanya dijalankan jika nilai slider > 0
    if denoise_strength > 0:
        # cv2.fastNlMeansDenoisingColored sangat ampuh menghilangkan noise tanpa merusak tepi objek
        # h mengatur kekuatan filter. Semakin besar, semakin halus gambarnya.
        image = cv2.fastNlMeansDenoisingColored(image, None, denoise_strength, denoise_strength, 7, 21)

    # ---------------------------------------------------
    # STEP 1: GAMMA CORRECTION
    # ---------------------------------------------------
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    img_gamma = cv2.LUT(image, table)

    # ---------------------------------------------------
    # STEP 2: CONTRAST STRETCHING
    # ---------------------------------------------------
    img_stretch = cv2.normalize(img_gamma, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # ---------------------------------------------------
    # STEP 3: CLAHE
    # ---------------------------------------------------
    lab = cv2.cvtColor(img_stretch, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
    cl = clahe.apply(l)
    
    lab_final = cv2.merge((cl, a, b))
    img_final = cv2.cvtColor(lab_final, cv2.COLOR_LAB2RGB)

    return img_final

@app.post("/process-image/")
async def process_image(
    file: UploadFile = File(...), 
    gamma: float = Form(1.2), 
    clipLimit: float = Form(1.5),
    denoiseStrength: int = Form(0) # Parameter baru untuk Noise
):
    # Baca file gambar dari frontend
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Proses gambar dengan nilai dinamis, termasuk Denoise
    processed_img = hybrid_super_enhancement(img_rgb, gamma, clipLimit, denoiseStrength)

    # Convert kembali ke format Base64
    processed_bgr = cv2.cvtColor(processed_img, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.jpg', processed_bgr)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return {"image_base64": f"data:image/jpeg;base64,{img_base64}"}