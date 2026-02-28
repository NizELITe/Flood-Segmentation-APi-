from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
import numpy as np
import cv2
import io
from tensorflow.keras.models import load_model
from model_file import EncoderBlock, DecoderBlock, AttentionGate

# -------------------
# App Initialization
# -------------------
app = FastAPI(title="Flood Segmentation API")

# -------------------
# Load Model
# -------------------
model = load_model(
    "flood_segmentation_model.h5",
    custom_objects={
        "EncoderBlock": EncoderBlock,
        "DecoderBlock": DecoderBlock,
        "AttentionGate": AttentionGate
    }
)

IMG_HEIGHT = 256
IMG_WIDTH = 256

# -------------------
# Utils
# -------------------
def preprocess_image(image):
    resized = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
    normalized = resized / 255.0
    return np.expand_dims(normalized, axis=0)

def segment_image(image):
    input_tensor = preprocess_image(image)
    
    pred = model.predict(input_tensor, verbose=0)[0]
    mask = (pred > 0.5).astype(np.uint8) * 255
    
    mask = cv2.resize(mask, (image.shape[1], image.shape[0]))

    # Overlay
    overlay = image.copy()
    overlay[mask == 255] = [0, 255, 0]
    blended = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)

    return blended

# -------------------
# Routes
# -------------------
@app.get("/")
def root():
    return {"message": "Flood Segmentation API is running 🚀"}

@app.post("/segment-image/")
async def segment_image_api(file: UploadFile = File(...)):
    contents = await file.read()

    # Convert bytes → OpenCV image
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        return {"error": "Invalid image file"}

    result = segment_image(image)

    # Encode result image
    _, encoded_img = cv2.imencode(".jpg", result)
    img_bytes = encoded_img.tobytes()

    return StreamingResponse(
        io.BytesIO(img_bytes),
        media_type="image/jpeg"
    )
