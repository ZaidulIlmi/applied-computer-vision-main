import io
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

app = FastAPI()

# 1. SETUP MODEL (Sama kayak Lab 1)
DEVICE = torch.device("cpu") # Kita jalankan di CPU laptop
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)

# ⚠️ PENTING: Ganti nama file ini dengan nama file .pth terakhir kamu!
model.load_state_dict(torch.load("model_deteksi_orang_sepeda.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

# 2. BIKIN ENDPOINT/JALUR API
@app.post("/detect")
async def detect_objects(file: UploadFile = File(...)):
    print(f"Menerima file: {file.filename}...")
    
    # Baca gambar yang dikirim dari Frontend
    image_bytes = await file.read()
    img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_tensor = F.to_tensor(img_pil).unsqueeze(0).to(DEVICE)

    # Suruh AI Menebak
    with torch.no_grad():
        prediksi = model(img_tensor)

    # Format hasilnya menjadi JSON yang rapi
    boxes = prediksi[0]['boxes'].numpy().tolist()
    labels = prediksi[0]['labels'].numpy().tolist()
    scores = prediksi[0]['scores'].numpy().tolist()

    hasil_deteksi = []
    for i in range(len(scores)):
        if scores[i] > 0.5: # Cuma ambil yang AI-nya yakin > 50%
            nama_objek = "Person" if labels[i] == 1 else "Bicycle"
            hasil_deteksi.append({
                "objek": nama_objek,
                "score": round(scores[i], 2),
                "box": boxes[i]  # [xmin, ymin, xmax, ymax]
            })
            
    return {"detections": hasil_deteksi}