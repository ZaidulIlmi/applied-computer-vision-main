import streamlit as st
import requests
from PIL import Image, ImageDraw

st.title("Detektor Orang & Sepeda (Lab 2)")

uploaded_file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    if st.button("Deteksi Objek", type="primary"):
        with st.spinner("AI sedang berpikir..."):
            # Kirim gambar ke Backend FastAPI
            files = {"file": uploaded_file.getvalue()}
            response = requests.post("http://127.0.0.1:8000/detect", files=files)
            
            if response.status_code == 200:
                data = response.json()
                
                # --- DETEKTIF MODE: Tampilkan isi asli JSON ke layar Web! ---
                st.info("🔎 Data mentah dari Backend:")
                st.json(data)
                # -----------------------------------------------------------
                
                if "detections" in data:
                    draw = ImageDraw.Draw(image)
                    
                    for d in data["detections"]:
                        box = d.get("box", [0,0,0,0]) # Aman dari error 'box'
                        
                        # Coba ambil 'label' atau 'name' atau 'class' (Aman dari error!)
                        nama_objek = d.get("label", d.get("name", d.get("class", "Objek")))
                        skor = d.get("score", d.get("confidence", 0.0))
                        
                        # Gambar kotak merah
                        draw.rectangle(box, outline="red", width=4)
                        draw.text((box[0], max(0, box[1]-15)), f"{nama_objek} ({skor})", fill="red")
                    
                    st.success(f"Berhasil mendeteksi {len(data['detections'])} objek!")
                    st.image(image, caption="Hasil Deteksi", use_container_width=True)
                else:
                    st.warning("Backend jalan, tapi nggak ngirim 'detections'.")
            else:
                st.error("Gagal! Status Code: " + str(response.status_code))