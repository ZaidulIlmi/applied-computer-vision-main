import pickle
import numpy as np

# 1. Buka dan muat file database-nya
with open('face_db.pkl', 'rb') as f:
    db = pickle.load(f)

print(f"--- ISI DATABASE WAJAH ({len(db)} Orang) ---")

# 2. Iterasi untuk melihat siapa saja yang terdaftar
for name, embedding in db.items():
    # embedding adalah vektor angka (biasanya 512 dimensi)
    print(f"👤 Nama: {name}")
    print(f"   📏 Ukuran Vektor: {embedding.shape}")
    print(f"   🔢 Contoh 5 Angka Pertama: {embedding[:5]}...")
    print("-" * 30)