
import os
import joblib
import pandas as pd

from datetime import datetime, timezone
from supabase import create_client

# ==================================
# KONEKSI SUPABASE
# ==================================

url = os.environ["SUPABASE_URL"]
key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

supabase = create_client(url, key)

print("Berhasil terhubung ke Supabase!")

# ==================================
# MEMUAT MODEL MACHINE LEARNING
# ==================================

model = joblib.load("model_jarak.pkl")

print("Model Random Forest berhasil dimuat!")

# ==================================
# MENGAMBIL DATA SENSOR
# ==================================

response = (
    supabase.table("sensor_data")
    .select("id,distance")
    .is_("processed_at", "null")
    .order("id")
    .limit(100)
    .execute()
)

data = response.data

print("Jumlah data belum diproses:", len(data))

if not data:
    print("Tidak ada data baru untuk diproses.")
    exit(0)

# ==================================
# PREDIKSI MACHINE LEARNING
# ==================================

berhasil = 0
gagal = 0

for row in data:

    sensor_id = row["id"]
    distance = row["distance"]

    try:
        X_new = pd.DataFrame({
            "distance": [distance]
        })

        # Prediksi AI
        prediction = model.predict(X_new)[0]

        confidence = max(
            model.predict_proba(X_new)[0]
        )

        processed_time = datetime.now(
            timezone.utc
        ).isoformat()

        # ==================================
        # SIMPAN HASIL KE SUPABASE
        # ==================================

        result = (
            supabase.table("sensor_data")
            .update({
                "prediction": str(prediction),
                "confidence": float(confidence),
                "processed_at": processed_time
            })
            .eq("id", sensor_id)
            .is_("processed_at", "null")
            .select(
                "id,prediction,confidence,processed_at"
            )
            .execute()
        )

        # ==================================
        # VERIFIKASI PENYIMPANAN
        # ==================================

        if result.data:

            berhasil += 1

            saved = result.data[0]

            print(
                f"BERHASIL DISIMPAN | "
                f"ID: {saved['id']} | "
                f"Jarak: {distance} cm | "
                f"AI: {saved['prediction']} | "
                f"Confidence: {saved['confidence']:.2f}"
            )

        else:

            gagal += 1

            print(
                f"GAGAL UPDATE | ID: {sensor_id} | "
                "Tidak ada baris yang diperbarui."
            )

    except Exception as e:

        gagal += 1

        print(
            f"ERROR | ID: {sensor_id} | {str(e)}"
        )

# ==================================
# LAPORAN AKHIR
# ==================================

print("\n========== HASIL PROSES ==========")
print("Total data       :", len(data))
print("Berhasil disimpan:", berhasil)
print("Gagal disimpan   :", gagal)
print("=================================")

if gagal > 0:
    raise RuntimeError(
        "Ada data yang gagal disimpan ke Supabase."
    )

print("Proses Machine Learning selesai!")
