
import os
import joblib
import pandas as pd
import time

from datetime import datetime, timezone
from supabase import create_client

# ==================================
# KONEKSI SUPABASE
# ==================================

url = os.environ["SUPABASE_URL"]
key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

supabase = create_client(url, key)

print("Berhasil terhubung ke Supabase!")

start_time = time.time()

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
    .select("id,distance,processed_at")
    .is_("processed_at", "null")
    .order("id")
    .limit(100)
    .execute()
)

data = response.data

print("Jumlah data ditemukan:", len(data))

if not data:
    print("Tidak ada data yang perlu diproses.")
    exit(0)

# ==================================
# PREDIKSI DAN UPDATE SUPABASE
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

        confidence = float(
            max(model.predict_proba(X_new)[0])
        )

        processed_time = datetime.now(
            timezone.utc
        ).isoformat()

        print(
            f"Mengirim UPDATE ID {sensor_id}..."
        )

        # UPDATE DAN MEMINTA DATA HASIL UPDATE
        result = (
            supabase.table("sensor_data")
            .update({
                "prediction": str(prediction),
                "confidence": confidence,
                "processed_at": processed_time
            })
            .eq("id", sensor_id)
            .is_("processed_at", "null")
            .select("id,distance,prediction,confidence,processed_at")
            .execute()
        )

        # VERIFIKASI
        if result.data:

            saved = result.data[0]

            berhasil += 1

            print(
                f"BERHASIL DISIMPAN | "
                f"ID: {saved['id']} | "
                f"Distance: {saved['distance']} | "
                f"AI: {saved['prediction']} | "
                f"Confidence: {saved['confidence']} | "
                f"Processed: {saved['processed_at']}"
            )

        else:

            gagal += 1

            print(
                f"UPDATE TIDAK MENGEMBALIKAN DATA | "
                f"ID: {sensor_id}"
            )

    except Exception as e:

        gagal += 1

        print(
            f"ERROR UPDATE ID {sensor_id}: {repr(e)}"
        )

# ==================================
# LAPORAN AKHIR
# ==================================

elapsed = time.time() - start_time

print("\n========== HASIL PROSES ==========")
print("Total data       :", len(data))
print("Berhasil disimpan:", berhasil)
print("Gagal disimpan   :", gagal)
print("Waktu proses     :", round(elapsed, 2), "detik")
print("==================================")

if gagal > 0:
    raise RuntimeError(
        "Sebagian data gagal disimpan ke Supabase."
    )

print("Proses Machine Learning selesai!")
