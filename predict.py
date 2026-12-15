
import os
import time
import joblib
import pandas as pd

from datetime import datetime, timezone
from supabase import create_client

# ==================================
# KONEKSI SUPABASE
# ==================================

url = os.environ.get("SUPABASE_URL")
key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")

if not url or not key:
    raise ValueError("SUPABASE_URL atau SUPABASE_SERVICE_ROLE_KEY belum diatur!")

supabase = create_client(url, key)

print("Berhasil terhubung ke Supabase!")

start_time = time.time()

# ==================================
# MEMUAT MODEL
# ==================================

model = joblib.load("model_jarak.pkl")

print("Model berhasil dimuat!")
print("Fitur model:", model.feature_names_in_)
print("Kelas model:", model.classes_)

# ==================================
# MENGAMBIL DATA SENSOR
# ==================================

try:
    response = (
        supabase.table("sensor_data")
        .select("id,distance,processed_at")
        .is_("processed_at", "null")
        .order("id")
        .limit(100)
        .execute()
    )

    data = response.data

except Exception as e:
    print("GAGAL MENGAMBIL DATA:", repr(e))
    raise

print("Jumlah data ditemukan:", len(data))

if not data:
    print("Tidak ada data sensor yang menunggu prediksi.")
    raise SystemExit(0)

# ==================================
# PREDIKSI DAN UPDATE
# ==================================

berhasil = 0
gagal = 0

for row in data:

    sensor_id = row["id"]
    distance = row["distance"]

    print("\nMemproses ID:", sensor_id)
    print("Distance:", distance)

    try:

        if distance is None:
            raise ValueError("Distance bernilai NULL")

        distance = float(distance)

        X_new = pd.DataFrame({
            "distance": [distance]
        })

        prediction = model.predict(X_new)[0]

        confidence = float(
            max(model.predict_proba(X_new)[0])
        )

        processed_time = datetime.now(
            timezone.utc
        ).isoformat()

        print("Hasil prediksi:", prediction)
        print("Confidence:", confidence)

        # UPDATE SUPABASE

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

        if result.data:

            saved = result.data[0]
            berhasil += 1

            print("UPDATE BERHASIL!")
            print("ID:", saved["id"])
            print("Prediction:", saved["prediction"])
            print("Confidence:", saved["confidence"])
            print("Processed:", saved["processed_at"])

        else:

            gagal += 1

            print("UPDATE TIDAK MENGUBAH DATA!")
            print("Periksa ID, kondisi NULL, dan izin UPDATE.")

    except Exception as e:

        gagal += 1

        print("GAGAL MEMPROSES ID:", sensor_id)
        print("DETAIL ERROR:", repr(e))

# ==================================
# LAPORAN
# ==================================

elapsed = time.time() - start_time

print("\n========== HASIL PROSES ==========")
print("Total data       :", len(data))
print("Berhasil         :", berhasil)
print("Gagal            :", gagal)
print("Waktu proses     :", round(elapsed, 2), "detik")
print("==================================")

if gagal > 0:
    raise RuntimeError("Ada data yang gagal diproses!")

print("Machine Learning selesai!")
