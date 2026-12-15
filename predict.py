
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

print("Jumlah data:", len(data))

# ==================================
# PREDIKSI MACHINE LEARNING
# ==================================

for row in data:

    sensor_id = row["id"]
    distance = row["distance"]

    X_new = pd.DataFrame({
        "distance": [distance]
    })

    prediction = model.predict(X_new)[0]

    confidence = max(
        model.predict_proba(X_new)[0]
    )

    processed_time = datetime.now(
        timezone.utc
    ).isoformat()

    # Update hasil prediksi ke Supabase
    result = (
        supabase.table("sensor_data")
        .update({
            "prediction": str(prediction),
            "confidence": float(confidence),
            "processed_at": processed_time
        })
        .eq("id", sensor_id)
        .is_("processed_at", "null")
        .execute()
    )

    print(
        f"ID: {sensor_id} | "
        f"Jarak: {distance} cm | "
        f"AI: {prediction} | "
        f"Confidence: {confidence:.2f}"
    )

print("Proses Machine Learning selesai!")
