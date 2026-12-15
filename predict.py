
# ==================================
# SIMPAN HASIL PREDIKSI KE SUPABASE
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
    .select("id, distance, prediction, confidence, processed_at")
    .execute()
)

# Verifikasi hasil penyimpanan
if result.data:

    saved = result.data[0]

    berhasil += 1

    print(
        f"BERHASIL DISIMPAN | "
        f"ID: {saved['id']} | "
        f"Jarak: {saved['distance']} cm | "
        f"AI: {saved['prediction']} | "
        f"Confidence: {saved['confidence']:.2f}"
    )

else:

    gagal += 1

    print(
        f"GAGAL DISIMPAN | ID: {sensor_id}"
    )
