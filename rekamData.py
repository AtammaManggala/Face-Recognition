import cv2
import os

# --- Konfigurasi awal ---
nama = "tammaq"  # Ganti dengan nama kamu
jumlah_data = 1000  # Jumlah gambar yang ingin diambil
output_dir = f"dataset_rgb/{nama}"  # Simpan dalam folder dataset_rgb

# Buat folder jika belum ada
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Inisialisasi kamera dan deteksi wajah
cam = cv2.VideoCapture(0)
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

count = 0
padding = 30  # untuk memperbesar area deteksi

print("[INFO] Mengambil data wajah RGB. Tekan 'q' untuk keluar...")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    # Gunakan frame BGR untuk deteksi wajah
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        x_new = max(x - padding, 0)
        y_new = max(y - padding, 0)
        w_new = w + (padding * 2)
        h_new = h + (padding * 2)

        # Ambil citra wajah dari frame asli (warna)
        wajah_rgb = frame[y_new:y_new + h_new, x_new:x_new + w_new]
        wajah_rgb = cv2.resize(wajah_rgb, (160, 160))

        # Simpan gambar RGB (BGR tetap 3 channel, cocok untuk training ResNet)
        cv2.imwrite(f"{output_dir}/{nama}_{count}.jpg", wajah_rgb)
        count += 1

        # Tampilkan rectangle dan teks
        cv2.rectangle(frame, (x_new, y_new), (x_new + w_new, y_new + h_new), (255, 0, 0), 2)
        cv2.putText(frame, f"Data ke-{count}", (x_new, y_new - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Tampilkan kamera
    cv2.imshow("Pengambilan Dataset RGB", frame)

    # Keluar jika tekan 'q' atau jumlah data sudah cukup
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if count >= jumlah_data:
        break

print("[INFO] Selesai mengambil data wajah RGB.")
cam.release()
cv2.destroyAllWindows()
