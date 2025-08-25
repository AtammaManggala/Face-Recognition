import cv2
import numpy as np
import json
import datetime
import csv
import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load model dan label
model = load_model('model_efficientnetb0_wajah.h5')
with open('label_map.json', 'r') as f:
    label_map = json.load(f)
label_map = {int(k): v for k, v in label_map.items()}

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Folder simpan foto absensi
folder_foto = "foto_absen"
os.makedirs(folder_foto, exist_ok=True)

# Variabel global
current_label = "Unknown"
current_confidence = 0.0
recognized = False
current_face_img = None  # Simpan wajah terakhir untuk diambil saat absen

# Nama file CSV log
csv_filename = "log_absensi.csv"

# Cek dan buat header file CSV jika belum ada
if not os.path.exists(csv_filename):
    with open(csv_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Nama', 'Tanggal', 'Jam', 'Foto'])

def absen():
    global current_label, current_confidence, recognized, current_face_img

    # Validasi jika wajah tidak dikenali
    if current_label == "Unknown":
        messagebox.showwarning("Gagal", "Data tidak diketahui, coba absen ulang.")
        return

    # Jika wajah dikenali dan gambar tersedia
    if recognized and current_face_img is not None:
        now = datetime.datetime.now()
        tanggal = now.strftime("%Y-%m-%d")
        jam = now.strftime("%H:%M:%S.%f")  # Format jam dengan mikrodetik untuk keakuratan

        # Format jam untuk nama file agar filename unik dan tidak tertimpa
        jam_file = now.strftime("%H-%M-%S-%f")
        nama_file_foto = f"{current_label}_{tanggal}_{jam_file}.jpg"
        path_foto = os.path.join(folder_foto, nama_file_foto)

        # Simpan foto wajah ke folder
        cv2.imwrite(path_foto, current_face_img)

        # Simpan data absensi ke file CSV
        with open(csv_filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([current_label, tanggal, jam, nama_file_foto])

        messagebox.showinfo("Absen", f"{current_label} berhasil absen!")
    else:
        messagebox.showwarning("Gagal", "Wajah belum dikenali dengan jelas!")


# Fungsi update frame
def update_frame():
    global current_label, current_confidence, recognized, current_face_img

    ret, frame = cap.read()
    if not ret:
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    recognized = False
    current_face_img = None

    for (x, y, w, h) in faces:
        face_rgb = frame[y:y+h, x:x+w]
        face_resized = cv2.resize(face_rgb, (160, 160))
        face_array = img_to_array(face_resized)
        face_array = np.expand_dims(face_array, axis=0) / 255.0

        pred = model.predict(face_array, verbose=0)
        pred_idx = int(np.argmax(pred))
        pred_confidence = float(pred[0][pred_idx]) * 100
        predicted_label = label_map.get(pred_idx, "Unknown")

        current_label = predicted_label
        current_confidence = pred_confidence

        if pred_confidence < 65:
            label_text = f"Unknown ({pred_confidence:.2f}%)"
            color = (0, 0, 255)
        elif pred_confidence < 85:
            label_text = f"{predicted_label} ({pred_confidence:.2f}%)"
            color = (0, 255, 255)
            recognized = True
            current_face_img = face_rgb
        else:
            label_text = f"{predicted_label} ({pred_confidence:.2f}%)"
            color = (0, 255, 0)
            recognized = True
            current_face_img = face_rgb

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)
    video_label.after(10, update_frame)

# GUI Tkinter
root = tk.Tk()
root.title("Sistem Absensi Wajah")

video_label = tk.Label(root)
video_label.pack()

absen_btn = tk.Button(root, text="Absen Sekarang", font=('Arial', 14), bg='green', fg='white', command=absen)
absen_btn.pack(pady=10)

cap = cv2.VideoCapture(0)
update_frame()
root.mainloop()

# Bersihkan
cap.release()
cv2.destroyAllWindows()
