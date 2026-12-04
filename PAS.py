import os
import pickle
import time
import urllib.request

import cv2
import numpy as np

# PENGATURAN 
CAMERA_INDEX = 0            
ADMIN_PIN = "1234"          
COSINE_THRESHOLD = 0.50    
CONFIRM_FRAMES = 2          
UNLOCK_SECONDS = 1.5          
SAMPLES_PER_PERSON = 12     
SAMPLE_INTERVAL = 0.4       

MODEL_DIR = "models"
DB_FILE = "faces_db.pkl"
WINDOW = "Kunci Pintu Wajah"
DET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
REC_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
DET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
           "face_detection_yunet/face_detection_yunet_2023mar.onnx")
REC_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
           "face_recognition_sface/face_recognition_sface_2021dec.onnx")


# KONTROL PINTU 
def unlock_door(name):
    print(f"[PINTU] TERBUKA untuk: {name}")
   

def lock_door():
    print("[PINTU] TERKUNCI")
    


# UTILITAS 
def download_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for url, path in ((DET_URL, DET_PATH), (REC_URL, REC_PATH)):
        if not os.path.exists(path):
            print(f"Mengunduh model: {os.path.basename(path)} ...")
            urllib.request.urlretrieve(url, path)
    print("Model siap.")


def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "rb") as f:
            return pickle.load(f)
    return {}  

def save_db(db):
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)


def identify(recognizer, feature, db):
    best_name, best_score = None, -1.0
    for name, embeddings in db.items():
        for emb in embeddings:
            score = recognizer.match(feature, emb, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_name, best_score = name, score
    if best_score >= COSINE_THRESHOLD:
        return best_name, best_score
    return None, best_score


def put_text(img, text, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_input_box(frame, title, text, hint, mask=False): #input teks utk pendaftaran
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    bx1, by1, bx2, by2 = 40, h // 2 - 50, w - 40, h // 2 + 50
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 255), 2)
    put_text(frame, title, (bx1, by1 - 12), (0, 255, 255), 0.7)
    shown = ("*" * len(text) if mask else text) + ("_" if int(time.time() * 2) % 2 else " ")
    put_text(frame, shown, (bx1 + 12, h // 2 + 8), (255, 255, 255), 0.8)
    put_text(frame, hint, (bx1, by2 + 28), (200, 200, 200), 0.5)


# PROGRAM UTAMA
def main():
    download_models()

    detector = cv2.FaceDetectorYN.create(DET_PATH, "", (320, 320), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(REC_PATH, "")
    db = load_db()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Kamera tidak bisa dibuka.")
        return

    # mode: run | pin_add | name_add | enroll | pin_del | name_del
    mode = "run"
    input_buf = ""
    message, message_until = "", 0.0

    door_open_until, door_is_open = 0.0, False
    streak_name, streak_count = None, 0

    enroll_name, enroll_samples, last_sample_time = "", [], 0.0

    def notify(text, seconds=3.0, color_msg=None):
        nonlocal message, message_until
        message, message_until = text, time.time() + seconds

    print("Program berjalan. Klik jendela kamera, lalu tekan A=tambah D=hapus Q=keluar")
    print(f"Wajah terdaftar: {list(db.keys()) or 'belum ada'}")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Gagal membaca kamera.")
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame)
        faces = faces if faces is not None else []
        now = time.time()

        # timeout pintu (selalu dicek, apa pun modenya)
        if door_is_open and now > door_open_until:
            lock_door()
            door_is_open = False
            streak_name, streak_count = None, 0

        # MODE PENDAFTARAN 
        if mode == "enroll":
            put_text(frame, f"MENDAFTAR: {enroll_name}  "
                            f"({len(enroll_samples)}/{SAMPLES_PER_PERSON})",
                     (10, 25), (0, 255, 255))
            put_text(frame, "Hadap kamera, gerakkan kepala sedikit. ESC = batal",
                     (10, 50), (0, 255, 255), 0.5)

            if len(faces) == 1:
                x, y, fw, fh = faces[0][:4].astype(int)
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 255), 2)
                if now - last_sample_time >= SAMPLE_INTERVAL:
                    aligned = recognizer.alignCrop(frame, faces[0])
                    enroll_samples.append(recognizer.feature(aligned))
                    last_sample_time = now
            elif len(faces) > 1:
                put_text(frame, "Hanya boleh 1 wajah di kamera!", (10, 80), (0, 0, 255))
            else:
                put_text(frame, "Wajah tidak terdeteksi", (10, 80), (0, 0, 255))

            if len(enroll_samples) >= SAMPLES_PER_PERSON:
                db.setdefault(enroll_name, []).extend(enroll_samples)
                save_db(db)
                print(f"Wajah '{enroll_name}' berhasil didaftarkan.")
                notify(f"Wajah '{enroll_name}' berhasil didaftarkan!")
                enroll_samples = []
                mode = "run"

        # MODE INPUT TEKS 
        elif mode in ("pin_add", "pin_del"):
            draw_input_box(frame, "Masukkan PIN admin", input_buf,
                           "Enter = OK   ESC = batal", mask=True)
        elif mode == "name_add":
            draw_input_box(frame, "Nama orang yang didaftarkan", input_buf,
                           "Enter = mulai ambil wajah   ESC = batal")
        elif mode == "name_del":
            draw_input_box(frame, "Nama yang akan dihapus", input_buf,
                           "Terdaftar: " + (", ".join(db.keys()) or "belum ada"))

        # MODE PENGENALAN 
        else:
            recognized = None
            for face in faces:
                x, y, fw, fh = face[:4].astype(int)
                if db:
                    aligned = recognizer.alignCrop(frame, face)
                    name, score = identify(recognizer, recognizer.feature(aligned), db)
                else:
                    name, score = None, 0.0

                if name:
                    color, label = (0, 200, 0), f"{name} ({score:.2f})"
                    recognized = name
                else:
                    color, label = (0, 0, 255), "Tidak dikenal"
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
                put_text(frame, label, (x, max(y - 8, 15)), color)

            if recognized and recognized == streak_name:
                streak_count += 1
            elif recognized:
                streak_name, streak_count = recognized, 1
            else:
                streak_name, streak_count = None, 0

            if streak_count >= CONFIRM_FRAMES:
                if not door_is_open:
                    unlock_door(streak_name)
                    door_is_open = True
                door_open_until = now + UNLOCK_SECONDS

            if door_is_open:
                put_text(frame, "PINTU TERBUKA", (10, 30), (0, 255, 0), 0.9)
            else:
                put_text(frame, "PINTU TERKUNCI", (10, 30), (0, 0, 255), 0.9)
            put_text(frame, "A=tambah  D=hapus  Q=keluar", (10, h - 12), (255, 255, 255), 0.5)

        # pesan sementara
        if message and now < message_until:
            put_text(frame, message, (10, h - 40), (0, 255, 255), 0.6)

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF

        # PENANGANAN TOMBOL 
        if mode == "run":
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("a"), ord("A")):
                mode, input_buf = "pin_add", ""
            elif key in (ord("d"), ord("D")):
                mode, input_buf = "pin_del", ""

        elif mode == "enroll":
            if key == 27:
                enroll_samples = []
                mode = "run"
                notify("Pendaftaran dibatalkan.")

        elif mode in ("pin_add", "name_add", "pin_del", "name_del"):
            if key == 27:                               # ESC
                mode, input_buf = "run", ""
            elif key in (8, 127):                       # Backspace
                input_buf = input_buf[:-1]
            elif 32 <= key <= 126:                      # karakter biasa
                input_buf += chr(key)
            elif key in (13, 10):                       # Enter
                value = input_buf.strip() if mode.startswith("name") else input_buf
                input_buf = ""
                if mode == "pin_add":
                    if value == ADMIN_PIN:
                        mode = "name_add"
                    else:
                        mode = "run"
                        notify("PIN salah!")
                elif mode == "pin_del":
                    if value == ADMIN_PIN:
                        mode = "name_del"
                    else:
                        mode = "run"
                        notify("PIN salah!")
                elif mode == "name_add":
                    if value:
                        enroll_name, enroll_samples, last_sample_time = value, [], 0.0
                        mode = "enroll"
                    else:
                        mode = "run"
                        notify("Nama tidak boleh kosong.")
                elif mode == "name_del":
                    if value in db:
                        del db[value]
                        save_db(db)
                        notify(f"'{value}' dihapus.")
                    else:
                        notify("Nama tidak ditemukan.")
                    mode = "run"

    if door_is_open:
        lock_door()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()