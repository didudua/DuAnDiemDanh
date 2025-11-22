import cv2
import numpy as np
import base64
import os
import uuid
import csv
import datetime
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from deepface import DeepFace
# from tensorflow.keras.models import load_model # <-- Đã xóa

# --- CẤU HÌNH ---
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
app = Flask(__name__)
CORS(app)

LOG_DIRECTORY = "DSDiemDanh"
DB_PATH = "./Database"
CONFIG_PATH = "config.json"
# DEBUG_DIR = "DebugFaces" # <-- Đã xóa

os.makedirs(DB_PATH, exist_ok=True)
os.makedirs(LOG_DIRECTORY, exist_ok=True)
# os.makedirs(DEBUG_DIR, exist_ok=True) # <-- Đã xóa

RECOGNITION_MODEL = "Facenet"
RECOGNITION_METRIC = "cosine"
DETECTOR_BACKEND = "mtcnn"
RECOGNITION_THRESHOLD = 0.40

# --- XÓA KHỐI LOAD LIVENESS MODEL ---


# --- HỖ TRỢ ---
def base64_to_image(b64):
    try:
        if "," in b64:
            b64 = b64.split(",")[1]
        nparr = np.frombuffer(base64.b64decode(b64), np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except:
        return None

# --- XÓA HÀM preprocess_liveness ---

def delete_cache():
    for file in os.listdir(DB_PATH):
        if file.endswith(".pkl"):
            try:
                os.remove(os.path.join(DB_PATH, file))
            except:
                pass


# --- CẤU HÌNH CA GIỜ ---
def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    return {"time_slots": []}


def get_attendance_status(check_in_time):
    config = load_config()
    for slot in config.get("time_slots", []):
        start = datetime.datetime.strptime(slot["start_time"], "%H:%M:%S").time()
        end = datetime.datetime.strptime(slot["end_time"], "%H:%M:%S").time()
        late_limit = (datetime.datetime.combine(datetime.date.today(), start)
                      + datetime.timedelta(minutes=slot["late_limit"])).time()

        if start <= check_in_time <= end:
            if check_in_time <= late_limit:
                return "Có mặt", f"{slot['start_time']}-{slot['end_time']}"
            else:
                return "Trễ", f"{slot['start_time']}-{slot['end_time']}"
    return "Vắng", None


# --- GHI ĐIỂM DANH ---
def log_attendance(name, mssv):
    today = datetime.date.today().isoformat()
    filepath = os.path.join(LOG_DIRECTORY, f"log_{today}.csv")
    now_time = datetime.datetime.now().time()
    status, slot = get_attendance_status(now_time)

    file_exists = os.path.exists(filepath)
    with open(filepath, 'a', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Họ tên', 'MSSV', 'Giờ đến', 'Trạng thái', 'Ca'])
        writer.writerow([name, mssv, datetime.datetime.now().strftime('%H:%M:%S %d/%m/%Y'), status, slot])

    print(f"✅ Điểm danh: {name} | MSSV: {mssv} | {status} | Ca: {slot}")


# --- API CHECK-IN (ĐÃ XÓA LIVENESS) ---
@app.route("/check-in", methods=["POST"])
def check_in():
    try:
        data = request.get_json(force=True)
        if not data or "image" not in data:
            return jsonify({"error": "Thiếu dữ liệu ảnh"}), 400

        frame = base64_to_image(data['image'])
        if frame is None:
            return jsonify({"error": "Lỗi ảnh"}), 400

        # --- LIVENESS ĐÃ BỊ XÓA ---
        # (Toàn bộ khối try-except DeepFace.analyze đã được xóa)
        
        # --- NHẬN DIỆN (CHẠY LUÔN) ---
        dfs = DeepFace.find(
            img_path=frame,
            db_path=DB_PATH,
            model_name=RECOGNITION_MODEL,
            distance_metric=RECOGNITION_METRIC,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True, # Nên đặt True để đảm bảo có mặt trong ảnh
            threshold=RECOGNITION_THRESHOLD,
            silent=True
        )

        found_names = []

        for df in dfs:
            if not df.empty:
                identity_path = df.iloc[0]['identity']
                folder_name = os.path.basename(os.path.dirname(identity_path))

                if "_" in folder_name:
                    mssv, name = folder_name.split("_", 1)
                else:
                    mssv, name = "", folder_name

                if name and name not in found_names:
                    found_names.append(name)
                    log_attendance(name, mssv)

        if found_names:
            return jsonify({"names": found_names}), 200
        return jsonify({"error": "Người lạ"}), 404

    except Exception as e:
        # Lỗi này thường xảy ra khi DeepFace.find không tìm thấy khuôn mặt
        # (do enforce_detection=True)
        if "Face could not be detected" in str(e):
            print(f"Lỗi /check-in: Không tìm thấy khuôn mặt")
            return jsonify({"error": "Không tìm thấy khuôn mặt"}), 400
            
        print(f"Lỗi /check-in: {e}")
        return jsonify({"error": str(e)}), 500


# --- API ADD EMPLOYEE ---
@app.route("/add-employee", methods=["POST"])
def add_employee():
    try:
        data = request.get_json(force=True)
        if not data or "name" not in data or "image" not in data:
            return jsonify({"error": "Thiếu tên hoặc ảnh"}), 400

        folder_name = data['name'].replace(" ", "_")
        folder_path = os.path.join(DB_PATH, folder_name)

        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        frame = base64_to_image(data['image'])
        if frame is None:
            return jsonify({"error": "Lỗi ảnh"}), 400

        cv2.imwrite(os.path.join(folder_path, f"{uuid.uuid4()}.jpg"), frame)
        delete_cache()

        return jsonify({"message": f"Đã thêm {data['name']}"}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- API ADMIN SET TIME ---
@app.route("/admin/set-time", methods=["POST"])
def set_time():
    try:
        data = request.get_json(force=True)
        if not data or "time_slots" not in data:
            return jsonify({"error": "Thiếu ca giờ"}), 400

        time_slots = data["time_slots"]
        with open(CONFIG_PATH, "w") as f:
            json.dump({"time_slots": time_slots}, f, indent=4)

        return jsonify({"message": "Cập nhật giờ học thành công"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- RUN SERVER ---
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)