import os, cv2, torch, shutil, subprocess
from ultralytics import YOLO

IDEAL_MODEL_CLASSES = ["mallet", "rock_hammer", "bottle"]


class ModelManager:
    WORKING_DIR = os.path.dirname(os.path.abspath(__file__))
    FFMPEG = os.path.join(
        WORKING_DIR, "ffmpeg-8.0.1-essentials_build", "bin", "ffmpeg.exe"
    ).replace("\\", "/")

    def __init__(self, model_name):
        self.model_name = model_name
        self.device, self.ffmpeg_accel = self.detect_gpu_backend()
        self.model = self.load_model()

    # -----------------------------
    # GPU / Device Detection
    # -----------------------------
    @staticmethod
    def detect_gpu_backend():
        # NVIDIA CUDA
        if torch.cuda.is_available():
            return "cuda", ["-hwaccel", "cuda"]

        # AMD ROCm
        if hasattr(torch, "hip") and torch.hip.is_available():
            # FFmpeg doesn't have a "rocm" hwaccel; vaapi is a decent generic accel on Linux
            return "rocm", ["-hwaccel", "vaapi"]

        # Intel XPU
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            # On Windows, d3d11va is the usual hardware accel
            return "xpu", ["-hwaccel", "d3d11va"]

        # CPU fallback
        return "cpu", []

    # -----------------------------
    # Model Loading
    # -----------------------------
    def load_model(self):
        path = os.path.join(self.WORKING_DIR, self.model_name)
        assert os.path.isfile(path), f"Model not found: {path}"

        model = YOLO(path)
        if self.device != "cpu":
            model.to(self.device)
        return model

    # -----------------------------
    # FFmpeg Helpers
    # -----------------------------
    @staticmethod
    def norm(path):
        return path.replace("\\", "/")

    @staticmethod
    def run_ffmpeg(input_path, out1, out2, ffmpeg_accel):
        subprocess.run([
            ModelManager.FFMPEG,
            *ffmpeg_accel,
            "-i", input_path,
            "-map", "0",
            "-c:v", "mjpeg",
            "-f", "tee",
            f"[f=image2]{out1}|[f=image2]{out2}"
        ])

    # -----------------------------
    # Video → Images + Labels
    # -----------------------------
    @staticmethod
    def vid_folder_to_export(class_num, item_name):
        base = ModelManager.WORKING_DIR
        vids = os.path.join(base, "training_data", "vids", f"{item_name}_vids")
        texts = os.path.join(base, "training_data", "text")
        export = os.path.join(base, "export")
        finished = os.path.join(base, "training_data", "finished_annotations")

        device, ffmpeg_accel = ModelManager.detect_gpu_backend()

        for vid in os.listdir(vids):
            if not vid.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
                continue

            name = os.path.splitext(vid)[0]
            txt = os.path.join(texts, f"{name}.txt")
            if not os.path.exists(txt):
                continue

            with open(txt) as f:
                ann = f.read().strip().split()
            ann[0] = str(class_num)

            out1_dir = os.path.join(export, "images", name)
            out2_dir = os.path.join(finished, f"{item_name}_images", name)
            os.makedirs(out1_dir, exist_ok=True)
            os.makedirs(out2_dir, exist_ok=True)

            out1 = ModelManager.norm(os.path.join(out1_dir, f"{name}_%06d.jpg"))
            out2 = ModelManager.norm(os.path.join(out2_dir, f"{name}_%06d.jpg"))
            inp = ModelManager.norm(os.path.join(vids, vid))

            ModelManager.run_ffmpeg(inp, out1, out2, ffmpeg_accel)

            # Write labels
            lbl1 = os.path.join(export, "labels", name)
            os.makedirs(lbl1, exist_ok=True)
            for img in os.listdir(out1_dir):
                if img.endswith(".jpg"):
                    label = img.replace(".jpg", ".txt")
                    with open(os.path.join(lbl1, label), "w") as f:
                        f.write(" ".join(ann))
                    with open(os.path.join(out2_dir, label), "w") as f:
                        f.write(" ".join(ann))

    # -----------------------------
    # Flattening
    # -----------------------------
    @staticmethod
    def flatten_folder(root):
        import time

        if not os.path.isdir(root):
            return

        for entry in os.scandir(root):
            if not entry.is_dir():
                continue

            sub = entry.path
            for dirpath, _, files in os.walk(sub):
                for file in files:
                    src = os.path.join(dirpath, file)
                    dst = os.path.join(root, file)

                    if os.path.exists(dst):
                        base, ext = os.path.splitext(file)
                        i = 1
                        while os.path.exists(os.path.join(root, f"{base}_{i}{ext}")):
                            i += 1
                        dst = os.path.join(root, f"{base}_{i}{ext}")

                    for _ in range(5):
                        try:
                            shutil.move(src, dst)
                            break
                        except PermissionError:
                            time.sleep(0.2)

            # Clean folder
            for _ in range(5):
                try:
                    os.rmdir(sub)
                    break
                except:
                    for leftover in os.scandir(sub):
                        try:
                            os.remove(leftover.path)
                        except:
                            pass
                    time.sleep(0.2)

    @staticmethod
    def flatten_all():
        base = ModelManager.WORKING_DIR
        ModelManager.flatten_folder(os.path.join(base, "export", "images"))
        ModelManager.flatten_folder(os.path.join(base, "export", "labels"))

        finished = os.path.join(base, "training_data", "finished_annotations")
        if os.path.isdir(finished):
            for entry in os.scandir(finished):
                if entry.is_dir() and entry.name.endswith("_images"):
                    ModelManager.flatten_folder(entry.path)

    # -----------------------------
    # Generate Training Data
    # -----------------------------
    @staticmethod
    def gen_train_file_from_vids(model_classes=IDEAL_MODEL_CLASSES):
        base = ModelManager.WORKING_DIR
        export_base = os.path.join(base, "export")
        os.makedirs(export_base, exist_ok=True)

        classes_path = os.path.join(export_base, "classes.txt")
        with open(classes_path, "w") as f:
            for name in model_classes:
                f.write(name + "\n")

        for idx, item in enumerate(model_classes):
            ModelManager.vid_folder_to_export(idx, item)

        ModelManager.flatten_all()

    # -----------------------------
    # YOLO Webcam Detection
    # -----------------------------
    def do_model_detection(self):
        model = self.model  # already loaded & moved to device
        cap = cv2.VideoCapture(0)
        cap.set(3, 640)
        cap.set(4, 480)

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            for result in model(frame, stream=True):
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = f"{model.names[cls]} {conf:.2f}"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            cv2.imshow("YOLO Detection", frame)
            if cv2.waitKey(1) == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ModelManager.gen_train_file_from_vids()
    # mm = ModelManager("yolo26l.pt")
    # mm.do_model_detection()
    # ModelManager.flatten_all()
