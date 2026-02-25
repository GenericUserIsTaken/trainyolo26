import shutil

from ultralytics import YOLO
import cv2
import os
import torch
import subprocess

MID_MODEL = "yolo26l.pt" #somehow detects hammers as other objects pretty consistantly
LARGE_MODEL = "yolo26x.pt" #can detect bottles, rarely detects rock hammer as scissors, never detects mallet
#both regular object detection models will not isolate the hammers in a messy scene, so if
#you want to demonstrate object detection, only have hammers in frame or only show bottle

INFERENCE_MID_MODEL = "yoloe-26l-seg.pt" #pretty bad at detecting both types of hammers, but will do it sometimes
INFERENCE_LARGE_MODEL = "yoloe-26x-seg.pt" #pretty consistant at detecting hammers, dont hold rock_hammer upsidedown, label isn't consistnat

IS_INFERENCE = False
MODEL_FILE_NAME = MID_MODEL

#from now on the orange hammer is going to be called "mallet"
#from now on the rock hamme is going to be called "rock_hammer"
#bottle is still called bottle lmao
IDEAL_MODEL_CLASSES = ["mallet","rock_hammer","bottle"]
UNTRAINED_MODEL_CLASSES = ["mallet","rock_hammer","hammer", "bottle"]

class ModelManager:
    WORKING_DIR = os.path.dirname(os.path.abspath(__file__))
    #FFMPEG_PATH = "ffmpeg-8.0.1-essentials_build\\bin\\ffmpeg.exe"
    FFMPEG_PATH = os.path.join(WORKING_DIR, "ffmpeg-8.0.1-essentials_build", "bin", "ffmpeg.exe").replace("\\", "/")

    def __init__(self, model_name, work_dir=""):
        self.model_name = model_name
        self.is_inference_model = len("yoloe-26x-seg.pt") == len(self.model_name)

        self.work_dir = work_dir if work_dir else self.get_work_dir()
        print("Parent Path: " + self.work_dir)

        self.model = self.load_model(self.model_name, self.work_dir)

    @staticmethod
    def get_work_dir():
        ModelManager.WORKING_DIR = ModelManager.WORKING_DIR if ModelManager.WORKING_DIR else os.path.dirname(os.getcwd())
        return ModelManager.WORKING_DIR

    def load_model(self, model_name, parent_dir=""):
        #note: running YOLO("yolov8l-world.pt") will download the model from their github
        file_path = parent_dir+"/"+model_name
        assert os.path.isfile(file_path), f"File {file_path} does not exist"
        #load local model
        model = YOLO(file_path)
        #load model onto gpu
        gpu = self.gpu_check()
        if(gpu != ""):
            model.to(gpu)
        print("Printing model info:")
        model.info()
        return model

    def save_model(self,path=""):
        path = path if path else self.parent_dir
        self.model.save(self.parent_dir+"/trained"+self.model_name)

    @staticmethod
    def gpu_check():
        #code to do cuda and fallback on cpu
        #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        #tensor = tensor.to(device)   

        print("Starting cuda check")
        # Check if GPU is available
        print("Torch Version:",torch.__version__)
        print("Torch Version Cuda:",torch.version.cuda)
        print("CUDA Available:", torch.cuda.is_available())
        

        # Get GPU details
        if torch.cuda.is_available():
            print("GPU Name:", torch.cuda.get_device_name(0))
            return "cuda"
        else:
            print("GPU Unavailable")
            return ""

    @staticmethod
    def esc(s):
        return s.replace('"', '\\"')


    @staticmethod
    def ffmpeg_path(path):
        return path.replace("\\", "/")

    @staticmethod
    def vid_folder_to_export(class_num, item_name):
        base = ModelManager.WORKING_DIR

        vid_path       = os.path.join(base, "training_data", "vids", f"{item_name}_vids")
        text_path      = os.path.join(base, "training_data", "text")
        export_base    = os.path.join(base, "export")
        finished_base  = os.path.join(base, "training_data", "finished_annotations")

        print("WORKING_DIR:", base)
        print("VID PATH:", vid_path, "EXISTS:", os.path.exists(vid_path))
        print("TEXT PATH:", text_path, "EXISTS:", os.path.exists(text_path))
        print("EXPORT BASE:", export_base, "EXISTS:", os.path.exists(export_base))
        print("FINISHED BASE:", finished_base, "EXISTS:", os.path.exists(finished_base))
        print("FFMPEG PATH:", ModelManager.FFMPEG_PATH, "EXISTS:", os.path.exists(ModelManager.FFMPEG_PATH))

        for vid_file in os.listdir(vid_path):
            print(f"\nWorking on {vid_file}")
            if not vid_file.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
                print("Skipping non-video:", vid_file)
                continue

            video_name = os.path.splitext(vid_file)[0]

            txt_path = os.path.join(text_path, f"{video_name}.txt")
            print("TXT PATH:", txt_path, "EXISTS:", os.path.exists(txt_path))
            if not os.path.exists(txt_path):
                print(f"[WARN] No annotation found for {vid_file}, skipping")
                continue

            with open(txt_path, "r") as f:
                annotation = f.read().strip().split()

            annotation[0] = str(class_num)

            export_img_dir   = os.path.join(export_base, "images", video_name)
            finished_img_dir = os.path.join(finished_base, f"{item_name}_images", video_name)

            os.makedirs(export_img_dir, exist_ok=True)
            os.makedirs(finished_img_dir, exist_ok=True)

            export_pattern   = ModelManager.ffmpeg_path(os.path.join(export_img_dir,   f"{video_name}_%06d.jpg"))
            finished_pattern = ModelManager.ffmpeg_path(os.path.join(finished_img_dir, f"{video_name}_%06d.jpg"))
            full_vid_path    = ModelManager.ffmpeg_path(os.path.join(vid_path, vid_file))

            print("FULL VIDEO PATH:", full_vid_path, "EXISTS:", os.path.exists(full_vid_path))
            print("EXPORT PATTERN:", export_pattern)
            print("FINISHED PATTERN:", finished_pattern)

            tee_arg = f"[f=image2]{export_pattern}|[f=image2]{finished_pattern}"

            print("FFMPEG ARGS:", [
                ModelManager.FFMPEG_PATH,
                "-i", full_vid_path,
                "-map", "0",
                "-f", "tee",
                tee_arg
            ])

            subprocess.run([
                ModelManager.FFMPEG_PATH,
                "-i", full_vid_path,
                "-map", "0",
                "-c:v", "mjpeg",     # <--- REQUIRED FIX
                "-f", "tee",
                f"[f=image2]{export_pattern}|[f=image2]{finished_pattern}"
            ])

            export_label_dir   = os.path.join(export_base, "labels", video_name)
            finished_label_dir = finished_img_dir

            os.makedirs(export_label_dir, exist_ok=True)

            for img in os.listdir(export_img_dir):
                if img.endswith(".jpg"):
                    label_name = img.replace(".jpg", ".txt")

                    with open(os.path.join(export_label_dir, label_name), "w") as f:
                        f.write(" ".join(annotation))

                    with open(os.path.join(finished_label_dir, label_name), "w") as f:
                        f.write(" ".join(annotation))

    @staticmethod
    def flatten_all():
        base = ModelManager.WORKING_DIR

        # 1. export/images
        ModelManager.flatten_folder(os.path.join(base, "export", "images"))

        # 2. export/labels
        ModelManager.flatten_folder(os.path.join(base, "export", "labels"))

        # 3. training_data/finished_annotations/*_images
        finished = os.path.join(base, "training_data", "finished_annotations")
        for entry in os.scandir(finished):
            if entry.is_dir() and entry.name.endswith("_images"):
                ModelManager.flatten_folder(entry.path)

    @staticmethod
    def flatten_folder(root):
        import time

        print(f"\n[FLATTEN] Starting flatten in: {root}")

        # Walk only first-level subfolders
        for entry in os.scandir(root):
            if not entry.is_dir():
                continue

            sub = entry.path
            print(f"[FLATTEN] Processing folder: {sub}")

            # Move all files from this subfolder (recursively)
            for dirpath, dirs, files in os.walk(sub):
                for file in files:
                    src = os.path.join(dirpath, file)
                    dst = os.path.join(root, file)

                    # Avoid overwriting
                    if os.path.exists(dst):
                        name, ext = os.path.splitext(file)
                        i = 1
                        while os.path.exists(os.path.join(root, f"{name}_{i}{ext}")):
                            i += 1
                        dst = os.path.join(root, f"{name}_{i}{ext}")

                    # Retry if file is still locked (FFmpeg still writing)
                    for attempt in range(5):
                        try:
                            shutil.move(src, dst)
                            break
                        except PermissionError:
                            print(f"[FLATTEN] File busy, retrying: {src}")
                            time.sleep(0.2)
                    else:
                        print(f"[FLATTEN] FAILED to move: {src}")

            # Try to remove the folder (may contain hidden files)
            for attempt in range(5):
                try:
                    os.rmdir(sub)
                    print(f"[FLATTEN] Removed folder: {sub}")
                    break
                except OSError:
                    # Remove hidden leftovers
                    for leftover in os.scandir(sub):
                        try:
                            os.remove(leftover.path)
                            print(f"[FLATTEN] Removed leftover: {leftover.path}")
                        except:
                            pass
                    time.sleep(0.2)
            else:
                print(f"[FLATTEN] FAILED to remove folder: {sub}")


    @staticmethod
    def gen_train_file_from_vids(model_classes=IDEAL_MODEL_CLASSES):
        base        = ModelManager.WORKING_DIR
        export_base = os.path.join(base, "export")

        # classes.txt in D:\export\
        classes_path = os.path.join(export_base, "classes.txt")
        with open(classes_path, "w") as f:
            for i in model_classes:
                f.write(i + "\n")

        for index, item in enumerate(model_classes):
            ModelManager.vid_folder_to_export(index, item)

        ModelManager.flatten_export_images()

    def train_model(self):
        pass

    def do_model_detection(self):
        # Load the pre-trained YOLOv8 model
        model = YOLO(MODEL_FILE_NAME)  # Use yolov8n.pt for lightweight inference

        if self.is_inference_model:
            model.set_classes(UNTRAINED_MODEL_CLASSES)

        # Open webcam (device index 0)
        cap = cv2.VideoCapture(0)

        # Set resolution (optional)
        cap.set(3, 640)  # Width
        cap.set(4, 480)  # Height

        # Loop to read frames from webcam
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Run YOLO detection
            results = model(frame, stream=True)

            # Annotate and display results
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    # Confidence
                    conf = round(float(box.conf[0]), 2)
                    # Class name
                    cls = int(box.cls[0])
                    label = f"{model.names[cls]} {conf}"

                    # Draw bounding box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            # Display the frame
            cv2.imshow('YOLOv8 Webcam Detection', frame)

            # Press 'q' to exit
            if cv2.waitKey(1) == ord('q'):
                break

        # Release resources
        cap.release()
        cv2.destroyAllWindows()   
    
   

if __name__ == "__main__":
    #ModelManager.gen_train_file_from_vids()
    ModelManager.flatten_all()
    #mm = ModelManager(MODEL_FILE_NAME)
    #mm.do_model_detection()
    