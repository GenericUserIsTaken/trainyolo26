import shutil

from ultralytics import YOLO
import cv2
import os
import torch

FFMPEG_PATH = "ffmpeg-8.0.1-essentials_build\\bin\\ffmpeg.exe"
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
    def vid_folder_to_export(class_num, item_name):
        vid_path = f"training_data\\vids\\{item_name}_vids"

        # for each vid in this folder
        for vid_file in os.listdir(vid_path):
            print(f"Working on {vid_file}")
            if not vid_file.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
                continue

            video_name = os.path.splitext(vid_file)[0]

            # find the txt file with its name in training_data\text,
            # otherwise if not found print something and skip video,
            # its a string that looks like this:
            # int_class_name float_x1 float_x2 float_x3 float_x4
            txt_path = f"training_data\\text\\{video_name}.txt"
            if not os.path.exists(txt_path):
                print(f"[WARN] No annotation found for {vid_file}, skipping")
                continue

            with open(txt_path, "r") as f:
                annotation = f.read().strip().split()

            # replace int_class_name with class_num
            annotation[0] = str(class_num)

            # ffmpeg split vid into images,
            # write images to both export\\images\\<video_name>
            # and finished_annotation\\{item_name}_images\\<video_name>
            export_img_dir = f"export\\images\\{video_name}"
            finished_img_dir = f"finished_annotation\\{item_name}_images\\{video_name}"

            os.makedirs(export_img_dir, exist_ok=True)
            os.makedirs(finished_img_dir, exist_ok=True)

            export_pattern = f"{export_img_dir}\\{video_name}_%06d.jpg"
            finished_pattern = f"{finished_img_dir}\\{video_name}_%06d.jpg"

            os.system(
            f'"{FFMPEG_PATH}" -i "{vid_path}\\{vid_file}" '
            f'-map 0 -f tee '
            f'"[f=image2]{export_pattern}|'
            f'[f=image2]{finished_pattern}"')


            # write bounding box information for each image using video information,
            # basically just replace int_class_name with class_num,
            # and output a txt named the same as the image
            # into both export\\labels\\<video_name>
            # and finished_annotation\\{item_name}_images\\<video_name>
            export_label_dir = f"export\\labels\\{video_name}"
            finished_label_dir = finished_img_dir

            os.makedirs(export_label_dir, exist_ok=True)

            # iterate only through this video's images
            for img in os.listdir(export_img_dir):
                if img.endswith(".jpg"):
                    label_name = img.replace(".jpg", ".txt")

                    # write to export/labels/<video_name>
                    with open(f"{export_label_dir}\\{label_name}", "w") as f:
                        f.write(" ".join(annotation))

                    # write to finished_annotation/{item_name}_images/<video_name>
                    with open(f"{finished_label_dir}\\{label_name}", "w") as f:
                        f.write(" ".join(annotation))



    @staticmethod
    def gen_train_file_from_vids(model_classes=IDEAL_MODEL_CLASSES):
        #classes.txt
        #["mallet","rock_hammer","bottle"], class numbers are indexes
        #ouptut classes.txt that just has these on a newline in order
        with open("export/classes.txt", "w") as f: 
            for i in model_classes: 
                f.write(i + "\n")

        for index, item in enumerate(model_classes):
            ModelManager.vid_folder_to_export(index,item)
        #output of vid_folder_to_export isn't flat so we should flatten
        print("awaitng before flatten")
        input()
        export_img_dir = f"export\\images"

        for name in os.listdir(export_img_dir):
            sub = os.path.join(export_img_dir, name)
            if os.path.isdir(sub):
                for file in os.listdir(sub):
                    shutil.move(os.path.join(sub, file), export_img_dir)
                os.rmdir(sub)

        #afterwards zip up export folder into zip 
        #and import into the google collab where we use google gpus to train yolo model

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
    ModelManager.gen_train_file_from_vids()
    #mm = ModelManager(MODEL_FILE_NAME)
    #mm.do_model_detection()
    