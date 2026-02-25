from ultralytics import YOLO
import cv2
import os
import torch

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
UNTRAINED_MODEL_CLASSES = ["mallet","rockhammer","hammer", "bottle"]


def pre_train_model(gpu_name = "",do_parent_dir=False):
    parent_dir = os.path.dirname(os.getcwd())
    print("Parent Path: " + parent_dir)
    # Initialize a YOLO-World model

    #check if local model is installed

    file_path = MODEL_FILE_NAME
    if(do_parent_dir):
        file_path = parent_dir+"/"+file_path
    print(file_path)
    assert os.path.isfile(file_path), f"File {file_path} does not exist"
    #note: running YOLO("yolov8l-world.pt") will download the model from their github

    #load local model
    model = YOLO(file_path)  # or select yolov8m/l-world.pt
    #load model onto gpu
    if(gpu_name != ""):
        model.to(gpu_name)
    print("Printing model info:")
    model.info()
    
    #inference yolo models can be optimized to search for specific items with the line below
    #model.set_classes(["hammer","rockhammer","mallet", "bottle"])

    # Save the model with the defined offline vocabulary
    model.save(parent_dir+"/"+"trainedyolo26l.pt")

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

def gen_train_file_from_vids():
    #this function outputs a folder called export that has:
    #images folder
    #labels folder
    #classes.txt
    #["mallet","rock_hammer","bottle"], class numbers are indexes
    #ouptut classes.txt that just has these on a newline in order

    #go through the vids folder for each class folder
    # for each video read the text file in the text folder with its name 
        # use ffmpeg to split videos into images, output to the finished annotations folder
        # for each image write a textfile with same name with bounding box annotations copied from video

    #afterwards move all txt files to labels and all images to images folder
    #zip up export folder into zip to import into the google collab where we use
    #google gpus to train yolo model
    pass

def train_model(gpu_name = "", model_name=""):
    pass

def do_model_detection(is_inference_model=False):
    # Load the pre-trained YOLOv8 model
    model = YOLO(MODEL_FILE_NAME)  # Use yolov8n.pt for lightweight inference

    if is_inference_model:
        model.set_classes(["mallet","rockhammer","hammer", "bottle"])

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
    #no gpu on laptop
    #print("gpu check")
    #gpu = gpu_check()
    #print("launching pre_training")
    #pre_train_model(gpu)
    do_model_detection(IS_INFERENCE)
   