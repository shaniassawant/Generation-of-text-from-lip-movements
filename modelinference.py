import sys
import os

# 🔧 Add path to access model.py and dataset.py
sys.path.append("D:/LipReadingProject/New_model_code/LipCoordNet/LipCoordNet_Project/LipCoordNet")

# ✅ Now import
from model import LipCoordNet
from dataset import MyDataset
import torch
import os
import cv2
import numpy as np
import face_alignment
import dlib
import glob 

# --- Constants ---
MODEL_PATH = r"D:\LipReadingProject\New_model_code\LipCoordNet\LipCoordNet_Project\LipCoordNet\pretrain\LipCoordNet_coords_loss_0.025581153109669685_wer_0.01746208431890914_cer_0.006488426950253695.pt"
SHAPE_PREDICTOR_PATH = r"D:\LipReadingProject\New_model_code\LipCoordNet\LipCoordNet_Project\LipCoordNet\lip_coordinate_extraction\shape_predictor_68_face_landmarks_GTX.dat"


# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load model once ---
model = LipCoordNet()
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device).eval()

# --- Dlib ---
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(SHAPE_PREDICTOR_PATH)

def get_position(size, padding=0.25):
    # (same as in inference.py)
    ...
    # return np.array(list(zip(x, y)))

def transformation_from_points(points1, points2):
    ...

def extract_lip_coordinates(detector, predictor, img_path):
    ...

def generate_lip_coordinates(frame_images_directory, detector, predictor):
    ...

def ctc_decode(y):
    y = y.argmax(-1)
    t = y.size(0)
    result = []
    for i in range(t + 1):
        result.append(MyDataset.ctc_arr2txt(y[:i], start=1))
    return result

def preprocess_and_align(video_path, temp_folder="samples"):
    if not os.path.exists(temp_folder):
        os.makedirs(temp_folder)

    os.system(f"ffmpeg -hide_banner -loglevel error -y -i {video_path} -qscale:v 2 -r 25 {temp_folder}/%04d.jpg")

    files = sorted(os.listdir(temp_folder), key=lambda x: int(os.path.splitext(x)[0]))
    array = [cv2.imread(os.path.join(temp_folder, file)) for file in files]
    array = list(filter(lambda im: im is not None, array))

    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType._2D, flip_input=False, device=str(device))
    points = [fa.get_landmarks(I) for I in array]

    front256 = get_position(256)
    video = []
    for point, scene in zip(points, array):
        if point is not None:
            shape = np.array(point[0])
            shape = shape[17:]
            M = transformation_from_points(np.matrix(shape), np.matrix(front256))
            img = cv2.warpAffine(scene, M[:2], (256, 256))
            (x, y) = front256[-20:].mean(0).astype(np.int32)
            w = 160 // 2
            img = img[y - w // 2: y + w // 2, x - w: x + w, ...]
            img = cv2.resize(img, (128, 64))
            video.append(img)

    video = np.stack(video, axis=0).astype(np.float32)
    video = torch.FloatTensor(video.transpose(3, 0, 1, 2)) / 255.0
    return video, temp_folder

def predict_from_video(video_path):
    video_tensor, sample_path = preprocess_and_align(video_path)
    coords = generate_lip_coordinates(sample_path, detector, predictor)
    with torch.no_grad():
        pred = model(video_tensor[None, ...].to(device), coords[None, ...].to(device))
    output = ctc_decode(pred[0])
    return output[-1]