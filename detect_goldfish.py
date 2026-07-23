import os
import numpy as np
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from PIL import Image

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

IMAGE_SIZE = 224
IMAGE_DIR = 'images'
TOP_K = 3

model = ResNet50(weights='imagenet')

def get_image_paths():
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        return []
    
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    files = [f for f in os.listdir(IMAGE_DIR) 
             if os.path.splitext(f)[1].lower() in extensions]
    
    if not files:
        return []
    
    return [os.path.join(IMAGE_DIR, f) for f in files]

def read_and_prep_images(img_paths):
    imgs = [load_img(path, target_size=(IMAGE_SIZE, IMAGE_SIZE)) 
            for path in img_paths]
    img_array = np.array([img_to_array(img) for img in imgs])
    return preprocess_input(img_array)

def show_images(img_paths):
    for path in img_paths:
        try:
            img = Image.open(path)
            img.show()
        except:
            pass

def detect_goldfish(img_paths):
    if not img_paths:
        return
    
    test_data = read_and_prep_images(img_paths)
    preds = model.predict(test_data)
    results = decode_predictions(preds, top=TOP_K)
    
    for i, img_path in enumerate(img_paths):
        print(f"\n{os.path.basename(img_path)}:")
        
        is_goldfish = any('goldfish' in label[1].lower() for label in results[i])
        
        for _, label, prob in results[i]:
            print(f" {label}: {prob*100:.2f}%")
        
        if is_goldfish:
            print("goldfish")
        else:
            print("not goldfish")

if __name__ == "__main__":
    img_paths = get_image_paths()
    
    if img_paths:
        show_images(img_paths)
        detect_goldfish(img_paths)