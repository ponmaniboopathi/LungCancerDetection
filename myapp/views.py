import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import xgboost as xgb
from django.shortcuts import render, redirect
from django.core.files.storage import FileSystemStorage
from django.conf import settings

# Constants
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 3  # Benign, Malignant, Normal
SSL_EPOCHS = 5  # Self-supervised learning epochs

# Paths
BASE_PATH = os.path.join(settings.MEDIA_ROOT, "data")
BENIGN_PATH = os.path.join(BASE_PATH, "benign")
MALIGNANT_PATH = os.path.join(BASE_PATH, "malignant")
NORMAL_PATH = os.path.join(BASE_PATH, "normal")

# Load pre-trained models (ensure these are loaded once)
feature_extractor = None
xgb_model = None

def load_models():
    global feature_extractor, xgb_model
    if feature_extractor is None:
        feature_extractor = build_feature_extractor()
    if xgb_model is None:
        xgb_model = xgb.XGBClassifier(objective='multi:softmax', num_class=NUM_CLASSES)
        # Load pre-trained XGBoost model weights here (if available)

def preprocess_image(image_path):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMAGE_SIZE)
    img = tf.keras.preprocessing.image.img_to_array(img)
    img = img / 255.0  # Normalize to [0, 1]
    return img

def build_feature_extractor():
    efficientnet = EfficientNetV2B0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    efficientnet.trainable = False  # Freeze EfficientNetV2 layers
    model = tf.keras.Sequential([
        efficientnet,
        GlobalAveragePooling2D()
    ])
    return model

def predict_cancer(image_path):
    img = preprocess_image(image_path)
    img_features = feature_extractor.predict(np.expand_dims(img, axis=0))
    prediction = xgb_model.predict(img_features)[0]
    if prediction == 0:
        return "No cancer (Benign)"
    elif prediction == 1:
        return "Cancer detected (Malignant)"
    else:
        return "No cancer (Normal)"

def home(request):
    return render(request, 'home.html')


def upload_image(request):
    if request.method == 'POST' and request.FILES['xray_image']:
        # Save the uploaded file
        upload = request.FILES['xray_image']
        fs = FileSystemStorage()
        filename = fs.save(upload.name, upload)
        image_path = os.path.join(settings.MEDIA_ROOT, filename)

        # Process the image (replace this with your actual logic)
        result = "Cancer detected (Malignant)"  # Replace with your prediction logic

        # Render the result template
        return render(request, 'result.html', {
            'result': result,
            'image_url': fs.url(filename)  # URL to access the uploaded image
        })
    return redirect('home')