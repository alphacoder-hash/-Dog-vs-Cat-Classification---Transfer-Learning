
import os
import numpy as np
from PIL import Image
import cv2
import glob
from zipfile import ZipFile
from sklearn.model_selection import train_test_split
import tensorflow as tf
import tensorflow_hub as hub
import tf_keras

# Dataset extraction
with ZipFile('/content/train.zip', 'r') as zip_ref:
    zip_ref.extractall()

# Preprocessing
original_folder = '/content/train/'
resized_folder = '/content/image_resized/'
os.mkdir(resized_folder)
file_list = os.listdir(original_folder)

labels = []
images = []
for i in range(2000):
    filename = file_list[i]
    img_path = os.path.join(original_folder, filename)
    img = Image.open(img_path).resize((224,224)).convert('RGB')
    images.append(np.array(img))
    labels.append(1 if filename.startswith('dog') else 0)

X = np.asarray(images)
Y = np.asarray(labels)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
X_train_scaled = X_train/255.0
X_test_scaled = X_test/255.0

# Model definition
mobilenet_model = 'https://tfhub.dev/google/tf2-preview/mobilenet_v2/feature_vector/4'
pretrained_model = hub.KerasLayer(mobilenet_model, input_shape=(224,224,3), trainable=False)
model = tf_keras.Sequential([pretrained_model, tf_keras.layers.Dense(2)])

# Training
model.compile(optimizer='adam', loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['acc'])
model.fit(X_train_scaled, Y_train, epochs=5)

# Evaluation
score, acc = model.evaluate(X_test_scaled, Y_test)
print(f'Test Accuracy: {acc}')
