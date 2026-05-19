# ==========================================
# PRAKTIKUM 8 - CNN ROCK PAPER SCISSORS
# ==========================================

# 1. IMPORT LIBRARY
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# 2. MENENTUKAN PATH DATASET
dataset_path = "./rockpaperscissors"


# 3. IMAGE DATA GENERATOR
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# DATA TRAINING
train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

# DATA VALIDASI
validation_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)


# 4. MEMBUAT MODEL CNN
model = Sequential([

    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(150,150,3)
    ),

    MaxPooling2D(2,2),

    Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    MaxPooling2D(2,2),

    Conv2D(
        128,
        (3,3),
        activation='relu'
    ),

    MaxPooling2D(2,2),

    Flatten(),

    Dense(
        512,
        activation='relu'
    ),

    Dense(
        3,
        activation='softmax'
    )
])


# 5. MENAMPILKAN ARSITEKTUR MODEL
model.summary()


# 6. COMPILE MODEL
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)


# 7. TRAINING MODEL
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)


# 8. EVALUASI MODEL
val_loss, val_acc = model.evaluate(validation_generator)

print("\nValidation Loss :", val_loss)
print("Validation Accuracy :", val_acc)


# 9. PREDIKSI DATA VALIDASI
predictions = model.predict(validation_generator)

print("\nHasil Prediksi:")
print(predictions)