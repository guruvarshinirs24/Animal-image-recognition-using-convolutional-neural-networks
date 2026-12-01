
# ANIMAL IMAGE RECOGNITION USING CNN

# 1. Install libraries
!pip install -q tensorflow tensorflow-datasets matplotlib

# 2. Import libraries
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# 3. Load dataset
print("Loading Animal Dataset...")

dataset, info = tfds.load(
    "cats_vs_dogs",
    split="train",
    with_info=True,
    as_supervised=True
)

# 4. Preprocessing
IMG_SIZE = 128
BATCH_SIZE = 32

def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

dataset = dataset.map(
    preprocess,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.shuffle(1000)

total = info.splits["train"].num_examples
train_size = int(total * 0.8)

train_data = dataset.take(train_size)
test_data = dataset.skip(train_size)

train_data = train_data.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_data = test_data.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# 5. Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128,128,3)),

    tf.keras.layers.Conv2D(32, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(128, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(2, activation="softmax")
])

# 6. Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 7. Train model
print("Training Started...")

history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=5
)

# 8. Evaluate model
loss, accuracy = model.evaluate(test_data)

print("Test Accuracy:", accuracy * 100, "%")

# 9. Accuracy graph
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# 10. Save model
model.save("animal_recognition_model.keras")

# 11. Upload image for prediction
print("Upload a Cat or Dog Image")
uploaded = files.upload()

class_names = ["cat", "dog"]

for filename in uploaded.keys():

    img = tf.keras.utils.load_img(
        filename,
        target_size=(128,128)
    )

    img_array = tf.keras.utils.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    result = np.argmax(prediction[0])
    confidence = np.max(prediction[0]) * 100

    print("--------------------------------")
    print("ANIMAL IMAGE RECOGNITION")
    print("Animal:", class_names[result])
    print("Confidence:", round(confidence, 2), "%")
    print("--------------------------------")

    plt.imshow(img)
    plt.title(class_names[result])
    plt.axis("off")
    plt.show()

print("PROJECT COMPLETED SUCCESSFULLY!")
