#!/usr/bin/env python
# coding: utf-8

# In[1]:


import tensorflow as tf

IMG_SIZE = (224, 224)   # Required for MobileNetV2
BATCH_SIZE = 32
SEED = 42


# In[2]:


train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "Dataset",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "Dataset",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


# In[9]:


class_names = train_ds.class_names
print("Classes:", class_names)


# In[3]:


from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models


# In[4]:


data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])


# In[5]:


base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)


# In[7]:


base_model.trainable = False


# In[10]:


num_classes = len(class_names)

model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])


# In[12]:


model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# In[13]:


EPOCHS = 10  # Keep small due to time constraints

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)


# In[14]:


val_loss, val_accuracy = model.evaluate(val_ds)
print(f"Validation Accuracy: {val_accuracy:.2f}")


# In[15]:


import numpy as np

y_true = []
y_pred = []

for images, labels in val_ds:
    predictions = model.predict(images)
    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)


# In[16]:


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()


# In[17]:


for images, labels in val_ds.take(1):
    pass


# In[18]:


predictions = model.predict(images)


# In[19]:


import numpy as np

predicted_labels = np.argmax(predictions, axis=1)


# In[20]:


import matplotlib.pyplot as plt

plt.figure(figsize=(10, 10))

for i in range(9):  # show 9 images
    ax = plt.subplot(3, 3, i + 1)
    
    plt.imshow(images[i].numpy().astype("uint8"))
    
    predicted_class = class_names[predicted_labels[i]]
    true_class = class_names[labels[i]]
    
    plt.title(f"Predicted: {predicted_class}\nActual: {true_class}")
    plt.axis("off")

plt.show()


# In[21]:


import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image


# In[22]:


live_test_dir = "live_test"


# In[27]:


def load_and_preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


# In[32]:


plt.figure(figsize=(12, 8))

image_files = os.listdir(live_test_dir)

for i, img_name in enumerate(image_files[:6]):  # show first 6 images
    img_path = os.path.join(live_test_dir, img_name)
    
    img_array = load_and_preprocess_image(img_path)
    prediction = model.predict(img_array)
    
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    img = image.load_img(img_path)
    
    ax = plt.subplot(2, 3, i + 1)
    plt.imshow(img)
    plt.title(f"{predicted_class}\nConfidence: {confidence:.2f}%")
    plt.axis("off")

plt.tight_layout()
plt.show()


# In[ ]:




