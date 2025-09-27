# Built-a-Handwritten-Digit-Classifier-with-CNN-Keras-
CNN to classify MNIST digits with Keras
import tensorflow as tf
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models  
from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt 

# Load and preprocess the MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)
x_train = x_train.astype('float32') / 255.0 
x_test = x_test.astype('float32') / 255.0
model = models.Sequential()
model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=(28, 28, 1)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(10, activation='softmax'))
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=10, batch_size=32, validation_split=0.1)
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'Test accuracy: {test_acc}')
model.summary()
# Save the model
import numpy as np
import matplotlib.pyplot as plt

idx = 0
plt.imshow(x_test[idx].reshape(28,28), cmap="gray")
plt.show()

pred = model.predict(np.expand_dims(x_test[idx], axis=0))
print("Predicted:", pred.argmax())
