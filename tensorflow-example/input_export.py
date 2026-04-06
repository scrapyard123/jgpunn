# Based on https://www.tensorflow.org/tutorials/quickstart/beginner
import tensorflow as tf
import json

mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

for i in range(3):
    digit = y_test[i]
    with open(f"input-{digit}.json", 'w') as fp:
        json.dump(x_test[i].tolist(), fp)
