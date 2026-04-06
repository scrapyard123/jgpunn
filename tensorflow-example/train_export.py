# Based on https://www.tensorflow.org/tutorials/quickstart/beginner
import tensorflow as tf
import json

mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  tf.keras.layers.Dense(128, activation='relu'),
  tf.keras.layers.Dense(10)
])

loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
model.compile(optimizer='adam', loss=loss_fn, metrics=['accuracy'])

model.fit(x_train, y_train, epochs=5)
model.evaluate(x_test, y_test, verbose=2)

# Verify operation
print(y_test[:3])
predictions = model(x_test[:3]).numpy()
print(tf.nn.softmax(predictions).numpy())

# Based on https://stackoverflow.com/questions/43971649/dump-weights-of-cnn-in-json-using-keras
weights_list = model.get_weights()
plain_weights = []
for weights in weights_list:
    plain_weights.append(weights.tolist())

with open('weights.json', 'w') as fp:
    json.dump(plain_weights, fp)
