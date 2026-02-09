import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model


MODEL_PATH = "./models/digit_cnn.keras"
TEST_DATA_PATH = "./data/test.csv"

model = load_model(MODEL_PATH)
print("Model loaded")


#load & preprocess test data
test_data = pd.read_csv(TEST_DATA_PATH).values

X_test = test_data / 255.0
X_test = X_test.reshape(-1, 28, 28, 1)


#predict
predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions, axis=1)


#visualize
for i in range(5):
    plt.imshow(X_test[i].reshape(28, 28), cmap="gray")
    plt.title(f"Predicted: {predicted_labels[i]}")
    plt.axis("off")
    plt.show()
