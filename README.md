# DL Lab 8: Fashion MNIST Image Classification

This project uses a Convolutional Neural Network (CNN) to classify images from the Fashion MNIST dataset. Fashion MNIST contains small grayscale images of clothing items such as shirts, shoes, bags, and coats.

The notebook file is:

```text
DL_Lab8.ipynb
```

## What The Code Does

The notebook follows this flow:

1. Import the required libraries.
2. Load the Fashion MNIST dataset.
3. Display sample images.
4. Check the class distribution.
5. Preprocess the image and label data.
6. Build a CNN model.
7. Compile and train the model.
8. Plot accuracy and loss graphs.
9. Evaluate the model on test data.
10. Make predictions.
11. Display a confusion matrix.
12. Predict one random test image and show the result.

## Dataset

Fashion MNIST has 10 classes:

| Class Index | Class Name |
| --- | --- |
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

Each image is:

- 28 pixels wide
- 28 pixels high
- Grayscale, meaning it has only one color channel

## Line-By-Line Code Explanation

### 1. Importing Libraries

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

from sklearn.metrics import confusion_matrix
```

| Code | Explanation |
| --- | --- |
| `import numpy as np` | Imports NumPy. NumPy is used for numerical operations, arrays, and functions like `argmax`. |
| `import matplotlib.pyplot as plt` | Imports Matplotlib's plotting module. It is used to display images and draw graphs. |
| `import seaborn as sns` | Imports Seaborn. It makes statistical plots, such as count plots and heatmaps, easier and nicer to read. |
| `import pandas as pd` | Imports Pandas. Here it is used to count how many examples exist for each class label. |
| `from tensorflow.keras.datasets import fashion_mnist` | Imports the Fashion MNIST dataset directly from Keras. |
| `from tensorflow.keras.models import Sequential` | Imports the `Sequential` model type. This lets us build a neural network layer by layer in order. |
| `from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense` | Imports the neural network layers used to build the CNN. |
| `from tensorflow.keras.utils import to_categorical` | Imports a helper function that converts labels into one-hot encoded format. |
| `from sklearn.metrics import confusion_matrix` | Imports a function used to compare actual labels with predicted labels. |

### 2. Loading The Dataset

```python
#load dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
```

| Code | Explanation |
| --- | --- |
| `#load dataset` | A comment explaining that the next line loads the dataset. Comments are ignored by Python. |
| `(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()` | Downloads and loads the Fashion MNIST dataset. `X_train` and `X_test` contain images. `y_train` and `y_test` contain the correct labels. |
| `print("Training Data Shape:", X_train.shape)` | Prints the shape of the training images, usually `(60000, 28, 28)`. This means 60,000 images of size 28 by 28 pixels. |
| `print("Testing Data Shape:", X_test.shape)` | Prints the shape of the testing images, usually `(10000, 28, 28)`. This means 10,000 test images. |

### 3. Defining Class Labels

```python
#class labels
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
```

| Code | Explanation |
| --- | --- |
| `#class labels` | A comment explaining that the next lines define the names of the clothing classes. |
| `class_names = [` | Starts a Python list called `class_names`. This list stores the readable names for each label number. |
| `"T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",` | Adds the names for class numbers 0 to 4. |
| `"Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"` | Adds the names for class numbers 5 to 9. |
| `]` | Ends the list. |

For example, if the label is `0`, it means `T-shirt/top`. If the label is `9`, it means `Ankle boot`.

### 4. Checking Shapes And Displaying Sample Images

```python
print('X_train shape:', X_train.shape)
print('y_train shape:', y_train.shape)
print('X_test shape:', X_test.shape)
print('y_test shape:', y_test.shape)

# Display sample images
plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(X_train[i].reshape(28,28), cmap=plt.cm.binary)
    plt.xlabel(class_names[y_train[i]])
plt.suptitle('Sample Fashion MNIST Images', fontsize=16)
plt.show()
```

| Code | Explanation |
| --- | --- |
| `print('X_train shape:', X_train.shape)` | Prints the shape of the training image data. |
| `print('y_train shape:', y_train.shape)` | Prints the shape of the training labels. |
| `print('X_test shape:', X_test.shape)` | Prints the shape of the test image data. |
| `print('y_test shape:', y_test.shape)` | Prints the shape of the test labels. |
| `# Display sample images` | A comment explaining that the next code shows example images. |
| `plt.figure(figsize=(10,10))` | Creates a new figure with size 10 by 10 inches. |
| `for i in range(25):` | Starts a loop that runs 25 times, so 25 images will be displayed. |
| `plt.subplot(5,5,i+1)` | Creates a 5 by 5 grid of plots and selects the current position. |
| `plt.xticks([])` | Removes the x-axis tick marks to make the image cleaner. |
| `plt.yticks([])` | Removes the y-axis tick marks to make the image cleaner. |
| `plt.grid(False)` | Turns off the grid lines. |
| `plt.imshow(X_train[i].reshape(28,28), cmap=plt.cm.binary)` | Displays the `i`th training image as a 28 by 28 grayscale image. |
| `plt.xlabel(class_names[y_train[i]])` | Shows the correct class name below the image. |
| `plt.suptitle('Sample Fashion MNIST Images', fontsize=16)` | Adds a main title above all 25 images. |
| `plt.show()` | Displays the figure on the screen. |

### 5. Counting The Training Labels

```python
pd.DataFrame(y_train.reshape(60000,)).value_counts()
```

| Code | Explanation |
| --- | --- |
| `y_train.reshape(60000,)` | Changes the label array into a simple one-dimensional shape with 60,000 labels. |
| `pd.DataFrame(...)` | Converts the labels into a Pandas DataFrame. |
| `.value_counts()` | Counts how many times each label appears in the training dataset. |

This helps confirm whether the dataset is balanced. A balanced dataset has a similar number of examples for each class.

### 6. Plotting The Class Distribution

```python
# Check class distribution in training data
plt.figure(figsize=(10, 5))
sns.countplot(x=y_train, hue=y_train, palette='viridis', legend=False)
plt.title('Distribution of Classes in Training Data')
plt.xlabel('Class Index')
plt.ylabel('Count')
plt.xticks(ticks=np.arange(10), labels=class_names, rotation=45)
plt.show()
```

| Code | Explanation |
| --- | --- |
| `# Check class distribution in training data` | A comment explaining that this code checks how many images belong to each class. |
| `plt.figure(figsize=(10, 5))` | Creates a new figure with width 10 inches and height 5 inches. |
| `sns.countplot(x=y_train, hue=y_train, palette='viridis', legend=False)` | Draws a count plot showing how many labels exist for each class. |
| `plt.title('Distribution of Classes in Training Data')` | Adds a title to the plot. |
| `plt.xlabel('Class Index')` | Labels the x-axis as class index. |
| `plt.ylabel('Count')` | Labels the y-axis as count. |
| `plt.xticks(ticks=np.arange(10), labels=class_names, rotation=45)` | Replaces numbers 0 to 9 on the x-axis with the class names and rotates them for readability. |
| `plt.show()` | Displays the plot. |

### 7. Preprocessing The Data

```python
#Data Preprocessing
#normalize
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

#reshape
X_train = X_train.reshape(-1,28,28,1)
X_test = X_test.reshape(-1,28,28,1)

#one hot encoding
y_train = to_categorical(y_train,10)
y_test = to_categorical(y_test,10)
```

| Code | Explanation |
| --- | --- |
| `#Data Preprocessing` | A comment explaining that the next section prepares the data before training. |
| `#normalize` | A comment explaining that the image pixel values will be normalized. |
| `X_train = X_train.astype('float32') / 255.0` | Converts training image values to decimal numbers and scales them from the range `0-255` to `0-1`. |
| `X_test = X_test.astype('float32') / 255.0` | Does the same normalization for test images. |
| `#reshape` | A comment explaining that the image shape will be changed. |
| `X_train = X_train.reshape(-1,28,28,1)` | Reshapes training data into the format expected by CNN layers: number of images, height, width, channels. |
| `X_test = X_test.reshape(-1,28,28,1)` | Reshapes test data in the same way. |
| `#one hot encoding` | A comment explaining that labels will be converted into one-hot encoded form. |
| `y_train = to_categorical(y_train,10)` | Converts training labels into 10-value vectors. For example, label `3` becomes `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`. |
| `y_test = to_categorical(y_test,10)` | Converts test labels into the same one-hot encoded format. |

Why this step matters:

- Neural networks train better when pixel values are small, so we divide by `255.0`.
- CNN layers expect image data to include a channel dimension, so grayscale images become `(28, 28, 1)`.
- The output layer has 10 neurons, so labels are converted into 10 categories.

### 8. Building The CNN Model

```python
#Build CNN Model
model = Sequential()
model.add(Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)))
model.add(MaxPooling2D((2,2)))
model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(128,activation='relu'))

# Output Layer
model.add(Dense(10,activation='softmax'))
```

| Code | Explanation |
| --- | --- |
| `#Build CNN Model` | A comment explaining that the model architecture is being created. |
| `model = Sequential()` | Creates an empty model where layers will be added one after another. |
| `model.add(Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)))` | Adds the first convolution layer. It uses 32 filters of size 3 by 3 to find simple image patterns like edges. |
| `model.add(MaxPooling2D((2,2)))` | Adds a pooling layer that reduces the image size by keeping the most important information from each 2 by 2 area. |
| `model.add(Conv2D(64,(3,3),activation='relu'))` | Adds a second convolution layer with 64 filters to learn more detailed patterns. |
| `model.add(MaxPooling2D((2,2)))` | Adds another pooling layer to reduce the feature map size again. |
| `model.add(Flatten())` | Converts the 2D feature maps into a 1D vector so they can be passed into dense layers. |
| `model.add(Dense(128,activation='relu'))` | Adds a fully connected layer with 128 neurons. This layer learns combinations of the features found by the CNN layers. |
| `# Output Layer` | A comment explaining that the final prediction layer is next. |
| `model.add(Dense(10,activation='softmax'))` | Adds the output layer with 10 neurons, one for each clothing class. `softmax` converts outputs into probabilities. |

### 9. Compiling The Model

```python
#compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

| Code | Explanation |
| --- | --- |
| `#compile model` | A comment explaining that the model is being prepared for training. |
| `model.compile(` | Starts the model compilation step. |
| `optimizer='adam',` | Uses the Adam optimizer, which updates the model weights during training. |
| `loss='categorical_crossentropy',` | Uses categorical crossentropy loss, which is suitable for multi-class classification with one-hot encoded labels. |
| `metrics=['accuracy']` | Tells Keras to show accuracy while training and evaluating the model. |
| `)` | Ends the compile function call. |

### 10. Training The Model

```python
#train model
history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)
```

| Code | Explanation |
| --- | --- |
| `#train model` | A comment explaining that the training process starts here. |
| `history = model.fit(` | Starts training the model and stores training results in `history`. |
| `X_train,` | Provides the training images. |
| `y_train,` | Provides the correct training labels. |
| `epochs=5,` | Trains the model for 5 full passes through the training data. |
| `batch_size=64,` | Processes 64 images at a time before updating the model weights. |
| `validation_split=0.2` | Uses 20 percent of the training data for validation while training. |
| `)` | Ends the training function call. |

The `history` variable stores values like training accuracy, validation accuracy, training loss, and validation loss for each epoch.

### 11. Plotting Accuracy And Loss

```python
# Plot training & validation accuracy values
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.tight_layout()
plt.show()
```

| Code | Explanation |
| --- | --- |
| `# Plot training & validation accuracy values` | A comment explaining that the next plot shows accuracy. |
| `plt.figure(figsize=(12, 5))` | Creates a new figure with width 12 inches and height 5 inches. |
| `plt.subplot(1, 2, 1)` | Creates the first plot in a layout with 1 row and 2 columns. |
| `plt.plot(history.history['accuracy'])` | Plots the training accuracy for each epoch. |
| `plt.plot(history.history['val_accuracy'])` | Plots the validation accuracy for each epoch. |
| `plt.title('Model Accuracy')` | Adds a title to the accuracy plot. |
| `plt.ylabel('Accuracy')` | Labels the y-axis as accuracy. |
| `plt.xlabel('Epoch')` | Labels the x-axis as epoch. |
| `plt.legend(['Train', 'Validation'], loc='upper left')` | Adds a legend that identifies the training and validation lines. |
| `# Plot training & validation loss values` | A comment explaining that the next plot shows loss. |
| `plt.subplot(1, 2, 2)` | Creates the second plot in the same figure. |
| `plt.plot(history.history['loss'])` | Plots the training loss for each epoch. |
| `plt.plot(history.history['val_loss'])` | Plots the validation loss for each epoch. |
| `plt.title('Model Loss')` | Adds a title to the loss plot. |
| `plt.ylabel('Loss')` | Labels the y-axis as loss. |
| `plt.xlabel('Epoch')` | Labels the x-axis as epoch. |
| `plt.legend(['Train', 'Validation'], loc='upper left')` | Adds a legend for the training and validation loss lines. |
| `plt.tight_layout()` | Adjusts spacing so the two plots do not overlap. |
| `plt.show()` | Displays the plots. |

Accuracy should generally increase during training. Loss should generally decrease. If validation accuracy is much worse than training accuracy, the model may be overfitting.

### 12. Evaluating The Model

```python
#evaluate model
test_loss, test_acc = model.evaluate(X_test, y_test)

print("Test Accuracy:", test_acc)
```

| Code | Explanation |
| --- | --- |
| `#evaluate model` | A comment explaining that the model will be tested on unseen data. |
| `test_loss, test_acc = model.evaluate(X_test, y_test)` | Evaluates the trained model using test images and test labels. It returns test loss and test accuracy. |
| `print("Test Accuracy:", test_acc)` | Prints the final accuracy on the test dataset. |

The test accuracy is important because it shows how well the model performs on images it did not train on.

### 13. Making Predictions

```python
#predictions
y_pred_probs = model.predict(X_test)

y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)
```

| Code | Explanation |
| --- | --- |
| `#predictions` | A comment explaining that the model will now make predictions. |
| `y_pred_probs = model.predict(X_test)` | Predicts probabilities for every test image. Each prediction has 10 probability values. |
| `y_pred = np.argmax(y_pred_probs, axis=1)` | Finds the class index with the highest predicted probability for each image. |
| `y_true = np.argmax(y_test, axis=1)` | Converts one-hot encoded test labels back into normal class numbers. |

Example: if the model outputs `[0.01, 0.02, 0.90, 0.01, ...]`, `np.argmax` returns `2` because class `2` has the highest probability.

### 14. Creating A Confusion Matrix

```python
#confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Fashion MNIST Confusion Matrix")

plt.show()
```

| Code | Explanation |
| --- | --- |
| `#confusion matrix` | A comment explaining that the next code creates a confusion matrix. |
| `cm = confusion_matrix(y_true, y_pred)` | Compares actual labels with predicted labels and stores the result in `cm`. |
| `plt.figure(figsize=(10,8))` | Creates a new figure for the confusion matrix. |
| `sns.heatmap(cm, annot=True, cmap='Blues',` | Starts drawing the confusion matrix as a heatmap. `annot=True` writes the numbers inside the cells. |
| `xticklabels=class_names,` | Uses class names as labels on the x-axis. |
| `yticklabels=class_names)` | Uses class names as labels on the y-axis and closes the heatmap function call. |
| `plt.xlabel("Predicted")` | Labels the x-axis as predicted labels. |
| `plt.ylabel("Actual")` | Labels the y-axis as actual labels. |
| `plt.title("Fashion MNIST Confusion Matrix")` | Adds a title to the heatmap. |
| `plt.show()` | Displays the confusion matrix. |

In a confusion matrix:

- Rows show the actual classes.
- Columns show the predicted classes.
- Large numbers on the diagonal mean the model is predicting correctly.
- Large numbers away from the diagonal show mistakes.

### 15. Selecting A Random Test Image

```python
# Select a random image from the test set
random_index = np.random.randint(0, len(X_test))
sample_image = X_test[random_index]
sample_true_label = y_true[random_index]

print(f"Selected image at index: {random_index}")
print(f"True label for this image: {class_names[sample_true_label]}")
```

| Code | Explanation |
| --- | --- |
| `# Select a random image from the test set` | A comment explaining that one random test image will be selected. |
| `random_index = np.random.randint(0, len(X_test))` | Picks a random number between `0` and the number of test images. |
| `sample_image = X_test[random_index]` | Gets the image at the randomly selected index. |
| `sample_true_label = y_true[random_index]` | Gets the correct label for that image. |
| `print(f"Selected image at index: {random_index}")` | Prints the selected image index. |
| `print(f"True label for this image: {class_names[sample_true_label]}")` | Prints the actual class name of the selected image. |

### 16. Predicting The Random Image

```python
# Reshape the image to add the batch dimension (1, 28, 28, 1)
processed_image = np.expand_dims(sample_image, axis=0)

# Make a prediction
prediction_probs = model.predict(processed_image)
predicted_class_index = np.argmax(prediction_probs)
predicted_class_name = class_names[predicted_class_index]

print(f"Model predicted: {predicted_class_name}")
```

| Code | Explanation |
| --- | --- |
| `# Reshape the image to add the batch dimension (1, 28, 28, 1)` | A comment explaining that the image must be reshaped before prediction. |
| `processed_image = np.expand_dims(sample_image, axis=0)` | Adds a batch dimension so the single image has shape `(1, 28, 28, 1)`. Keras expects predictions to be made on batches of images. |
| `# Make a prediction` | A comment explaining that the model will now predict the class. |
| `prediction_probs = model.predict(processed_image)` | Predicts the probability of each class for the selected image. |
| `predicted_class_index = np.argmax(prediction_probs)` | Finds the class with the highest predicted probability. |
| `predicted_class_name = class_names[predicted_class_index]` | Converts the predicted class number into a readable class name. |
| `print(f"Model predicted: {predicted_class_name}")` | Prints the model's predicted class name. |

### 17. Showing The Random Image With Prediction

```python
# Visualize the image with its prediction
plt.figure(figsize=(4, 4))
plt.imshow(sample_image.reshape(28, 28), cmap=plt.cm.binary)
plt.title(f"True: {class_names[sample_true_label]}\nPredicted: {predicted_class_name}", color='green' if predicted_class_index == sample_true_label else 'red')
plt.axis('off')
plt.show()
```

| Code | Explanation |
| --- | --- |
| `# Visualize the image with its prediction` | A comment explaining that the selected image will be displayed with the result. |
| `plt.figure(figsize=(4, 4))` | Creates a small figure for one image. |
| `plt.imshow(sample_image.reshape(28, 28), cmap=plt.cm.binary)` | Displays the selected image as a 28 by 28 grayscale image. |
| `plt.title(f"True: {class_names[sample_true_label]}\nPredicted: {predicted_class_name}", color='green' if predicted_class_index == sample_true_label else 'red')` | Shows the actual label and predicted label as the title. The title is green if the prediction is correct and red if it is wrong. |
| `plt.axis('off')` | Hides the x-axis and y-axis around the image. |
| `plt.show()` | Displays the final image. |

## Important Beginner Notes

### What Is A CNN?

A Convolutional Neural Network, or CNN, is a neural network that works well with images. It learns small visual patterns first, such as edges and corners, and then combines them into larger patterns, such as sleeves, shoes, or bags.

### What Is Normalization?

Image pixels usually have values from `0` to `255`. Dividing by `255.0` changes them into values from `0` to `1`. This makes training smoother and faster.

### What Is One-Hot Encoding?

The original labels are simple numbers like `0`, `1`, or `2`. One-hot encoding converts them into vectors.

Example:

```text
Label 3 becomes [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
```

This format matches the 10 output neurons in the final layer.

### What Is Softmax?

`softmax` converts the final output values into probabilities. Since there are 10 classes, the model outputs 10 probabilities. The class with the highest probability becomes the final prediction.

### What Is A Confusion Matrix?

A confusion matrix shows where the model is correct and where it is confused. It is useful because accuracy alone does not show which classes are being mixed up.

## How To Run

Open `DL_Lab8.ipynb` in Jupyter Notebook, JupyterLab, Google Colab, or VS Code, then run the cells from top to bottom.

Required Python libraries:

```text
numpy
matplotlib
seaborn
pandas
tensorflow
scikit-learn
```

