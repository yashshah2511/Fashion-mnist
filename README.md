# Fashion MNIST Classification using Deep Learning

A comprehensive deep learning project implementing Convolutional Neural Networks (CNN) to classify fashion items using the Fashion MNIST dataset. This project demonstrates model optimization techniques and compares baseline models with improved architectures.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Objective & Goals](#objective--goals)
- [Dataset Information](#dataset-information)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Getting Started](#getting-started)
- [Results & Analysis](#results--analysis)
- [Key Improvements](#key-improvements)
- [Usage Instructions](#usage-instructions)
- [Dependencies](#dependencies)
- [Authors & Contribution](#authors--contribution)

---

## 🎯 Project Overview

This project implements a deep learning solution to classify fashion items into 10 categories using Convolutional Neural Networks (CNNs). The project includes:

- **Base Model**: A standard CNN architecture with L2 regularization
- **Improved Model**: An optimized CNN with advanced techniques (Batch Normalization, Dropout, Early Stopping, Learning Rate Reduction)
- **Comprehensive Analysis**: Performance comparison and optimization strategies

---

## 🎓 Objective & Goals

### Objectives:
1. Build and train a CNN model for fashion item classification
2. Achieve high accuracy on the Fashion MNIST dataset
3. Implement regularization techniques to prevent overfitting
4. Compare different model architectures and optimization strategies
5. Analyze and visualize model performance metrics

### Goals:
- **Base Model Accuracy**: Establish a baseline CNN performance
- **Improved Model Accuracy**: Achieve higher accuracy with regularization techniques
- **Minimize Overfitting**: Use dropout, batch normalization, and early stopping
- **Optimize Training**: Implement adaptive learning rate reduction
- **Documentation**: Provide clear insights into model decisions and results

---

## 📊 Dataset Information

### Dataset: Fashion MNIST
- **Source**: TensorFlow Keras Dataset
- **Size**: 70,000 images (60,000 training + 10,000 testing)
- **Image Dimensions**: 28 × 28 pixels (grayscale)
- **Classes**: 10 fashion categories
- **Format**: Normalized pixel values (0-1)

### Fashion Categories:
1. **T-shirt/top**
2. **Trouser**
3. **Pullover**
4. **Dress**
5. **Coat**
6. **Sandal**
7. **Shirt**
8. **Sneaker**
9. **Bag**
10. **Ankle boot**

### Dataset Visualization:

![Fashion MNIST Sample Images](images/dataset_images.png)

*Sample images from each category in the Fashion MNIST dataset*

### Data Statistics:
```
Training Set Shape: (60,000, 28, 28)
Training Labels Shape: (60,000,)
Test Set Shape: (10,000, 28, 28)
Test Labels Shape: (10,000,)
Balanced Distribution: ~6,000 images per class
```

### Data Preprocessing:
- **Normalization**: Pixel values scaled from [0-255] to [0-1]
- **Reshaping**: Images reshaped to (28, 28, 1) for CNN compatibility
- **Validation Split**: 20% of training data used for validation

---

## 📁 Project Structure

```
assignment2/
├── README.md                           # Project documentation
├── jupyter files/
│   └── assignment (1).ipynb           # Main Jupyter notebook with all code
├── images/
│   ├── dataset_images.png             # Fashion MNIST sample images
│   ├── base_model.png                 # Base model performance curves
│   └── best_model.png                 # Improved model performance curves
└── model_outputs/
    ├── base_model_summary.txt         # Base model architecture
    └── improved_model_summary.txt     # Improved model architecture
```

---

## 🧠 Model Architecture

### Base Model (model1)

**Architecture:**
```
- Conv2D Layer 1: 32 filters, (3,3) kernel, ReLU activation
  └─ MaxPooling2D: (2,2)
- Conv2D Layer 2: 64 filters, (3,3) kernel, ReLU activation
  └─ MaxPooling2D: (2,2)
- Conv2D Layer 3: 128 filters, (3,3) kernel, ReLU activation
  └─ MaxPooling2D: (2,2)
- Conv2D Layer 4: 256 filters, (3,3) kernel, ReLU activation
  └─ MaxPooling2D: (2,2)
- Flatten Layer
- Dense Layer 1: 128 neurons, ReLU activation, L2 Regularization
- Dense Layer 2: 64 neurons, ReLU activation, L2 Regularization
- Output Layer: 10 neurons, Softmax activation
```

**Training Configuration:**
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Metrics: Accuracy
- Epochs: 25
- Batch Size: 32
- Validation Split: 20%
- Regularization: L2 (0.001)

### Improved Model (model - Best)

**Architecture Enhancements:**
```
- Conv2D Layer 1: 32 filters, (3,3) kernel, ReLU activation, L2 Regularization
  ├─ BatchNormalization
  └─ MaxPooling2D: (2,2)
- Conv2D Layer 2: 64 filters, (3,3) kernel, ReLU activation, L2 Regularization
  ├─ BatchNormalization
  └─ MaxPooling2D: (2,2)
- Conv2D Layer 3: 128 filters, (3,3) kernel, ReLU activation, L2 Regularization
  ├─ BatchNormalization
  └─ MaxPooling2D: (2,2)
- Flatten Layer
- Dense Layer 1: 128 neurons, ReLU activation, Dropout(0.5), L2 Regularization
- Dense Layer 2: 64 neurons, ReLU activation, Dropout(0.5), L2 Regularization
- Dense Layer 3: 32 neurons, ReLU activation, Dropout(0.5), L2 Regularization
- Output Layer: 10 neurons, Softmax activation
```

**Advanced Training Techniques:**
- **Batch Normalization**: Normalizes activations between layers for faster convergence
- **Dropout (0.5)**: Prevents overfitting by randomly deactivating neurons
- **Early Stopping**: Monitors validation loss with patience=4
- **Learning Rate Reduction**: Reduces LR by 30% when validation loss plateaus (patience=2)
- **L2 Regularization**: Weight decay (0.001) to prevent large weights

**Training Configuration:**
- Optimizer: Adam (with adaptive learning rate)
- Loss Function: Sparse Categorical Crossentropy
- Metrics: Accuracy
- Epochs: 25 (with early stopping)
- Batch Size: 32
- Validation Split: 20%

---

## 📈 Results & Analysis

### Base Model Performance

**Accuracy & Loss Curves:**

![Base Model Results](images/base_model.png)

*Base model shows signs of overfitting - training accuracy continues to increase while validation accuracy plateaus around 92%*

**Analysis:**
- **Training Accuracy**: ~98.5% (reaches near-perfect on training data)
- **Validation Accuracy**: ~92% (plateaus after epoch 5)
- **Overfitting Gap**: ~6.5% (significant difference between train and validation)
- **Issue**: Model memorizes training data without generalizing well to validation data
- **Cause**: 
  - High model complexity (4 Conv layers + 256 filters)
  - Insufficient regularization
  - No dropout layers
  - No batch normalization

### Improved Model Performance

**Accuracy & Loss Curves:**

![Improved Model Results](images/best_model.png)

*Improved model shows better generalization with minimal gap between training and validation curves*

**Analysis:**
- **Training Accuracy**: ~95% (stable convergence)
- **Validation Accuracy**: ~93-94% (consistent improvement)
- **Overfitting Gap**: ~1-2% (minimal overfitting)
- **Improvement**: Better generalization through regularization techniques
- **Key Features**:
  - Batch normalization stabilizes gradients
  - Dropout prevents co-adaptation of neurons
  - Early stopping prevents unnecessary training
  - Learning rate reduction helps fine-tuning
  - Reduced complexity (3 Conv layers) with better regularization

---

## 🚀 Key Improvements

### Architectural Changes:

| Aspect | Base Model | Improved Model |
|--------|-----------|----------------|
| Conv Layers | 4 | 3 |
| Max Filters | 256 | 128 |
| Batch Norm | ❌ No | ✅ Yes |
| Dropout | ❌ No | ✅ Yes (0.5) |
| L2 Regularization | ✅ Conv + Dense | ✅ All layers |
| Early Stopping | ❌ No | ✅ Yes |
| LR Reduction | ❌ No | ✅ Yes |
| Dense Layers | 2 | 3 + Dropout |
| Total Parameters | ~1.3M | ~0.6M |

### Performance Improvements:

1. **Better Generalization**: Reduced overfitting from 6.5% to 1-2%
2. **Faster Convergence**: Batch normalization speeds up training
3. **Stable Learning**: Early stopping prevents overtraining
4. **Adaptive Optimization**: Learning rate reduction fine-tunes in later epochs
5. **Regularization**: Multiple techniques prevent memorization
6. **Efficiency**: Fewer parameters but better performance

---

## 📥 Getting the Dataset

### Automatic Download (Recommended):
The Fashion MNIST dataset is included in TensorFlow/Keras and downloads automatically on first use:

```python
from tensorflow.keras import datasets

(train_images, train_labels), (test_images, test_labels) = \
    datasets.fashion_mnist.load_data()
```

### Manual Download:
- Official source: [Fashion MNIST GitHub](https://github.com/zalandoresearch/fashion-mnist)
- Direct download: The dataset is cached in `~/.keras/datasets/`

### Dataset Details:
- **Format**: NumPy arrays
- **Total Size**: ~30 MB (compressed)
- **License**: MIT License (free to use)

---

## 🛠️ Getting Started

### Prerequisites:
- Python 3.7+
- Jupyter Notebook or JupyterLab
- TensorFlow 2.x
- NumPy
- Matplotlib

### Installation:

1. **Clone the repository:**
```bash
git clone <your-repo-url>
cd assignment2
```

2. **Install dependencies:**
```bash
pip install tensorflow numpy matplotlib jupyter
```

3. **Launch Jupyter Notebook:**
```bash
jupyter notebook "jupyter files/assignment (1).ipynb"
```

### Running the Code:

1. Open the Jupyter notebook
2. Run cells sequentially from top to bottom
3. The dataset will auto-download on first run
4. Training typically takes 2-5 minutes per model
5. Results and visualizations display automatically

---

## 📊 Usage Instructions

### Step 1: Load and Explore Data
```python
import tensorflow as tf
(train_images, train_labels), (test_images, test_labels) = \
    tf.keras.datasets.fashion_mnist.load_data()
```

### Step 2: Preprocess Data
```python
# Normalize
train_images = train_images / 255.0
test_images = test_images / 255.0

# Reshape for CNN
train_images = train_images.reshape(-1, 28, 28, 1)
test_images = test_images.reshape(-1, 28, 28, 1)
```

### Step 3: Build Model
```python
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    # ... additional layers ...
    layers.Dense(10, activation='softmax')
])
```

### Step 4: Compile Model
```python
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```

### Step 5: Train Model
```python
history = model.fit(
    train_images, train_labels,
    epochs=25,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr]
)
```

### Step 6: Evaluate Model
```python
test_loss, test_accuracy = model.evaluate(test_images, test_labels)
print(f"Test Accuracy: {test_accuracy}")
```

### Step 7: Visualize Results
```python
import matplotlib.pyplot as plt

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Loss')
plt.legend()
plt.show()
```

---

## 📦 Dependencies

```
tensorflow>=2.10.0
numpy>=1.21.0
matplotlib>=3.5.0
jupyter>=1.0.0
```

### Installation:
```bash
pip install tensorflow numpy matplotlib jupyter
```

---

## 🔑 Key Takeaways

### What We Learned:

1. **CNN Architecture Design**: Building effective convolutional networks for image classification
2. **Overfitting Prevention**: Multiple techniques (dropout, batch norm, regularization, early stopping)
3. **Optimization Strategies**: Adaptive learning rates and early stopping for better convergence
4. **Model Comparison**: Quantitative analysis of model improvements
5. **Deep Learning Best Practices**: Proper data preprocessing, normalization, and validation strategies

### Technical Insights:

- **Batch Normalization** reduces internal covariate shift and accelerates training
- **Dropout** acts as model averaging, improving generalization
- **L2 Regularization** penalizes large weights, preventing overfitting
- **Early Stopping** prevents unnecessary computation and improves generalization
- **Learning Rate Scheduling** helps fine-tune convergence in later training stages

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👤 Author

**Yash** - Deep Learning Assignment 2

---

## 📞 Support & Questions

For questions or issues:
- Create an issue in the GitHub repository
- Refer to the Jupyter notebook for detailed code explanations
- Check TensorFlow documentation: [https://www.tensorflow.org/](https://www.tensorflow.org/)

---

## 🔗 References

- [Fashion MNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)
- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- [Keras API Guide](https://keras.io/)
- [Batch Normalization Paper](https://arxiv.org/abs/1502.03167)
- [Dropout Technique](https://jmlr.org/papers/v15/srivastava14a.html)

---

## 📅 Project Timeline

- **Dataset Loading**: Fetch and explore Fashion MNIST
- **Data Preprocessing**: Normalize and reshape images
- **Base Model**: Build and train baseline CNN
- **Analysis**: Evaluate base model performance
- **Improved Model**: Implement advanced techniques
- **Comparison**: Analyze improvements and results
- **Documentation**: Complete project documentation

---

**Last Updated**: April 21, 2026

**Project Status**: ✅ Complete and Ready for Production

---

**Happy Learning! 🎉**
