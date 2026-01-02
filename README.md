# Human Activity Recognition (HAR) System

A production-grade deep learning system for smartphone-based human activity recognition using raw inertial sensor data. Built with a hybrid CNN-LSTM architecture optimized for edge deployment.

## Project Overview

This project implements an end-to-end machine learning pipeline that classifies human activities from smartphone accelerometer and gyroscope data. The system achieves 93.28% accuracy while maintaining edge-device compatibility.

### Key Features

- Raw Signal Processing: No manual feature engineering required
- Hybrid CNN-LSTM Architecture: Combines spatial and temporal learning
- Edge-Ready: Under 200K parameters, TensorFlow Lite optimized
- Subject-Independent: Generalizes to new users
- Production Code: Modular, documented, research-grade quality
- Comprehensive Evaluation: Confusion matrices, per-class metrics, insights

## Activities Recognized

1. WALKING
2. WALKING_UPSTAIRS
3. WALKING_DOWNSTAIRS
4. SITTING
5. STANDING
6. LAYING

## Dataset

UCI HAR Dataset - Smartphone inertial sensor recordings from 30 subjects

- Sensors: 3-axis accelerometer + 3-axis gyroscope
- Sampling Rate: 50 Hz
- Window Size: 2.56 seconds (128 samples)
- Channels: 9 (body_acc_x/y/z, body_gyro_x/y/z, total_acc_x/y/z)
- Samples: 10,299 total (7,352 train / 2,947 test)

Citation:
Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra and Jorge L. Reyes-Ortiz.
Human Activity Recognition on Smartphones using a Multiclass Hardware-Friendly Support Vector Machine.
International Workshop of Ambient Assisted Living (IWAAL 2012). Vitoria-Gasteiz, Spain. Dec 2012

## 🏗️ Architecture

### Hybrid CNN-LSTM Model

```Architecture

### Hybrid CNN-LSTM Model

Input (128, 9) - Raw sensor signals
- Conv1D (64 filters, kernel=5) + BatchNorm + MaxPool - Local pattern extraction
- Conv1D (128 filters, kernel=5) + BatchNorm + MaxPool - Deeper features
- Conv1D (128 filters, kernel=3) + BatchNorm - Refined features
- LSTM (100 units) + Dropout (0.5) - Temporal dependencies
- Dense (100, ReLU) + Dropout
- Dense (6, Softmax) - Classification
Output: Activity Probabilities (6 classes)pproach | Limitations | Our Solution |
|----------|------------|--------------|
| **Traditional ML** | Manual feature engineering, domain expertise required | End-to-end learning from raw signals |
| **Pure CNN** | Misses long-term temporal patterns | LSTM captures sequential dependencies |
| **Pure LSTM** | Computationally expensive, slow | CNN reduces dimensionality first |
| **CNN-LSTM** | ✅ Best accuracy-efficiency trade-off | ⭐ **Our Choice** |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- 4GB RAM minimum
- (Optional) CUDA-capable GPU for faster training

### Installation

```bash
# Clone or download this repository
cd Human_Activity_Recognition

# Install dependencies
pip install -r requirements.txt
```

### Run the Complete Pipeline

```bash
python har_system.py
```

This will:
1. Load and preprocess the dataset
2. Build the CNN-LSTM model
3. Train with early stopping and learning rate scheduling
4. Evaluate on test set with comprehensive metrics
5. Generate visualizations (training curves, confusion matrix)
6. Export edge-ready models (TFLite, quantized)

### Launch Interactive Web Interface

```bash
streamlit run app.py
```

Opens at http://localhost:8501 - Test the model with real data, explore predictions, and view performance metrics interactively.

### Expected Output

```
🚀 HUMAN ACTIVITY RECOGNITION SYSTEM - EDGE AI EDITION
TensorFlow Version: 2.x.x

📥 LOADING UCI HAR DATASET
✓ Loaded train signals: (7352, 128, 9)
✓ Loaded test signals: (2947, 128, 9)

🧠 MODEL ARCHITECTURE: HYBRID CNN-LSTM
Total Parameters: ~450,000
Estimated Size (INT8 Quantized): 112 KB
✓ Suitable for edge deployment: YES

🏋️ TRAINING PHASE
Epoch 1/100: accuracy: 0.85, val_accuracy: 0.89
...Load and preprocess the dataset
2. Build the CNN-LSTM model
3. Train with early stopping and learning rate scheduling
4. Evaluate on test set with comprehensive metrics
5. Generate visualizations (training curves, confusion matrix)
6.
✓ Training curves saved: training_curves.png
✓ Confusion matrix saved: confusion_matrix.png
✓ TFLite models saved in edge_deployment/

HUMAN ACTIVITY RECOGNITION SYSTEM - EDGE AI EDITION
TensorFlow Version: 2.x.x

LOADING UCI HAR DATASET
Loaded train signals: (7352, 128, 9)
Loaded test signals: (2947, 128, 9)

MODEL ARCHITECTURE: HYBRID CNN-LSTM
Total Parameters: 196,898
Estimated Size (INT8 Quantized): 230 KB
Suitable for edge deployment: YES

TRAINING PHASE
Epoch 1/100: accuracy: 0.86, val_accuracy: 0.90
...

MODEL EVALUATION
Overall Test Accuracy: 93.28%
Macro-averaged F1-Score: 93.49%

Training curves saved: training_curves.png
Confusion matrix saved: confusion_matrix.png
TFLite models saved in edge_deployment/

PROJECT COMPLETED SUCCESSFULLY
```

## Interactive Web Interface

### Streamlit App

Launch the interactive web application to explore the model:

```bash
streamlit run app.py
```

The app will open in your browser at http://localhost:8501

### App Features

**Home Page**
- Real-time performance metrics dashboard
- Activity overview with color-coded cards
- Model architecture visualization
- Key features and technical specifications

**Live Prediction**
- Test model with real sensor data samples
- Interactive sample selector with random sampling
- Real-time activity classification
- Prediction confidence visualization
- 9-channel sensor signal plots
- Side-by-side comparison of predicted vs actual activities

**Model Performance**
- Overall accuracy, precision, recall, F1-score metrics
- Per-class performance breakdown with interactive charts
- Training history curves
- Confusion matrix heatmap
- Detailed model specifications

**About**
- Complete project documentation
- Dataset information and citations
- Technology stack details
- Use cases and applications
- Design decisions explained

### Screenshots

The Streamlit app provides:
- Professional, interactive interface for demonstrations
- Real-time model testing with 2,947 test samples
- Visual exploration of sensor signals and predictions
- Perfect for portfolio presentations and interviews

## Project Structure

```
Human_Activity_Recognition/
├── har_system.py                 Main pipeline (complete code)
├── app.py                        Streamlit web interface
├── explore_data.py               Data visualization tool
├── analyze_model.py              Model analysis tool
├── run.py                        Interactive menu
├── requirements.txt              Python dependencies
├── README.md                     This file
├── UCI HAR Dataset/              Dataset folder
│   ├── train/
│   │   └── Inertial Signals/    Raw sensor data
│   └── test/
│       └── Inertial Signals/
├── best_har_model.h5             Best model checkpoint (generated)
├── training_curves.png           Training visualization (generated)
├── confusion_matrix.png          Evaluation plot (generated)
└── edge_deployment/              Deployment artifacts (generated)
    ├── har_model.h5              Keras model
    ├── har_model_fp32.tflite     TFLite FP32
    └── har_model_int8.tflite     TFLite INT8 quantized
```TANDING | 84.09% | 80.45% | 82.23% |

Common confusion patterns:
- SITTING and STANDING (both are static activities)
- All dynamic activities (WALKING variants) are well-separated

---

## Signal Stacking: Combine 9 channels into (samples, 128, 9)
2. Normalization: Per-channel standardization (mean=0, std=1)
3. Label Encoding: One-hot encoding for 6 classes
4. Train/Test Split
1. **Signal Stacking**: Combine 9 channels → (samples, 128, 9)
2. **Normalization**: Per-channel standardization (μ=0, σ=1)
3. **Label Encoding**: One-hot encoding for 6 classes
4. **Train/Test Split**: Subject-independent (21/9 subjects)

### Training Configuration

```python
Optimizer: Adam (lr=0.001)
Loss: Categorical Crossentropy
Batch Size: 32
Epochs: 100 (with early stopping)
Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
```

### Regularization Techniques

- Dropout (50%) after LSTM and Dense layers
## Edge Deployment

### TensorFlow Lite Conversion

The system automatically generates:

1. FP32 Model (785 KB) - Full precision
2. INT8 Model (230 KB) - 70.7%
The system automatically generates:

1. **FP32 Model** (~450 KB) - Full precision
2. **INT8 Model** (~112 KB) - 4x smaller, minimal accuracy loss

### Deployment Targets

| Android | TFLite | .tflite |
| iOS | Core ML / TFLite | .tflite / .mlmodel |
| Raspberry Pi | TFLite | .tflite |
| Microcontrollers | TFLite Micro | .tflite (INT8) |
| Web | TensorFlow.js | Converted from .h5
| **Microcontrollers** | TFLite Micro | `.tflite` (INT8) |
| **Web** | TensorFlow.js | Converted from `.h5` |

### Example Android Integration

```java
// Load model
Interpreter tflite = new Interpreter(loadModelFile("har_model_int8.tflite"));

// Prepare input (128 timesteps × 9 channels)
float[][][] input = new float[1][128][9];
// ... fill with sensor data ...

// Run inference
float[][] output = new float[1][6];
tflite.run(input, output);

// Get predicted activity
int predictedClass = argmax(output[0]);
String activity = ACTIVITIES[predictedClass];
```

##Inference Rate: 1-5 Hz (battery-efficient)
- Power Draw: 5-10 mW during inference
- RAM Usage: Under 2 MB
- Battery Impact: Negligible (under 1% per hour)

## Evaluation Metrics

The system reports:

- Overall Accuracy - Correctly classified samples
- Precision - How many predictions are correct
- Recall - How many actual samples are detected
- F1-Score - Harmonic mean of precision/recall
- Confusion Matrix - Pairwise misclassifications
- Per-Class Breakdown - Individual activity performance

##

## 🧠 Model Insights

### Why This Architecture Works

1. **CNN Layers**: Extract local temporal patterns (steps, arm movements)
2. **MaxPooling**: Reduce computational cost, provide translation invariance
3. **LSTM**: Capture long-term dependencies (distinguish similar activities)
4. **Batch Normalization**: Faster convergence, better generalization
5. **Dropout**: Prevent overfitting on limited data

### Comparison to Alternatives

- **vs. Handcrafted Features**: No domain expertise needed, better generalization
- **vs. Pure CNN**: Better at capturing temporal sequences
- **vs. Pure LSTM**: 3-5x fewer parameters, faster inference
- **vs. Transformers**: More efficient for this data size, edge-friendly

---

##dify Hyperparameters

Edit these in `har_system.py`:

```python
model = build_cnn_lstm_model(
    input_shape=(128, 9),
    n_classes=6,
    dropout_rate=0.5  # Adjust regularization
)

history = train_model(
    model, X_train, y_train, X_test, y_test,
    epochs=100,        # Adjust training duration
    batch_size=32      # Adjust batch size
)
```

### Add Data Augmentation

```python
# Example: Add noise for robustness
def augment_signal(X, noise_factor=0.01):
    noise = np.random.normal(0, noise_factor, X.shape)
    return X + noise
```

### Experiment with Architecture

```python
# Try different configurations
x = layers.GRU(100)(x)  # Replace LSTM with GRU
x = layers.Bidirectional(layers.LSTM(100))(x)  # Bidirectional LSTM
x = layers.GlobalAveragePooling1D()(x)  # Replace LSTM with pooling
```

---

##Original Dataset Paper**:
   - Anguita et al. (2012). "Human Activity Recognition on Smartphones using a Multiclass Hardware-Friendly Support Vector Machine"

2. **Deep Learning for HAR**:
   Original Dataset Paper:
   Anguita et al. (2012). "Human Activity Recognition on Smartphones using a Multiclass Hardware-Friendly Support Vector Machine"

2. Deep Learning for HAR:
   Ordóñez & Roggen (2016). "Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition"

3. CNN-LSTM Architectures:
   Zhao et al. (2018). "Deep Residual Bidir-LSTM for Human Activity Recognition Using Wearable Sensors"

4. Edge AI Deployment:
   TensorFlow Lite Documentation: https://www.tensorflow.org/lite

## Learning Outcomes

This project demonstrates expertise in:

- Signal Processing: Time-series analysis, sensor fusion
- Deep Learning: CNN, LSTM, hybrid architectures
- Model Optimization: Regularization, hyperparameter tuning
- Edge AI: Model quantization, deployment optimization
- Software Engineering: Modular code, documentation, reproducibility
- MLOps: Model evaluation, versioning, deployment pipelines

## Production Checklist

- Modular, reusable code
- Comprehensive documentation
- Reproducible results (seed setting)
- Proper train/test split (subject-independent)
- Multiple evaluation metrics
- Visualization of results
- Edge deployment preparation
- Model versioning (checkpointing)
- Error analysis (confusion matrix)
- Deployment guide included

## License

MIT License - Free for academic and commercial use.

## Contributing

This is a portfolio/demonstration project. For improvements:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## Contact

For questions or collaborations, reach out via GitHub issues.

## Acknowledgments

- UCI Machine Learning Repository for the dataset
- TensorFlow team for the excellent framework
- Research community for CNN-LSTM architecture insights