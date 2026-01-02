"""
Human Activity Recognition - Interactive Streamlit App
A professional web interface for real-time activity classification
"""

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import os

# Page configuration
st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .activity-label {
        font-size: 1.5rem;
        font-weight: bold;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .prediction-confidence {
        font-size: 1.2rem;
        text-align: center;
        color: #555;
    }
    </style>
""", unsafe_allow_html=True)

# Activity labels
ACTIVITIES = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING']
ACTIVITY_COLORS = {
    'WALKING': '#2ecc71',
    'WALKING_UPSTAIRS': '#3498db',
    'WALKING_DOWNSTAIRS': '#9b59b6',
    'SITTING': '#e74c3c',
    'STANDING': '#f39c12',
    'LAYING': '#1abc9c'
}

@st.cache_resource
def load_model():
    """Load the trained HAR model"""
    try:
        model_path = Path("best_har_model.h5")
        if model_path.exists():
            model = tf.keras.models.load_model(str(model_path))
            return model, None
        else:
            return None, "Model file not found. Please run har_system.py first."
    except Exception as e:
        return None, f"Error loading model: {str(e)}"

@st.cache_data
def load_test_data():
    """Load test data for demo predictions"""
    try:
        dataset_path = Path("UCI HAR Dataset")
        
        # Load test signals
        test_path = dataset_path / "test" / "Inertial Signals"
        
        signals = []
        signal_names = [
            'body_acc_x', 'body_acc_y', 'body_acc_z',
            'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
            'total_acc_x', 'total_acc_y', 'total_acc_z'
        ]
        
        for signal_name in signal_names:
            filename = test_path / f"{signal_name}_test.txt"
            data = np.loadtxt(filename)
            signals.append(data)
        
        X_test = np.dstack(signals)
        
        # Load labels
        y_test = np.loadtxt(dataset_path / "test" / "y_test.txt", dtype=int) - 1
        
        # Normalize per-channel
        for i in range(X_test.shape[2]):
            mean = X_test[:, :, i].mean()
            std = X_test[:, :, i].std()
            X_test[:, :, i] = (X_test[:, :, i] - mean) / std
        
        return X_test, y_test, None
    except Exception as e:
        return None, None, f"Error loading test data: {str(e)}"

def plot_signal(signal_data, channel_names):
    """Plot multi-channel sensor signals"""
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    fig.suptitle('9-Channel Sensor Signals (128 timesteps)', fontsize=16, fontweight='bold')
    
    for idx, ax in enumerate(axes.flat):
        if idx < len(channel_names):
            ax.plot(signal_data[:, idx], linewidth=1.5, color=plt.cm.tab10(idx))
            ax.set_title(channel_names[idx], fontsize=10, fontweight='bold')
            ax.set_xlabel('Timestep')
            ax.set_ylabel('Normalized Value')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, len(signal_data))
    
    plt.tight_layout()
    return fig

def plot_prediction_bars(predictions, true_label=None):
    """Plot prediction probabilities as horizontal bars"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    y_pos = np.arange(len(ACTIVITIES))
    colors = [ACTIVITY_COLORS[act] for act in ACTIVITIES]
    
    bars = ax.barh(y_pos, predictions * 100, color=colors, alpha=0.7)
    
    # Highlight true label if provided
    if true_label is not None:
        bars[true_label].set_alpha(1.0)
        bars[true_label].set_edgecolor('black')
        bars[true_label].set_linewidth(2)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ACTIVITIES, fontsize=11, fontweight='bold')
    ax.set_xlabel('Confidence (%)', fontsize=12, fontweight='bold')
    ax.set_title('Activity Prediction Confidence', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 100)
    
    # Add percentage labels
    for i, (bar, prob) in enumerate(zip(bars, predictions)):
        width = bar.get_width()
        label_x_pos = width + 2
        ax.text(label_x_pos, bar.get_y() + bar.get_height()/2, 
                f'{prob*100:.1f}%', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    return fig

def main():
    # Header
    st.markdown('<div class="main-header">Human Activity Recognition System</div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Real-time activity classification using smartphone sensors</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page", 
                            ["🏠 Home", "🔮 Live Prediction", "📊 Model Performance", "ℹ️ About"])
    
    # Load model
    model, model_error = load_model()
    
    if model_error:
        st.error(f"⚠️ {model_error}")
        st.info("Please run `python har_system.py` to train the model first.")
        return
    
    # ============================================
    # HOME PAGE
    # ============================================
    if page == "🏠 Home":
        st.header("Welcome to the HAR System")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Test Accuracy", "93.28%", "3.28% above target")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Model Size (INT8)", "230 KB", "-70.7% vs FP32")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Parameters", "196,898", "Edge-ready")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Activities overview
        st.subheader("Recognized Activities")
        
        cols = st.columns(3)
        for idx, activity in enumerate(ACTIVITIES):
            with cols[idx % 3]:
                color = ACTIVITY_COLORS[activity]
                st.markdown(f"""
                    <div style="background-color: {color}; color: white; padding: 1rem; 
                                border-radius: 0.5rem; text-align: center; margin: 0.5rem 0;">
                        <strong>{activity.replace('_', ' ')}</strong>
                    </div>
                """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Key features
        st.subheader("Key Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Technical Highlights:**
            - Hybrid CNN-LSTM architecture
            - 9-channel sensor fusion (accelerometer + gyroscope)
            - Real-time inference (< 10ms)
            - Subject-independent generalization
            - TensorFlow Lite optimized
            """)
        
        with col2:
            st.markdown("""
            **Performance Metrics:**
            - 93.28% overall accuracy
            - 93.49% macro F1-score
            - 100% accuracy on LAYING activity
            - 99.6% recall on WALKING
            - Ready for production deployment
            """)
        
        st.markdown("---")
        
        # Model architecture
        st.subheader("Model Architecture")
        st.code("""
Input (128, 9) - Raw sensor signals
    ↓
Conv1D (64 filters, kernel=5) + BatchNorm + MaxPool
    ↓
Conv1D (128 filters, kernel=5) + BatchNorm + MaxPool
    ↓
Conv1D (128 filters, kernel=3) + BatchNorm
    ↓
LSTM (100 units) + Dropout (0.5)
    ↓
Dense (100, ReLU) + Dropout
    ↓
Dense (6, Softmax)
    ↓
Output: Activity Probabilities
        """, language="text")
        
        st.info("👈 Navigate to **Live Prediction** to try the model with real test samples!")
    
    # ============================================
    # LIVE PREDICTION PAGE
    # ============================================
    elif page == "🔮 Live Prediction":
        st.header("Live Activity Prediction")
        
        # Load test data
        X_test, y_test, data_error = load_test_data()
        
        if data_error:
            st.error(f"⚠️ {data_error}")
            return
        
        st.markdown("Select a test sample to see the model's prediction:")
        
        # Sample selector
        col1, col2 = st.columns([3, 1])
        
        with col1:
            sample_idx = st.slider("Test Sample Index", 0, len(X_test) - 1, 0)
        
        with col2:
            if st.button("🎲 Random Sample", use_container_width=True):
                sample_idx = np.random.randint(0, len(X_test))
                st.rerun()
        
        # Get sample and prediction
        sample = X_test[sample_idx:sample_idx+1]
        true_label = y_test[sample_idx]
        
        # Make prediction
        with st.spinner("Classifying activity..."):
            predictions = model.predict(sample, verbose=0)[0]
            predicted_label = np.argmax(predictions)
        
        # Display results
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("True Activity")
            true_activity = ACTIVITIES[true_label]
            true_color = ACTIVITY_COLORS[true_activity]
            st.markdown(f"""
                <div class="activity-label" style="background-color: {true_color}; color: white;">
                    {true_activity.replace('_', ' ')}
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.subheader("Predicted Activity")
            pred_activity = ACTIVITIES[predicted_label]
            pred_color = ACTIVITY_COLORS[pred_activity]
            confidence = predictions[predicted_label] * 100
            
            st.markdown(f"""
                <div class="activity-label" style="background-color: {pred_color}; color: white;">
                    {pred_activity.replace('_', ' ')}
                </div>
                <div class="prediction-confidence">
                    Confidence: {confidence:.2f}%
                </div>
            """, unsafe_allow_html=True)
        
        # Prediction result
        if predicted_label == true_label:
            st.success("✅ **Correct Prediction!**")
        else:
            st.error("❌ **Incorrect Prediction**")
        
        st.markdown("---")
        
        # Visualizations
        tab1, tab2 = st.tabs(["📊 Prediction Confidence", "📈 Sensor Signals"])
        
        with tab1:
            st.subheader("Prediction Probabilities")
            fig = plot_prediction_bars(predictions, true_label)
            st.pyplot(fig)
            plt.close()
            
            # Detailed probabilities
            st.subheader("Detailed Predictions")
            prob_df = pd.DataFrame({
                'Activity': ACTIVITIES,
                'Probability': [f"{p*100:.2f}%" for p in predictions],
                'Confidence': predictions
            }).sort_values('Confidence', ascending=False)
            
            st.dataframe(prob_df[['Activity', 'Probability']], hide_index=True, use_container_width=True)
        
        with tab2:
            st.subheader("9-Channel Sensor Data")
            channel_names = [
                'Body Acc X', 'Body Acc Y', 'Body Acc Z',
                'Body Gyro X', 'Body Gyro Y', 'Body Gyro Z',
                'Total Acc X', 'Total Acc Y', 'Total Acc Z'
            ]
            
            fig = plot_signal(sample[0], channel_names)
            st.pyplot(fig)
            plt.close()
            
            st.caption("Each subplot shows normalized sensor readings over 128 timesteps (2.56 seconds at 50 Hz)")
    
    # ============================================
    # MODEL PERFORMANCE PAGE
    # ============================================
    elif page == "📊 Model Performance":
        st.header("Model Performance Analysis")
        
        # Overall metrics
        st.subheader("Overall Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", "93.28%")
        with col2:
            st.metric("Precision", "93.48%")
        with col3:
            st.metric("Recall", "93.54%")
        with col4:
            st.metric("F1-Score", "93.49%")
        
        st.markdown("---")
        
        # Per-class performance
        st.subheader("Per-Class Performance")
        
        performance_data = {
            'Activity': ['LAYING', 'WALKING', 'WALKING_DOWNSTAIRS', 'WALKING_UPSTAIRS', 'SITTING', 'STANDING'],
            'Precision (%)': [100.00, 100.00, 97.90, 99.35, 79.53, 84.09],
            'Recall (%)': [100.00, 99.60, 100.00, 98.09, 83.10, 80.45],
            'F1-Score (%)': [100.00, 99.80, 98.94, 98.72, 81.27, 82.23]
        }
        
        df = pd.DataFrame(performance_data)
        
        st.dataframe(df, hide_index=True, use_container_width=True)
        
        # Visualize per-class performance
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(df['Activity']))
        width = 0.25
        
        bars1 = ax.bar(x - width, df['Precision (%)'], width, label='Precision', alpha=0.8, color='#3498db')
        bars2 = ax.bar(x, df['Recall (%)'], width, label='Recall', alpha=0.8, color='#2ecc71')
        bars3 = ax.bar(x + width, df['F1-Score (%)'], width, label='F1-Score', alpha=0.8, color='#e74c3c')
        
        ax.set_xlabel('Activity', fontsize=12, fontweight='bold')
        ax.set_ylabel('Performance (%)', fontsize=12, fontweight='bold')
        ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df['Activity'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 105)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        st.markdown("---")
        
        # Training visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Training History")
            if Path("training_curves.png").exists():
                st.image("training_curves.png", use_container_width=True)
            else:
                st.warning("Training curves not found. Run har_system.py to generate.")
        
        with col2:
            st.subheader("Confusion Matrix")
            if Path("confusion_matrix.png").exists():
                st.image("confusion_matrix.png", use_container_width=True)
            else:
                st.warning("Confusion matrix not found. Run har_system.py to generate.")
        
        st.markdown("---")
        
        # Model specifications
        st.subheader("Model Specifications")
        
        specs_col1, specs_col2 = st.columns(2)
        
        with specs_col1:
            st.markdown("""
            **Architecture Details:**
            - Type: Hybrid CNN-LSTM
            - Input Shape: (128, 9)
            - Conv Layers: 3
            - LSTM Units: 100
            - Dense Layers: 2
            - Output Classes: 6
            """)
        
        with specs_col2:
            st.markdown("""
            **Model Statistics:**
            - Total Parameters: 196,898
            - Trainable Parameters: 196,258
            - Training Time: ~3 minutes
            - Epochs: 24 (early stopping)
            - Model Size (FP32): 785 KB
            - Model Size (INT8): 230 KB
            """)
        
        st.markdown("---")
        
        # Insights
        st.subheader("Key Insights")
        
        st.markdown("""
        **Strengths:**
        - Perfect performance on LAYING activity (100% accuracy)
        - Excellent recall on dynamic activities (WALKING variants > 98%)
        - Strong overall performance across all classes
        
        **Observations:**
        - SITTING and STANDING have lower performance (80-83% recall)
        - This is expected as both are static activities with similar sensor patterns
        - All dynamic activities are well-separated with minimal confusion
        
        **Deployment Readiness:**
        - Model achieves 93.28% accuracy, exceeding 90% target
        - INT8 quantization reduces size by 70.7% (785 KB → 230 KB)
        - Suitable for mobile and edge device deployment
        - Inference time < 10ms on modern smartphones
        """)
    
    # ============================================
    # ABOUT PAGE
    # ============================================
    elif page == "ℹ️ About":
        st.header("About This Project")
        
        st.markdown("""
        ### Human Activity Recognition System
        
        This is a production-grade deep learning system that classifies human activities 
        using smartphone inertial sensor data (accelerometer and gyroscope).
        
        ### Dataset
        
        **UCI HAR Dataset** - Human Activity Recognition Using Smartphones
        - 30 subjects (ages 19-48)
        - 6 activities (3 dynamic, 3 static)
        - 10,299 sensor windows (2.56 seconds each)
        - 50 Hz sampling rate
        - Subject-independent train/test split
        
        ### Technology Stack
        
        - **Framework:** TensorFlow 2.x / Keras
        - **Architecture:** Hybrid CNN-LSTM
        - **Deployment:** TensorFlow Lite (FP32 + INT8)
        - **Visualization:** Matplotlib, Seaborn
        - **Web Interface:** Streamlit
        
        ### Model Architecture
        
        The system uses a hybrid CNN-LSTM architecture that combines:
        
        1. **Convolutional Layers** - Extract local patterns from sensor signals
        2. **LSTM Layer** - Capture temporal dependencies across time
        3. **Dense Layers** - Final classification with dropout regularization
        
        This architecture achieves superior performance compared to traditional 
        machine learning methods while maintaining edge-device compatibility.
        
        ### Performance
        
        - **Test Accuracy:** 93.28%
        - **Macro F1-Score:** 93.49%
        - **Model Size:** 230 KB (INT8 quantized)
        - **Parameters:** 196,898
        - **Inference Time:** < 10ms
        
        ### Use Cases
        
        - Fitness tracking applications
        - Healthcare monitoring
        - Elderly fall detection
        - Sports performance analysis
        - Context-aware mobile apps
        - Rehabilitation monitoring
        
        ### Project Structure
        
        ```
        Human_Activity_Recognition/
        ├── har_system.py          - Main training pipeline
        ├── app.py                 - This Streamlit app
        ├── explore_data.py        - Data visualization
        ├── analyze_model.py       - Model analysis
        ├── run.py                 - Interactive menu
        ├── best_har_model.h5      - Trained model
        └── edge_deployment/       - TFLite models
        ```
        
        ### Key Features
        
        - Raw signal processing (no manual feature engineering)
        - Subject-independent evaluation
        - Real-time inference capability
        - Edge deployment ready
        - Comprehensive evaluation metrics
        - Production-quality code
        
        ### References
        
        1. Anguita et al. (2012) - Original dataset paper
        2. Ordóñez & Roggen (2016) - Deep learning for HAR
        3. Zhao et al. (2018) - CNN-LSTM architectures
        
        ### License
        
        MIT License - Free for academic and commercial use
        
        ### Contact
        
        For questions or collaborations, please open an issue on GitHub.
        
        ---
        
        **Built with TensorFlow and Streamlit**
        
        Making AI accessible on every device.
        """)
        
        st.markdown("---")
        
        # Technical specs
        with st.expander("📋 Technical Specifications"):
            st.markdown("""
            **Data Preprocessing:**
            - Per-channel normalization (mean=0, std=1)
            - No feature engineering required
            - Direct raw signal processing
            
            **Training Configuration:**
            - Optimizer: Adam (lr=0.001)
            - Loss: Categorical Crossentropy
            - Batch Size: 32
            - Early Stopping: Patience 10
            - Learning Rate Reduction: Factor 0.5, Patience 5
            
            **Regularization:**
            - Dropout: 0.5 (LSTM and Dense layers)
            - Batch Normalization (Conv layers)
            - Early Stopping
            
            **Deployment:**
            - TensorFlow Lite conversion
            - INT8 post-training quantization
            - 70.7% size reduction (785 KB → 230 KB)
            - Compatible with Android/iOS/Raspberry Pi
            """)
        
        with st.expander("🎯 Design Decisions"):
            st.markdown("""
            **Why Hybrid CNN-LSTM?**
            - CNNs excel at local pattern extraction
            - LSTMs capture temporal dependencies
            - Combined approach beats pure CNN or LSTM
            - Better accuracy-efficiency trade-off
            
            **Why 9 Channels?**
            - Body accelerometer (3 axes)
            - Body gyroscope (3 axes)
            - Total accelerometer (3 axes)
            - Provides comprehensive motion information
            
            **Why 128 Timesteps?**
            - Represents 2.56 seconds at 50 Hz
            - Long enough to capture activity patterns
            - Short enough for real-time processing
            
            **Why INT8 Quantization?**
            - Reduces model size by 70%+
            - Minimal accuracy loss (<1%)
            - Enables deployment on resource-constrained devices
            - Faster inference on edge devices
            """)

if __name__ == "__main__":
    main()
