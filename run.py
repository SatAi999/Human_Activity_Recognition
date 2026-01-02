"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Human Activity Recognition - Master Control Script
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Interactive menu for running different components of the HAR system.

Usage: python run.py

This script provides a user-friendly interface to:
- Explore the dataset
- Train the model
- Analyze results
- Export for deployment
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import sys
from pathlib import Path


def print_header():
    """Print welcome banner."""
    print("\n" + "=" * 80)
    print("""
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║                                                                           ║
    ║              🏃 HUMAN ACTIVITY RECOGNITION SYSTEM 🏃                      ║
    ║                                                                           ║
    ║                    Production-Grade Edge AI Solution                      ║
    ║                                                                           ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    """)
    print("=" * 80)


def check_environment():
    """Check if dependencies are installed."""
    print("\n🔍 Checking environment...")
    
    required = {
        'tensorflow': 'TensorFlow',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'sklearn': 'Scikit-learn'
    }
    
    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} (missing)")
            missing.append(name)
    
    if missing:
        print(f"\n❌ Missing dependencies: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("✓ All dependencies installed!")
    return True


def check_dataset():
    """Check if dataset is available."""
    dataset_path = Path('UCI HAR Dataset')
    
    if dataset_path.exists():
        print(f"✓ Dataset found at: {dataset_path.absolute()}")
        return True
    else:
        print(f"✗ Dataset not found at: {dataset_path.absolute()}")
        
        # Check if zip exists
        zip_path = Path('UCI HAR Dataset.zip')
        if zip_path.exists():
            print(f"Found dataset zip file: {zip_path}")
            print("The main script will extract it automatically.")
            return True
        else:
            print("\n❌ Dataset not found!")
            print("Please download UCI HAR Dataset and place it in this directory.")
            return False


def check_trained_model():
    """Check if trained model exists."""
    model_path = Path('best_har_model.h5')
    
    if model_path.exists():
        print(f"✓ Trained model found: {model_path}")
        return True
    else:
        print(f"✗ No trained model found")
        return False


def print_menu():
    """Print main menu."""
    print("\n" + "─" * 80)
    print("MAIN MENU")
    print("─" * 80)
    print("""
    1. 📊 Explore Dataset (Visualize raw signals and statistics)
    2. 🏋️  Train Model (Complete training pipeline)
    3. 🔬 Analyze Model (Advanced performance analysis)
    4. 📦 Export for Deployment (Generate TFLite models)
    5. 🚀 Run Everything (Full pipeline: explore → train → analyze)
    
    6. 📚 View Documentation
    7. 🔍 System Status
    
    0. ❌ Exit
    """)
    print("─" * 80)


def run_exploration():
    """Run data exploration script."""
    print("\n" + "=" * 80)
    print("📊 RUNNING DATA EXPLORATION")
    print("=" * 80 + "\n")
    
    try:
        import explore_data
        explore_data.main()
    except Exception as e:
        print(f"\n❌ Error during exploration: {e}")
        print("Please check that explore_data.py exists and the dataset is available.")


def run_training():
    """Run training script."""
    print("\n" + "=" * 80)
    print("🏋️ RUNNING MODEL TRAINING")
    print("=" * 80 + "\n")
    
    try:
        import har_system
        har_system.main()
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        print("Please check that har_system.py exists and all dependencies are installed.")


def run_analysis():
    """Run model analysis script."""
    print("\n" + "=" * 80)
    print("🔬 RUNNING MODEL ANALYSIS")
    print("=" * 80 + "\n")
    
    if not check_trained_model():
        print("\n⚠️  No trained model found!")
        print("Please run option 2 (Train Model) first.")
        return
    
    try:
        import analyze_model
        analyze_model.main()
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        print("Please check that analyze_model.py exists and the model is trained.")


def export_deployment():
    """Export model for deployment."""
    print("\n" + "=" * 80)
    print("📦 EXPORTING FOR DEPLOYMENT")
    print("=" * 80 + "\n")
    
    if not check_trained_model():
        print("\n⚠️  No trained model found!")
        print("Please run option 2 (Train Model) first.")
        return
    
    try:
        import tensorflow as tf
        from tensorflow import keras
        
        model = keras.models.load_model('best_har_model.h5')
        
        # Create deployment directory
        os.makedirs('edge_deployment', exist_ok=True)
        
        print("Converting to TensorFlow Lite...")
        
        # FP32
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        
        tflite_path = 'edge_deployment/har_model_fp32.tflite'
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"✓ Saved FP32 model: {tflite_path} ({len(tflite_model)/1024:.1f} KB)")
        
        # INT8
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_quantized = converter.convert()
        
        tflite_quant_path = 'edge_deployment/har_model_int8.tflite'
        with open(tflite_quant_path, 'wb') as f:
            f.write(tflite_quantized)
        
        print(f"✓ Saved INT8 model: {tflite_quant_path} ({len(tflite_quantized)/1024:.1f} KB)")
        
        # Save Keras model
        model.save('edge_deployment/har_model.h5')
        print(f"✓ Saved Keras model: edge_deployment/har_model.h5")
        
        print("\n✅ Deployment package ready in: edge_deployment/")
        
    except Exception as e:
        print(f"\n❌ Error during export: {e}")


def run_everything():
    """Run complete pipeline."""
    print("\n" + "=" * 80)
    print("🚀 RUNNING COMPLETE PIPELINE")
    print("=" * 80 + "\n")
    
    print("Step 1/3: Data Exploration")
    run_exploration()
    
    input("\n⏸️  Press Enter to continue to training...")
    
    print("\nStep 2/3: Model Training")
    run_training()
    
    input("\n⏸️  Press Enter to continue to analysis...")
    
    print("\nStep 3/3: Model Analysis")
    run_analysis()
    
    print("\n" + "=" * 80)
    print("✅ COMPLETE PIPELINE FINISHED!")
    print("=" * 80)


def view_documentation():
    """Display documentation info."""
    print("\n" + "=" * 80)
    print("📚 DOCUMENTATION")
    print("=" * 80)
    print("""
Available Documentation Files:

1. README.md - Complete project overview, architecture, and usage
2. PROJECT_GUIDE.md - Detailed execution guide and troubleshooting
3. DEPLOYMENT_GUIDE.txt - Edge deployment instructions (after training)

Quick Reference:

📊 Dataset: UCI HAR Dataset
   - 10,299 samples (7,352 train / 2,947 test)
   - 6 activities: Walking, Walking Upstairs/Downstairs, Sitting, Standing, Laying
   - 9 sensor channels: 3-axis accelerometer + gyroscope + total acceleration

🧠 Model: Hybrid CNN-LSTM
   - ~450K parameters
   - Target accuracy: >90%
   - Edge-deployable: <500 KB

🚀 Expected Results:
   - Test Accuracy: 92-94%
   - Training Time: 10-15 min (CPU)
   - Inference: <10ms per sample

For detailed information, open README.md in your editor.
    """)
    print("=" * 80)


def system_status():
    """Display system status."""
    print("\n" + "=" * 80)
    print("🔍 SYSTEM STATUS")
    print("=" * 80 + "\n")
    
    # Check Python version
    print(f"Python Version: {sys.version.split()[0]}")
    
    # Check TensorFlow
    try:
        import tensorflow as tf
        print(f"TensorFlow Version: {tf.__version__}")
        print(f"GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    except ImportError:
        print("TensorFlow: Not installed")
    
    print()
    
    # Check files
    files_status = {
        'har_system.py': 'Main training script',
        'explore_data.py': 'Data exploration tool',
        'analyze_model.py': 'Model analysis tool',
        'requirements.txt': 'Dependencies list',
        'README.md': 'Documentation',
        'UCI HAR Dataset/': 'Dataset directory',
        'best_har_model.h5': 'Trained model (optional)'
    }
    
    print("📁 Project Files:")
    for file, description in files_status.items():
        exists = Path(file).exists()
        status = "✓" if exists else "✗"
        print(f"  {status} {file:<25} - {description}")
    
    print()
    
    # Recommendations
    print("💡 Recommendations:")
    
    if not Path('UCI HAR Dataset').exists():
        print("  ⚠️  Dataset missing - run option 1 or place dataset in project folder")
    
    if not Path('best_har_model.h5').exists():
        print("  ⚠️  No trained model - run option 2 to train")
    else:
        print("  ✓ Ready for analysis and deployment")
    
    print("\n" + "=" * 80)


def main():
    """Main menu loop."""
    print_header()
    
    while True:
        print_menu()
        
        try:
            choice = input("Enter your choice (0-7): ").strip()
            
            if choice == '1':
                if not check_environment() or not check_dataset():
                    input("\nPress Enter to return to menu...")
                    continue
                run_exploration()
                input("\nPress Enter to return to menu...")
                
            elif choice == '2':
                if not check_environment() or not check_dataset():
                    input("\nPress Enter to return to menu...")
                    continue
                run_training()
                input("\nPress Enter to return to menu...")
                
            elif choice == '3':
                if not check_environment():
                    input("\nPress Enter to return to menu...")
                    continue
                run_analysis()
                input("\nPress Enter to return to menu...")
                
            elif choice == '4':
                export_deployment()
                input("\nPress Enter to return to menu...")
                
            elif choice == '5':
                if not check_environment() or not check_dataset():
                    input("\nPress Enter to return to menu...")
                    continue
                run_everything()
                input("\nPress Enter to return to menu...")
                
            elif choice == '6':
                view_documentation()
                input("\nPress Enter to return to menu...")
                
            elif choice == '7':
                system_status()
                input("\nPress Enter to return to menu...")
                
            elif choice == '0':
                print("\n" + "=" * 80)
                print("Thank you for using HAR System!")
                print("=" * 80 + "\n")
                break
                
            else:
                print("\n❌ Invalid choice. Please enter a number between 0-7.")
                input("Press Enter to continue...")
                
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
            print("=" * 80 + "\n")
            break
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            input("Press Enter to continue...")


if __name__ == "__main__":
    main()
