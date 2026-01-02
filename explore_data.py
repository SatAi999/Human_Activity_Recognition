"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Data Exploration and Visualization Tool
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Visualize raw sensor signals and understand the dataset before training.
This script helps you understand what the model is learning from.

Run this BEFORE training to explore the data!
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class HARDataExplorer:
    """Explore and visualize UCI HAR dataset."""
    
    def __init__(self, data_dir='UCI HAR Dataset'):
        self.data_dir = Path(data_dir)
        self.activity_labels = {
            1: 'WALKING',
            2: 'WALKING_UPSTAIRS', 
            3: 'WALKING_DOWNSTAIRS',
            4: 'SITTING',
            5: 'STANDING',
            6: 'LAYING'
        }
        self.colors = sns.color_palette("husl", 6)
        
    def load_sample_signals(self, subset='train', n_samples=5):
        """Load a few sample signals for visualization."""
        signals = {}
        signal_names = [
            'body_acc_x', 'body_acc_y', 'body_acc_z',
            'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
            'total_acc_x', 'total_acc_y', 'total_acc_z'
        ]
        
        for signal_name in signal_names:
            filename = self.data_dir / subset / 'Inertial Signals' / f"{signal_name}_{subset}.txt"
            data = np.loadtxt(filename)
            signals[signal_name] = data[:n_samples]
        
        # Load labels
        label_file = self.data_dir / subset / f"y_{subset}.txt"
        labels = np.loadtxt(label_file, dtype=int)[:n_samples]
        
        return signals, labels
    
    def plot_signal_comparison(self, save_path='signal_comparison.png'):
        """
        Plot sample signals from each activity class for comparison.
        """
        print("📊 Generating signal comparison plot...")
        
        # Load all training data
        signals = {}
        for signal in ['body_acc_x', 'body_gyro_x']:
            filename = self.data_dir / 'train' / 'Inertial Signals' / f"{signal}_train.txt"
            signals[signal] = np.loadtxt(filename)
        
        labels = np.loadtxt(self.data_dir / 'train' / 'y_train.txt', dtype=int)
        
        # Create figure
        fig, axes = plt.subplots(6, 2, figsize=(16, 12))
        fig.suptitle('Signal Patterns Across Activities', fontsize=18, fontweight='bold', y=0.995)
        
        time = np.arange(128) / 50  # Convert to seconds (50 Hz sampling)
        
        for activity_id, activity_name in self.activity_labels.items():
            row = activity_id - 1
            
            # Find first sample of this activity
            idx = np.where(labels == activity_id)[0][0]
            
            # Plot accelerometer
            axes[row, 0].plot(time, signals['body_acc_x'][idx], 
                            color=self.colors[row], linewidth=1.5, alpha=0.8)
            axes[row, 0].set_ylabel(activity_name, fontweight='bold', fontsize=11)
            axes[row, 0].grid(True, alpha=0.3)
            
            if row == 0:
                axes[row, 0].set_title('Body Accelerometer (X-axis)', fontweight='bold', fontsize=12)
            if row == 5:
                axes[row, 0].set_xlabel('Time (seconds)', fontsize=10)
            
            # Plot gyroscope
            axes[row, 1].plot(time, signals['body_gyro_x'][idx], 
                            color=self.colors[row], linewidth=1.5, alpha=0.8)
            axes[row, 1].grid(True, alpha=0.3)
            
            if row == 0:
                axes[row, 1].set_title('Gyroscope (X-axis)', fontweight='bold', fontsize=12)
            if row == 5:
                axes[row, 1].set_xlabel('Time (seconds)', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.show()
    
    def plot_multi_channel_sample(self, activity_id=1, sample_idx=0, save_path='multichannel_view.png'):
        """
        Plot all 9 channels for a single activity sample.
        """
        print(f"📊 Generating multi-channel view for {self.activity_labels[activity_id]}...")
        
        signal_names = [
            'body_acc_x', 'body_acc_y', 'body_acc_z',
            'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
            'total_acc_x', 'total_acc_y', 'total_acc_z'
        ]
        
        # Load all signals
        signals = []
        for signal_name in signal_names:
            filename = self.data_dir / 'train' / 'Inertial Signals' / f"{signal_name}_train.txt"
            data = np.loadtxt(filename)
            
            # Find sample of this activity
            labels = np.loadtxt(self.data_dir / 'train' / 'y_train.txt', dtype=int)
            activity_indices = np.where(labels == activity_id)[0]
            signals.append(data[activity_indices[sample_idx]])
        
        # Create plot
        fig, axes = plt.subplots(3, 3, figsize=(16, 10))
        fig.suptitle(f'9-Channel Sensor View: {self.activity_labels[activity_id]}', 
                    fontsize=16, fontweight='bold')
        
        time = np.arange(128) / 50
        
        for idx, (signal_data, signal_name) in enumerate(zip(signals, signal_names)):
            row, col = idx // 3, idx % 3
            ax = axes[row, col]
            
            ax.plot(time, signal_data, linewidth=1.5, color=self.colors[idx % 6])
            ax.set_title(signal_name.replace('_', ' ').title(), fontweight='bold')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Amplitude')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.show()
    
    def plot_class_distribution(self, save_path='class_distribution.png'):
        """Plot training vs test class distribution."""
        print("📊 Generating class distribution plot...")
        
        y_train = np.loadtxt(self.data_dir / 'train' / 'y_train.txt', dtype=int)
        y_test = np.loadtxt(self.data_dir / 'test' / 'y_test.txt', dtype=int)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Class Distribution', fontsize=16, fontweight='bold')
        
        # Training set
        train_counts = [np.sum(y_train == i) for i in range(1, 7)]
        ax1.bar(range(6), train_counts, color=self.colors, alpha=0.8, edgecolor='black')
        ax1.set_xticks(range(6))
        ax1.set_xticklabels([self.activity_labels[i] for i in range(1, 7)], rotation=45, ha='right')
        ax1.set_ylabel('Sample Count', fontsize=12)
        ax1.set_title('Training Set (7,352 samples)', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add count labels
        for i, count in enumerate(train_counts):
            ax1.text(i, count + 20, str(count), ha='center', fontweight='bold')
        
        # Test set
        test_counts = [np.sum(y_test == i) for i in range(1, 7)]
        ax2.bar(range(6), test_counts, color=self.colors, alpha=0.8, edgecolor='black')
        ax2.set_xticks(range(6))
        ax2.set_xticklabels([self.activity_labels[i] for i in range(1, 7)], rotation=45, ha='right')
        ax2.set_ylabel('Sample Count', fontsize=12)
        ax2.set_title('Test Set (2,947 samples)', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add count labels
        for i, count in enumerate(test_counts):
            ax2.text(i, count + 10, str(count), ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.show()
    
    def plot_signal_statistics(self, save_path='signal_statistics.png'):
        """Plot mean and std for each signal across all activities."""
        print("📊 Generating signal statistics plot...")
        
        signal_names = [
            'body_acc_x', 'body_acc_y', 'body_acc_z',
            'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
            'total_acc_x', 'total_acc_y', 'total_acc_z'
        ]
        
        stats = {activity: {'mean': [], 'std': []} for activity in self.activity_labels.values()}
        
        labels = np.loadtxt(self.data_dir / 'train' / 'y_train.txt', dtype=int)
        
        for signal_name in signal_names:
            filename = self.data_dir / 'train' / 'Inertial Signals' / f"{signal_name}_train.txt"
            data = np.loadtxt(filename)
            
            for activity_id, activity_name in self.activity_labels.items():
                activity_data = data[labels == activity_id]
                stats[activity_name]['mean'].append(np.mean(activity_data))
                stats[activity_name]['std'].append(np.std(activity_data))
        
        # Create heatmap
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Signal Statistics by Activity', fontsize=16, fontweight='bold')
        
        mean_matrix = np.array([stats[act]['mean'] for act in self.activity_labels.values()])
        std_matrix = np.array([stats[act]['std'] for act in self.activity_labels.values()])
        
        # Mean heatmap
        sns.heatmap(mean_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                   xticklabels=signal_names, yticklabels=self.activity_labels.values(),
                   cbar_kws={'label': 'Mean Value'}, ax=ax1)
        ax1.set_title('Mean Signal Values', fontweight='bold', fontsize=12)
        ax1.set_xlabel('Sensor Channel')
        
        # Std heatmap
        sns.heatmap(std_matrix, annot=True, fmt='.2f', cmap='YlOrRd',
                   xticklabels=signal_names, yticklabels=self.activity_labels.values(),
                   cbar_kws={'label': 'Std Deviation'}, ax=ax2)
        ax2.set_title('Signal Variability', fontweight='bold', fontsize=12)
        ax2.set_xlabel('Sensor Channel')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.show()
    
    def generate_all_visualizations(self):
        """Generate complete exploratory data analysis."""
        print("\n" + "=" * 80)
        print("🔍 EXPLORATORY DATA ANALYSIS")
        print("=" * 80 + "\n")
        
        self.plot_class_distribution()
        self.plot_signal_comparison()
        self.plot_multi_channel_sample(activity_id=1)  # Walking
        self.plot_multi_channel_sample(activity_id=6)  # Laying
        self.plot_signal_statistics()
        
        print("\n" + "=" * 80)
        print("✓ All visualizations generated!")
        print("=" * 80)
        print("\n🔍 Key Insights:")
        print("   • Dynamic activities (WALKING*) show high variance in accelerometer")
        print("   • Static activities (SITTING/STANDING) have low signal variance")
        print("   • Gyroscope captures rotational movements effectively")
        print("   • Total acceleration includes gravity component")
        print("=" * 80 + "\n")


def main():
    """Run exploratory data analysis."""
    explorer = HARDataExplorer('UCI HAR Dataset')
    explorer.generate_all_visualizations()
    
    print("💡 Next Steps:")
    print("   1. Review the generated visualizations")
    print("   2. Understand what patterns the CNN-LSTM will learn")
    print("   3. Run: python har_system.py")
    print("\n")


if __name__ == "__main__":
    main()
