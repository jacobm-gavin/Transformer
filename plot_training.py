import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

def plot_training_results(log_file_path):
    """
    Plot training results from a JSON log file.
    """
    with open(log_file_path, 'r') as f:
        data = json.load(f)
    
    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Training Results - Started: {data["start_time"]}', fontsize=16)
    
    # Plot 1: Epoch Loss
    epochs = [epoch['epoch'] for epoch in data['epochs']]
    avg_losses = [epoch['avg_loss'] for epoch in data['epochs']]
    
    ax1.plot(epochs, avg_losses, 'b-o', linewidth=2, markersize=6)
    ax1.set_title('Average Loss per Epoch')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')  # Log scale often better for loss
    
    # Plot 2: Batch-wise Loss (for first few epochs to avoid clutter)
    batch_data = pd.DataFrame(data['batch_losses'])
    first_3_epochs = batch_data[batch_data['epoch'] <= 3]
    
    for epoch in first_3_epochs['epoch'].unique():
        epoch_batches = first_3_epochs[first_3_epochs['epoch'] == epoch]
        ax2.plot(epoch_batches['batch'], epoch_batches['loss'], 
                alpha=0.7, label=f'Epoch {epoch}')
    
    ax2.set_title('Batch-wise Loss (First 3 Epochs)')
    ax2.set_xlabel('Batch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training Duration per Epoch
    durations = [epoch['duration'] for epoch in data['epochs']]
    ax3.bar(epochs, durations, color='green', alpha=0.7)
    ax3.set_title('Training Time per Epoch')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Duration (seconds)')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Loss Improvement
    loss_improvements = []
    for i in range(1, len(avg_losses)):
        improvement = avg_losses[i-1] - avg_losses[i]
        loss_improvements.append(improvement)
    
    colors = ['red' if x < 0 else 'green' for x in loss_improvements]
    ax4.bar(epochs[1:], loss_improvements, color=colors, alpha=0.7)
    ax4.set_title('Loss Change Between Epochs')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Loss Improvement')
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    output_path = log_file_path.replace('.json', '_plots.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"📊 Plots saved to: {output_path}")
    
    # Show statistics
    print(f"\n📈 Training Statistics:")
    print(f"   Total Epochs: {len(epochs)}")
    print(f"   Final Loss: {avg_losses[-1]:.4f}")
    print(f"   Best Loss: {min(avg_losses):.4f}")
    print(f"   Total Training Time: {sum(durations):.1f}s ({sum(durations)/60:.1f} min)")
    print(f"   Average Epoch Time: {np.mean(durations):.1f}s")
    
    plt.show()
    return fig

def compare_training_runs(log_dir='logs'):
    """
    Compare multiple training runs.
    """
    log_files = list(Path(log_dir).glob('training_*.json'))
    
    if len(log_files) < 2:
        print("Need at least 2 training log files to compare")
        return
    
    plt.figure(figsize=(12, 8))
    
    for log_file in log_files[:5]:  # Compare up to 5 runs
        with open(log_file, 'r') as f:
            data = json.load(f)
        
        epochs = [epoch['epoch'] for epoch in data['epochs']]
        avg_losses = [epoch['avg_loss'] for epoch in data['epochs']]
        
        run_name = log_file.stem.replace('training_', '')
        plt.plot(epochs, avg_losses, '-o', label=run_name, linewidth=2, markersize=4)
    
    plt.title('Training Runs Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    comparison_path = f"{log_dir}/training_comparison.png"
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    print(f"📊 Comparison plot saved to: {comparison_path}")
    plt.show()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        log_file = sys.argv[1]
        plot_training_results(log_file)
    else:
        # Find the most recent log file
        log_files = list(Path('logs').glob('training_*.json'))
        if log_files:
            latest_log = max(log_files, key=lambda x: x.stat().st_mtime)
            print(f"📁 Using latest log file: {latest_log}")
            plot_training_results(str(latest_log))
        else:
            print("❌ No training log files found in logs/ directory")
            print("💡 Run your training script first to generate logs")
