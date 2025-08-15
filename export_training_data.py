import json
import csv
from pathlib import Path

def export_training_data_to_csv(log_file_path):
    with open(log_file_path, 'r') as f:
        data = json.load(f)
    
    base_name = Path(log_file_path).stem
    
    # Export epoch-level data
    epoch_csv = f"logs/{base_name}_epochs.csv"
    with open(epoch_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'avg_loss', 'duration_seconds', 'total_batches'])
        
        for epoch_data in data['epochs']:
            writer.writerow([
                epoch_data['epoch'],
                epoch_data['avg_loss'],
                epoch_data['duration'],
                epoch_data['total_batches']
            ])
    
    # Export batch-level data (first 1000 batches to keep file manageable)
    batch_csv = f"logs/{base_name}_batches.csv"
    with open(batch_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'batch', 'loss'])
        
        for batch_data in data['batch_losses'][:1000]:  # Limit to first 1000 batches
            writer.writerow([
                batch_data['epoch'],
                batch_data['batch'],
                batch_data['loss']
            ])
    
    print(f"Exported epoch data to: {epoch_csv}")
    print(f"Exported batch data to: {batch_csv}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        log_file = sys.argv[1]
        export_training_data_to_csv(log_file)
    else:
        # Find the most recent log file
        log_files = list(Path('logs').glob('training_*.json'))
        if log_files:
            latest_log = max(log_files, key=lambda x: x.stat().st_mtime)
            print(f"Using latest log file: {latest_log}")
            export_training_data_to_csv(str(latest_log))
        else:
            print("No training log files found in logs/ directory")
