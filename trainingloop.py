from numpy import matrix_transpose
import torch
import pandas as pd
import json
import os
from datetime import datetime
from torch.utils.data import DataLoader
from Transformer import Transformer
from training import PAD, build_vocab, clean_df, TranslationDataset, collate_fn

print('Loading data...')
df_small = pd.read_csv('data/en-fr.csv', nrows=500_000)
df_small = clean_df(df_small)

en_stoi, en_itos = build_vocab(df_small['en'])
fr_stoi, fr_itos = build_vocab(df_small['fr'])

train_ds = TranslationDataset(df_small['en'], df_small['fr'], en_stoi, fr_stoi)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=collate_fn)

src_vocab_size = len(en_itos)
tgt_vocab_size = len(fr_itos)

print("Source vocabulary size:", src_vocab_size)
print("Target vocabulary size:", tgt_vocab_size)


print("instantiating model...")
model = Transformer(
    src_vocab_size=src_vocab_size,
    tgt_vocab_size=tgt_vocab_size,
    d_model=512,
    num_heads=8,
    num_layers=6,
    d_ff=2048,
    max_seq_length=256,
    dropout=0.1,
    )
print('compiling model')
model = torch.compile(model)

criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # no cuda :(
model.to(device)

print('beginning training...\n')

import time
best_loss = float('inf')
train_losses = []

# Create logging directories and files
os.makedirs('logs', exist_ok=True)
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
log_file = f'logs/training_{timestamp}.json'

# Initialize training log
training_log = {
    'model_config': {
        'src_vocab_size': src_vocab_size,
        'tgt_vocab_size': tgt_vocab_size,
        'd_model': 512,
        'num_heads': 8,
        'num_layers': 6,
        'd_ff': 2048,
        'max_seq_length': 256,
        'dropout': 0.1,
        'batch_size': 64,
        'learning_rate': 0.0001
    },
    'epochs': [],
    'batch_losses': [],
    'start_time': timestamp
}

for epoch in range(10):
    model.train()
    epoch_start_time = time.time()
    total_loss = 0.0
    num_batches = len(train_dl)
    epoch_data = {
        'epoch': epoch + 1,
        'batches': [],
        'start_time': time.time()
    }
    
    print(f"Epoch {epoch + 1}/10:")
    print("-" * 50)
    
    for batch_idx, (src, tgt_in, tgt_out) in enumerate(train_dl):
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        optimizer.zero_grad()
        logits = model(src, tgt_in)
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        
        # Store batch data for logging
        batch_data = {
            'batch': batch_idx + 1,
            'loss': loss.item(),
            'running_avg': total_loss / (batch_idx + 1)
        }
        epoch_data['batches'].append(batch_data)
        training_log['batch_losses'].append({
            'epoch': epoch + 1,
            'batch': batch_idx + 1,
            'loss': loss.item()
        })
        
        # Print progress every 100 batches
        if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
            current_loss = total_loss / (batch_idx + 1)
            progress = (batch_idx + 1) / num_batches * 100
            print(f"  Batch {batch_idx + 1:4d}/{num_batches} ({progress:5.1f}%) | "
                  f"Current Loss: {loss.item():.4f} | Avg Loss: {current_loss:.4f}")
    
    # Epoch summary
    avg_loss = total_loss / num_batches
    epoch_time = time.time() - epoch_start_time
    train_losses.append(avg_loss)
    
    # Store epoch data
    epoch_data.update({
        'end_time': time.time(),
        'duration': epoch_time,
        'avg_loss': avg_loss,
        'total_batches': num_batches
    })
    training_log['epochs'].append(epoch_data)
    
    # Check if this is the best model so far
    is_best = avg_loss < best_loss
    if is_best:
        best_loss = avg_loss
        print(f"  ★ New best loss: {best_loss:.4f}")
        # Save best model checkpoint
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': best_loss,
        }, f'logs/best_model_{timestamp}.pt')
    
    print(f"  Epoch {epoch + 1} Complete:")
    print(f"    Average Loss: {avg_loss:.4f}")
    print(f"    Epoch Time: {epoch_time:.2f}s")
    print(f"    Best Loss So Far: {best_loss:.4f}")
    
    # Show loss trend
    if len(train_losses) > 1:
        loss_change = train_losses[-1] - train_losses[-2]
        trend = "↓" if loss_change < 0 else "↑"
        print(f"    Loss Change: {trend} {abs(loss_change):.4f}")
    
    # Save training log after each epoch
    with open(log_file, 'w') as f:
        json.dump(training_log, f, indent=2)
    
    print()

# Final summary
training_log['end_time'] = datetime.now().strftime('%Y%m%d_%H%M%S')
training_log['total_duration'] = time.time() - time.mktime(datetime.strptime(timestamp, '%Y%m%d_%H%M%S').timetuple())
training_log['final_loss'] = train_losses[-1]
training_log['best_loss'] = best_loss

# Save final log
with open(log_file, 'w') as f:
    json.dump(training_log, f, indent=2)

print(f"\n🎉 Training completed!")
print(f"📊 Training logs saved to: {log_file}")
print(f"💾 Best model saved to: logs/best_model_{timestamp}.pt")
print(f"📈 Final loss: {train_losses[-1]:.4f}")
print(f"🏆 Best loss: {best_loss:.4f}")
