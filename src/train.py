"""
PHOTON Training Script
Following the experimental setup from the paper (Section 3.1)

Dataset: The Pile (uncopyrighted) - 134B tokens
Tokenizer: Llama tokenizer (vocab_size = 32000)
Batch size: 256
Context window: 2048
Epochs: 1
Optimizer: Adam (lr=3e-4, warmup=3000 steps)
Loss weights: α=0, β=0 (no auxiliary losses)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
import os
import time
import json
from pathlib import Path
from tqdm import tqdm

from photon import PHOTON
from config import get_photon_600m_config, get_photon_1_2b_config


class SimpleTextDataset(Dataset):
    """Simple dataset for tokenized text"""
    def __init__(self, data_path, seq_len=2048):
        self.seq_len = seq_len
        # TODO: Load actual tokenized data from The Pile
        # For now, using dummy data for structure
        self.data = torch.randint(0, 32000, (1000, seq_len))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        tokens = self.data[idx]
        # Input: tokens[:-1], Target: tokens[1:]
        return tokens[:-1], tokens[1:]


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, last_epoch=-1):
    """Create a schedule with linear warmup and linear decay"""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))
    
    return LambdaLR(optimizer, lr_lambda, last_epoch)


def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_checkpoint(model, optimizer, scheduler, epoch, step, loss, save_dir):
    """Save model checkpoint"""
    os.makedirs(save_dir, exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }
    path = os.path.join(save_dir, f'checkpoint_step_{step}.pt')
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model, optimizer, scheduler, checkpoint_path):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch'], checkpoint['step'], checkpoint['loss']


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch, config, log_file=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_tokens = 0
    start_time = time.time()
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for step, (input_ids, targets) in enumerate(progress_bar):
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        
        # Forward pass
        if config.alpha > 0 or config.beta > 0:
            # Use hierarchical loss
            loss, token_loss, rec_loss, context_loss = model.compute_hierarchical_loss(
                input_ids, targets, alpha=config.alpha, beta=config.beta
            )
        else:
            # Use only token loss (paper setting: α=0, β=0)
            _, loss = model(input_ids, targets)
            token_loss = loss
            rec_loss = 0.0
            context_loss = 0.0
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if config.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        
        # Optimizer step
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
        # Statistics
        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)
        num_tokens = batch_size * seq_len
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens
        
        # Logging
        if (step + 1) % config.log_interval == 0:
            avg_loss = total_loss / total_tokens
            elapsed = time.time() - start_time
            tokens_per_sec = total_tokens / elapsed
            lr = scheduler.get_last_lr()[0]
            
            log_msg = (
                f"Epoch {epoch} | Step {step + 1} | "
                f"Loss: {loss.item():.4f} | Avg Loss: {avg_loss:.4f} | "
                f"LR: {lr:.2e} | Tokens/sec: {tokens_per_sec:.2f}"
            )
            
            if config.alpha > 0 or config.beta > 0:
                log_msg += f" | Token: {token_loss:.4f} | Rec: {rec_loss:.4f} | Context: {context_loss:.4f}"
            
            print(log_msg)
            
            if log_file:
                with open(log_file, 'a') as f:
                    f.write(log_msg + '\n')
            
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{avg_loss:.4f}',
                'lr': f'{lr:.2e}'
            })
    
    avg_loss = total_loss / total_tokens
    return avg_loss


def evaluate(model, dataloader, device):
    """Evaluate the model"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for input_ids, targets in tqdm(dataloader, desc="Evaluating"):
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            
            _, loss = model(input_ids, targets)
            
            batch_size = input_ids.size(0)
            seq_len = input_ids.size(1)
            num_tokens = batch_size * seq_len
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    
    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    return avg_loss, perplexity


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train PHOTON model")
    parser.add_argument('--model', type=str, default='600m', choices=['600m', '1.2b'],
                        help='Model size')
    parser.add_argument('--data_path', type=str, default='./data',
                        help='Path to training data')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size (overrides config)')
    parser.add_argument('--epochs', type=int, default=1,
                        help='Number of epochs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--eval_only', action='store_true',
                        help='Only run evaluation')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Configuration
    if args.model == '600m':
        config = get_photon_600m_config()
    else:
        config = get_photon_1_2b_config()
    
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    
    print("=" * 60)
    print(f"PHOTON Training - {args.model.upper()} Model")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Batch size: {config.batch_size}")
    print(f"Context window: {config.context_window}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Warmup steps: {config.warmup_steps}")
    print(f"Loss weights - α: {config.alpha}, β: {config.beta}")
    print("=" * 60)
    
    # Save config
    config_path = output_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(vars(config), f, indent=2, default=str)
    
    # Model
    print("\nInitializing model...")
    model = PHOTON(
        vocab_size=config.vocab_size,
        embed_dim=config.embed_dim,
        encoder_levels=config.encoder_levels,
        decoder_levels=config.decoder_levels,
        n_converter_outputs=config.n_converter_outputs
    )
    model = model.to(device)
    
    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: {total_params * 4 / (1024**3):.2f} GB (fp32)")
    
    # Data
    print("\nLoading data...")
    # TODO: Replace with actual dataset loading
    train_dataset = SimpleTextDataset(args.data_path, seq_len=config.context_window)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # For evaluation
    eval_dataset = SimpleTextDataset(args.data_path, seq_len=config.context_window)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Steps per epoch: {len(train_loader)}")
    
    # Optimizer
    optimizer = Adam(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_epsilon,
        weight_decay=config.weight_decay
    )
    
    # Scheduler
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps
    )
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        print(f"\nLoading checkpoint from {args.resume}")
        start_epoch, _, _ = load_checkpoint(model, optimizer, scheduler, args.resume)
        start_epoch += 1
    
    # Log file
    log_file = output_dir / 'training.log'
    
    # Evaluation only
    if args.eval_only:
        print("\nRunning evaluation...")
        eval_loss, perplexity = evaluate(model, eval_loader, device)
        print(f"Evaluation Loss: {eval_loss:.4f}")
        print(f"Perplexity: {perplexity:.4f}")
        return
    
    # Training
    print("\nStarting training...")
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*60}")
        
        # Train
        avg_loss = train_epoch(
            model, train_loader, optimizer, scheduler,
            device, epoch, config, log_file
        )
        
        print(f"\nEpoch {epoch} - Average Loss: {avg_loss:.4f}")
        
        # Evaluate
        print("\nEvaluating...")
        eval_loss, perplexity = evaluate(model, eval_loader, device)
        print(f"Evaluation Loss: {eval_loss:.4f}")
        print(f"Perplexity: {perplexity:.4f}")
        
        # Save checkpoint
        save_checkpoint(
            model, optimizer, scheduler,
            epoch, (epoch + 1) * len(train_loader),
            avg_loss, output_dir
        )
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)


if __name__ == "__main__":
    main()
