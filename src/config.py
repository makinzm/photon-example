"""
Configuration for PHOTON models based on the paper specifications.
Reference: Table 6 and Table 7 in the paper
"""

from dataclasses import dataclass
from typing import List, Dict


@dataclass
class ModelConfig:
    """Base configuration for PHOTON model"""
    vocab_size: int = 32000  # Llama tokenizer
    
    # Embedding dimension (level 0)
    embed_dim: int = 416
    
    # Encoder levels configuration
    encoder_levels: List[Dict] = None
    
    # Decoder levels configuration  
    decoder_levels: List[Dict] = None
    
    # Context converter outputs (R_l in the paper)
    n_converter_outputs: int = 2
    
    # Training hyperparameters
    batch_size: int = 256
    context_window: int = 2048
    learning_rate: float = 3e-4
    warmup_steps: int = 3000
    max_steps: int = None  # Will be calculated based on dataset
    
    # Loss weights (paper uses α=0, β=0)
    alpha: float = 0.0  # Weight for L_rec
    beta: float = 0.0   # Weight for L_context
    
    # Optimizer
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    weight_decay: float = 0.0
    
    # Other settings
    gradient_clip: float = 1.0
    log_interval: int = 100
    eval_interval: int = 1000
    save_interval: int = 5000


def get_photon_600m_config():
    """
    PHOTON 600M configuration based on Table 6 in the paper.
    
    Total parameters: ~646M
    
    Architecture:
    - Level 0 (Embeddings): embed_dim = 416
    - Level 1 (Encoder): dim = 1664, layers = 4, chunk_size = 4, method = concat
    - Level 2 (Encoder): dim = 1664, layers = 4, chunk_size = 4, method = linear
    - Level 2 (Decoder): dim = 1664, layers = 4, output_dim = 1664
    - Level 1 (Decoder): dim = 1664, layers = 4, output_dim = 1664
    """
    
    config = ModelConfig()
    config.embed_dim = 416
    
    # Encoder configuration
    config.encoder_levels = [
        {
            'input_dim': 416,      # From embeddings
            'dim': 1664,           # Hidden dimension
            'chunk_size': 4,       # C_1 = 4
            'chunking_method': 'concat',
            'n_heads': 32,
            'n_kv_heads': 32,      # Full attention (not GQA)
            'hidden_dim': 4096,    # FFN intermediate dimension
            'n_layers': 4,
        },
        {
            'input_dim': 1664,     # From level 1
            'dim': 1664,
            'chunk_size': 4,       # C_2 = 4
            'chunking_method': 'linear',  # Average pooling + projection
            'n_heads': 32,
            'n_kv_heads': 32,
            'hidden_dim': 4096,
            'n_layers': 4,
        }
    ]
    
    # Decoder configuration (reversed order: level 2 -> level 1)
    config.decoder_levels = [
        {
            'dim': 1664,           # Input from level 2 encoder
            'output_dim': 1664,    # Output to level 1
            'chunk_size': 4,       # Must match encoder C_2
            'n_heads': 32,
            'n_kv_heads': 32,
            'hidden_dim': 4096,
            'n_layers': 4,
        },
        {
            'dim': 1664,           # Input from level 1
            'output_dim': 1664,    # Output to level 0 (token embeddings)
            'chunk_size': 4,       # Must match encoder C_1
            'n_heads': 32,
            'n_kv_heads': 32,
            'hidden_dim': 4096,
            'n_layers': 4,
        }
    ]
    
    return config


def get_photon_1_2b_config():
    """
    PHOTON 1.2B configuration based on Table 7 in the paper.
    
    Total parameters: ~1.23B
    
    Architecture:
    - Level 0 (Embeddings): embed_dim = 480
    - Level 1 (Encoder): dim = 1920, layers = 6, chunk_size = 4, method = concat
    - Level 2 (Encoder): dim = 1920, layers = 6, chunk_size = 4, method = linear
    - Level 2 (Decoder): dim = 1920, layers = 6, output_dim = 1920
    - Level 1 (Decoder): dim = 1920, layers = 6, output_dim = 1920
    """
    
    config = ModelConfig()
    config.embed_dim = 480
    
    # Encoder configuration
    config.encoder_levels = [
        {
            'input_dim': 480,      # From embeddings
            'dim': 1920,
            'chunk_size': 4,
            'chunking_method': 'concat',
            'n_heads': 32,
            'n_kv_heads': 32,
            'hidden_dim': 5120,
            'n_layers': 6,
        },
        {
            'input_dim': 1920,
            'dim': 1920,
            'chunk_size': 4,
            'chunking_method': 'linear',
            'n_heads': 32,
            'n_kv_heads': 32,
            'hidden_dim': 5120,
            'n_layers': 6,
        }
    ]
    
    # Decoder configuration
    config.decoder_levels = [
        {
            'dim': 1920,
            'output_dim': 1920,
            'chunk_size': 4,
            'n_heads': 32,
            'n_kv_heads': 32,
            'hidden_dim': 5120,
            'n_layers': 6,
        },
        {
            'dim': 1920,
            'output_dim': 1920,
            'chunk_size': 4,
            'n_heads': 32,
            'n_kv_heads': 32,
            'hidden_dim': 5120,
            'n_layers': 6,
        }
    ]
    
    return config


def get_photon_tiny_config():
    """
    Tiny PHOTON configuration for quick testing.
    
    This is NOT from the paper, just for development/testing purposes.
    Total parameters: ~10M
    """
    
    config = ModelConfig()
    config.embed_dim = 128
    config.batch_size = 4
    config.context_window = 512
    
    # Encoder configuration
    config.encoder_levels = [
        {
            'input_dim': 128,
            'dim': 256,
            'chunk_size': 4,
            'chunking_method': 'concat',
            'n_heads': 4,
            'n_kv_heads': 4,
            'hidden_dim': 512,
            'n_layers': 2,
        },
        {
            'input_dim': 256,
            'dim': 256,
            'chunk_size': 4,
            'chunking_method': 'linear',
            'n_heads': 4,
            'n_kv_heads': 4,
            'hidden_dim': 512,
            'n_layers': 2,
        }
    ]
    
    # Decoder configuration
    config.decoder_levels = [
        {
            'dim': 256,
            'output_dim': 256,
            'chunk_size': 4,
            'n_heads': 4,
            'n_kv_heads': 4,
            'hidden_dim': 512,
            'n_layers': 2,
        },
        {
            'dim': 256,
            'output_dim': 256,
            'chunk_size': 4,
            'n_heads': 4,
            'n_kv_heads': 4,
            'hidden_dim': 512,
            'n_layers': 2,
        }
    ]
    
    return config


def print_config_summary(config: ModelConfig):
    """Print a summary of the configuration"""
    print("=" * 60)
    print("PHOTON Model Configuration Summary")
    print("=" * 60)
    print(f"Vocabulary size: {config.vocab_size}")
    print(f"Embedding dimension: {config.embed_dim}")
    print(f"Number of encoder levels: {len(config.encoder_levels)}")
    print(f"Number of decoder levels: {len(config.decoder_levels)}")
    print(f"Converter outputs (R_l): {config.n_converter_outputs}")
    print()
    
    print("Encoder Levels:")
    print("-" * 60)
    for i, level in enumerate(config.encoder_levels, 1):
        print(f"Level {i}:")
        print(f"  Input dim: {level['input_dim']}, Hidden dim: {level['dim']}")
        print(f"  Chunk size: {level['chunk_size']}, Method: {level['chunking_method']}")
        print(f"  Heads: {level['n_heads']}, KV heads: {level['n_kv_heads']}")
        print(f"  FFN dim: {level['hidden_dim']}, Layers: {level['n_layers']}")
    print()
    
    print("Decoder Levels:")
    print("-" * 60)
    for i, level in enumerate(config.decoder_levels, 1):
        print(f"Level {i}:")
        print(f"  Input dim: {level['dim']}, Output dim: {level['output_dim']}")
        print(f"  Chunk size: {level['chunk_size']}")
        print(f"  Heads: {level['n_heads']}, KV heads: {level['n_kv_heads']}")
        print(f"  FFN dim: {level['hidden_dim']}, Layers: {level['n_layers']}")
    print()
    
    print("Training Configuration:")
    print("-" * 60)
    print(f"Batch size: {config.batch_size}")
    print(f"Context window: {config.context_window}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Warmup steps: {config.warmup_steps}")
    print(f"Loss weights - α (L_rec): {config.alpha}, β (L_context): {config.beta}")
    print("=" * 60)


if __name__ == "__main__":
    print("\n### PHOTON 600M Configuration ###\n")
    config_600m = get_photon_600m_config()
    print_config_summary(config_600m)
    
    print("\n### PHOTON 1.2B Configuration ###\n")
    config_1_2b = get_photon_1_2b_config()
    print_config_summary(config_1_2b)
    
    print("\n### PHOTON Tiny Configuration (for testing) ###\n")
    config_tiny = get_photon_tiny_config()
    print_config_summary(config_tiny)
