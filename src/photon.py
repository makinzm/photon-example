import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import math


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE).
    
    References: [ [2104.09864] RoFormer: Enhanced Transformer with Rotary Position Embedding ]( https://arxiv.org/abs/2104.09864 )
    """
    def __init__(self, dim: int, max_seq_len: int = 2048):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len

    def forward(self, x, seq_len: int):
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def apply_rotary_emb(q, k, cos, sin):
    """Apply rotary embeddings to queries and keys"""
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Attention(nn.Module):
    """Multi-head attention with optional causal masking"""
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, causal: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.causal = causal
        
        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        
        self.rotary_emb = RotaryEmbedding(self.head_dim)

    def forward(self, x, kv_cache: Optional[Tuple] = None):
        batch_size, seq_len, _ = x.shape
        
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        cos, sin = self.rotary_emb(x, seq_len)
        q, k = apply_rotary_emb(q, k, cos, sin)
        
        # Handle KV cache
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=2)
            v = torch.cat([v_cache, v], dim=2)
        
        # Expand KV for grouped-query attention
        if self.n_kv_heads < self.n_heads:
            k = k.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
            v = v.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        
        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if self.causal:
            mask = torch.triu(torch.ones(seq_len, k.size(2), device=x.device), diagonal=k.size(2) - seq_len + 1)
            scores = scores.masked_fill(mask.bool(), float('-inf'))
        
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        out = self.o_proj(out)
        
        return out, (k[:, :self.n_kv_heads], v[:, :self.n_kv_heads])


class FeedForward(nn.Module):
    """Feed-forward network with SwiGLU activation"""
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    """Standard Transformer block (LLaMA-style)"""
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, hidden_dim: int, causal: bool = True):
        super().__init__()
        self.attention = Attention(dim, n_heads, n_kv_heads, causal)
        self.feed_forward = FeedForward(dim, hidden_dim)
        self.attention_norm = torch.nn.RMSNorm(dim)
        self.ffn_norm = torch.nn.RMSNorm(dim)

    def forward(self, x, kv_cache: Optional[Tuple] = None):
        # Self-attention with residual
        attn_out, new_kv_cache = self.attention(self.attention_norm(x), kv_cache)
        x = x + attn_out
        
        # FFN with residual
        x = x + self.feed_forward(self.ffn_norm(x))
        
        return x, new_kv_cache


class ContextChunker(nn.Module):
    """Aggregates sequences into chunks by concatenation or pooling"""
    def __init__(self, input_dim: int, output_dim: int, chunk_size: int, method: str = "concat"):
        super().__init__()
        self.chunk_size = chunk_size
        self.method = method
        
        if method == "concat":
            self.proj = nn.Linear(input_dim * chunk_size, output_dim, bias=False)
        elif method == "linear":
            self.proj = nn.Linear(input_dim, output_dim, bias=False)
        else:
            raise ValueError(f"Unknown chunking method: {method}")

    def forward(self, x):
        batch_size, seq_len, dim = x.shape
        n_chunks = seq_len // self.chunk_size
        
        if self.method == "concat":
            # Reshape and concatenate
            x = x[:, :n_chunks * self.chunk_size].view(batch_size, n_chunks, self.chunk_size * dim)
            return self.proj(x)
        else:  # linear
            x = x[:, :n_chunks * self.chunk_size].view(batch_size, n_chunks, self.chunk_size, dim)
            x = x.mean(dim=2)  # Average pooling
            return self.proj(x)


class ContextConverter(nn.Module):
    """Expands a single latent vector into multiple conditioning vectors"""
    def __init__(self, dim: int, n_outputs: int):
        super().__init__()
        self.n_outputs = n_outputs
        # Use Conv1d to expand one vector to n_outputs vectors
        self.conv = nn.Conv1d(dim, dim * n_outputs, kernel_size=1)

    def forward(self, x):
        # x: [batch, 1, dim] or [batch, dim]
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        x = x.transpose(1, 2)  # [batch, dim, 1]
        x = self.conv(x)  # [batch, dim * n_outputs, 1]
        x = x.squeeze(-1)  # [batch, dim * n_outputs]
        x = x.view(x.size(0), self.n_outputs, -1)  # [batch, n_outputs, dim]
        return x


class HierarchicalEncoder(nn.Module):
    """Bottom-up hierarchical encoder
    
    Returns both the final latents (X^{l}) and the pre-contextualized aggregated features (A^{l})
    needed for computing L_context.
    """
    def __init__(self, levels: List[dict]):
        super().__init__()
        self.levels = nn.ModuleList()
        
        for level_config in levels:
            chunker = ContextChunker(
                level_config['input_dim'],
                level_config['dim'],
                level_config['chunk_size'],
                level_config.get('chunking_method', 'concat')
            )
            
            encoder_blocks = nn.ModuleList([
                TransformerBlock(
                    level_config['dim'],
                    level_config['n_heads'],
                    level_config['n_kv_heads'],
                    level_config['hidden_dim'],
                    causal=True
                )
                for _ in range(level_config['n_layers'])
            ])
            
            self.levels.append(nn.ModuleDict({
                'chunker': chunker,
                'encoder': encoder_blocks,
                'norm': torch.nn.RMSNorm(level_config['dim'])
            }))

    def forward(self, x):
        latents = [x]  # X^{l}
        aggregated = []  # A^{l}
        
        for level in self.levels:
            # Chunk the previous level
            a = level['chunker'](x)  # A^{l}
            aggregated.append(a)
            
            # Apply encoder blocks to get contextualized representation
            x = a
            for block in level['encoder']:
                x, _ = block(x)
            
            x = level['norm'](x)  # X^{l}
            latents.append(x)
        
        return latents, aggregated


class HierarchicalDecoder(nn.Module):
    """Top-down hierarchical decoder with local autoregressive decoding"""
    def __init__(self, levels: List[dict], n_converter_outputs: int = 2):
        super().__init__()
        self.levels = nn.ModuleList()
        self.n_converter_outputs = n_converter_outputs
        
        # start_tokenを別途保存するためのParameterList
        self.start_tokens = nn.ParameterList()
        
        for level_config in levels:
            converter = ContextConverter(level_config['dim'], n_converter_outputs)
            
            decoder_blocks = nn.ModuleList([
                TransformerBlock(
                    level_config['output_dim'],
                    level_config['n_heads'],
                    level_config['n_kv_heads'],
                    level_config['hidden_dim'],
                    causal=True
                )
                for _ in range(level_config['n_layers'])
            ])
            
            # start_tokenをParameterListに追加
            self.start_tokens.append(nn.Parameter(torch.randn(level_config['dim'])))
            
            # ModuleDictにはModuleのみを追加
            self.levels.append(nn.ModuleDict({
                'converter': converter,
                'decoder': decoder_blocks,
                'norm': torch.nn.RMSNorm(level_config['output_dim'])
            }))

    def forward(self, latents: List[torch.Tensor], chunk_sizes: List[int]):
        # Start from the top level
        x = latents[-1]
        
        # Store reconstructions for each level (for L_rec computation)
        reconstructions = []
        
        # Decode top-down
        for i, (level, chunk_size) in enumerate(zip(reversed(self.levels), reversed(chunk_sizes))):
            level_idx = len(self.levels) - 1 - i
            batch_size, n_chunks, dim = x.shape
            outputs = []
            
            for chunk_idx in range(n_chunks):
                # Get conditioning from previous chunk (or start token)
                if chunk_idx == 0:
                    cond_latent = self.start_tokens[level_idx].unsqueeze(0).expand(batch_size, -1)
                else:
                    cond_latent = x[:, chunk_idx - 1]
                
                # Convert to conditioning sequence
                cond_seq = level['converter'](cond_latent)
                
                # Initialize chunk output
                chunk_out = torch.zeros(
                    batch_size, chunk_size, level['norm'].weight.size(0),
                    device=x.device, dtype=x.dtype
                )
                
                # Autoregressively decode within chunk
                for pos in range(chunk_size):
                    # Concatenate conditioning and current chunk prefix
                    context = torch.cat([cond_seq, chunk_out[:, :pos]], dim=1) if pos > 0 else cond_seq
                    
                    # Apply decoder blocks
                    decoded = context
                    for block in level['decoder']:
                        decoded, _ = block(decoded)
                    
                    # Take the last position as the next token
                    chunk_out[:, pos] = decoded[:, -1]
                
                outputs.append(chunk_out)
            
            x = torch.cat(outputs, dim=1)
            x = level['norm'](x)
            reconstructions.append(x)
        
        # Reverse to match the level order (level 1, level 2, ..., level L)
        reconstructions = list(reversed(reconstructions))
        
        return x, reconstructions


class PHOTON(nn.Module):
    """PHOTON: Hierarchical Autoregressive Model"""
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        encoder_levels: List[dict],
        decoder_levels: List[dict],
        n_converter_outputs: int = 2
    ):
        super().__init__()
        
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder = HierarchicalEncoder(encoder_levels)
        self.decoder = HierarchicalDecoder(decoder_levels, n_converter_outputs)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        
        # Extract chunk sizes for decoder
        self.chunk_sizes = [level['chunk_size'] for level in encoder_levels]
        
        # Store level dimensions for loss computation
        self.level_dims = [embed_dim] + [level['dim'] for level in encoder_levels]
        
        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None):
        # Embed tokens
        x = self.token_embedding(input_ids)
        
        # Bottom-up encoding
        latents, aggregated = self.encoder(x)
        
        # Top-down decoding
        reconstructed, reconstructions = self.decoder(latents, self.chunk_sizes)
        
        # Compute logits
        logits = self.lm_head(reconstructed)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100
            )
        
        return logits, loss

    def compute_hierarchical_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        alpha: float = 0.0,
        beta: float = 0.0
    ):
        """Compute full PHOTON loss with auxiliary objectives
        
        Following the paper's definitions:
        - L_token: standard next-token prediction
        - L_rec: recursive reconstruction loss (Eq. in Section 2.2)
        - L_context: next-context prediction loss (Eq. in Section 2.2)
        """
        x = self.token_embedding(input_ids)
        
        # Encode
        latents, aggregated = self.encoder(x)
        
        # Decode
        reconstructed, reconstructions = self.decoder(latents, self.chunk_sizes)
        
        # Next-token loss
        logits = self.lm_head(reconstructed)
        token_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-100
        )
        
        # Recursive reconstruction loss (L_rec)
        # Paper: L_rec = (1 / Σ_l M_l C_l D_{l-1}) Σ_{l,g} D(X̂^{l-1}_{I^l_g}, X^{l-1}_{I^l_g})
        rec_loss = 0.0
        if alpha > 0:
            total_elements = 0
            total_loss = 0.0
            
            for l in range(len(reconstructions)):
                # reconstructions[l] corresponds to X̂^{l}
                # latents[l] corresponds to X^{l}
                # We compare decoder's reconstruction at level l with encoder's representation at level l
                x_hat = reconstructions[l]  # [batch, seq_len, dim]
                x_true = latents[l][:, :x_hat.size(1), :]  # Ensure matching dimensions
                
                # Compute MSE loss
                diff = F.mse_loss(x_hat, x_true, reduction='sum')
                total_loss += diff
                total_elements += x_hat.numel()
            
            rec_loss = total_loss / total_elements if total_elements > 0 else 0.0
        
        # Next-context loss (L_context)
        # Paper: L_context = Σ^L_{l=1} (1/(M_l - 1)) Σ^{M_l}_{g=2} D(X^l_g, A^l_g)
        # where X^l_g is the contextualized representation from F^l_θ(A^l_{1:g-1})
        # and A^l_g is the aggregated but not yet contextualized representation
        context_loss = 0.0
        if beta > 0:
            for l in range(len(aggregated)):
                a = aggregated[l]  # A^{l}: [batch, M_l, dim]
                x = latents[l + 1]  # X^{l}: [batch, M_l, dim] (contextualized)
                
                M_l = a.size(1)
                if M_l > 1:
                    # We want to predict each A^l_g from the prefix X^l_{1:g-1}
                    # In the forward pass, X^l is already computed from A^l using causal masking
                    # So X^l_g should predict A^l_g (not A^l_{g+1})
                    # Compare X^l[:, 1:] with A^l[:, 1:] (skip the first position since it has no causal prefix)
                    context_loss += F.mse_loss(x[:, 1:], a[:, 1:])
        
        total_loss = token_loss + alpha * rec_loss + beta * context_loss
        
        return total_loss, token_loss, rec_loss, context_loss
