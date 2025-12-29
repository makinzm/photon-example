import torch
import torch.nn as nn
import pytest
import math
from src.photon import (
    RotaryEmbedding,
    apply_rotary_emb,
    Attention,
    FeedForward,
    TransformerBlock,
    ContextChunker,
    ContextConverter,
    HierarchicalEncoder,
    HierarchicalDecoder,
    PHOTON,
)


class TestRotaryEmbedding:
    def test_init(self):
        dim = 64
        max_seq_len = 128
        rope = RotaryEmbedding(dim, max_seq_len)
        assert rope.max_seq_len == max_seq_len
        assert rope.inv_freq.shape[0] == dim // 2

    def test_forward(self):
        dim = 64
        rope = RotaryEmbedding(dim)
        x = torch.randn(2, 10, dim)
        cos, sin = rope.forward(x, seq_len=10)
        assert cos.shape == (10, dim)
        assert sin.shape == (10, dim)


class TestApplyRotaryEmb:
    def test_apply_rotary_emb(self):
        batch_size, n_heads, seq_len, head_dim = 2, 4, 8, 32
        q = torch.randn(batch_size, n_heads, seq_len, head_dim)
        k = torch.randn(batch_size, n_heads, seq_len, head_dim)
        cos = torch.randn(seq_len, head_dim)
        sin = torch.randn(seq_len, head_dim)
        
        q_embed, k_embed = apply_rotary_emb(q, k, cos, sin)
        
        assert q_embed.shape == q.shape
        assert k_embed.shape == k.shape


class TestAttention:
    def test_init_causal(self):
        dim, n_heads, n_kv_heads = 128, 4, 2
        attn = Attention(dim, n_heads, n_kv_heads, causal=True)
        assert attn.n_heads == n_heads
        assert attn.n_kv_heads == n_kv_heads
        assert attn.causal is True

    def test_init_non_causal(self):
        dim, n_heads, n_kv_heads = 128, 4, 4
        attn = Attention(dim, n_heads, n_kv_heads, causal=False)
        assert attn.causal is False

    def test_forward_without_kv_cache(self):
        dim, n_heads, n_kv_heads = 64, 4, 2
        attn = Attention(dim, n_heads, n_kv_heads, causal=True)
        x = torch.randn(2, 8, dim)
        
        out, kv_cache = attn.forward(x)
        
        assert out.shape == (2, 8, dim)
        assert kv_cache[0].shape == (2, n_kv_heads, 8, dim // n_heads)
        assert kv_cache[1].shape == (2, n_kv_heads, 8, dim // n_heads)

    def test_forward_with_kv_cache(self):
        dim, n_heads, n_kv_heads = 64, 4, 2
        attn = Attention(dim, n_heads, n_kv_heads, causal=True)
        x = torch.randn(2, 4, dim)
        
        # First pass
        _, kv_cache = attn.forward(x)
        
        # Second pass with cache
        x_new = torch.randn(2, 2, dim)
        out, new_kv_cache = attn.forward(x_new, kv_cache=kv_cache)
        
        assert out.shape == (2, 2, dim)
        assert new_kv_cache[0].shape[2] == 6  # 4 + 2

    def test_forward_grouped_query_attention(self):
        """Test when n_kv_heads < n_heads (GQA)"""
        dim, n_heads, n_kv_heads = 64, 8, 2
        attn = Attention(dim, n_heads, n_kv_heads, causal=True)
        x = torch.randn(2, 4, dim)
        
        out, _ = attn.forward(x)
        
        assert out.shape == (2, 4, dim)

    def test_forward_non_causal(self):
        """Test non-causal attention (no masking)"""
        dim, n_heads, n_kv_heads = 64, 4, 4
        attn = Attention(dim, n_heads, n_kv_heads, causal=False)
        x = torch.randn(2, 6, dim)
        
        out, _ = attn.forward(x)
        
        assert out.shape == (2, 6, dim)


class TestFeedForward:
    def test_init(self):
        dim, hidden_dim = 128, 512
        ff = FeedForward(dim, hidden_dim)
        assert ff.w1.in_features == dim
        assert ff.w1.out_features == hidden_dim

    def test_forward(self):
        dim, hidden_dim = 64, 256
        ff = FeedForward(dim, hidden_dim)
        x = torch.randn(2, 8, dim)
        
        out = ff.forward(x)
        
        assert out.shape == x.shape


class TestTransformerBlock:
    def test_init(self):
        dim, n_heads, n_kv_heads, hidden_dim = 128, 4, 2, 512
        block = TransformerBlock(dim, n_heads, n_kv_heads, hidden_dim, causal=True)
        assert isinstance(block.attention, Attention)
        assert isinstance(block.feed_forward, FeedForward)

    def test_forward_without_kv_cache(self):
        dim, n_heads, n_kv_heads, hidden_dim = 64, 4, 2, 256
        block = TransformerBlock(dim, n_heads, n_kv_heads, hidden_dim, causal=True)
        x = torch.randn(2, 8, dim)
        
        out, kv_cache = block.forward(x)
        
        assert out.shape == x.shape
        assert kv_cache is not None

    def test_forward_with_kv_cache(self):
        dim, n_heads, n_kv_heads, hidden_dim = 64, 4, 2, 256
        block = TransformerBlock(dim, n_heads, n_kv_heads, hidden_dim, causal=True)
        x = torch.randn(2, 4, dim)
        
        _, kv_cache = block.forward(x)
        x_new = torch.randn(2, 2, dim)
        out, new_kv_cache = block.forward(x_new, kv_cache=kv_cache)
        
        assert out.shape == (2, 2, dim)


class TestContextChunker:
    def test_init_concat(self):
        chunker = ContextChunker(64, 128, chunk_size=4, method="concat")
        assert chunker.chunk_size == 4
        assert chunker.method == "concat"

    def test_init_linear(self):
        chunker = ContextChunker(64, 128, chunk_size=4, method="linear")
        assert chunker.method == "linear"

    def test_init_invalid_method(self):
        with pytest.raises(ValueError, match="Unknown chunking method"):
            ContextChunker(64, 128, chunk_size=4, method="invalid")

    def test_forward_concat(self):
        input_dim, output_dim, chunk_size = 64, 128, 4
        chunker = ContextChunker(input_dim, output_dim, chunk_size, method="concat")
        x = torch.randn(2, 12, input_dim)  # 3 chunks
        
        out = chunker.forward(x)
        
        assert out.shape == (2, 3, output_dim)

    def test_forward_linear(self):
        input_dim, output_dim, chunk_size = 64, 128, 4
        chunker = ContextChunker(input_dim, output_dim, chunk_size, method="linear")
        x = torch.randn(2, 8, input_dim)  # 2 chunks
        
        out = chunker.forward(x)
        
        assert out.shape == (2, 2, output_dim)


class TestContextConverter:
    def test_init(self):
        dim, n_outputs = 64, 4
        converter = ContextConverter(dim, n_outputs)
        assert converter.n_outputs == n_outputs

    def test_forward_3d_input(self):
        dim, n_outputs = 64, 4
        converter = ContextConverter(dim, n_outputs)
        x = torch.randn(2, 1, dim)
        
        out = converter.forward(x)
        
        assert out.shape == (2, n_outputs, dim)

    def test_forward_2d_input(self):
        dim, n_outputs = 64, 4
        converter = ContextConverter(dim, n_outputs)
        x = torch.randn(2, dim)
        
        out = converter.forward(x)
        
        assert out.shape == (2, n_outputs, dim)


class TestHierarchicalEncoder:
    def test_init(self):
        levels = [
            {
                'input_dim': 64,
                'dim': 64,
                'chunk_size': 4,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 2,
                'chunking_method': 'concat'
            }
        ]
        encoder = HierarchicalEncoder(levels)
        assert len(encoder.levels) == 1

    def test_forward_single_level(self):
        levels = [
            {
                'input_dim': 64,
                'dim': 64,
                'chunk_size': 4,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        encoder = HierarchicalEncoder(levels)
        x = torch.randn(2, 8, 64)
        
        latents = encoder.forward(x)
        
        assert len(latents[0]) == 2  # input + 1 level
        assert latents[0][0].shape == (2, 8, 64)

    def test_forward_multi_level(self):
        levels = [
            {
                'input_dim': 64,
                'dim': 64,
                'chunk_size': 4,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            },
            {
                'input_dim': 64,
                'dim': 64,
                'chunk_size': 2,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1,
                'chunking_method': 'linear'
            }
        ]
        encoder = HierarchicalEncoder(levels)
        x = torch.randn(2, 8, 64)
        
        latents = encoder.forward(x)
        
        assert len(latents[0]) == 3  # input + 2 levels


class TestHierarchicalDecoder:
    def test_init(self):
        levels = [
            {
                'dim': 64,
                'output_dim': 64,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 2
            }
        ]
        decoder = HierarchicalDecoder(levels, n_converter_outputs=2)
        assert len(decoder.levels) == 1
        assert decoder.n_converter_outputs == 2

    def test_forward_single_level(self):
        levels = [
            {
                'dim': 64,
                'output_dim': 64,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        decoder = HierarchicalDecoder(levels, n_converter_outputs=2)
        
        # Create latent hierarchy
        latents = [
            torch.randn(2, 8, 64),  # level 0
            torch.randn(2, 2, 64)   # level 1 (top)
        ]
        chunk_sizes = [4]
        
        out = decoder.forward(latents, chunk_sizes)
        
        assert out[0].shape == (2, 8, 64)

    def test_forward_multi_level(self):
        levels = [
            {
                'dim': 64,
                'output_dim': 64,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            },
            {
                'dim': 64,
                'output_dim': 64,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        decoder = HierarchicalDecoder(levels, n_converter_outputs=2)
        
        latents = [
            torch.randn(2, 16, 64),  # level 0
            torch.randn(2, 4, 64),   # level 1
            torch.randn(2, 1, 64)    # level 2 (top)
        ]
        chunk_sizes = [4, 4]
        
        out = decoder.forward(latents, chunk_sizes)
        
        assert out[0].shape[0] == 2
        assert out[0].shape[2] == 64


class TestPHOTON:
    def test_init(self):
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [
            {
                'input_dim': 64,
                'dim': 64,
                'chunk_size': 4,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        decoder_levels = [
            {
                'dim': 64,
                'output_dim': 64,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        
        assert isinstance(model.token_embedding, nn.Embedding)
        assert isinstance(model.encoder, HierarchicalEncoder)
        assert isinstance(model.decoder, HierarchicalDecoder)
        assert model.chunk_sizes == [4]

    def test_init_weights_linear(self):
        """Test weight initialization for Linear layers"""
        vocab_size = 50
        embed_dim = 32
        encoder_levels = [{
            'input_dim': 32, 'dim': 32, 'chunk_size': 2,
            'n_heads': 2, 'n_kv_heads': 2, 'hidden_dim': 128, 'n_layers': 1
        }]
        decoder_levels = [{
            'dim': 32, 'output_dim': 32, 'n_heads': 2,
            'n_kv_heads': 2, 'hidden_dim': 128, 'n_layers': 1
        }]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        
        # Check that weights are initialized (not all zeros)
        for module in model.modules():
            if isinstance(module, nn.Linear):
                assert not torch.allclose(module.weight, torch.zeros_like(module.weight))

    def test_init_weights_embedding(self):
        """Test weight initialization for Embedding layers"""
        vocab_size = 50
        embed_dim = 32
        encoder_levels = [{
            'input_dim': 32, 'dim': 32, 'chunk_size': 2,
            'n_heads': 2, 'n_kv_heads': 2, 'hidden_dim': 128, 'n_layers': 1
        }]
        decoder_levels = [{
            'dim': 32, 'output_dim': 32, 'n_heads': 2,
            'n_kv_heads': 2, 'hidden_dim': 128, 'n_layers': 1
        }]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        
        # Check embedding initialization
        assert not torch.allclose(
            model.token_embedding.weight,
            torch.zeros_like(model.token_embedding.weight)
        )

    def test_forward_without_targets(self):
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [
            {
                'input_dim': 64,
                'dim': 64,
                'chunk_size': 4,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        decoder_levels = [
            {
                'dim': 64,
                'output_dim': 64,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        input_ids = torch.randint(0, vocab_size, (2, 8))
        
        logits, loss = model.forward(input_ids)
        
        assert logits.shape == (2, 8, vocab_size)
        assert loss is None

    def test_forward_with_targets(self):
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [
            {
                'input_dim': 64,
                'dim': 64,
                'chunk_size': 4,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        decoder_levels = [
            {
                'dim': 64,
                'output_dim': 64,
                'n_heads': 4,
                'n_kv_heads': 2,
                'hidden_dim': 256,
                'n_layers': 1
            }
        ]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        input_ids = torch.randint(0, vocab_size, (2, 8))
        targets = torch.randint(0, vocab_size, (2, 8))
        
        logits, loss = model.forward(input_ids, targets)
        
        assert logits.shape == (2, 8, vocab_size)
        assert loss is not None
        assert loss.item() > 0

    def test_forward_with_ignore_index(self):
        """Test forward with -100 in targets (should be ignored)"""
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [{
            'input_dim': 64, 'dim': 64, 'chunk_size': 4,
            'n_heads': 4, 'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        decoder_levels = [{
            'dim': 64, 'output_dim': 64, 'n_heads': 4,
            'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        input_ids = torch.randint(0, vocab_size, (2, 8))
        targets = torch.randint(0, vocab_size, (2, 8))
        targets[:, 0] = -100  # Ignore first token
        
        logits, loss = model.forward(input_ids, targets)
        
        assert loss is not None

    def test_compute_hierarchical_loss_token_only(self):
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [{
            'input_dim': 64, 'dim': 64, 'chunk_size': 4,
            'n_heads': 4, 'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        decoder_levels = [{
            'dim': 64, 'output_dim': 64, 'n_heads': 4,
            'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        input_ids = torch.randint(0, vocab_size, (2, 8))
        targets = torch.randint(0, vocab_size, (2, 8))
        
        total_loss, token_loss, rec_loss, context_loss = model.compute_hierarchical_loss(
            input_ids, targets, alpha=0.0, beta=0.0
        )
        
        assert total_loss.item() > 0
        assert token_loss.item() > 0
        assert rec_loss == 0.0
        assert context_loss == 0.0

    def test_compute_hierarchical_loss_with_rec(self):
        """Test with reconstruction loss (alpha > 0)"""
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [{
            'input_dim': 64, 'dim': 64, 'chunk_size': 4,
            'n_heads': 4, 'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        decoder_levels = [{
            'dim': 64, 'output_dim': 64, 'n_heads': 4,
            'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        input_ids = torch.randint(0, vocab_size, (2, 8))
        targets = torch.randint(0, vocab_size, (2, 8))
        
        total_loss, token_loss, rec_loss, context_loss = model.compute_hierarchical_loss(
            input_ids, targets, alpha=0.1, beta=0.0
        )
        
        assert total_loss.item() > 0
        assert rec_loss > 0.0

    def test_compute_hierarchical_loss_with_context(self):
        """Test with next-context loss (beta > 0)"""
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [{
            'input_dim': 64, 'dim': 64, 'chunk_size': 4,
            'n_heads': 4, 'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        decoder_levels = [{
            'dim': 64, 'output_dim': 64, 'n_heads': 4,
            'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        input_ids = torch.randint(0, vocab_size, (2, 8))
        targets = torch.randint(0, vocab_size, (2, 8))
        
        total_loss, token_loss, rec_loss, context_loss = model.compute_hierarchical_loss(
            input_ids, targets, alpha=0.0, beta=0.1
        )
        
        assert total_loss.item() > 0
        assert context_loss > 0.0

    def test_compute_hierarchical_loss_with_both_auxiliary(self):
        """Test with both reconstruction and context loss"""
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [{
            'input_dim': 64, 'dim': 64, 'chunk_size': 4,
            'n_heads': 4, 'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        decoder_levels = [{
            'dim': 64, 'output_dim': 64, 'n_heads': 4,
            'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
        }]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        input_ids = torch.randint(0, vocab_size, (2, 8))
        targets = torch.randint(0, vocab_size, (2, 8))
        
        total_loss, token_loss, rec_loss, context_loss = model.compute_hierarchical_loss(
            input_ids, targets, alpha=0.1, beta=0.1
        )
        
        assert total_loss.item() > 0
        assert token_loss.item() > 0
        assert rec_loss > 0.0
        assert context_loss > 0.0

    def test_compute_hierarchical_loss_multi_level_context(self):
        """Test context loss with multiple encoder levels (size > 1)"""
        vocab_size = 100
        embed_dim = 64
        encoder_levels = [
            {
                'input_dim': 64, 'dim': 64, 'chunk_size': 4,
                'n_heads': 4, 'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
            },
            {
                'input_dim': 64, 'dim': 64, 'chunk_size': 2,
                'n_heads': 4, 'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
            }
        ]
        decoder_levels = [
            {
                'dim': 64, 'output_dim': 64, 'n_heads': 4,
                'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
            },
            {
                'dim': 64, 'output_dim': 64, 'n_heads': 4,
                'n_kv_heads': 2, 'hidden_dim': 256, 'n_layers': 1
            }
        ]
        
        model = PHOTON(vocab_size, embed_dim, encoder_levels, decoder_levels)
        input_ids = torch.randint(0, vocab_size, (2, 16))
        targets = torch.randint(0, vocab_size, (2, 16))
        
        total_loss, token_loss, rec_loss, context_loss = model.compute_hierarchical_loss(
            input_ids, targets, alpha=0.0, beta=0.1
        )
        
        assert context_loss > 0.0
