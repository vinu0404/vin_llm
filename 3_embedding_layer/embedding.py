import torch
import torch.nn as nn

class LLMEmbedding:
    def __init__(self, vocab_size, embedding_dim, context_size):
        """
        vocab_size   : tokenizer vocab (GPT2 = 50257)
        embedding_dim: embedding dimension (GPT2 = 768)
        context_size : max sequence length
        """

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.context_size = context_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_embedding = nn.Embedding(context_size, embedding_dim)

    def get_batch_embeddings(self, batch):
        """
        batch : tuple (input_ids, target_ids)
        Returns: input_embeddings = tok_emb + pos_emb
        """
        input_ids, target_ids = batch  #(from dataloader using next(iter(dataloader)

        # 1. Token embeddings
        tok_emb = self.token_embedding(input_ids)      # (B, ctx, dim)

        # 2. Positional embeddings (shared across batch)
        positions = torch.arange(self.context_size).to(input_ids.device)  
        pos_emb = self.pos_embedding(positions)        # (ctx, dim)
        pos_emb = pos_emb.unsqueeze(0)                 # (1, ctx, dim)

        # 3. Combine them
        final_emb = tok_emb + pos_emb                  # (B, ctx, dim)

        return final_emb, target_ids
