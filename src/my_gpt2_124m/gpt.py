import torch 
import torch.nn as nn
from dataclasses import dataclass
import tiktoken

@dataclass
class GPTConfig:
    n_embd: int = 784
    vocab_sz: int = 50257
    context_len: int = 1024
    n_layers: int = 12
    n_heads: int = 12

class MyGPT2(nn.Module):
    def __init__(self, config: GPTConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        # NOTE: Names of params here are chosen to match the names
        #       in HuggingFace's model, to make it easier for us 
        #       to load their weights without having to re-map every
        #       name.
        self.transformer = nn.ModuleDict(dict(
            # Character Embedding
            wte = nn.Embedding(config.vocab_sz, config.n_embd),
            # Position embedding
            wpe = nn.Embedding(config.context_len, config.n_embd),
            # All of the transformer layers
            h = nn.ModuleList([TransformerLayer(config) for _ in range(config.n_layers)]),
             # The final layer norm
            ln_f = nn.LayerNorm(config.n_embd)
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_sz, bias=False)
    
    def forward(self, x):
        B, T = x.shape # batch_sz, <=context_len. value at each index is a token.
        char_emb = self.transformer.wte(x) # B, T, n_embd

        pos = torch.arange(T, dtype=torch.long, device=x.device)
        pos_emb = self.transformer.wpe(pos) # B, T, n_embd
        x = char_emb + pos_emb
        for layer in self.transformer.h:
            x = layer(x)
        x = self.transformer.ln_f(x)
        return self.lm_head(x)

    @classmethod
    def from_pretrained(cls, model_name):
        """Loads pretrained GPT-2 model weights from HuggingFace"""
        assert model_name in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        
        # This import takes a long time, so we put it here instead of at the top(?)
        from transformers import GPT2LMHeadModel

        print(f"Loading weights from pretrained GPT: {model_name}")

        config_args = {
            'gpt2':        dict(n_layers=12, n_heads=12, n_embd=768),  # 124M
            'gpt2-medium': dict(n_layers=24, n_heads=16, n_embd=1024), # 350M
            'gpt2-large':  dict(n_layers=36, n_heads=20, n_embd=1280), # 774M
            'gpt2-xl':     dict(n_layers=48, n_heads=25, n_embd=1600), # 1558M
        }[model_name]

        config_args['vocab_sz'] = 50257 # same for all models
        config_args['context_len'] = 1024 # same for all models

        # Create a from-scratch initialized version of my GPT model
        config = GPTConfig(**config_args)
        my_model = MyGPT2(config)
        my_sd = my_model.state_dict()
        my_sd_keys = my_sd.keys()
        my_sd_keys = [k for k in my_sd_keys if not k.endswith('.attn.bias')] # discard this buffer; not a param

        # Create a HuggingFace model
        hf_model = GPT2LMHeadModel.from_pretrained(model_name)
        hf_sd = hf_model.state_dict()
        hf_sd_keys = hf_sd.keys()
        hf_sd_keys = [k for k in hf_sd_keys if not k.endswith('.attn.masked_bias')] # discard this buffer; not a param
        hf_sd_keys = [k for k in hf_sd_keys if not k.endswith('.attn.bias')] # discard this buffer; not a param

        # In the hugging face model, these weights are transposed compared to in our model.
        # They use a Conv1D class which stores its weights as [in, out], whereas nn.Linear 
        # stores its weights as [out, in]
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']

        if len(my_sd_keys) != len(hf_sd_keys):
            with_gt = my_sd_keys if len(my_sd_keys) > len(hf_sd_keys) else hf_sd_keys
            with_lt = my_sd_keys if len(my_sd_keys) < len(hf_sd_keys) else hf_sd_keys
            missing = [k for k in with_gt if k not in with_lt]
            print(f"keys mising: {missing}")
        assert len(my_sd_keys) == len(hf_sd_keys), f"Mismatched keys: {len(my_sd_keys)} != {len(hf_sd_keys)}"

        for k in hf_sd_keys:
            if any(k.endswith(tr) for tr in transposed):
                # transpose and copy
                assert hf_sd[k].shape[::-1] == my_sd[k].shape
                with torch.no_grad():
                    my_sd[k].copy_(hf_sd[k].t())
            else:
                # vanilla copy
                assert hf_sd[k].shape == my_sd[k].shape
                with torch.no_grad():
                    my_sd[k].copy_(hf_sd[k])

        return my_model


class TransformerLayer(nn.Module):
    """
    One layer of the transformer. Contains:
    - layer norm
    - Multi-head attention (+ residual)
    - layer norm
    - Feed forward MLP (+ residual)
    """
    def __init__(self, config: GPTConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Note: arg being a single integer means we'll do the normalization 
        #       over the last dimension, and the arg has to be the size of that dim
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = FeedForward(config.n_embd)

    def forward(self, x):
        x += self.attn(self.ln_1(x))
        x += self.mlp(self.ln_2(x))
        return x
    

class MultiHeadAttention(nn.Module):
    def __init__(self, config: GPTConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.n_heads = config.n_heads 
        self.context_len = config.context_len

        # Here, we concat the Key, Query, and Value all into a single layer,
        # and we also concat all the heads together.
        # Normally, each of kqv for a single head would be [n_embd, head_size]. 
        # So two things are happening here:
        # 1. we're concatenating n_heads heads together, and each has a head_size
        #    such that n_heads * head_size == n_embd (head_size is a derived parameter)
        # 2. We're concatenating k, q, v together
        # And the end result is that our size is n_embd, n_embd * 3
        self.c_attn = nn.Linear(config.n_embd, config.n_embd * 3)
        
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

        # shape could drop the leading 1, 1, and it would broadcast fine. 
        # but this is more explicit and maybe safer to future changes.
        # name is "bias" to match HF/OAI's naming convention.
        self.register_buffer("bias", torch.tril(torch.ones(1, 1, config.context_len, config.context_len)))

    def forward(self, x):
        B, T, C = x.shape # [batch size, context len, n_embd]
        assert T <= self.context_len, f"Attempted to forward context of size {T}; must be <= {self.context_len}"
        
        qkv = self.c_attn(x) # B, T, 3*C
        q, k, v = torch.chunk(qkv, 3, -1) # each B, T, C (C == n_embd == "n_head * head_size")

        # View these as if they were multiple heads in parallel. Make n_heads a batch dimension.
        # I understand how this is *plausible*, but I don't fully understand how the view & transpose
        # definitely does what we want it to do.
        head_sz = C // self.n_heads
        q = q.view(B, T, self.n_heads, head_sz).transpose(2, 1) # B, n_h, T, head_sz
        k = k.view(B, T, self.n_heads, head_sz).transpose(2, 1) # B, n_h, T, head_sz
        v = v.view(B, T, self.n_heads, head_sz).transpose(2, 1) # B, n_h, T, head_sz

        attn = q @ k.transpose(-2, -1) * head_sz ** -0.5 # B, n_h, T, T
        attn = attn.masked_fill(self.bias[:, :, :T, :T] == 0, -torch.inf)
        attn = attn.softmax(dim=-1) # still B, n_h, T, T

        final = attn @ v # B, n_h, T, head_sz
        final = final.transpose(1, 2).contiguous() # B, T, n_h, head_sz
        final = final.view(B, T, C) # B, T, C. Works because C == n_h * head_size

        return self.c_proj(final) # B, T, C
        

class FeedForward(nn.Module):
    """
    The feed-forward MLP part of a single transformer layer. Performs:
    - Linear
    - GELU
    - Linear
    Leaves the dimension of the input unchanged
    """
    def __init__(self, n_embd: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.c_fc = nn.Linear(n_embd, 4 * n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * n_embd, n_embd)
    
    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x
    

def generate(model, input_str="", max_length=100):
    was_training = model.training
    model.eval()
    model.to('cuda')

    # todo maybe do this onece outside
    enc = tiktoken.get_encoding('gpt2')
    tokens = torch.tensor(enc.encode(input_str), dtype=torch.long)

    B = 5
    tokens = tokens.expand(B, tokens.nelement())
    x = tokens.to('cuda')

    while x.shape[1] < max_length:
        with torch.no_grad():
            # B, T, vocab_sz
            logits = model(x[:,-model.config.context_len:])

            # Get the last prediction only
            logits = logits[:, -1, :].squeeze(1) # B, vocab_sz

            probs = logits.softmax(dim=-1) # B, vocab_sz

            # Consider only the top 50 tokens to prevent shenanigans
            topk_probs, topk_indices = torch.topk(probs, 50, dim=-1) # B, 50
            new_ix = torch.multinomial(topk_probs, 1, replacement=True) # B, 1
            token_ix = torch.gather(topk_indices, -1, new_ix) # B, 1

            x = torch.cat((x, token_ix), dim=1)
    
    for i in range(x.shape[0]):
        this_row = x[i, :].tolist()
        decoded = enc.decode(this_row)
        print(f"> {decoded}")

    model.train(was_training)
    return x


if __name__ == "__main__":
    model = MyGPT2.from_pretrained("gpt2")
    print("no crash!")

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # This correctly replicates Karpthy's output.
    generate(model, "Four score and seven years ago", 30)