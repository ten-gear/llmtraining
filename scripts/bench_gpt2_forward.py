"""Time one GPT-2 training forward in PyTorch.

Matches llmtraining/src/gpt2_train.ts: batch 4, block 1024, vocab 50304, 12 pre-norm
blocks, RoPE on Q and K, causal attention, erf GELU. Autograd stays on.
Float32 storage, TF32 matmul, autocast disabled.

    python scripts/bench_gpt2_forward.py [warmup] [iters]
"""

import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

VOCAB = 50304
N_EMBD = 768
N_HEAD = 12
N_LAYER = 12
BLOCK_SIZE = 1024
BATCH_SIZE = 4
ROPE_THETA = 10000.0


def read_count(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if str(value) != raw or value < 1:
        raise SystemExit(f"{name} must be a positive integer, received {raw}")
    return value


def rope_tables(seq: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    index = torch.arange(half, dtype=torch.float32)
    freq = ROPE_THETA ** (-index * 2 / head_dim)
    position = torch.arange(seq, dtype=torch.float32)
    angle = position[:, None] * freq[None, :]
    return torch.cos(angle), torch.sin(angle)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Half-split rotation: first half pairs with second half. cos/sin are [seq, half].
    time = x.shape[-2]
    half = x.shape[-1] // 2
    cos_t = cos[:time][None, None, :, :]
    sin_t = sin[:time][None, None, :, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat((x0 * cos_t - x1 * sin_t, x1 * cos_t + x0 * sin_t), dim=-1)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, max_seq: int) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must divide by n_head")
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.norm1 = nn.LayerNorm(n_embd, eps=1e-5)
        self.q = nn.Linear(n_embd, n_embd)
        self.k = nn.Linear(n_embd, n_embd)
        self.v = nn.Linear(n_embd, n_embd)
        self.out_proj = nn.Linear(n_embd, n_embd)
        self.norm2 = nn.LayerNorm(n_embd, eps=1e-5)
        self.fc = nn.Linear(n_embd, 4 * n_embd)
        self.proj = nn.Linear(4 * n_embd, n_embd)
        cos, sin = rope_tables(max_seq, self.head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.norm1(x)
        batch, time, _channels = hidden.shape

        def heads(y: torch.Tensor) -> torch.Tensor:
            return y.view(batch, time, self.n_head, self.head_dim).transpose(1, 2)

        query = apply_rope(heads(self.q(hidden)), self.cos, self.sin)
        key = apply_rope(heads(self.k(hidden)), self.cos, self.sin)
        value = heads(self.v(hidden))
        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=True,
            scale=self.head_dim ** -0.5,
        )
        mixed = context.transpose(1, 2).contiguous().view(batch, time, -1)
        x = x + self.out_proj(mixed)
        return x + self.proj(F.gelu(self.fc(self.norm2(x)), approximate="none"))


class GPT2(nn.Module):
    def __init__(self, vocab: int, n_embd: int, n_head: int, n_layer: int, max_seq: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, n_embd)
        self.blocks = nn.ModuleList(TransformerBlock(n_embd, n_head, max_seq) for _ in range(n_layer))
        self.norm = nn.LayerNorm(n_embd, eps=1e-5)
        self.head = nn.Linear(n_embd, vocab)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def enable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        matmul.fp32_precision = "tf32"
    conv = getattr(torch.backends.cudnn, "conv", None)
    if conv is not None and hasattr(conv, "fp32_precision"):
        conv.fp32_precision = "tf32"


def tf32_enabled() -> bool:
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        return str(matmul.fp32_precision) == "tf32"
    return bool(matmul.allow_tf32) and torch.get_float32_matmul_precision() == "high"


def forward_once(model: GPT2, ids: torch.Tensor) -> None:
    logits = model(ids)
    torch.cuda.synchronize()
    del logits


def main() -> None:
    if len(sys.argv) > 3:
        raise SystemExit("usage: bench_gpt2_forward.py [warmup] [iters]")
    warmup = read_count(sys.argv[1], "warmup") if len(sys.argv) > 1 else 3
    iters = read_count(sys.argv[2], "iters") if len(sys.argv) > 2 else 10
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    enable_tf32()
    if not tf32_enabled():
        raise SystemExit("TF32 matmul is off")

    torch.set_grad_enabled(True)
    model = GPT2(VOCAB, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE)
    model.to(device="cuda", dtype=torch.float32)
    model.train()
    if any(parameter.dtype != torch.float32 or not parameter.is_cuda for parameter in model.parameters()):
        raise SystemExit("parameters must be CUDA float32")

    ids = torch.arange(BATCH_SIZE * BLOCK_SIZE, device="cuda") % VOCAB
    ids = ids.view(BATCH_SIZE, BLOCK_SIZE)
    count = sum(parameter.numel() for parameter in model.parameters())
    print(f"device cuda  dtype float32  autocast off  tf32 on  parameters {count}")

    with torch.autocast(device_type="cuda", enabled=False):
        if torch.is_autocast_enabled():
            raise SystemExit("autocast is enabled")
        for _ in range(warmup):
            forward_once(model, ids)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(iters):
            forward_once(model, ids)
        elapsed = time.perf_counter() - started

    mean_ms = elapsed / iters * 1000
    tokens_per_sec = BATCH_SIZE * BLOCK_SIZE / (mean_ms / 1000)
    print(f"forward mean {mean_ms:.3f} ms  tokens/s {tokens_per_sec:.1f}")


if __name__ == "__main__":
    main()
