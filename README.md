## TenGear GPT-2

A 162M parameter GPT-2 trained with the published [`tengear`](https://www.npmjs.com/package/tengear) package. Pretraining ran for 2,000,000 steps on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) sample-10BT, about 8 billion tokens. Supervised tuning then ran for 200,000 steps on [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), 819.2 million tokens, starting from the FineWeb-Edu weights.

Weights: https://huggingface.co/alexwmson/TenGear-llm.

## Results

| Stage | Tokens | Validation loss | HellaSwag |
| --- | --- | --- | --- |
| FineWeb-Edu | 8.192 billion | 2.934 | 0.319 |
| Smol-SmolTalk | 819.2 million | 1.423 | 0.317 |

The HellaSwag column is the full validation set, from `logging/<run>/hellaswag-full.txt`. The curves below are the 512-example monitor logged every 10,000 steps.

![Validation loss](docs/val_loss_light.png#gh-light-mode-only)
![Validation loss](docs/val_loss_dark.png#gh-dark-mode-only)

FineWeb-Edu validation is next-token loss on shard 013, a held-out slice of sample-10BT. Smol-SmolTalk validation is assistant-token loss on the official test split. Each point is the mean of the first 100 batches, 409,600 tokens, logged every 10,000 steps.

![HellaSwag](docs/hellaswag_light.png#gh-light-mode-only)
![HellaSwag](docs/hellaswag_dark.png#gh-dark-mode-only)

Each point is the accuracy on a 512 sample of HellaSwag validation examples for speed. The full-set scores are the ones in the table.

## Training

| | |
| --- | --- |
| Parameters | 162,373,248 |
| Shape | vocab 50,304, width 768, 12 layers, 12 heads, context 1,024 |
| Block | pre-norm residual, LayerNorm ε = 1e-5, exact GELU |
| Attention | separate Q, K, V, and output projections, each with a bias. RoPE on Q and K, θ = 10,000, rotate-half, full head dimension |
| Embeddings | untied `embed.table` and output head |
| Tokenizer | GPT-2 byte-pair encoding. Token 50256 is `<\|endoftext\|>`. Ids 50257–50303 are unused |
| Initialization | normal with standard deviation 0.02. Residual projections are scaled by 1/sqrt(2 × 12) |
| Optimizer | AdamW, β₁ = 0.9, β₂ = 0.95, ε = 1e-8, weight decay 0.01 |
| Schedule | For FineWeb-Edu: peak learning rate 6e-4, 10,000-step warmup, cosine down to 6e-5. For Smol-SmolTalk: peak learning rate 6e-5, 4,000-step warmup, cosine down to 6e-6 |
| Batch | 4 sequences of 1,024 tokens. Gradients accumulate for x micro-batches, before a step. For FineWeb-Edu this was [8, 16, 32, 64], one index for each quarter. For Smol-SmolTalk it used a flat [8]. |
| Pretrain data | FineWeb-Edu sample-10BT. Shards 000–012 are train. Shard 013 is validation |
| Supervised data | Smol-SmolTalk train split. The official test split is validation. Loss is on assistant tokens and the `<\|endoftext\|>` after each assistant turn. Role headers, user text, and the newlines between turns are left out |
| Supervised start | weights loaded from `checkpoints/fineweb-edu`. AdamW state and the learning-rate schedule start over |
| Checkpoints | every 10,000 steps, in `checkpoints/fineweb-edu` and `checkpoints/smol-smoltalk` |
| Metrics | `logging/<run>/metrics.csv` -> step, train loss, validation loss, learning rate, tokens seen, tokens/sec, step time, gradient norm, weight norm, peak memory, HellaSwag |

## Reproduce

You'll need Node and npm. Training calls `initBackend({ backend: "auto" })`, which uses the CUDA build of TenGear when an Nvidia GPU is available, otherwise it tries using WebGPU. Preparing FineWeb-Edu downloads the sample-10BT shards, about 28 GB of parquet, then encodes them with the GPT-2 tokenizer.

```bash
npm install
npm run prepare:fineweb-edu
npm run train:fineweb-edu -- 2000000
npm run prepare:smol-smoltalk
npm run train:smol-smoltalk -- 200000
```

`train:smol-smoltalk` reads `checkpoints/fineweb-edu`. Encoded tokens are stored in `data/`, checkpoints in `checkpoints/`, and metrics in `logging/`.

If you want to run something smaller, try TinyStories:

```bash
npm run prepare:tinystories
npm run train:tinystories -- 133722
```

133722 steps is ~1 epoch of the full dataset.

## Example output

Here's a quick example of the models output, it's trained to produce text starting after 'assistant', and it's trained to end the turn on it's own.

```
user
What color is the sky
assistant
The sky is a deep, rich blue, with a gentle, ethereal glow that seems to emanate from the very fabric of reality. It's a color that's both calming and mesmerizing, a reminder of the beauty and wonder that lies just beyond the edge of our mundane reality.
```
