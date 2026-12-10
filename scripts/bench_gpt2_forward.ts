// Time one GPT-2 training forward in tengear.
// Same shape as bench_gpt2_forward.py and gpt2_train.ts. Float32 storage.
// cuBLAS stays on CUBLAS_DEFAULT_MATH, which runs SGEMM in TF32. Autograd stays on.
//
//   tsx scripts/bench_gpt2_forward.ts [warmup] [iters]

import { getBackend, getBackendKind, initBackend, Tensor, tensorScope, TensorData, writeStorage } from "tengear";
import { GPT2 } from "../src/gpt2_train.js";

const VOCAB = 50304;
const N_EMBD = 768;
const N_HEAD = 12;
const N_LAYER = 12;
const BLOCK_SIZE = 1024;
const BATCH_SIZE = 4;

function readCount(raw: string | undefined, name: string, fallback: number): number {
    if (raw === undefined)
        return fallback;
    const value = Number(raw);
    if (!Number.isInteger(value) || value < 1)
        throw new Error(`${name} must be a positive integer, received ${raw}`);
    return value;
}

function parameterCount(model: GPT2): number {
    return model.parameters().reduce((total, parameter) => {
        const value = parameter.value;
        return total + (value instanceof Tensor ? value.size() : 1);
    }, 0);
}

function tokenIds(batch: number, time: number, vocab: number): Tensor {
    const values = new Float32Array(batch * time);
    for (let i = 0; i < values.length; i++)
        values[i] = i % vocab;
    const data = TensorData.empty([batch, time]);
    writeStorage(data._storage, values);
    return new Tensor(data);
}

// Synchronize before the scope releases the activations the forward just wrote.
async function forwardOnce(model: GPT2, ids: Tensor): Promise<void> {
    await tensorScope(async () => {
        const logits = model.forward(ids);
        await getBackend().synchronize();
        return logits.shape();
    });
}

const warmup = readCount(process.argv[2], "warmup", 3);
const iters = readCount(process.argv[3], "iters", 10);
if (process.argv.length > 4)
    throw new Error("usage: bench_gpt2_forward.ts [warmup] [iters]");

await initBackend({ backend: "cuda" });
if (getBackendKind() !== "cuda")
    throw new Error(`CUDA is required, backend is ${getBackendKind()}`);

const model = new GPT2(VOCAB, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE);
model.train();
const ids = tokenIds(BATCH_SIZE, BLOCK_SIZE, VOCAB);
console.log(`device cuda  dtype float32  autocast off  tf32 on  parameters ${parameterCount(model)}`);

for (let i = 0; i < warmup; i++)
    await forwardOnce(model, ids);

const started = performance.now();
for (let i = 0; i < iters; i++)
    await forwardOnce(model, ids);
const meanMs = (performance.now() - started) / iters;
const tokensPerSec = BATCH_SIZE * BLOCK_SIZE / (meanMs / 1000);
console.log(`forward mean ${meanMs.toFixed(3)} ms  tokens/s ${tokensPerSec.toFixed(1)}`);
