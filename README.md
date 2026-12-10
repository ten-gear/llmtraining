# tengear-llm

GPT-2 training scripts that use the published [`tengear`](https://www.npmjs.com/package/tengear) package.

```bash
npm install
npm run prepare:tinystories
npm run train:tinystories
```

The other datasets are `fineweb-edu`, `smol-smoltalk`, and the HellaSwag eval (`prepare:hellaswag`). Checkpoints land in `checkpoints/`, metrics in `logging/`, and encoded tokens in `data/`.

`train:smol-smoltalk` resumes from `checkpoints/fineweb-edu`.
