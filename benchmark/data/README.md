# Raw data

| File | What it holds |
|---|---|
| `results.json` | every timed image of version 2.0: group, settings, seed, start and seconds |
| `results_v1.2.json` | every timed image of the first paper, including the kernel stages |
| `length.json`, `order.json` | the effect of the prompt, measured with version 1.2 |
| `model_level.json` | single model runs: change of the output, and GPU time per kernel in milliseconds |
| `guidance.json` | what the negative prompt does in each step, in percent of the step's output |
| `ideas.json` | every tested way to save negative runs, with time and similarity |
| `similarity.json` | similarity (SSIM) of the test pictures to normal ComfyUI's and to 1660BOLT+'s |

`../figures.py` draws the paper's graphs from these files.
