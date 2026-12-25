# 1660BOLT+ and 1660LS+: one-megapixel images in under 40 seconds on a graphics card without tensor cores

*Silveroni, with Claude (Anthropic). December 2026, second version. Not peer reviewed.*

## Abstract

The GTX 16-series is still common in home computers, but it lacks the tensor cores that modern image generators rely on for speed. We present two ComfyUI nodes for these cards. **1660BOLT+** runs the INT8 layers and the attention of a diffusion transformer with CUDA kernels written for the TU116 chip. **1660LS+** builds on it and computes the negative prompt in fewer model runs. On a GTX 1660 Ti, a 5-billion-parameter MOSS-Image model makes an 832×1248 picture with 10 steps and CFG 1.4 in 160 s with normal ComfyUI, 62 s with 1660BOLT+ and **38 s** with 1660LS+, 4.2 times faster. Steps, CFG, resolution, model and clock speeds are the same in all three.

1660LS+ rests on two observations, each with a short derivation. After the first steps, the effect of the negative prompt shrinks at a rate that follows from the noise schedule and soon drowns in rounding noise, so later steps can do without its model run. And in the first step, which starts from pure noise, the negative prompt's run hardly depends on the seed, so it can be kept and reused. Together they reduce 20 model runs to 12.

The pictures are not identical to ComfyUI's. In four test scenes they differ about as much as ComfyUI's own pictures do when the input changes by a single rounding step. We found no loss of quality, but 1660LS+ can change a detail, such as the headlights of a car.

**Contents:** [1 Introduction](#1-introduction) · [2 Background](#2-background) · [3 1660BOLT+](#3-1660bolt-faster-kernels) · [4 1660LS+](#4-1660ls-fewer-runs-for-the-negative-prompt) · [5 Setup](#5-experimental-setup) · [6 Results](#6-results) · [7 What didn't work](#7-what-didnt-work) · [8 Limitations](#8-limitations) · [9 Repeat it](#9-repeat-the-measurements) · [10 Conclusion](#10-conclusion)

## 1. Introduction

A GTX 1660 Ti has 6 GB of memory and no tensor cores, the units that multiply small matrices in one instruction on RTX cards. Software for INT8 models is mostly written for those units and falls back to general routines on a 16-series card.

The project started with a question from the card's owner: can software alone make this faster? The rules were strict:

- exactly 10 steps and CFG 1.4, at 832×1248
- the same model, with no distilled or retrained version
- no overclocking and no new hardware
- the negative prompt acts in every step
- no visible loss in quality

The first target was 60 s for one image, the second 40 s. This second version of the paper adds 1660LS+ (section 4), the measurements behind it and a new set of timings. Its contributions are:

1. four sets of INT8 kernels for a chip without tensor cores, which reach up to 83% of its measured peak speed (section 3)
2. a recording of what the negative prompt does in each of 10 steps, and how much of that is rounding noise (section 4.1)
3. a rule for how its effect fades, and the reason why its first run can be reused for other seeds (sections 4.2 and 4.3)
4. the ideas that failed, with their numbers (section 7)

## 2. Background

### 2.1 The model

MOSS-Image [1] is a diffusion transformer. We used the community checkpoint Jib Mix Moss V4:

| | |
|---|---|
| Layers | 42, each with attention and a gated feed-forward part |
| Width | 3,072 values per token, 24 attention heads of 128 |
| Feed-forward | 3,072 → 2 × 8,192 → 3,072 |
| Parameters | 5.1 billion, 4.8 billion of them in 168 INT8 layers |
| Size on disk | 5.4 GB |
| Tokens at 832×1248 | 4,056 for the picture, plus the prompt |
| Work per model run | 23.8 trillion multiply-adds: 19.5 in the INT8 layers, 4.3 in attention |

It is a flow model. Training mixes a picture x₀ with noise ε to x = (1 − σ)·x₀ + σ·ε. The network's raw output is the direction v = ε − x₀, which gives a prediction of the finished picture: x₀ = x − σ·v. All formulas below use this prediction, as ComfyUI's samplers do.

Sampling starts at the noise level σ = 1, pure noise, and walks to σ = 0. Our ten steps are at σ = 1.000, 0.978, 0.948, 0.904, 0.836, 0.720, 0.500, 0.257, 0.117 and 0.043.

### 2.2 Guidance and the negative prompt

In every step the model runs twice. It predicts the finished picture once with the prompt, *c*, and once with the negative prompt, *u*. Classifier-free guidance (CFG) [3] steers with the difference:

> result = c + (w − 1) · d, with d = c − u and w = CFG = 1.4

Ten steps are therefore 20 model runs, and about half of the time goes into the negative prompt.

Others have looked for savings here. Adaptive Guidance [4] stops the second run once both predictions have converged. Guidance in a limited interval [5] is only applied at middle noise levels, because it does little at low ones and harm at high ones. Compress Guidance [6] applies it in a small part of the steps. FasterCache [7] reuses the difference from earlier steps and corrects its coarse and fine detail. These methods were built for more steps, between which little changes. With ten steps and a weak CFG, our recordings look different (section 4.1). Our question is also narrower: not which guidance gives the better picture, but how to get the *same* picture with fewer runs.

### 2.3 The format

The weights are stored in INT8 with one scale per output value. *ConvRot* [2] multiplies every group of 256 values with a Hadamard matrix before rounding. This spreads extreme values over the whole group, so that 8 bits are enough. The activations are rotated in the same way at run time and rounded with one scale per token. Because the matrix is orthogonal, the two rotations cancel out in the product.

### 2.4 The card

The TU116 chip has 1,536 ordinary cores in 24 processors and 288 GB/s of memory bandwidth. Its cores have an instruction called `dp4a`, which multiplies four pairs of 8-bit numbers and adds the results to a running sum. A test program that does nothing but calculate on registers gives the card's real peak:

| Number format | Trillion multiply-adds per second |
|---|---|
| INT8 (`dp4a`) | 11.3 |
| Half precision (fp16) | 5.8 |
| Single precision (fp32) | 2.9 |

INT8 is the fastest way to do matrix math on this card, if memory can keep up.

### 2.5 The baseline

We compare with ComfyUI 0.43.0 and comfy-kitchen 0.2.45, its library of fast kernels. This baseline already uses INT8 for both the matrix multiplications and the attention, so it is not an artificially slow one.

## 3. 1660BOLT+: faster kernels

![One run of the model: 6.8 s of GPU time in normal ComfyUI, 3.3 s with 1660BOLT+](images/gpu_time.png)

A profile of one model run shows three costs: the heavy math, many small steps in between, and copying weights that don't fit on the card. We worked on the first two.

### 3.1 The matrix kernel

Every INT8 layer computes

> y[m, n] = sₓ[m] · s_w[n] · Σₖ X[m, k] · W[n, k]

with the sum exact in 32-bit integers. The hard part is not the arithmetic but getting the numbers to it in time.

**Block: enough work per fetched byte.** A block of 8 × 16 threads computes 128 × 128 results together. For every k it fetches 256 bytes from video memory and does 16,384 multiply-adds with them, 64 per byte. At the speed we reach, that is about 147 GB/s, half of what the card's memory delivers. Blocks of 64 × 64 results would need all of it.

**Tile: enough work per shared-memory read.** Each thread holds a tile of 16 × 8 sums in registers. A word of W that it reads from shared memory then feeds 16 `dp4a` instructions, and a word of X feeds 8:

```c
for (int q = 0; q < 8; q++) {                      // 16 values of k in each pass
    for (int j = 0; j < 8; j++) b[j] = sw[q][j][SKEW(ty, q)];
    for (int i = 0; i < 16; i++) {
        uint4 a = sx[q][i][SKEW(tx, q)];           // 16 bytes of one row of X
        for (int j = 0; j < 8; j++) {
            acc[i][j] = __dp4a(a.x, b[j].x, acc[i][j]);
            acc[i][j] = __dp4a(a.y, b[j].y, acc[i][j]);
            acc[i][j] = __dp4a(a.z, b[j].z, acc[i][j]);
            acc[i][j] = __dp4a(a.w, b[j].w, acc[i][j]);
        }
    }
}
```

One pass is 24 reads for 512 `dp4a`. The tile can't be larger: with its inputs it fills 254 of the 255 registers a thread may use.

**Two blocks per processor.** The block walks along k in rounds of 128 values. All fetches of a round leave together, so the wait for video memory is paid once per round, not once per value. Registers and shared memory leave room for a second block on each processor, which computes while the first one waits.

**Bank shifting.** This was the largest single gain. Shared memory has 8 banks of 16 bytes, and threads that use the same bank at the same time must queue. In the obvious layout, the 32 threads of a group store their words to a single bank. We store word q of row position t at position

> SKEW(t, q) = (t & ~7) | ((t + q) & 7)

so that both the stores and the later reads spread over all eight banks.

The scales are multiplied in the same order as in comfy-kitchen, so the result is bit-for-bit the same.

### 3.2 Attention entirely in INT8

Attention compares every token with every other one: about 4,096 × 4,096 scores for each of the 24 heads. As in FlashAttention [8], the scores never leave the chip. A block of 256 threads computes 128 rows of one head and walks over all keys, 128 at a time. For row i and the keys j of a round:

1. **Scores.** The exact integer product of query and key becomes a base-2 logarithm: sᵢⱼ = log₂(e) · (Qᵢ·Kⱼ) · σ(qᵢ) · σ(kⱼ) / √128 + log₂ σ(vⱼ), where σ(·) are the INT8 scales.
2. **Probabilities.** With tᵢ the largest score of the round, pᵢⱼ = 2^(sᵢⱼ − tᵢ) is rounded to a byte.
3. **Values.** The bytes are multiplied with the INT8 values, again with `dp4a`.
4. **Running sums.** If tᵢ is a new maximum, everything summed so far shrinks by 2^(old − new). At the end the sum is divided by the total probability.

Three ideas keep the error low:

- **Rotation.** A Hadamard transform over the 128 values of a head spreads extreme values in queries, keys and values. It cancels out in the first product and is undone after the second.
- **Scales move into the probabilities.** Every value row has its own scale, the term log₂ σ(vⱼ) above. The values stay in INT8, and the 8 bits go where they matter most.
- **Rounding errors are passed on.** The error of one rounded probability is added to the next one, as in image dithering.

### 3.3 Merged layers

Between the large steps, a layer normalizes, scales, shifts, rotates, rounds, activates and adds. As separate steps, each one reads and writes the whole tensor in video memory. We moved them into their neighbours. One layer now takes twelve kernel launches:

| Launch | Kernel | What it does in one pass |
|---|---|---|
| 1 | rotate and round | RMS norm, scale and shift from the time step, ConvRot rotation, rounding |
| 2 | matrix | projection to queries, keys and values |
| 3, 4 | position and round | RMS norm per head, rotary position, rotation, rounding (queries, keys) |
| 5 | round | rotation and rounding (values) |
| 6 | attention | section 3.2 |
| 7 | rotate and round | rotation, rounding |
| 8 | matrix + add | output projection, gate, addition to the main path |
| 9 | rotate and round | as launch 1 |
| 10 | matrix + activation | up-projection and the activation 25 tanh(h/25) · 4 tanh(g/4) · sigmoid(g) of value h and gate g, written in fp16 |
| 11 | rotate and round | rotation, rounding |
| 12 | matrix + add | down-projection, gate, addition to the main path |

The rounding kernel keeps a whole token in the registers of one block of up to 512 threads, so it reads and writes each value once. These small steps fell from 1.12 s to 0.11 s per run.

### 3.4 Fast activation

With the merged layers switched off, comfy-kitchen's own kernel combines activation, rotation and rounding. The widest layer needs exactly the 48 KB of shared memory that this card has, but the library's check asks for less than that and takes the slow route. We allow the exact fit. About 1 value in 100,000 rounds to a neighbouring step.

### 3.5 Safety

On first use, the node compares its kernels with the operations they replace, using random data. If they disagree, it switches them off and ComfyUI continues as usual. Anything the kernels don't cover, such as masks, reference images, training or other nodes' patches, also goes to ComfyUI's own code. ComfyUI's files are not changed.

## 4. 1660LS+: fewer runs for the negative prompt

After section 3, a model run is close to the card's limit (section 6.3). What is left is to need fewer of them.

![Grid of model runs: 20 for normal ComfyUI and 1660BOLT+, 12 for 1660LS+, 11 with the faster setting](images/runs.png)

### 4.1 What the negative prompt does in each step

We recorded both predictions in all ten steps for two scenes, the portrait with three seeds and the library with two, always with a real run for both prompts. To tell signal from noise, one picture per scene also ran every step a second time with its input multiplied by 1.00000012, one rounding step of a 32-bit number. What comes out the same is signal, the rest is noise.

![What the negative prompt adds to each step, from 17% in step 1 to 1% in step 10, next to the rounding noise of one model run](images/guidance.png)

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Noise level σ | 1.000 | 0.978 | 0.948 | 0.904 | 0.836 | 0.720 | 0.500 | 0.257 | 0.117 | 0.043 |
| Added by the negative prompt, portrait | 17.1% | 13.5% | 7.1% | 4.5% | 2.5% | 1.5% | 1.3% | 1.4% | 1.3% | 1.0% |
| Added by the negative prompt, library | 17.6% | 15.5% | 15.9% | 7.6% | 4.4% | 2.5% | 1.8% | 1.6% | 1.5% | 1.1% |
| Rounding noise of one model run, portrait | 0.7% | 1.7% | 2.2% | 1.7% | 1.7% | 1.8% | 2.4% | 3.1% | 2.9% | 2.3% |
| Rounding noise of one model run, library | 1.1% | 2.6% | 5.5% | 4.0% | 3.3% | 2.9% | 2.9% | 3.4% | 3.3% | 2.6% |
| Part of the difference that repeats, portrait | 100% | 100% | 99% | 97% | 94% | 77% | 45% | 27% | 16% | 9% |
| Part of the difference that repeats, library | 100% | 100% | 98% | 95% | 91% | 80% | 59% | 31% | 21% | 12% |
| Direction shared with the step before, portrait |  | 0.33 | 0.23 | 0.48 | 0.43 | 0.36 | 0.18 | 0.09 | 0.09 | 0.06 |
| Direction shared with the step before, library |  | 0.44 | 0.17 | 0.02 | 0.07 | 0.09 | 0.09 | 0.09 | 0.11 | 0.09 |

The first four rows are shares of the step's whole output. The direction is 1 when two differences point the same way, and 0 when they have nothing in common.

Three things stand out:

- **It fades.** The negative prompt adds about 17% to the output of the first step and 1% to that of the last. From step 6 on, that is less than the rounding noise of a single model run.
- **It turns.** The difference of one step has little in common with the one before, as the last two rows show. Caching methods such as FasterCache [7] reuse the difference over several steps, but they take many small steps. We take ten large ones. So in steps 2 and 3, nothing cheap can replace a real run.
- **The rest is noise.** Up to step 5, at least 90% of the difference comes out the same when the step is repeated. In steps 8 to 10 it is 9 to 31%.

### 4.2 The fading rule

How large should the difference be in a step where it isn't computed? The mixture x = (1 − σ)·x₀ + σ·ε has an answer. By Tweedie's formula, the best prediction of the picture is

> E[x₀ | x] = (x + σ² ∇ log p(x)) / (1 − σ)

This holds for the prompt and for the negative prompt. In the difference of the two, x cancels out:

> d(σ) = σ² / (1 − σ) · g, with g = ∇ log p(x | prompt) − ∇ log p(x | negative prompt)

The first factor depends on the noise level only and falls quickly. The second is a direction: the change of x that makes the prompt more likely and the negative prompt less. 1660LS+ keeps g from the last real run, at noise level σₗ, and applies the known factor:

> d(σ) ≈ d(σₗ) · [σ² / (1 − σ)] / [σₗ² / (1 − σₗ)]

**Example.** The last real run of our ten steps is step 3, at σₗ = 0.948. Its factor is 0.948² / 0.052 = 17.3. Step 6, at σ = 0.720, has 0.720² / 0.280 = 1.85. So step 6 uses the difference of step 3 times 1.85 / 17.3 = 0.11. For all steps:

| Step | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| Noise level σ | 0.948 | 0.904 | 0.836 | 0.720 | 0.500 | 0.257 | 0.117 | 0.043 |
| Part of step 3's difference that is used | 1 | 0.50 | 0.25 | 0.11 | 0.029 | 0.005 | 0.0009 | 0.0001 |

We found the rule the other way round. We first fitted how the recorded difference shrinks, and derived the formula afterwards. The dashed lines in the graph above show it, anchored at step 3. In steps 4 to 6 it gives 86 to 108% of the measured size in the library and 65 to 81% in the portrait. After that the measured difference stays larger, but more and more of it is rounding noise.

The rule gives about the right size, but not the right direction. This graph shows what that costs:

![Error of the output without a real negative run: 6 to 19% when the difference is kept at full strength, falling below the rounding noise when it fades](images/stand_in.png)

Keeping the difference at full strength is clearly wrong. With fading, the error falls to the level of the rounding noise by step 6 or 7. But leaving the difference out is just as good by this measure, and better in steps 4 to 6 of the library: the right size doesn't help when the direction is wrong.

The finished pictures agree. This is their similarity to 1660BOLT+ after three real negative runs:

| Difference in steps 4 to 10 | Portrait | Library |
|---|---|---|
| Fading | 0.982 | 0.902 |
| Left out | 0.979 | 0.914 |
| Kept at full strength | 0.905 | 0.808 |

So the gain comes from knowing which runs matter, not from the fading itself. We kept the fading because it costs nothing, and because our rule was that the negative prompt acts in every step.

A higher CFG makes the same mistake larger. The error of the result is (w − 1) times the error of d, so at CFG 2.5 every value in this graph would be 1.5 / 0.4 = 3.75 times as high.

### 4.3 The first step belongs to the prompt, not to the seed

At σ = 1 the input is pure noise. It holds nothing of a picture, so the best prediction can't depend on it: E[x₀ | x, prompt] is simply E[x₀ | prompt], an average of all pictures that fit the prompt. A real network is not perfect, but it comes close:

![Error when a result of another seed is used: 6 to 7% for the negative prompt's run in step 1, 71% and more from step 2 on](images/first_step.png)

In step 1, the negative prompt's run with another seed's noise is off by only 6 to 7% of the difference. In the output of the step that is about 1%, as much as the rounding noise of one model run. In step 2 the input holds 2.2% picture, and that is already enough to make a borrowed run useless.

So 1660LS+ runs the negative prompt once on a fixed noise, keeps the result (2 MB), and uses it in the first step of every later picture. The fixed noise matters: a seed gives the same picture, whatever was made before it. Our first version remembered the difference d of an earlier picture instead. That was less accurate (12 to 21%), only helped when both prompts were repeated, and made a picture depend on the one before it.

### 4.4 The schedule

```text
size(σ) = σ² / (1 − σ)          (the σ in the denominator is capped at 0.99, because the first step has σ = 1)

in each step, with noise level σ and input x:
    c = model(x, prompt)
    if σ = 1 and there is a remembered run for this negative prompt:   u = remembered run
    else if σ > negative_until:                                        u = model(x, negative prompt)
    else:                                                              u = c − d_last · size(σ) / size(σ_last)
    after a remembered or real run:                                    d_last, σ_last = c − u, σ
    hand c and u to the sampler
```

`negative_until` is a noise level, not a number of steps, so other step counts and schedulers get a fitting number of real runs. The default of 0.93 means the first three of our ten steps, and 0.96 the first two. For other settings, MOSS-Image's noise schedule gives:

| Model runs per picture, by number of steps | 8 | 10 | 15 | 20 | 25 | 30 | 40 |
|---|---|---|---|---|---|---|---|
| Two runs per step | 16 | 20 | 30 | 40 | 50 | 60 | 80 |
| 1660LS+, `bong_tangent` | 9 | 12 | 18 | 25 | 31 | 38 | 51 |
| 1660LS+, `simple` | 10 | 12 | 19 | 25 | 31 | 38 | 50 |
| 1660LS+, `beta` | 10 | 13 | 19 | 26 | 33 | 39 | 53 |

Between 34 and 44% of the runs fall away, whatever the step count, because 25 to 35% of the steps lie above σ = 0.93. We have looked at pictures with 10 and 20 steps only.

The sampler still receives both predictions in every step. CFG and everything built on it work as before.

### 4.5 Implementation

The node wraps two functions that ComfyUI offers for this: the one that starts a sampling run, and the one that computes both predictions of a step. Nothing in ComfyUI is overwritten.

- **What a remembered run belongs to:** a fingerprint of everything the negative prompt gives the model, the model with its LoRAs, and the picture size. The 16 most recent ones are kept in main memory until ComfyUI closes. A change of model or kernel switches clears them.
- **When it steps back:** models that are not flow models, and prompts with a time range or hooks, keep their two runs per step.
- **Other cards:** this part of the node uses no special kernels. On a card the kernels don't support, it works with ComfyUI's own.

## 5. Experimental setup

| | |
|---|---|
| Graphics card | GTX 1660 Ti 6 GB, stock clocks, about 1,890 MHz during the tests |
| Processor, memory | Intel Core i5-10400F, 16 GB |
| System | Linux 7.2, driver 615.71, CUDA compiler 13.4 |
| Software | ComfyUI 0.43.0, PyTorch 2.14.1+cu130, comfy-kitchen 0.2.45, Python 3.12 |
| Model | Jib Mix Moss V4, INT8 ConvRot |
| Text encoder, VAE | Qwen3.5 9B W4A8, FLUX.2 small VAE |
| Settings | 832×1248, 10 steps, CFG 1.4, `er_sde` [9], `bong_tangent` (from the RES4LYF add-on) |

Times are ComfyUI's own, from the start of a job to the saved image. The first image after a restart is not counted. In the main test all versions took turns, in forward and in backward order, so that a warm card could not favour one of them. A desktop with a browser was running, as it would be at home.

Similarity is SSIM, computed on the full-size RGB pictures with scikit-image's default settings. 1 means identical.

The kernel stages (6.2), the profile (6.3) and the effect of the prompt (6.5) were measured with version 1.2, and the matrix and attention kernels have not changed since. The pictures of normal ComfyUI and 1660BOLT+ in section 6.4 and their times with a new prompt also come from that session. Everything else was measured with version 2.0. The prompts are in the [appendix](#appendix-test-prompts).

## 6. Results

### 6.1 Speed

![Time for one image. Same prompt again: 160, 62 and 38 s. New prompt: 199, 79 and 52 s](images/speed.png)

| Same prompt again | Model runs | Times | Average | Speed-up | Energy |
|---|---|---|---|---|---|
| Normal ComfyUI | 20 | 159.8, 159.2, 160.5 s | 159.9 s | | 4.7 Wh |
| 1660BOLT+ | 20 | 62.6, 62.0, 62.0 s | 62.2 s | 2.6× | 2.2 Wh |
| 1660LS+, first image with a negative prompt | 13 | 41.2, 41.3, 40.9 s | 41.2 s | 3.9× | 1.4 Wh |
| **1660LS+** | 12 | 38.2, 38.3, 37.9 s | **38.1 s** | **4.2×** | 1.3 Wh |
| 1660LS+ with `negative_until` 0.96 | 11 | 35.2, 35.1, 34.9 s | 35.0 s | 4.6× | 1.2 Wh |

Energy is the card's own power reading, taken every two seconds, times the duration. In the first paper's session a day earlier, normal ComfyUI needed 155.5 s and 1660BOLT+ 63.3 s. Differences of 2 to 3% between sessions are normal.

With a new prompt, the text encoder and the image model have to swap places, because their 7.3 and 5.4 GB don't fit on the card together. Averages of the four test scenes:

| New prompt every time | Average | Speed-up |
|---|---|---|
| Normal ComfyUI | 199.5 s | |
| 1660BOLT+ | 79.2 s | 2.5× |
| **1660LS+** | **52.1 s** | **3.8×** |

Reading a new prompt takes 14 to 16 s in all three versions. Normal ComfyUI loses another 25 s, because its model runs are slower with these prompts than with the main test's (section 6.5).

### 6.2 What each part adds

The two nodes save time in two independent ways: a cheaper model run, and fewer of them.

| | 20 model runs | 12 model runs |
|---|---|---|
| ComfyUI's kernels | 159.9 s | 91.1 s |
| Our kernels | 62.2 s (1660BOLT+) | **38.1 s (1660LS+)** |

The number at the top right is a single image. It was made without our library, so that the node fell back to ComfyUI's kernels.

![Seconds per image against model runs per image, one line for ComfyUI's kernels and one for ours](images/cost.png)

With our kernels the times lie on a straight line: 2.0 s plus 3.0 s for every model run. So each negative run that falls away saves 3 s. With ComfyUI's kernels it saves 8 to 9 s.

The kernels themselves were built up in stages:

![Time for a 4-step image, from 64.4 s to 25.9 s in six stages](images/ablation.png)

The matrix kernel and the attention kernel bring the most. Each row was measured twice, once going up the list and once going down.

### 6.3 Where the time goes now

| Seconds of GPU time per model run | Normal ComfyUI | 1660BOLT+ and 1660LS+ |
|---|---|---|
| Matrix multiplies and attention | 5.24 | 2.74 |
| Small steps in between | 1.12 | 0.11 |
| Copying weights to the card | 0.46 | 0.47 |

The copies partly run while the card computes, so a run takes less time than the sum.

How close is the heavy math to the card's peak of 11.3 trillion multiply-adds per second?

| Work in one model run | Multiply-adds | Time | Speed | Share of the peak |
|---|---|---|---|---|
| Projection to queries, keys and values | 4.9 trillion | 0.53 s | 9.1 trillion/s | 81% |
| Up-projection with its activation | 8.7 trillion | 0.93 s | 9.4 trillion/s | 83% |
| Output and down-projection with their additions | 6.0 trillion | 0.63 s | 9.4 trillion/s | 83% |
| Attention | 4.3 trillion | 0.63 s | 6.9 trillion/s | 61% |
| **Together** | 23.8 trillion | 2.72 s | 8.7 trillion/s | 77% |
| The same work in normal ComfyUI | 23.8 trillion | 5.24 s | 4.5 trillion/s | 40% |

Attention stays further from the peak because of its probabilities. For every 4,096 `dp4a`, a thread also executes about 1,100 floating-point instructions, and both kinds share the same units. We don't expect large further gains from faster kernels.

![Where the time of one image with a new prompt goes](images/picture_time.png)

With 1660LS+, the negative prompt takes 6 s of an image. The largest part left is the ten runs with the prompt. With a new prompt, reading it comes second. Most of that is loading the two models in turn, which the nodes don't change.

### 6.4 Image quality

Turning on approximate math always changes the picture a little. The question is whether it makes it *worse*, or only *different*. Two controls give a scale:

- **One rounding step:** normal ComfyUI again, with the model's input multiplied by 1.00000012, the smallest change that 32-bit numbers can hold.
- **No negative prompt:** 1660BOLT+ at CFG 1. This is what a picture loses when the negative runs are simply left out.

![Similarity to the normal picture for four scenes](images/quality.png)

| Similarity to normal ComfyUI's picture | Portrait | Diner | Library | Anime |
|---|---|---|---|---|
| One rounding step changed | 0.976 | 0.884 | 0.535 | 0.837 |
| 1660BOLT+ | 0.966 | 0.900 | 0.541 | 0.896 |
| **1660LS+** | **0.967** | **0.873** | **0.590** | **0.897** |
| 1660LS+ at 0.96 | 0.955 | 0.868 | 0.553 | 0.859 |
| No negative prompt | 0.878 | 0.726 | 0.456 | 0.671 |

Both nodes stay about as close to normal ComfyUI as ComfyUI stays to itself after one rounding step. The library shows what that means: its picture is so sensitive that every version draws another staircase, the control too.

![Library with a spiral staircase, four versions: normal, one rounding step changed, 1660BOLT+, 1660LS+](images/compare_library.jpg)

Measured against 1660BOLT+, the change that comes from saving runs is visible on its own:

| Similarity to 1660BOLT+'s picture | Portrait | Diner | Library | Anime |
|---|---|---|---|---|
| **1660LS+** | **0.963** | **0.886** | **0.733** | **0.920** |
| 1660LS+ at 0.96 | 0.947 | 0.880 | 0.727 | 0.875 |
| No negative prompt | 0.883 | 0.740 | 0.429 | 0.685 |

SSIM can't tell worse from different, so we also compared all pictures side by side:

- **1660BOLT+** changes only small things in the background, apart from the staircase.
- **1660LS+** can change larger details. In the diner scene the red car has two headlights instead of four, and the white car is another model. The control does such things as well: its anime girl loses the fur collar, which 1660LS+ keeps.
- **1660LS+ at 0.96** changes more. The anime girl has no scarf and no fur collar, and the white car is a van.
- **No negative prompt** gives clearly other pictures. The man in the library is gone, and the anime girl stands differently. So 1660LS+ is not simply a CFG of 1: the negative prompt keeps its effect.

![The library with 20 model runs, with 1660LS+ and without a negative prompt. Only the last one is another picture](images/no_negative.jpg)

The other three scenes in normal ComfyUI, 1660BOLT+ and 1660LS+:

![Portrait in an autumn park, three nearly identical versions](images/compare_portrait.jpg)

![Red car in front of a diner, three versions with small differences](images/compare_diner.jpg)

![Girl with fennec ears on a station platform, three versions with small differences](images/compare_anime.jpg)

We found no blur, noise or broken details that only appeared with one of the nodes.

### 6.5 The effect of the prompt

![Three-step test images take 55 to 58 s in normal ComfyUI and 19 to 21 s with 1660BOLT+, for prompts from 8 to 64 words](images/prompt_length.png)

The length of the prompt hardly matters: from 8 to 64 words, both versions stay within about 8% of their fastest time. A detailed prompt of 191 tokens costs little more: 63.6 s with 1660BOLT+ and 39.7 s with 1660LS+, each the average of two images.

In these short tests, 1660BOLT+ was 2.7 to 2.9 times faster than normal ComfyUI, more than in the main test. The reason is the main test's prompt. It runs at 15.3 to 16.0 s per step in normal ComfyUI, while the ten other prompts we tried need about 17.6 to 18.4 s. We ran two prompts in both orders to rule out that the order of the tests caused it:

| Normal ComfyUI, repeated prompt, 3 steps | Measured first | Measured after 1660BOLT+ |
|---|---|---|
| Main test's prompt | 50.1, 50.3 s | 50.0, 50.3 s |
| Another prompt of similar length | 56.5, 58.2 s | 57.5, 57.7 s |

The likely reason is that this prompt's 40 tokens and the 4,056 image tokens add up to exactly 4,096, a size that general GPU routines handle well. None of the other prompts does that. We did not test this explanation further. So the main test happens to show normal ComfyUI at its best.

### 6.6 Other settings

1660LS+ was built for 10 steps at CFG 1.4. One image each shows what happens elsewhere. All but the last use the portrait scene, and similarity is measured against 1660BOLT+ with the same settings.

| Setting | Model runs | 1660BOLT+ | 1660LS+ | Similarity |
|---|---|---|---|---|
| `euler` sampler, `simple` scheduler | 20 → 12 | 63.6 s | 37.9 s | 0.971 |
| 20 steps | 40 → 25 | 120.4 s | 75.4 s | 0.973 |
| CFG 2.5 | 20 → 12 | 60.7 s | 37.1 s | 0.897 |
| Anima Turbo v1.1, `simple` scheduler, own prompt | 20 → 11 | 29.1 s | 17.1 s | 0.482 |

Another sampler and more steps change little. At CFG 2.5 the scarf gets another knit pattern and the trees move, as the larger error at a higher CFG predicts (section 4.2).

Anima is another model, for which the rule was not tuned. Its picture is as good and shows the same scene, but the clouds, the man's eyes and parts of his coat are different. Anima's noise schedule has only two of ten steps above 0.93. A lower `negative_until` gives it more real runs.

## 7. What didn't work

### 7.1 Kernels

- **Other tile shapes.** More than 20 variants of the matrix kernel were slower than, or no better than, the 16×8 tile with shifted memory banks.
- **Feeding the idle half-precision units.** The chip has separate fp16 units that sit idle during INT8 work. In a test on registers, both together reach 14.4 trillion multiply-adds per second, 27% more than INT8 alone. We built a complete kernel that sends a quarter of the data through them. It was 30% slower. As soon as every instruction reads different registers, as real code must, the gain shrinks to at most 4.5%: reading registers is the bottleneck, not calculating.
- **Keeping more of the model on the card.** Starting ComfyUI with `--reserve-vram 0.2` changed nothing: 6.07 s against 6.05 s for two model runs. The card waits for weights only 3% of the time.
- **Reading weights ahead from disk** during the last step, to make the change to the next prompt faster: 20.47 s with it, 20.41 s without.

### 7.2 The negative prompt

We tested 22 ways to spend fewer runs on the negative prompt, with two pictures each. This graph shows the portrait:

![Every tested idea by time and similarity. The fading versions lie furthest up and to the left](images/ideas.png)

The library scene is the harder test. This table has the main ideas for both scenes, with the times of the portrait:

| Idea | Model runs | Seconds | Portrait | Library |
|---|---|---|---|---|
| **1660LS+: step 1 from memory, real in steps 2 and 3, then fading** | 12 | 37.6 | 0.963 | 0.733 |
| 1660LS+ at 0.96: step 1 from memory, real in step 2, then fading | 11 | 34.3 | 0.947 | 0.727 |
| Real in steps 1 to 5, then fading | 15 | 47.1 | 0.998 | 0.995 |
| Real in steps 1 to 4, then fading | 14 | 44.1 | 0.995 | 0.974 |
| Real in steps 1 to 3, then fading | 13 | 41.2 | 0.982 | 0.902 |
| Real in steps 1 and 2, then fading | 12 | 37.7 | 0.958 | 0.770 |
| Real in step 1 only, then fading | 11 | 35.7 | 0.896 | 0.565 |
| Real in steps 1 to 3, then left out | 13 | 42.1 | 0.979 | 0.914 |
| Real in steps 1 to 4, then kept at full strength | 14 | 43.7 | 0.982 | 0.948 |
| Real in steps 1 to 3, then kept at full strength | 13 | 40.6 | 0.905 | 0.808 |
| Real in steps 1, 2, 4 and 7, kept in between | 14 | 45.5 | 0.959 | 0.752 |
| The same with FasterCache's correction | 14 | 44.9 | 0.959 | 0.762 |
| The same, continuing the trend in between | 14 | 44.5 | 0.865 | 0.665 |
| Real in steps 1, 3 and 6, kept in between | 13 | 40.9 | 0.880 | 0.564 |
| Real in steps 1, 4, 7 and 10, kept in between | 14 | 44.8 | 0.861 | 0.538 |
| Half-size negative run in every step | 10 + 20 small ones | 48.3 | 0.895 | 0.503 |
| *1660BOLT+ with one rounding step changed* | 20 | | 0.977 | 0.577 to 0.723 |

The last two columns are the similarity to 1660BOLT+'s picture. The last row shows how much a scene changes from almost nothing: in the library, 1660LS+ stays as close as that.

Two of the failures can be seen without a measurement:

![Four portraits: all 20 runs, 1660LS+, over-saturated with the difference kept at full strength, washed out when following the trend](images/failed_ideas.jpg)

- **Spreading the real runs evenly** over the ten steps was the worst use of them. They are needed at the start.
- **Keeping the difference at full strength** over-saturates the colours, like a CFG that is too high.
- **Continuing the trend** of the last two real runs gave washed-out, hazy colours.
- **FasterCache's correction** of coarse and fine detail changed little here: 0.959 with and without it in the portrait, 0.762 against 0.752 in the library.
- **A half-size negative run in every step** cost more time than fewer full ones and changed the library more than any other idea. The model is less accurate at half size: even in step 1, where 98% of the difference is coarse detail, it was off by 43 to 48%.
- **Remembering steps 2 and 3 as well** failed before any picture was made: another seed's difference is off by about its own size there (section 4.3).

### 7.3 Around the model

- **A smaller share of the card for the text encoder,** so that the image model could stay loaded: ComfyUI's limit had no effect, and a new prompt took as long as before.
- **Two prompts in one job** save 3 of 116 s.

## 8. Limitations

- One card, one computer. 1660LS+ was built on one checkpoint and one setting. Section 6.6 has a single image each for a few others.
- The fading rule and `negative_until` were chosen on two scenes, the portrait and the library. The diner and the anime scene were made afterwards, and nothing was changed because of them. Four scenes are good evidence about quality, not proof.
- SSIM measures difference, not beauty, and our visual check was not a blind study.
- A higher CFG makes the errors of 1660LS+ larger (sections 4.2 and 6.6). For models that need a CFG of 4 and more, 1660BOLT+ is the safer choice.
- The remembered first run needs a start from pure noise. Image-to-image work starts later and doesn't use it. We have not tested 1660LS+ with image-to-image, inpainting, reference images or LoRAs.
- The number of runs per test is small, three for the main numbers and one for each of the other settings.
- The included library is for Linux only.
- The comparison is with one version of ComfyUI. Later versions may be faster.

## 9. Repeat the measurements

The benchmark needs the models above and the [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) add-on.

```bash
# from inside this folder: the control node and the recording node, only needed for tests
cp -r benchmark/nudge_node ../1660bolt_nudge
cp -r benchmark/record_node ../1660bolt_record
# restart ComfyUI, then:
python benchmark/benchmark.py headline quality cfg1    # the main timings and pictures, about an hour
python benchmark/benchmark.py record                   # every step's predictions, for section 4
```

| Script | What it does |
|---|---|
| `benchmark.py` | makes the test images and writes their times to `results.json` |
| `similarity.py` | compares the images |
| `guidance.py` | computes the numbers of section 4 from the recordings |
| `model_level.py` | measures single model runs, with ComfyUI closed |
| `figures.py` | draws the graphs (needs matplotlib) |

Our raw data is in [`benchmark/data`](benchmark/data). The ideas of section 7.2 were tested with a separate node that is not included.

## 10. Conclusion

A graphics card from 2019 without tensor cores makes a 1-megapixel picture with a 5-billion-parameter model in 38 s. The speed comes from two independent steps.

The kernels bring a model run close to what the chip can do. They use the one instruction it is good at, keep the memory from getting in the way, and touch the data as rarely as possible.

1660LS+ then asks which runs are needed at all. For the negative prompt the answer is two out of ten. Its first run belongs to the prompt and not to the picture. Its last seven are small, shrink at a known rate and soon disappear in the rounding noise. We only found this by recording every step first: the obvious plan, to spread the real runs evenly, was the worst one.

## References

1. OpenMOSS Team. *MOSS-Image Technical Report*. [arXiv:2610.23374](https://arxiv.org/abs/2610.23374), 2026.
2. *ConvRot: Rotation-Based Plug-and-Play 4-bit Quantization for Diffusion Transformers*. [arXiv:2512.03673](https://arxiv.org/abs/2512.03673), 2025.
3. J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance*. [arXiv:2207.12598](https://arxiv.org/abs/2207.12598), 2022.
4. A. Castillo et al. *Adaptive Guidance: Training-free Acceleration of Conditional Diffusion Models*. [arXiv:2312.12487](https://arxiv.org/abs/2312.12487), 2023.
5. T. Kynkäänniemi et al. *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models*. [arXiv:2404.07724](https://arxiv.org/abs/2404.07724), 2024.
6. A.-D. Dinh, D. Liu, C. Xu. *Compress Guidance in Conditional Diffusion Sampling*. [arXiv:2408.11194](https://arxiv.org/abs/2408.11194), 2024.
7. Z. Lv et al. *FasterCache: Training-Free Video Diffusion Model Acceleration with High Quality*. [arXiv:2410.19355](https://arxiv.org/abs/2410.19355), 2024.
8. T. Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135), 2022.
9. Q. Cui et al. *Elucidating the Solution Space of Extended Reverse-Time SDE for Diffusion Models*. [arXiv:2309.06169](https://arxiv.org/abs/2309.06169), 2023.
10. [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and comfy-kitchen.

## Appendix: test prompts

The negative prompt was always "blurry, low quality, distorted".

| Test | Prompt |
|---|---|
| Main test, stages of the kernels | Portrait photo of an elderly fisherman in a wool sweater holding a rope with both hands on a harbour pier, soft evening light, detailed weathered face |
| Portrait | Portrait photo of a young woman with curly red hair and freckles laughing, green scarf, autumn park |
| Diner | A red vintage car parked in front of a diner at dusk, neon sign that reads OPEN, wet asphalt with reflections |
| Library | A modern glass library interior with spiral stairs, tall bookshelves and people reading, bright daylight |
| Anime | Anime style illustration of a girl with long wavy blonde hair, blue eyes, massive fennec ears and a big fluffy tail, warm coat, holding an umbrella on a rainy station platform |
| Anima | masterpiece, best quality, safe, 1boy, old man, lighthouse keeper with a white beard, wool sweater and yellow raincoat, holding a brass lantern with both hands, rocky coast, stormy sea, dusk |

The four scenes use the seeds 700 to 703, in this order. The prompts for the test of the prompt length are in `benchmark/benchmark.py`.
