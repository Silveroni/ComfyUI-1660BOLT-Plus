# 1660BOLT+: fast INT8 image generation on a graphics card without tensor cores

*Silveroni, with Claude (Anthropic). December 2026. Not peer reviewed.*

## Abstract

The GTX 16-series is still common in home computers, but it lacks the tensor cores that modern image generators rely on for speed. We wrote four sets of CUDA kernels for these cards and connected them to ComfyUI as one node. On a GTX 1660 Ti, a 5-billion-parameter MOSS-Image model makes an 832×1248 picture with 10 steps and CFG 1.4 in **63.3 s instead of 155.5 s**, 2.5 times faster. With a new prompt every time it takes 79.2 s instead of 199.5 s. Steps, CFG, resolution, model and clock speeds are unchanged. The pictures are not identical to ComfyUI's, but in our tests they differ about as much as ComfyUI's own pictures do when the input changes by a single rounding step. The goal was 60 s. We came within about 3 s of it.

## 1. Introduction

A GTX 1660 Ti has 6 GB of memory and no tensor cores, the units that multiply small matrices in one instruction on RTX cards. Software for INT8 models is mostly written for those units, and falls back to general routines on a 16-series card.

The project started with a simple question from the card's owner: can software alone make this faster? The rules were strict:

- exactly 10 steps and CFG 1.4, at 832×1248
- the same model, with no distilled or retrained version
- no overclocking and no new hardware
- no visible loss in quality

The target was one image in 60 s or less.

## 2. Background

**The model.** MOSS-Image [1] is a diffusion transformer with 42 layers, 24 attention heads and a width of 3072. A CFG other than 1 runs the model twice per step, so 10 steps are 20 runs. At 832×1248 each run handles 4,056 image tokens plus the prompt. We used the community checkpoint Jib Mix Moss V4.

**The format.** The weights are stored in INT8. *ConvRot* [2] rotates every group of 256 values with a Hadamard matrix before rounding, which spreads out extreme values so that 8 bits are enough.

**The card.** The TU116 chip has an instruction called `dp4a`, which multiplies four pairs of 8-bit numbers and adds them up. It runs on the ordinary cores. That makes INT8 the fastest way to do matrix math on this card, if memory can keep up.

**The baseline.** We compare with ComfyUI 0.43.0 and comfy-kitchen 0.2.45, its library of fast kernels. This baseline already uses INT8 for both the matrix multiplications and the attention, so it is not an artificially slow one.

## 3. Method

![One run of the model: 6.8 s of GPU time in normal ComfyUI, 3.3 s with 1660BOLT+](images/gpu_time.png)

A profile of one model run shows three costs: the heavy math, many small steps in between, and copying weights that don't fit on the card. We worked on the first two.

### 3.1 An INT8 matrix kernel that keeps the cores fed

Each thread holds a 16×8 tile of results in registers. One word read from shared memory then feeds 8 or 16 `dp4a` instructions, not just one. Using 128 threads per block leaves room for a second block on each processor, which computes while the first waits for memory.

The largest single gain here came from a traffic jam. Shared memory has several banks, and threads that read the same bank at the same time must queue. We shift each word by its position, so that every group of threads spreads over all banks. By our own estimate the kernel reaches 84% of the card's theoretical INT8 speed, up from 63% in the first version.

The result is bit-for-bit the same as comfy-kitchen's.

### 3.2 Fast activation

comfy-kitchen can combine the activation, the rotation and the rounding in one pass. The widest layer needs exactly the 48 KB of shared memory that this card has, but the library's check asks for less than that and takes the slow route. We allow the exact fit. About 1 value in 100,000 rounds to a neighbouring step.

### 3.3 Attention entirely in INT8

The attention scores never leave the chip. Each block handles 128 rows of one head and walks over all keys 128 at a time. Both large products, *query × key* and *probability × value*, use `dp4a`. Three ideas keep the error low:

- **Rotation.** A Hadamard transform spreads extreme values in queries, keys and values. It cancels out in the first product and is undone after the second.
- **Scales move into the probabilities.** Every value row has its own scale. We multiply it into the probability, so that the values stay in INT8 and the 8 bits go where they matter most.
- **Rounding errors are passed on.** The error of one rounded probability is added to the next one, as in image dithering.

### 3.4 Merged layers

Between the large steps, a layer normalizes, scales, shifts, rotates, rounds, activates and adds. As separate steps, each one reads and writes the whole tensor in video memory. We moved them into the neighbouring large kernels, so the data is only touched once. These small steps fell from 1.12 s to 0.11 s per run.

### 3.5 Safety

On first use, the node compares its kernels with the operations they replace, using random data. If they disagree, it switches itself off and ComfyUI continues as usual. Anything the kernels don't cover, such as masks, reference images, training or other nodes' patches, also goes to ComfyUI's own code. ComfyUI's files are not changed.

## 4. Experimental setup

| | |
|---|---|
| Graphics card | GTX 1660 Ti 6 GB, stock clocks, about 1,900 MHz during the tests |
| Processor, memory | Intel Core i5-10400F, 16 GB |
| System | Linux 7.2, driver 615.71, CUDA compiler 13.4 |
| Software | ComfyUI 0.43.0, PyTorch 2.14.1+cu130, comfy-kitchen 0.2.45, Python 3.12 |
| Model | Jib Mix Moss V4, INT8 ConvRot |
| Text encoder, VAE | Qwen3.5 9B W4A8, FLUX.2 small VAE |
| Settings | 832×1248, 10 steps, CFG 1.4, `er_sde`, `bong_tangent` (from the RES4LYF add-on) |

Times are ComfyUI's own, from the start of a job to the saved image. The first image after a restart is not counted. In the main test, normal ComfyUI and 1660BOLT+ took turns so that a warm card could not favour one side. A desktop with a browser was running, as it would be at home.

## 5. Results

### 5.1 Speed

![Time for one image](images/speed.png)

| | Runs | Times | Average |
|---|---|---|---|
| Same prompt, normal ComfyUI | 3 | 155.5, 155.6, 155.5 s | 155.5 s |
| Same prompt, 1660BOLT+ | 5 | 61.7, 61.6, 63.8, 66.4, 63.0 s | **63.3 s** |
| New prompt, normal ComfyUI | 4 | 200.3, 195.6, 199.4, 202.6 s | 199.5 s |
| New prompt, 1660BOLT+ | 4 | 80.0, 79.2, 78.1, 79.5 s | **79.2 s** |

The ten steps themselves take about 58 to 62 s with 1660BOLT+. The rest is decoding and saving. With a new prompt, the text encoder (7 GB) and the image model (5.8 GB) have to swap places, because they don't fit on the card together.

### 5.2 What each part adds

![Time for a 4-step image, from 64.4 s to 25.9 s in six stages](images/ablation.png)

The matrix kernel and the attention kernel bring the most. Each row was measured twice, once going up the list and once going down.

### 5.3 Where the time goes now

| Seconds per model run | Normal ComfyUI | 1660BOLT+ |
|---|---|---|
| Matrix multiplies and attention | 5.24 | 2.74 |
| Small steps in between | 1.12 | 0.11 |
| Copying weights to the card | 0.46 | 0.47 |

Twenty runs of heavy math alone now take about 55 s, and the kernel for most of it is already near the card's limit. We don't expect large further gains from software at these settings.

### 5.4 The effect of the prompt

![Three-step test images take 55 to 58 s in normal ComfyUI and 19 to 21 s with 1660BOLT+, for prompts from 8 to 64 words](images/prompt_length.png)

The length of the prompt hardly matters: from 8 to 64 words, both versions stay within about 8% of their fastest time. In these short tests, 1660BOLT+ was 2.7 to 2.9 times faster.

That is more than the 2.5 times of the main test, so we looked for the reason. The main test's prompt runs at 15.3 to 16.0 s per step in normal ComfyUI. The ten other prompts we tried need about 17.6 to 18.4 s. We ran two prompts in both orders to rule out that the order of the tests caused it:

| Normal ComfyUI, repeated prompt, 3 steps | Measured first | Measured after 1660BOLT+ |
|---|---|---|
| Main test's prompt | 50.1, 50.3 s | 50.0, 50.3 s |
| Another prompt of similar length | 56.5, 58.2 s | 57.5, 57.7 s |

It is the prompt. The likely reason is that its 40 tokens and the 4,056 image tokens add up to exactly 4,096, a size that general GPU routines handle well. None of the other prompts does that. We did not test this explanation further.

So the main test happens to show normal ComfyUI at its best. We keep **2.5 times** as the headline, because it is the number we measured with complete 10-step images.

### 5.5 Image quality

Turning on approximate math always changes the picture a little. The question is whether it makes it *worse*, or only *different*. As a control we made every picture a third time with **normal ComfyUI**, but with the model's input multiplied by 1.00000012, the smallest change that 32-bit numbers can hold.

![Similarity to the normal picture for four scenes, for 1660BOLT+ and for the control](images/quality.png)

| Similarity to normal ComfyUI (SSIM) | 1660BOLT+ | Control |
|---|---|---|
| Portrait | 0.966 | 0.976 |
| Diner | 0.900 | 0.884 |
| Library | 0.541 | 0.535 |
| Anime | 0.896 | 0.837 |

In the library scene, the staircase and the shelves are clearly different. The control shows the same effect without any of our code:

![Library with a spiral staircase in three versions, each with a different staircase](images/compare_library.jpg)

The model itself amplifies the smallest differences. A direct measurement of single model runs agrees:

| Change of the model's output | Step 1 | Step 2 | Step 3 | Step 4 |
|---|---|---|---|---|
| 1660BOLT+ | 1.33% | 3.93% | 2.32% | 2.18% |
| Control, one rounding step up | 1.41% | 4.09% | 2.30% | 2.21% |
| Control, one rounding step down | 1.40% | 3.43% | 2.23% | 2.21% |
| INT8 matrix kernel only | 0 | 0 | 0 | 0 |

So in these tests, 1660BOLT+ changes the output about as much as rounding noise does. We also looked at all pictures side by side and found no blur, noise or broken details that only appeared with 1660BOLT+.

## 6. What didn't work

- **Other tile shapes.** More than 20 variants of the matrix kernel were slower than, or no better than, the 16×8 tile with shifted memory banks.
- **Reading weights ahead from disk** during the last step, to make the change to the next prompt faster: 20.47 s with it, 20.41 s without.
- **Reaching 60 s.** The best run took 61.6 s and the average is 63.3 s.

## 7. Limitations

- One card, one computer, one model. Other GTX 16-series cards should behave similarly, but nobody had tested them when this was written. Since then, a user reported v1.2 working on a GTX 1660, and v1.3 added Anima models ([README](README.md#anima)).
- The included library is for Linux only.
- Four scenes are good evidence about quality, not proof. SSIM measures difference, not beauty, and our visual check was not a blind study.
- The number of runs per test is small, three to five for the main numbers.
- The comparison is with one version of ComfyUI. Later versions may be faster.

## 8. Repeat the measurements

The benchmark needs the models above and the [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) add-on.

```bash
cp -r benchmark/nudge_node ../1660bolt_nudge   # the control node, from inside this folder
# restart ComfyUI, then:
python benchmark/benchmark.py                  # all timings, about an hour
```

`benchmark/model_level.py` measures single model runs with ComfyUI closed, and `benchmark/figures.py` draws the graphs (it needs matplotlib). Our raw data is in [`benchmark/data`](benchmark/data).

## 9. Conclusion

A graphics card from 2019 without tensor cores can generate a 1-megapixel picture with a 5-billion-parameter model in about a minute. The speed-up came from three ordinary ideas applied to one specific chip: use the instruction the card is good at, keep the memory from getting in the way, and touch the data as rarely as possible.

## References

1. OpenMOSS Team. *MOSS-Image Technical Report*. [arXiv:2610.23374](https://arxiv.org/abs/2610.23374), 2026.
2. *ConvRot: Rotation-Based Plug-and-Play 4-bit Quantization for Diffusion Transformers*. [arXiv:2512.03673](https://arxiv.org/abs/2512.03673), 2025.
3. [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and comfy-kitchen.
