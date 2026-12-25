# 1660BOLT+ and 1660LS+

**Make ComfyUI 2.5× to 4× faster on a GTX 1660 Ti, with the same steps, CFG and image size.**

Two ComfyUI custom nodes for GTX 16-series cards (GTX 1660 Ti, 1660 Super, 1660, 1650). These cards have no tensor cores, so most modern INT8 speed-ups skip them. **1660BOLT+** brings CUDA kernels written for them. **1660LS+** has the same kernels and also needs fewer model runs for the negative prompt.

![Time for one image with the same prompt again: 160 s in normal ComfyUI, 62 s with 1660BOLT+, 38 s with 1660LS+](images/speed.png)

| 832×1248, 10 steps, CFG 1.4 | Normal ComfyUI | 1660BOLT+ | 1660LS+ |
|---|---|---|---|
| Same prompt again | 160 s | 62 s | **38 s** |
| New prompt every time | 199 s | 79 s | **52 s** |
| Model runs per image | 20 | 20 | 12 |
| Energy per image, card only | 4.7 Wh | 2.2 Wh | 1.3 Wh |

Measured on one GTX 1660 Ti (6 GB) with the MOSS-Image checkpoint Jib Mix Moss V4. All ten steps are computed, the CFG and the image size stay the same, and so does the model. Nothing is overclocked.

**New in v2.0: 1660LS+.** It comes in the same download, next to 1660BOLT+. Already installed? [Update](#update), your old workflows keep working.

📄 **[Read the paper](PAPER.md)**: how both nodes work, all experiments, what failed, and the limits.

## Which node should I use?

| | 1660BOLT+ | 1660LS+ |
|---|---|---|
| **How it saves time** | Faster kernels | The same kernels, and 12 model runs instead of 20 |
| **Pictures** | Closest to normal ComfyUI | The same scene, but more details can differ |
| **CFG** | Any | Saves runs above CFG 1. At CFG 1 it is as fast as 1660BOLT+ |
| **Tested with** | MOSS-Image and Anima | MOSS-Image (Jib Mix Moss V4), mostly at 10 steps and CFG 1.4 |

Use one of them, not both. If you want speed and work with settings like ours, take 1660LS+.

## What the pictures look like

Same seed, same settings: normal ComfyUI, 1660BOLT+ and 1660LS+.

![Portrait of a laughing woman with red curls in an autumn park, three nearly identical versions](images/compare_portrait.jpg)

![Red vintage car in front of a diner at dusk, three versions with small differences](images/compare_diner.jpg)

![Girl with fennec ears and an umbrella on a station platform, three versions with small differences](images/compare_anime.jpg)

The pictures are not identical. In the diner, for example, 1660LS+ gives the red car two headlights instead of four, and the white car is another model. We found no blur, noise or broken details that only appeared with our nodes. Normal ComfyUI's own pictures change about as much when its input changes by a single rounding step, as [the paper](PAPER.md#64-image-quality) shows.

## How 1660LS+ works, in short

With a CFG above 1, every step runs the model twice: once for your prompt and once for the negative prompt. We recorded what the negative prompt does and found two things:

- Its effect is large in the first steps and then fades at a known rate. So 1660LS+ runs it for real in the first steps, and lets the last measured effect fade in the others. The negative prompt still acts in every step.
- In the very first step, its run is nearly the same for every seed. So 1660LS+ keeps that run in memory and reuses it, for new prompts and seeds too.

This is not the same as turning the negative prompt off. At CFG 1 our test pictures changed far more, as [the paper](PAPER.md#64-image-quality) shows.

![Which model runs are computed: 20 for normal ComfyUI and 1660BOLT+, 12 for 1660LS+](images/runs.png)

## Anima

[@aivv73](https://github.com/aivv73) extended the attention kernel and the merged layers to models built like Anima (ComfyUI's Cosmos Predict2 code). Measured on our GTX 1660 Ti with [Anima Turbo v1.1 INT8 ConvRot](https://huggingface.co/wingbrother/Anima-Turbo-v1.1-int8-convrot-256-learned):

| Image | Normal ComfyUI | 1660BOLT+ | Speed-up |
|---|---|---|---|
| 832×1248, 10 steps, CFG 1 | 31.1 s | **14.3 s** | 2.2× |
| 832×1248, 10 steps, CFG 1.4 | 59.6 s | **26.6 s** | 2.2× |
| 896×1152, 6 steps, CFG 1 | 19.1 s | **10.2 s** | 1.9× |
| 1408×1408, 6 steps, CFG 1 | 50.0 s | **22.2 s** | 2.3× |

The first two rows are averages of two images. The last two are one image each, measured before the merged layers, which make a step about 10% faster. All with a repeated prompt. On a GTX 1660 6 GB with an Anima 2.9B Turbo model, @aivv73 measured 2.0× to 2.5× ([details](https://github.com/Silveroni/ComfyUI-1660BOLT-Plus/pull/1)). As with MOSS-Image, details of a picture can differ from normal ComfyUI's.

To use it, take any Anima workflow with an INT8 ConvRot model (group size 256) and connect **1660BOLT+** between `Load Diffusion Model` and `KSampler`. **1660LS+** works there too when the CFG is above 1. In our two tests at CFG 1.4 it took 16.1 s instead of 26.6 s. The pictures were as good, but more of their details changed than with MOSS-Image.

## Will it work for me?

| | |
|---|---|
| **Tested** | GTX 1660 Ti 6 GB, Linux, Python 3.12, ComfyUI 0.43.0, PyTorch 2.14.1 (CUDA 13.0), comfy-kitchen 0.2.45 |
| **Reported working** | 1660BOLT+ on a GTX 1660 6 GB, Linux, PyTorch 2.11.0 (CUDA 13.0), by @aivv73 |
| **Should work, untested** | Other Turing cards without tensor cores: GTX 1660 Super, 1650 Super, 1650 |
| **Models** | The full speed-up needs a **MOSS-Image** model in **INT8 ConvRot** format, such as Jib Mix Moss V4. **Anima** in INT8 ConvRot format is about 2× faster. Other INT8 ConvRot models may gain from the matrix and attention kernels, but have not been tested |
| **Kernels not supported** | Windows (the included library is for 64-bit Linux), AMD and Intel cards, GTX 10-series and older |
| **RTX cards** | The kernels bring nothing there: these cards have tensor cores and faster kernels of their own |
| **Other cards with 1660LS+** | Saving negative runs needs no special card. On ours, it took 91 s instead of 160 s with ComfyUI's own kernels |

## Install

### 1. Check your card and driver

```bash
nvidia-smi
```

You need a GTX 16-series card and driver **580 or newer**, which CUDA 13 requires.

### 2. Activate the Python environment ComfyUI uses

For a virtual environment, for example:

```bash
source /path/to/your/venv/bin/activate
```

### 3. Install PyTorch for CUDA 13.0

ComfyUI turns off its own fast CUDA code on older builds. Check what you have:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
```

If the version doesn't end in `+cu130`, write it down in case you want to go back, then run:

```bash
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

### 4. Install comfy-kitchen 0.2.45

```bash
pip install comfy-kitchen==0.2.45
```

ComfyUI 0.43.0 asks for version 0.2.40, which crashed with INT8 models on our GTX 1660 Ti. pip may print a warning about the version, which you can ignore. **Repeat this step after every ComfyUI update**, because installing ComfyUI's requirements puts the old version back.

### 5. Download the nodes

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/Silveroni/ComfyUI-1660BOLT-Plus.git
```

There is nothing to compile. The library `libbolt.so` is included.

### 6. Get the models

| File | Folder |
|---|---|
| A MOSS-Image INT8 ConvRot model. We used **Jib Mix Moss V4** | `ComfyUI/models/diffusion_models` |
| [qwen3.5_9b_w4a8_gptq.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors) | `ComfyUI/models/text_encoders` |
| [flux2-vae_small.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | `ComfyUI/models/vae` |

The official [moss_image_sft_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_sft_int8_convrot.safetensors) has the same architecture and format, but we haven't tested it. It is made for more steps and a higher CFG: start with 25 steps and CFG 2.5, and with **1660BOLT+**.

**Optional:** our pictures were made with the `bong_tangent` scheduler, which comes from the add-on [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF). The example workflows use ComfyUI's built-in `simple` scheduler instead, so you don't need it. The choice changes the look of the picture, not the work per step.

### 7. Restart ComfyUI and use it

1. Restart ComfyUI completely.
2. Drag [`example_workflows/1660LS_Plus_MOSS_Image.json`](example_workflows/1660LS_Plus_MOSS_Image.json) or [`example_workflows/1660BOLT_Plus_MOSS_Image.json`](example_workflows/1660BOLT_Plus_MOSS_Image.json) into the window. Or, in your own workflow, double-click the canvas, search for **1660LS+** or **1660BOLT+**, and connect it **between `Load Diffusion Model` and `KSampler`**.
3. Press Run.

### 8. Check that it is active

The terminal should show this line with the first image:

```
1660BOLT+: INT8 and attention kernels active.
```

1660LS+ also reports every image:

```
1660LS+: 12 model runs instead of 20. The negative prompt had its own run in 2 of 10 steps, its first step came from memory.
```

To feel the difference, bypass the node (select it and press Ctrl+B) and generate again.

### Update

```bash
cd /path/to/ComfyUI/custom_nodes/ComfyUI-1660BOLT-Plus
git pull
```

Then restart ComfyUI. 1660BOLT+ makes the same pictures as in v1.3, and 1660LS+ appears next to it.

**Uninstall:** delete the folder. The nodes don't change ComfyUI's files.

## Settings

Leave the switches on for full speed. Each one is there so you can compare.

**Both nodes:**

| Switch | What it does |
|---|---|
| `fast_activation` | A faster route for the feed-forward activation. About 1 value in 100,000 rounds differently |
| `fast_attention` | Our attention kernel instead of comfy-kitchen's |
| `int8_attention` | Does all of `fast_attention` in INT8, which is faster still |
| `fused_layers` | Runs each layer's small steps inside the big ones. For MOSS-Image and Anima, needs the other three |

With all four off, only the INT8 matrix kernel is used. Its results are bit-for-bit the same as normal ComfyUI's.

**1660LS+ only:**

| Setting | Default | What it does |
|---|---|---|
| `fast_negative` | on | Saves model runs for the negative prompt. Turn it off for 1660BOLT+'s pictures |
| `negative_until` | 0.93 | The negative prompt gets a real run while the noise level is above this. 0.93 is the first 3 of our 10 steps. **0.96** is the first 2: about 3 s faster, but details change more often. Lower is slower and closer to 1660BOLT+ |
| `remember_first_step` | on | Keeps the negative prompt's first run and reuses it. The first image with a new negative prompt, LoRA or image size takes about 3 s longer. Turned off, every image takes 3 s longer and stays closer to 1660BOLT+ |

## If something goes wrong

| What you see | What to do |
|---|---|
| A node is missing or red | Look for an error in the terminal at start-up. Update ComfyUI: the nodes need a version with MOSS-Image support |
| `needs a GTX 16-series card and comfy-kitchen's CUDA backend` | Your PyTorch is not a CUDA 13.0 build, or it is a different card. Go back to step 3 |
| `self-check failed` | The nodes compare their kernels with ComfyUI's before using them. If they disagree the kernels stay off, and your images still work. Check step 4, then open an issue with the line from the terminal |
| ComfyUI crashes with an INT8 model, with or without the node | Usually comfy-kitchen 0.2.40. Repeat step 4 |
| `GLIBC_2.34 not found` | Your Linux is too old for the included library. Install the CUDA toolkit and run `./build.sh` |
| No speed-up | Check that the node isn't bypassed, that the model is INT8 **ConvRot**, and that the terminal shows the "active" line |
| 1660LS+ is only as fast as 1660BOLT+ | At CFG 1 there is no negative run to save. Prompts with a time range or hooks keep their two runs per step |
| The first image is slow | Normal. The models are loaded from disk first. A new prompt also takes about 15 s longer than a repeated one |

**Rebuild the library** (only after editing a `.cu` file): `./build.sh`, or `NVCC=/path/to/nvcc ./build.sh`.

## Which cards and searches is this for?

If you were looking for one of these, you're in the right place: ComfyUI slow on GTX 1660 Ti, speed up ComfyUI on GTX 1660 Super or GTX 1650, faster image generation on 6 GB VRAM, low VRAM Stable Diffusion alternatives on old graphics cards, INT8 without tensor cores, Turing TU116 and TU117 CUDA kernels, `dp4a` matrix multiplication, INT8 attention, faster CFG, skip or cache the negative prompt, CFG cache, MOSS-Image on GTX 16-series, Jib Mix Moss, Anima on GTX 1660 Ti, faster Anima Turbo on 6 GB VRAM.

It does not speed up Stable Diffusion 1.5, SDXL or Flux checkpoints in fp16, fp8 or GGUF format.

## License and credit

**Free for personal and other noncommercial use, with credit. Commercial use is not allowed.** The source is available under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). Keep this line in every copy:

> Required Notice: Copyright 2026 Silveroni (1660BOLT+)

Made by [Silveroni](https://github.com/Silveroni), who set the goal and the rules and tested every version, together with Claude (Anthropic), which wrote the code and ran the measurements.

**Contributors:** [@aivv73](https://github.com/aivv73) added fast attention ([#1](https://github.com/Silveroni/ComfyUI-1660BOLT-Plus/pull/1)) and merged layers ([#2](https://github.com/Silveroni/ComfyUI-1660BOLT-Plus/pull/2)) for Anima and Cosmos-style models. Contributions and results from other cards are welcome.

Thanks to the authors of [ComfyUI](https://github.com/comfyanonymous/ComfyUI), comfy-kitchen, [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) and Jib Mix.
