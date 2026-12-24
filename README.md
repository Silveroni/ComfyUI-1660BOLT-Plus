# 1660BOLT+

**Make ComfyUI about 2.5× faster on a GTX 1660 Ti, with the same steps, CFG and image size.**

1660BOLT+ is a ComfyUI custom node with CUDA kernels written for GTX 16-series cards (GTX 1660 Ti, 1660 Super, 1660, 1650). These cards have no tensor cores, so most modern INT8 speed-ups skip them. This one doesn't.

![Time for one image: 156 s against 63 s with the same prompt, 199 s against 79 s with a new prompt](images/speed.png)

| 832×1248, 10 steps, CFG 1.4 | Normal ComfyUI | 1660BOLT+ | Speed-up |
|---|---|---|---|
| Same prompt again | 155.5 s | **63.3 s** | 2.5× |
| New prompt every time | 199.5 s | **79.2 s** | 2.5× |

Measured on one GTX 1660 Ti (6 GB) with the MOSS-Image checkpoint Jib Mix Moss V4. No skipped steps, no lower CFG, no smaller image, no other model, no overclocking.

**New in v1.3: Anima models are about 2× faster too**, thanks to a contribution by [@aivv73](https://github.com/aivv73). [See the timings](#anima).

📄 **[Read the paper](PAPER.md)**: how it works, all experiments, what failed, and the limits.

## What the pictures look like

Same seed, same settings. Left is normal ComfyUI, right is 1660BOLT+.

![Portrait of a laughing woman with red hair, both versions nearly the same](images/compare_portrait.jpg)
![Red car in front of a diner at dusk, both versions nearly the same](images/compare_diner.jpg)
![Anime character with fennec ears on a station platform, small differences in the ears](images/compare_anime.jpg)

The pictures are not identical. Small details can move, and in some scenes larger ones do. [The paper](PAPER.md#55-image-quality) shows that normal ComfyUI changes about as much when its input is changed by a single rounding step.

## Anima

[@aivv73](https://github.com/aivv73) extended the attention kernel to models built like Anima (ComfyUI's Cosmos Predict2 code). Measured on our GTX 1660 Ti with [Anima Turbo v1.1 INT8 ConvRot](https://huggingface.co/wingbrother/Anima-Turbo-v1.1-int8-convrot-256-learned):

| Image | Normal ComfyUI | 1660BOLT+ v1.2 | 1660BOLT+ v1.3 | Speed-up |
|---|---|---|---|---|
| 832×1248, 10 steps, CFG 1 | 30.7 s | 26.1 s | **15.7 s** | 2.0× |
| 832×1248, 10 steps, CFG 1.4 | 60.0 s | 50.5 s | **29.0 s** | 2.1× |
| 896×1152, 6 steps, CFG 1 | 19.1 s | 16.3 s | **10.2 s** | 1.9× |
| 1408×1408, 6 steps, CFG 1 | 50.0 s | 44.8 s | **22.2 s** | 2.3× |

The first row is the average of four images, the others are one image each, all with a repeated prompt. On a GTX 1660 6 GB with an Anima 2.9B Turbo model, @aivv73 measured 2.0× to 2.5× ([details](https://github.com/Silveroni/ComfyUI-1660BOLT-Plus/pull/1)). As with MOSS-Image, details of a picture can differ from normal ComfyUI's.

To use it, take any Anima workflow with an INT8 ConvRot model (group size 256) and connect **1660BOLT+** between `Load Diffusion Model` and `KSampler`. MOSS-Image results are unchanged from v1.2.

## Will it work for me?

| | |
|---|---|
| **Tested** | GTX 1660 Ti 6 GB, Linux, Python 3.12, ComfyUI 0.43.0, PyTorch 2.14.1 (CUDA 13.0), comfy-kitchen 0.2.45 |
| **Reported working** | GTX 1660 6 GB, Linux, PyTorch 2.11.0 (CUDA 13.0), by @aivv73 |
| **Should work, untested** | Other Turing cards without tensor cores: GTX 1660 Super, 1650 Super, 1650 |
| **Models** | The full speed-up needs a **MOSS-Image** model in **INT8 ConvRot** format, such as Jib Mix Moss V4. **Anima** in INT8 ConvRot format is about 2× faster. Other INT8 ConvRot models may gain from the matrix and attention kernels, but have not been tested |
| **Not supported** | Windows (the included library is for 64-bit Linux), AMD and Intel cards, GTX 10-series and older |
| **No benefit expected** | RTX cards. They have tensor cores and faster kernels of their own |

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

### 5. Download 1660BOLT+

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

The official [moss_image_sft_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_sft_int8_convrot.safetensors) has the same architecture and format, but we haven't tested it. It is made for more steps and a higher CFG: start with 25 steps and CFG 2.5.

**Optional:** our pictures were made with the `bong_tangent` scheduler, which comes from the add-on [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF). The example workflow uses ComfyUI's built-in `simple` scheduler instead, so you don't need it. The choice changes the look of the picture, not the work per step.

### 7. Restart ComfyUI and use it

1. Restart ComfyUI completely.
2. Drag [`example_workflows/1660BOLT_Plus_MOSS_Image.json`](example_workflows/1660BOLT_Plus_MOSS_Image.json) into the window. Or, in your own workflow, double-click the canvas, search for **1660BOLT+**, and connect it **between `Load Diffusion Model` and `KSampler`**.
3. Press Run.

### 8. Check that it is active

The terminal should show this line with the first image:

```
1660BOLT+: INT8 and attention kernels active.
```

To feel the difference, bypass the node (select it and press Ctrl+B) and generate again.

## The four switches

Leave them all on for full speed. Each one is there so you can compare.

| Switch | What it does |
|---|---|
| `fast_activation` | A faster route for the feed-forward activation. About 1 value in 100,000 rounds differently |
| `fast_attention` | Our attention kernel instead of comfy-kitchen's |
| `int8_attention` | Does all of `fast_attention` in INT8, which is faster still |
| `fused_layers` | Runs each layer's small steps inside the big ones. MOSS-Image only, needs the other three |

With all four off, only the INT8 matrix kernel is used. Its results are bit-for-bit the same as normal ComfyUI's.

## If something goes wrong

| What you see | What to do |
|---|---|
| The node is missing or red | Look for an error in the terminal at start-up. Update ComfyUI: the node needs a version with MOSS-Image support |
| `needs a GTX 16-series card and comfy-kitchen's CUDA backend` | Your PyTorch is not a CUDA 13.0 build, or it is a different card. Go back to step 3 |
| `self-check failed` | The node compares its kernels with ComfyUI's before using them. If they disagree it stays off, and your images still work at normal speed. Check step 4, then open an issue with the line from the terminal |
| ComfyUI crashes with an INT8 model, with or without the node | Usually comfy-kitchen 0.2.40. Repeat step 4 |
| `GLIBC_2.34 not found` | Your Linux is too old for the included library. Install the CUDA toolkit and run `./build.sh` |
| No speed-up | Check that the node isn't bypassed, that the model is INT8 **ConvRot**, and that the terminal shows the "active" line |
| The first image is slow | Normal. The models are loaded from disk first. A new prompt also takes about 16 s longer than a repeated one |

**Update:** `git pull` inside the folder. **Uninstall:** delete the folder. The node doesn't change ComfyUI's files.

**Rebuild the library** (only after editing a `.cu` file): `./build.sh`, or `NVCC=/path/to/nvcc ./build.sh`.

## Which cards and searches is this for?

If you were looking for one of these, you're in the right place: ComfyUI slow on GTX 1660 Ti, speed up ComfyUI on GTX 1660 Super or GTX 1650, faster image generation on 6 GB VRAM, low VRAM Stable Diffusion alternatives on old graphics cards, INT8 without tensor cores, Turing TU116 and TU117 CUDA kernels, `dp4a` matrix multiplication, INT8 attention, MOSS-Image on GTX 16-series, Jib Mix Moss, Anima on GTX 1660 Ti, faster Anima Turbo on 6 GB VRAM.

It does not speed up Stable Diffusion 1.5, SDXL or Flux checkpoints in fp16, fp8 or GGUF format.

## License and credit

**Free for personal and other noncommercial use, with credit. Commercial use is not allowed.** The source is available under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). Keep this line in every copy:

> Required Notice: Copyright 2026 Silveroni (1660BOLT+)

Made by [Silveroni](https://github.com/Silveroni), who set the goal and the rules and tested every version, together with Claude (Anthropic), which wrote the code and ran the measurements.

**Contributors:** [@aivv73](https://github.com/aivv73) added fast attention for Anima and Cosmos-style models ([#1](https://github.com/Silveroni/ComfyUI-1660BOLT-Plus/pull/1)). Contributions and results from other cards are welcome.

Thanks to the authors of [ComfyUI](https://github.com/comfyanonymous/ComfyUI), comfy-kitchen, [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) and Jib Mix.
