# Embedded x86 AI

Tutorials, demos, workshops, and enablement material for AI development with ROCm and Ryzen AI on AMD embedded x86 platforms.

## Labs

| Name | Description |
|------|-------------|
| [reachymini-lab](labs/reachymini-lab/) | Reachy Mini robot that sees, listens, and answers — running fully local on AMD |

## Skills

| Name | Description |
|------|-------------|
| [skills](skills/) | Claude Code skills for CUDA-to-HIP porting: port, test, benchmark, and attribute performance gaps. See [QUICKSTART.md](skills/QUICKSTART.md) to get started. |

## Workshops

| Name | Event | Description |
|------|-------|-------------|
| [vvla-pipeline](workshops/vvla-pipeline/) | Advancing AI 2026 | Voice-vision-language-action pipeline driving a physical SO-101 arm (NPU + iGPU + CPU). Without robot hardware, the same pipeline drives a MuJoCo digital twin of the arm (`./run_pipeline.sh --digital-twin`) |
| [vision-kernels-rocm](workshops/vision-kernels-rocm/) | Advancing AI 2026 | Write custom HIP/ROCm vision kernels feeding a simulated robot arm (iGPU) |
| [ryzen-ai-always-on](workshops/ryzen-ai-always-on/) | Advancing AI 2026 | Always-on inference on the Ryzen AI NPU — YOLO26 pose and pinch-to-teleop of a simulated SO-101 arm (MuJoCo) |
| [SO-101_SmolVLA_SAM3](workshops/SO-101_SmolVLA_SAM3/) | – | Speak a voice command to put a cube of your choice in the box. Gemma 4 E4B (NPU) turns the spoken sentence into a pick command, SAM 3 (iGPU) outlines the three cubes in both camera pictures so the two that were not named are painted over (CPU), and SmolVLA (iGPU) plans 50 joint targets at a time from those pictures to move a simulated SO-101 arm (SAPIEN, CPU) until the cube is in the box |

For the VVLA workshop, follow the [workshop README](workshops/vvla-pipeline/).

## Issues and Support

Open a [GitHub issue](../../issues) to report bugs or ask questions.

## License

**NOTICE:** The user acknowledges and agrees that use of certain materials in this repo requires installation of Ryzen AI software which is subject to the Ryzen AI end-user licence published with that software's documentation (the "Ryzen AI EULA"). The user understands that once the user compiles the open source files offered in this GitHub repo, any use of such compiled product must comply with the terms of the Ryzen AI EULA.

Workshops and labs: [BSD 3-Clause](LICENSE) — Copyright (C) 2026 Advanced Micro Devices, Inc.

Third-party material inside a workshop or lab keeps its own licence. Where a folder holds a `THIRD_PARTY_NOTICES.md` or a `LICENSE` of its own, that file, not the BSD 3-Clause above, applies to the files it names (for example [workshops/SO-101_SmolVLA_SAM3/THIRD_PARTY_NOTICES.md](workshops/SO-101_SmolVLA_SAM3/THIRD_PARTY_NOTICES.md)).

