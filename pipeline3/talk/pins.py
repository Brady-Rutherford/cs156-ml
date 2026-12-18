"""Everything the pod installs or downloads for the pretrained lip-sync path (rung 2), pinned in
one place (checked 14 Dec 2026). These are EXTERNAL pretrained models, labelled as such in every
output; the project's own model is talk/a2f.py.

    python -m talk.pins show                 # the table below
    python -m talk.pins get KEY              # one value, for the pod scripts

Sources and licences:
  LatentSync 1.6  https://github.com/bytedance/LatentSync (Apache-2.0 code),
                  https://huggingface.co/ByteDance/LatentSync-1.6 (openrail++ weights). It detects
                  faces with InsightFace buffalo_l (non-commercial research licence; this is a
                  non-commercial class project). Repaints the lower face on a 512 x 512 crop of
                  every frame of a VIDEO and pastes it back; >= 18 GB of GPU memory.
  MuseTalk 1.5    https://github.com/TMElyralab/MuseTalk (MIT code and weights),
                  https://huggingface.co/TMElyralab/MuseTalk. Inpaints the mouth on a 256 x 256
                  face; image or video input; < 8 GB.
  GFPGAN 1.4      https://github.com/TencentARC/GFPGAN (Apache-2.0) face restoration, with
  Real-ESRGAN     https://github.com/xinntao/Real-ESRGAN (BSD-3) x2 for the background: the
                  labelled pretrained upscaler that brings 100-150 px faces to the ~300 px the
                  lip-sync models want.
  sd-vae-ft-mse   https://huggingface.co/stabilityai/sd-vae-ft-mse (MIT), used by both models.
"""

from __future__ import annotations

import sys

PINS: dict[str, str] = {
    # LatentSync 1.6
    "latentsync_git": "https://github.com/bytedance/LatentSync.git",
    "latentsync_commit": "a229c3948406bc2cf6eaf4873e662e70c6a04746",
    "latentsync_python": "3.10.13",
    "latentsync_hf": "ByteDance/LatentSync-1.6",
    "latentsync_hf_rev": "c42c7e6c8e9c213626389fa7d9a3c444b8536353",
    "latentsync_files": "latentsync_unet.pt whisper/tiny.pt",
    "latentsync_unet_config": "configs/unet/stage2_512.yaml",
    "buffalo_l_url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    # MuseTalk 1.5
    "musetalk_git": "https://github.com/TMElyralab/MuseTalk.git",
    "musetalk_commit": "c7513c27150a86d8c11222a5058940269fd06196",
    "musetalk_python": "3.10",
    "musetalk_hf": "TMElyralab/MuseTalk",
    "musetalk_hf_rev": "b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975",
    "musetalk_torch": "torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2",
    "musetalk_torch_index": "https://download.pytorch.org/whl/cu118",
    "musetalk_mmcv_index": "https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html",
    "whisper_tiny_hf": "openai/whisper-tiny",
    "dwpose_hf": "yzd-v/DWPose",
    "dwpose_file": "dw-ll_ucoco_384.pth",
    "face_parse_hf": "kevinwang676/MuseTalk",                 # mirror of 79999_iter.pth (unpinned)
    "face_parse_file": "models/face-parse-bisent/79999_iter.pth",
    "resnet18_url": "https://download.pytorch.org/models/resnet18-5c106cde.pth",
    "s3fd_url": "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth",
    # shared
    "sd_vae_hf": "stabilityai/sd-vae-ft-mse",
    "sd_vae_rev": "31f26fdeee1355a5c34592e401dd41e45d25a493",
    # restoration (labelled pretrained upscaler)
    "restore_python": "3.10",
    "restore_torch": "torch==2.5.1 torchvision==0.20.1",
    "restore_torch_index": "https://download.pytorch.org/whl/cu121",
    "restore_pip": "basicsr==1.4.2 facexlib==0.3.0 gfpgan==1.3.8 realesrgan==0.3.0 numpy<2",
    "gfpgan_url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
    "realesrgan_x2_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
}


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "get" and argv[1] in PINS:
        print(PINS[argv[1]])
        return 0
    if argv == ["show"]:
        for k, v in PINS.items():
            print(f"{k:24s} {v}")
        return 0
    print("usage: python -m talk.pins show | get KEY", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
