"""Everything the pod installs or downloads, pinned in one place (checked 14 Dec 2026).

`setup.sh` reads the package lists from here (`python -m voices.pins pip ENV`), `fetch.py` the
model revisions, and `tts.py` / `checks.py` load only the local copies that fetch.py made, with
the Hugging Face hub offline. All weights are public: no token is needed or sent.

Sources (licences and versions):
  VoxCPM2      https://github.com/OpenBMB/VoxCPM, https://pypi.org/project/voxcpm/ (2.0.3, 2026-05-11),
               https://huggingface.co/openbmb/VoxCPM2 (Apache-2.0 code and weights)
  Qwen3-TTS    https://github.com/QwenLM/Qwen3-TTS, https://pypi.org/project/qwen-tts/ (0.1.1, 2026-02-06),
               https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base (Apache-2.0 code and weights)
  Whisper      https://huggingface.co/openai/whisper-large-v3 (Apache-2.0)
  SV model     https://huggingface.co/bezzam/wavlm_large_finetune_seed_tts_eval (CC-BY-SA-3.0; the
               UniSpeech WavLM-large + ECAPA-TDNN checkpoint used by Seed-TTS-eval), loaded with
               https://github.com/huggingface/open-tts-leaderboard transformers/score_similarity.py
  x-vector     https://huggingface.co/microsoft/wavlm-base-plus-sv (second, cheaper similarity scale)
"""

from __future__ import annotations

import sys

PYTHON = "3.12"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"      # CUDA 12.8 wheels: Ampere, Hopper, Blackwell
TORCH = ["torch==2.8.0", "torchaudio==2.8.0"]

# One virtual environment per cloning model (their transformers pins differ), one for the checks.
ENVS: dict[str, list[str]] = {
    "voxcpm": ["voxcpm==2.0.3", "torchcodec==0.7.0", "numpy", "scipy"],
    "qwen": ["qwen-tts==0.1.1", "numpy", "scipy"],
    "eval": ["transformers==4.57.3", "accelerate==1.12.0", "huggingface_hub", "safetensors", "numpy", "scipy"],
    # the accent instrument (Vox-Profile's Whisper wrapper wants an older transformers / hub)
    "accent": ["transformers==4.46.3", "huggingface-hub==0.31.4", "tokenizers==0.20.3", "safetensors==0.5.3",
               "loralib==0.1.2", "numpy==1.26.4", "scipy==1.13.1"],
}
# MaskGCT (Amphion): the third zero-shot model, chosen for accent retention (README). Code MIT at a
# pinned commit; weights CC-BY-NC-4.0 (non-commercial: fine for private coursework). Its own
# environment: Python 3.10, torch 2.5.1 (CUDA 12.4 wheels; H100 sm_90), Amphion's requirements.
MASKGCT = {"git": "https://github.com/open-mmlab/Amphion.git", "commit": "26f6883110181f1dbfe95c70a7c7dbaf4de5f42a",
           "repo": "amphion/MaskGCT", "revision": "265c6cef07625665d0c28d2faafb1415562379dc",
           "files": ["semantic_codec/model.safetensors", "acoustic_codec/model.safetensors",
                     "acoustic_codec/model_1.safetensors", "t2s_model/model.safetensors",
                     "s2a_model/s2a_model_1layer/model.safetensors", "s2a_model/s2a_model_full/model.safetensors"],
           "w2v_bert": {"repo": "facebook/w2v-bert-2.0", "revision": "da985ba0987f70aaeb84a80f2851cfac8c697a7b"},
           "python": "3.10", "torch": ["torch==2.5.1", "torchaudio==2.5.1"],
           "torch_index": "https://download.pytorch.org/whl/cu124",
           "extra": ["langsegment-backup==0.3.5.post1"]}

# added to the voxcpm env for fine-tuning (the trainer logs to TensorBoard)
FT_EXTRA = ["tensorboard==2.20.0"]
# VoxCPM's official LoRA trainer, at the tag of the pinned package (it is not in the wheel)
FT_SCRIPT_URL = "https://raw.githubusercontent.com/OpenBMB/VoxCPM/2.0.3/scripts/train_voxcpm_finetune.py"

# Vox-Profile (USC SAIL, 2025): English accent classifiers; code (RAIL licence, no commercial use)
VOXPROFILE = {"git": "https://github.com/tiantiaf0627/vox-profile-release.git",
              "commit": "f4c9de5992c46362e0e7f027c9bff51e1c6ac8a2"}
# loaded by hub id inside the Vox-Profile code: cached at these revisions with refs/main pointed at them
ACCENT_HUB: dict[str, dict] = {
    "narrow_accent": {"repo": "tiantiaf/whisper-large-v3-narrow-accent",
                      "revision": "3a0e270a9520666b46ae2f45ab637af77084a812"},      # openrail
    "whisper_large": {"repo": "openai/whisper-large-v3", "revision": "06f233fe06e710322aca913c1bc4249a0d71fce1",
                      "allow": ["*.json", "model.safetensors", "*.txt"]},
    "whisper_tiny": {"repo": "openai/whisper-tiny", "revision": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
                     "allow": ["*.json", "*.txt"]},
}

MODELS: dict[str, dict] = {
    "voxcpm2": {"repo": "openbmb/VoxCPM2", "revision": "7936080b41163874f38610f46f438e2c0757f9fd",
                "env": "voxcpm", "licence": "Apache-2.0", "params": "2.3B", "gpu_gb": 8,
                "arch": "tokenizer-free: language model over continuous latents + local diffusion, 48 kHz"},
    "qwen3tts": {"repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "revision": "fd4b254389122332181a7c3db7f27e918eec64e3",
                 "env": "qwen", "licence": "Apache-2.0", "params": "1.9B", "gpu_gb": 8,
                 "arch": "autoregressive language model over discrete 12 Hz codec tokens, 24 kHz"},
}

EVAL: dict[str, dict] = {
    "whisper": {"repo": "openai/whisper-large-v3", "revision": "06f233fe06e710322aca913c1bc4249a0d71fce1"},
    "wavlm_large": {"repo": "microsoft/wavlm-large", "revision": "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c",
                    "allow": ["config.json", "preprocessor_config.json"]},
    "sv_ckpt": {"repo": "bezzam/wavlm_large_finetune_seed_tts_eval",
                "revision": "f127f699a44abb1c6e05f03522bd1b8c48be3184", "file": "wavlm_large_finetune.pth",
                "sha256": "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"},
    "xvector": {"repo": "microsoft/wavlm-base-plus-sv", "revision": "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"},
}
SCORER_URL = ("https://raw.githubusercontent.com/huggingface/open-tts-leaderboard/"
              "9be706f3d3de7bc1669a1c49f4a70bcac61897c9/transformers/score_similarity.py")


def main(argv: list[str]) -> int:
    if argv == ["ft-extra"]:
        print(" ".join(FT_EXTRA))
        return 0
    if len(argv) == 2 and argv[0] == "pip" and argv[1] in ENVS:
        print(" ".join(ENVS[argv[1]]))
        return 0
    if argv == ["torch"]:
        print(" ".join(TORCH))
        return 0
    if argv == ["index"]:
        print(TORCH_INDEX)
        return 0
    if argv == ["python"]:
        print(PYTHON)
        return 0
    print("usage: python -m voices.pins pip {voxcpm|qwen|eval} | torch | index | python", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
