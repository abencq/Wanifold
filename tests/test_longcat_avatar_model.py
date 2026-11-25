"""Headless model-path test for LongCat Avatar's guide_pixels branch.

Run from the repository root:

    venv/bin/python -m pytest tests/test_longcat_avatar_model.py -v

The test builds a LongCatModel object without its real weights and drives the
production ``generate`` method with a fake VAE and transformer. That is enough
to check the branch seam the real run relies on: the file's decoded kept run is
the head guide, the identity image is encoded as a separate reference latent,
and no source latent is frozen for a pixel-rule branch. It is a model-path
contract test, not a live render.
"""

import math
import os
import struct
import sys
import wave
from types import SimpleNamespace

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.longcat.longcat_main import LongCatModel
from models.longcat.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from shared.utils import latent_io


class FakeVAE:
    """The VAE calls the model uses, with deterministic values by input shape."""

    dtype = torch.float32
    z_dim = 16

    def encode(self, videos, tile_size=0):
        out = []
        for video in videos:
            channels, frames, height, width = video.shape
            latents = 1 + (frames - 1) // 4
            value = 1.0 if frames == 1 else 0.5
            out.append(torch.full((16, latents, height // 8, width // 8), value))
        return out

    def decode_to_cpu_uint8(self, latents, tile_size=0):
        out = []
        for latent in latents:
            frames = 1 + 4 * (latent.shape[1] - 1)
            height = latent.shape[2] * 8
            width = latent.shape[3] * 8
            out.append(torch.zeros(3, frames, height, width, dtype=torch.uint8))
        return out

    def decode(self, latents, tile_size=0):
        return self.decode_to_cpu_uint8(latents, tile_size)


class FakeTransformer:
    """A no-op transformer that preserves the denoising tensor shape."""

    def __init__(self):
        self.config = SimpleNamespace(in_channels=16)
        self.blocks = [SimpleNamespace(hidden_size=64)]

    def __call__(self, **inputs):
        hidden = inputs.get("hidden_states")
        if isinstance(hidden, list):
            return [torch.zeros_like(value) for value in hidden]
        return torch.zeros_like(hidden)


def fake_avatar_model():
    model = LongCatModel.__new__(LongCatModel)
    model.is_avatar = True
    model.is_avatar_v1_5 = False
    model.is_avatar_v1_6 = False
    model.device = torch.device("cpu")
    model.dtype = torch.float32
    model.VAE_dtype = torch.float32
    model.base_model_type = "longcat_avatar"
    model.model_type = "longcat_avatar"
    model.model_filename = "fake_longcat_avatar.safetensors"
    model.model_def = {
        "fps": 16,
        "reference_image_enabled": True,
        "branch_pixel_rule": "guide_pixels",
    }
    model.vae_scale_factor_temporal = 4
    model.vae_scale_factor_spatial = 8
    model.vae = FakeVAE()
    model.transformer = FakeTransformer()
    model.scheduler = FlowMatchEulerDiscreteScheduler()
    model.num_timesteps = 1000
    model.num_distill_sample_steps = 8
    model._interrupt = False
    model._reference_image = None
    model._reference_latent = None
    model._audio_chunks = {}
    model._kv_cache = None
    model.vae_file = None
    model._clear_runtime_caches = lambda: None
    model._validate_sparse_attention = lambda latents: None
    model._encode_prompt = lambda *args, **kwargs: (
        torch.zeros(1, 1, 4, 16),
        torch.ones(1, 4, dtype=torch.bool),
        None,
        None,
    )
    model._audio_calls = []

    def _fake_audio(audio_path, frame_num, fps, window_start_frame_no, audio_stride):
        model._audio_calls.append((audio_path, frame_num, fps, window_start_frame_no, audio_stride))
        return torch.zeros(1, 8, 8)

    model._build_audio_windows = _fake_audio
    return model


def test_longcat_avatar_pixel_rule_branch_conditions_on_the_file_guide():
    # A source file kept to frame 129 decodes to the 13-frame guide for a
    # 113-frame head window: the plan's 4 frozen head latents are not used, the
    # 13 frames are re-encoded as the guide, and the identity image is a
    # separate reference latent prepended after that encode.
    model = fake_avatar_model()
    ref_image = torch.full((3, 256, 256), 1.0)
    prefix_latents = torch.full((1, 16, 4, 32, 32), 0.25)
    kept_latents = torch.zeros(16, 33, 32, 32)
    kept_specs = [{
        "window_no": 1,
        "latents": kept_latents,
        "frame_count": 129,
        "head_trim": 0,
        "tail_trim": 0,
    }]

    seen = []

    def callback(step, latents, *args, **kwargs):
        if latents is not None:
            seen.append(latents.clone())

    result = model.generate(
        seed=1,
        input_prompt="prompt",
        sampling_steps=1,
        input_ref_images=[ref_image],
        frame_num=113,
        batch_size=1,
        height=256,
        width=256,
        guide_scale=1.0,
        audio_cfg_scale=1.0,
        audio_guide="dummy",
        fps=16,
        prefix_frames_count=13,
        prefix_latents=prefix_latents,
        prefix_kept_windows=kept_specs,
        prefix_kept_frames=129,
        branch_head_mode="pixel_rule",
        return_latent_slice=slice(4, None),
        callback=callback,
        window_no=1,
    )

    assert isinstance(result, dict)
    assert result["x"].shape == (3, 113, 256, 256)
    assert result["decoded_prefix"].shape == (3, 129, 256, 256)
    # The kept region is the file's decode (fake zeros normalized to -1), not
    # the identity image's pixels.
    assert result["decoded_prefix"].max().item() == -1.0
    assert result["latent_slice"].shape == (1, 16, 25, 32, 32)
    assert seen and seen[0][:, :4].min().item() == 0.5
    assert seen[0][:, :4].max().item() == 0.5
    # The anchor is the encoded identity image (1.0), not the guide's first
    # latent (0.5): the old first-latent fallback would have written 0.5 here.
    assert model._reference_latent.shape == (1, 16, 1, 32, 32)
    assert model._reference_latent.min().item() == 1.0
    assert model._reference_latent.max().item() == 1.0
    # The branch is still an Avatar job: the audio guide is consumed for the
    # head window's audio embedding, separate from the identity reference.
    assert len(model._audio_calls) == 1
    assert model._audio_calls[0][0] == "dummy"
    assert model._audio_calls[0][1] == 113
    assert model._audio_calls[0][4] == 2


def test_longcat_avatar_saves_guide_waveform_in_companion(tmp_path):
    """The Avatar companion carries the guide waveform, not a generated audio latent."""
    model = fake_avatar_model()
    audio_path = tmp_path / "guide.wav"
    sample_rate = 8000
    sample_count = sample_rate
    samples = [
        int(0.25 * 32000 * math.sin(2.0 * math.pi * 440.0 * index / sample_rate))
        for index in range(sample_count)
    ]
    with wave.open(str(audio_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))

    result = model.generate(
        seed=1,
        input_prompt="prompt",
        sampling_steps=1,
        frame_num=13,
        batch_size=1,
        height=256,
        width=256,
        guide_scale=1.0,
        audio_cfg_scale=1.0,
        audio_guide="dummy",
        audio_guide_original=str(audio_path),
        fps=16,
        window_no=1,
        save_latents=True,
        latent_model_type="longcat_avatar",
        app_version="test",
        return_latent_slice=slice(0, None),
    )

    assert isinstance(result, dict)
    companion = result["latent_file_obj"]
    audio_entry = companion.get(latent_io.LATENT_FORMAT_ID_AUDIO)
    assert audio_entry is not None
    assert audio_entry["audio_kind"] == "waveform"
    assert audio_entry["sample_rate"] == sample_rate
    assert audio_entry["channels"] == 1
    assert audio_entry["samples"] == sample_count
    assert audio_entry["windows"][0]["samples"] == sample_count
    assert audio_entry["shape"] == [1, sample_count]
