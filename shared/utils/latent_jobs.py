# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The latent save/decode/branch engine, moved out of ``wgp.py``.

Everything the app needs to *save latents*, *decode a saved latent*
(the Media Flow *Latent Decode* job) and *branch from a saved latent*: the
model-family detection (which families write the all-latent sidecar), the
branch-point resolution (the keep-frames field to a latent boundary), the
branch-prefix preparation (the kept latents carried over the cut point),
the per-family decode jobs (LTX2, Wan, MiniMax H3, Magi Human, Ovi) and the
all-latent sidecar assembly (the ``*_latent.pt`` companion written next to
the media).

A shared module must not import ``wgp``: ``wgp.py``'s module state enters by
injection through :class:`JobContext` (built in ``wgp.py`` once the
settings, the model registry and the job functions are defined).
"""

import io
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable

import gradio as gr
import numpy as np
import torch
from PIL import Image

from mmgp import offload

from shared import config_groups as model_config_groups
from shared import notifications
from shared.api import get_api_output_options, store_api_output_artifact
from shared.attention import get_default_attention_mode
from shared.utils import files_locator as fl
from shared.utils import latent_io
from shared.utils.audio_video import combine_and_concatenate_video_with_audio_tracks, save_hdr_video, save_video, write_wav_file
from shared.utils.frame_scheduler import build_default_window_plan
from shared.utils.utils import convert_image_to_tensor, convert_tensor_to_image, convert_video_tensor_to_uint8_chunked, filter_letters, get_video_info, has_video_file_extension
from shared.utils.virtual_media import media_source_exists


@dataclass(frozen=True)
class JobContext:
    """The ``wgp.py`` module state the latent engine reads (injected).

    The dict/registry fields are shared by reference (the app mutates their
    contents in place); the quantization/verbose fields are read-only once
    ``wgp`` has started; the callables are ``wgp`` module functions (the
    model lookups, the status clear, the generation info and the
    *Continue Last Video* fallback).
    """
    server_config: dict
    save_path: str
    WanGP_version: str
    verbose_level: int
    lock: threading.Lock
    primary_settings: dict
    model_types_handlers: dict
    transformer_quantization: str
    text_encoder_quantization: str
    get_model_def: Callable
    get_model_record: Callable
    get_model_config_groups: Callable
    get_base_model_type: Callable
    get_available_filename: Callable
    clear_status: Callable
    get_gen_info: Callable
    resolve_last_video: Callable


def _prefix_to_frames_space(entry, prefix, frames_space, transform="logc3", device="cpu"):
    """Convert prefix frames into the pixel space of the decoded window so
    the two can be concatenated directly.

    ``frames_space`` is ``"uint8"`` (SDR output), ``"vae"`` (Wan/LongCat HDR:
    VAE range [-1, 1]) or ``"linear"`` (LTX-2 HDR: HDR-linear). The prefix is
    uint8, VAE range or HDR-linear depending on how the original source was
    read (today: the all-latent sidecar's embedded i2v start image, uint8
    PNG bytes).
    """
    if prefix is None:
        return None
    from shared.utils.hdr import hdr_linear_to_vae_range, vae_range_to_hdr_linear
    try:
        if prefix.dtype == torch.float16:
            prefix = prefix.float()
        prefix = prefix.to(device=device)
        prefix_is_linear = bool(entry.get("input_video_is_hdr")) and torch.is_floating_point(prefix)
        if prefix.dtype == torch.uint8:
            if frames_space == "uint8":
                return prefix
            if frames_space == "vae":
                return prefix.float().div_(255.0).sub_(0.5)
            return prefix.float().div_(255.0)
        if prefix_is_linear:
            if frames_space == "linear":
                return prefix
            if frames_space == "vae":
                return hdr_linear_to_vae_range(prefix, transform=transform)
            return prefix.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
        # VAE-range float prefix (float SDR source).
        if frames_space == "vae":
            return prefix
        if frames_space == "linear":
            return vae_range_to_hdr_linear(prefix, transform=transform)
        return prefix.add_(1.0).mul_(0.5).clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
    except Exception as exc:
        print(f"Latent decode: the prefix frames could not be converted to the decoded sample's pixel space: {exc}")
        return None


_LTX2_BASE_TYPES = ("ltx2_19B", "ltx2_22B", "ltx2_25_22B", "ltx2_22B_edit_anything", "ltx2_22B_msr", "joyai_echo")
_H3_BASE_TYPES = ("minimax_h3_fl2va", "minimax_h3_fl2va_pruned", "minimax_h3_control",
                  "minimax_h3_control_pruned", "minimax_h3_ref2va",
                  "minimax_h3_ref2va_pruned", "minimax_h3_tts_ref2va_pruned", "viggle_animate")
# The H3 classes whose model-side branch/reference path carries reference images.
_H3_REFERENCE_BRANCH_TYPES = ("minimax_h3_ref2va", "minimax_h3_ref2va_pruned")
# LongCat Avatar's branch path uses the identity reference image as a separate ref latent.
_LONGCAT_AVATAR_BRANCH_TYPES = ("longcat_avatar", "longcat_avatar_v1_5")
# The Wan family's base types (the models.wan handlers' supported types):
# the Wan 2.1 VAE's 8x 16-channel 4/1 layout for every type except the 5B
# class (ti2v_2_2, lucy_edit, kiwi_edit), which loads the Wan 2.2 VAE
# (16x spatial, a different checkpoint).
_WAN_BASE_TYPES = ("multitalk", "infinitetalk", "fantasy", "vace_14B", "vace_14B_2_2", "vace_multitalk_14B",
                   "vace_standin_14B", "vace_lynx_14B", "t2v_1.3B", "standin", "lynx_lite", "lynx", "t2v",
                   "t2v_2_2", "vace_1.3B", "vace_ditto_14B", "phantom_1.3B", "phantom_14B", "recam_1.3B",
                   "animate", "animate2", "alpha", "alpha2", "alpha_lynx", "chrono_edit", "shotplan_t2v",
                   "shotplan_t2v_2_2", "i2v", "i2v_2_2", "i2v_2_2_multitalk", "ti2v_2_2", "lucy_edit",
                   "kiwi_edit", "flf2v_720p", "fun_inp_1.3B", "fun_inp", "mocha", "steadydancer", "wanmove",
                   "scail", "scail2_14B", "scail2_1.3B", "vista4d", "i2v_2_2_svi2pro", "bernini",
                   "bernini_1.3B", "sky_df_1.3", "sky_df_14B")


def _is_ltx2_family(base_model_type, model_def):
    """Whether the latent's model family is LTX-2 (separate video/audio VAEs
    and an optional vocoder; the set mirrors ltx2_handler.family_handler).
    """
    base_model_type = str(base_model_type or "")
    if base_model_type in _LTX2_BASE_TYPES:
        return True
    return str((model_def or {}).get("architecture") or "").startswith("ltx2")


def _is_h3_family(base_model_type, model_def):
    """Whether the latent's model family is MiniMax H3 (separate video/audio
    VAEs, 32 kHz stereo audio, and a piecewise 5/17 latent-to-pixel layout;
    the set mirrors minimax_h3_handler.family_handler).
    """
    base_model_type = str(base_model_type or "")
    if base_model_type in _H3_BASE_TYPES:
        return True
    return str((model_def or {}).get("architecture") or "") in _H3_BASE_TYPES


# How a family's head window takes the pixel rule: 'guide_pixels' (the head is the
# kept region's decoded frames, fed through the doors a video continuation uses) or
# 'encoded_head' (those frames are encoded onto the new window's grid and held).
_BRANCH_PIXEL_RULE_CAPABILITIES = ("guide_pixels", "encoded_head")


def branch_pixel_rule_capability(base_model_type, model_def):
    """The family's pixel-rule capability, or None while it has none and its head
    is frozen latents. LTX2 predates the declaration."""
    capability = str((model_def or {}).get("branch_pixel_rule") or "")
    if capability in _BRANCH_PIXEL_RULE_CAPABILITIES:
        return capability
    return "guide_pixels" if _is_ltx2_family(base_model_type, model_def) else None


def branch_head_takes_rule(base_model_type, model_def):
    """Whether the family builds its head from decoded pixels, either shape. Its
    kept region is then drawn from one decode inside the engine, beside the head
    it feeds, and never spliced into a window whose head that decode made."""
    return branch_pixel_rule_capability(base_model_type, model_def) is not None


# The Magi Human family's base types (the models.magi_human handler's
# supported types): the catalog keeps the distill arch as its own
# architecture (the handler's family maps fold it into the base only for
# the model swap), so both arches are listed — the sr1080 sub-models carry
# one of these arches too.
_MAGI_HUMAN_BASE_TYPES = ("magi_human", "magi_human_distill")


def _is_magi_human_family(base_model_type, model_def):
    """Whether the latent's model family is Magi Human (the models.magi_human
    handler: the Turbo VAED video VAE — 48 channels, the 4/1 latent layout,
    16x spatial — and one 64-channel audio latent per pixel frame at
    44.1 kHz; the set mirrors magi_human_handler.family_handler).
    """
    base_model_type = str(base_model_type or "")
    if base_model_type in _MAGI_HUMAN_BASE_TYPES:
        return True
    return str((model_def or {}).get("architecture") or "") in _MAGI_HUMAN_BASE_TYPES


def _is_ovi_family(base_model_type, model_def):
    """Whether the latent's model family is Ovi (the models.wan ovi_handler:
    the Wan 2.2 5B-class VAE for the video — 48 channels, the 4/1 latent
    layout, 16x spatial — and the 16 kHz mmaudio/BigVGAN VAE for the
    soundtrack; the type mirrors ovi_handler.family_handler's supported
    types).
    """
    base_model_type = str(base_model_type or "")
    if base_model_type == "ovi":
        return True
    return str((model_def or {}).get("architecture") or "") == "ovi"


def _is_wan_family(ctx, base_model_type, model_def):
    """Whether the latent's model family is Wan (the models.wan handlers:
    the Wan 2.1 / 2.2 video VAEs, the 4/1 latent layout; the set mirrors
    the handlers' query_supported_types, with the model registry deciding
    for types outside it).
    """
    base_model_type = str(base_model_type or "")
    if base_model_type in _WAN_BASE_TYPES:
        return True
    handler = ctx.model_types_handlers.get(base_model_type)
    if handler is not None and str(getattr(handler, "__module__", "")).startswith("models.wan"):
        return True
    architecture = str((model_def or {}).get("architecture") or "")
    return architecture in _WAN_BASE_TYPES or architecture == "wan"


# The LongCat family's base types (the models.longcat handler's supported
# types): the 1.3B LongCat video / avatar models, all on the Wan 2.1 VAE
# (16 channels, 4/1 temporal, 8x spatial).
_LONGCAT_BASE_TYPES = ("longcat_video", "longcat_avatar", "longcat_avatar_v1_5")


def _is_longcat_family(ctx, base_model_type, model_def):
    """Whether the latent's model family is LongCat (the models.longcat
    handler: the Wan 2.1 VAE, the 4/1 latent layout; the set mirrors
    longcat_handler.family_handler.query_supported_types, with the model
    registry deciding for types outside it).
    """
    base_model_type = str(base_model_type or "")
    if base_model_type in _LONGCAT_BASE_TYPES:
        return True
    handler = ctx.model_types_handlers.get(base_model_type)
    if handler is not None and str(getattr(handler, "__name__", "")).startswith("models.longcat"):
        return True
    return str((model_def or {}).get("architecture") or "") in _LONGCAT_BASE_TYPES


def _is_all_latent_family(ctx, base_model_type, model_def):
    """Whether the model family writes the all-latent sidecar (LTX2, Wan,
    LongCat, MiniMax H3, Magi Human and Ovi: the sidecar is the sole content
    source). Ovi is included through the Wan family's handler."""
    return (_is_ltx2_family(base_model_type, model_def)
            or _is_wan_family(ctx, base_model_type, model_def)
            or _is_longcat_family(ctx, base_model_type, model_def)
            or _is_h3_family(base_model_type, model_def)
            or _is_magi_human_family(base_model_type, model_def))


# The *Misc.* tab's *Save Latents* choice (per generation): it overrides
# the *Configuration* option's *Save Latents* for that one job.
SAVE_LATENT_CHOICES = [
    ("Configuration (global default)", 0),
    ("On", 1),
    ("Off", 2),
]


def effective_save_latents(choice, default):
    """The *Save Latents* decision for one generation.

    ``choice`` is the per-generation *Misc.* tab radio (0 follows the
    *Configuration* option, 1 writes the companion file, 2 skips it).
    ``None`` — a setting saved before the choice existed, or a Deepy /
    API job, which has no such control — follows the *Configuration*
    option as well.
    """
    try:
        choice = int(choice)
    except (TypeError, ValueError):
        choice = 0
    return bool(default) if choice <= 0 else choice == 1


# The dtype string a sidecar records for its VAE, mapped to the torch dtype
# the decode jobs use (the app writes "16"/"32" for the VAE precision); the
# server config's vae_precision is the fallback for sidecars that do not
# record the field.
_DTYPE_MAP = {"float16": torch.float16, "16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float, "32": torch.float}

def _h3_window_commit(entry, model_def, window):
    """The pixel frames a window's latents commit to the sidecar's final video.

    For MiniMax H3 the decoded length follows the VAE's piecewise 5/17
    layout (``h3_video_latent_pixel_frames``), the window is truncated to its
    recorded ``h3_target_frames`` and its ``head_trim``/``tail_trim`` are
    dropped; other families fall back to the linear ``latent_stride``/
    ``frame_offset`` layout (``window_pixel_frames``). Returns 0 when the
    window's latents are absent.
    """
    latents = window.get("latents")
    if latents is None or int(latents.shape[1]) <= 0:
        return 0
    if _is_h3_family(str(entry.get("base_model_type") or ""), model_def):
        from shared.utils.latent_io import h3_video_latent_pixel_frames
        decoded = h3_video_latent_pixel_frames(int(latents.shape[1]))
        target = int(window.get("h3_target_frames") or 0)
        if target > 0 and decoded > target:
            decoded = target
    else:
        decoded = latent_io.window_pixel_frames(latents, int(entry.get("latent_stride") or 0), int(entry.get("frame_offset") or 0))
    return max(0, int(decoded) - int(window.get("head_trim") or 0) - int(window.get("tail_trim") or 0))


# ---------------------------------------------------------------------------
# Latent Branch: the *From latent* checkbox makes a *Continue Video*
# / *Continue Last Video* job branch from the source video's saved
# ``*_latent.pt`` sidecar: the branch point (the keep-frames field) resolves
# to a latent boundary of the sidecar (before the latent containing the
# frame by default, after it when *Round branch frame* is checked), the
# source video is truncated at that cut, and the kept latents carry over
# into the job's sidecar. The frame math and the carry-over live in
# shared/utils/latent_io.py.
# ---------------------------------------------------------------------------

KEEP_FRAMES_VIDEO_SOURCE_LABEL = "Truncate Video beyond this number of resampled Frames (empty=Keep All, negative truncates from End)"
BRANCH_FRAMES_VIDEO_SOURCE_LABEL = "Branch after this number of resampled Frames (empty=Branch at the End, negative counts from the End); the latent containing the frame is regenerated, the latents before it are kept unchanged"
BRANCH_FIT_LATENT_LABEL = "Round branch frame up to a latent boundary"
# The pickers' labels switch with the *From latent* mode and with the
# value's *origin*: off (the classic flow) the video is the continuation
# source; on, the two pickers are the same pair seen from either end —
# the latent file is the branch source (the primary input) and the video
# is its companion (a preview of the cut; the branch reads the latent
# file, so it is optional). Whichever picker the app itself filled (the
# companion video of a picked latent file, or the latent file matched to
# a selected video) carries the "Detected..." variant; a value the user
# selected keeps the plain one.
VIDEO_SOURCE_LABEL = "Video to Continue"
COMPANION_VIDEO_LABEL = "Companion video file (used for preview only)"
DETECTED_COMPANION_VIDEO_LABEL = "Detected companion video file (used for preview only)"
# The latent file's picker is the primary input of the *From latent* mode:
# the file names the branch source on its own (its companion video, when
# found, is only a preview aid), so the label says so. The "Detected"
# variant is the mirror of the companion video's: the file the app
# matched to a selected video (the backward direction of the operation).
BRANCH_LATENT_FILE_LABEL = "Select *_latent.pt file"
DETECTED_LATENT_FILE_LABEL = "Detected latent file (matched to the selected video)"
# The *From latent* checkbox's tooltip: which families the mode applies to
# and how the two head modes keep the pre-cut section (the full support table
# is in docs/SETTINGS.md).
BRANCH_LATENT_TOOLTIP = ("Branch from a saved latent file (written by the 'Save Latents' option). "
                         "LTX2 / Wan / Ovi / LongCat / MiniMax H3 / Magi Human. Choose the branch head mode "
                         "in the generation form; the choices are filtered to this model and a single available "
                         "mode is locked. 'Rebuild overlap' keeps motion continuous but the handoff is not "
                         "bit-identical (decoded guide, re-denoised overlap or re-encoded head depending on "
                         "the family). 'Keep pre-cut latents exact' copies them verbatim only where the "
                         "family has a full-freeze path. The carried-prefix LTX2 classes (19B/22B/2.5) are "
                         "rebuild-only (decoded guide). MiniMax H3 and LongCat Avatar offer both modes and "
                         "default to rebuild overlap: H3 re-encodes the kept tail as the branch head, "
                         "LongCat Avatar decodes the kept run as the guide. H3 job modes that block the "
                         "prefix rebuild the pre-cut part. Families without a carried prefix rebuild the "
                         "pre-cut part. See docs/SETTINGS.md. The frame count is "
                         "the new segment added after the kept part; the job log prints the planned total "
                         "before generation.")


def _branch_family_mismatch_error(ctx, entry, model_type, base_model_type):
    """Error message when a sidecar's model family cannot serve a branch job
    (the frozen prefix latents are VAE-specific and never cross families)."""
    sidecar_model_type = str(entry.get("model_type") or "")
    sidecar_base = str(entry.get("base_model_type") or "")
    sidecar_def = ctx.get_model_def(sidecar_model_type) if len(sidecar_model_type) > 0 else None
    job_def = ctx.get_model_def(model_type) if len(str(model_type or "")) > 0 else None
    sidecar_ltx2 = _is_ltx2_family(sidecar_base, sidecar_def)
    job_ltx2 = _is_ltx2_family(base_model_type, job_def)
    sidecar_h3 = _is_h3_family(sidecar_base, sidecar_def)
    job_h3 = _is_h3_family(base_model_type, job_def)
    if sidecar_ltx2 != job_ltx2 or sidecar_h3 != job_h3:
        return f"the latent file was saved by a different model family ({sidecar_model_type or sidecar_base}); a branch job must use the same family as the original job"
    if not sidecar_ltx2 and not sidecar_h3 and len(sidecar_base) > 0 and len(str(base_model_type or "")) > 0 and sidecar_base != str(base_model_type):
        return f"the latent file was saved by model family '{sidecar_base}' but this job runs family '{base_model_type}'"
    return ""


def _branch_latent_search_dirs(ctx):
    """The folders a *From latent* name-based sidecar lookup searches,
    besides the file's own directory: the app's save path, its ``videos``
    subdirectory (kept for configs that use one), and each entry of the
    ``branch_latent_search_dirs`` setting (with its ``videos``
    subdirectory) — for example another instance's save folder, when the
    media was selected from there."""
    search_dirs = [ctx.save_path, os.path.join(ctx.save_path, "videos")]
    for extra in ctx.primary_settings.get("branch_latent_search_dirs") or []:
        extra = os.path.expanduser(str(extra or "").strip())
        if len(extra) == 0:
            continue
        search_dirs += [extra, os.path.join(extra, "videos")]
    return search_dirs


def resolve_latent_branch(ctx, image_prompt_type, video_source, state, model_type, keep_frames="", fit=False, *, base_model_type=None, model_def=None, latent_file=None):
    """Validate and resolve a *From latent* branch job.

    ``fit`` selects the branch-point resolution (see
    :func:`latent_io.branch_point_for_frame`): the mid-latent default
    (unchecked) resolves to the boundary before the latent containing the
    picked frame, the rounded (fit) resolution clamps to the boundary after
    it. ``latent_file`` names the source latent file directly and is the
    primary input: when it is present and readable the branch resolves from
    the file's recorded windows alone, so the companion video (
    ``video_source``) is only a preview / cross-check aid — the branch
    works when the companion video is gone (deleted, moved, on another
    machine). A named file that is no longer on disk (moved, deleted, or
    an auto-detected value persisted from a previous session) is not a
    hard error when a video is present: the classic video-based lookup
    applies instead (the same sidecar, next to the video or by name).
    Without a file the classic flow applies: the sidecar is found next to
    the selected video (or by name across the save directories), and the
    video is then required.

    Returns ``(info, error)``: on success ``info`` carries the latent file
    ``path`` and ``sidecar_obj``, the resolved branch point (see
    :func:`latent_io.branch_point_for_frame`), the ``branch_frame`` the user
    asked for, the effective ``video`` (in *Continue Last Video* the
    auto-resolved last video when the picker is empty),
    ``video_present`` (whether the companion video is resolvable — the
    advisory frame-count cross-check runs only then), the
    ``prefill_prompt``/``prefill_seed`` the form should pick up and the
    identity ``warnings``; on failure ``info`` is None and ``error`` is a
    user-facing message.
    """
    if len(filter_letters(str(image_prompt_type or ""), "VL")) == 0:
        return None, "requires Continue Video / Continue Last Video to be selected"
    video_source = str(video_source or "").strip()
    if len(video_source) == 0 and "L" in str(image_prompt_type or ""):
        # *Continue Last Video* with an empty picker: the app's last video
        # (the same list the form's picker fills from), resolved by the
        # context's resolve_last_video callable (the gallery's last file,
        # then the newest file in the save path).
        video_source = ctx.resolve_last_video(state)
    # The latent file is the primary input: an explicitly named file
    # resolves the branch on its own, so it is looked up before the
    # companion-video gate (a missing video is not an error once the file
    # is resolved). A named file that is no longer on disk (moved,
    # deleted, or an auto-detected value persisted from a previous session)
    # is not a hard error when a video is present: the classic video-based
    # lookup applies (the same sidecar, next to the video or by name).
    explicit_latent = str(latent_file or "").strip()
    sidecar_path = None
    if len(explicit_latent) > 0 and media_source_exists(explicit_latent):
        sidecar_path = latent_io.find_latent_file(explicit_latent)
    if sidecar_path is None:
        if len(explicit_latent) > 0:
            if not media_source_exists(video_source):
                return None, f"the selected latent file could not be found ({os.path.basename(explicit_latent)}) and no source video is present to look its sidecar up"
            print(f"From latent: the latent file {os.path.basename(explicit_latent)} is no longer present; looking up the saved latent file of the selected video instead.", flush=True)
        elif not media_source_exists(video_source):
            return None, "no source video was found for the branch job"
        # No explicit file (or the named one is gone): the classic flow,
        # the sidecar is the video's own companion, found next to it.
        sidecar_path = latent_io.find_latent_file(video_source)
        if sidecar_path is None:
            # The video was selected from outside the save path: its
            # upload temp name was mangled by Gradio (the @ in the fps tag
            # is stripped), so the next-to-file lookup misses. Match the
            # name across the save directories instead.
            sidecar_path = latent_io.find_latent_file_in_dirs(video_source, _branch_latent_search_dirs(ctx))
            if sidecar_path is None:
                search_dirs = _branch_latent_search_dirs(ctx)
                print(f"From latent: no saved latent file matched {os.path.basename(video_source)} in {[os.path.abspath(d) for d in search_dirs if os.path.isdir(d)]}.", flush=True)
                missing_file_clause = f"the selected latent file {os.path.basename(explicit_latent)} is no longer present, and " if len(explicit_latent) > 0 else ""
                return None, (f"{missing_file_clause}no saved latent file was found for {os.path.basename(video_source)}; the original job must have been run with the 'Save Latents' option enabled, "
                              f"and if the video was selected from outside the app save directory its *_latent.pt file can be picked with the 'Latent file' option "
                              f"or its folder added to the 'branch_latent_search_dirs' setting")
    try:
        sidecar_obj = latent_io.load_latent_file(sidecar_path)
        entry = latent_io.latent_payload(sidecar_obj)
    except Exception as exc:
        return None, f"the latent file {os.path.basename(sidecar_path)} could not be read ({exc})"
    if entry is None:
        return None, f"{os.path.basename(sidecar_path)} is not a WanGP latent file"
    # Whether the companion video is resolvable (a virtual-media entry or
    # an existing file): the advisory cross-checks below run only then.
    video_present = media_source_exists(video_source)
    family_error = _branch_family_mismatch_error(ctx, entry, model_type, base_model_type)
    if family_error:
        return None, family_error
    # The branch flow only reads the all-latent layout (every kept frame
    # stored as latents): it carries the sidecar's latents verbatim, so a
    # file in any other layout is refused up front with the one generic
    # message instead of silently dropping a kept region.
    if not latent_io.is_all_latent_entry(entry):
        return None, (latent_io.non_current_latent_message(f"{os.path.basename(sidecar_path)}")
                      # Without a companion video there is no pixel fallback
                      # to suggest (the branch has no video to run from).
                      + (" Run this job without the latent file instead (it will then use the pixels of the source video)." if video_present else ""))
    total_frames = latent_io.sidecar_total_frames(entry)
    if total_frames < 1:
        return None, "the latent file contains no decodable windows"
    # A flagged file (its recorded committed length differs from the written
    # video's length) has bookkeeping that cannot seed a branch cut: the cut
    # is measured against the recorded length, so a mismatched file would
    # place the branch at the wrong frame. Refuse it, naming both lengths.
    _mismatch = latent_io.sidecar_length_mismatch(entry)
    if _mismatch is not None:
        return None, (f"the latent file's recorded length ({_mismatch[0]} frames) does not match the video it was written for "
                      f"({_mismatch[1]} frames); the file was flagged at save time and a branch cut depends on that length, "
                      f"so the branch is refused. Re-run the original job to fix the length, or run this job without the latent file.")
    keep_text = str(keep_frames or "").strip()
    if len(keep_text) == 0:
        branch_frame = total_frames
    else:
        try:
            branch_frame = int(keep_text)
        except ValueError:
            return None, f"the branch point '{keep_text}' is not a valid frame count"
        if branch_frame < 0:
            branch_frame = total_frames + branch_frame
    branch_point = latent_io.branch_point_for_frame(entry, branch_frame, fit=bool(fit))
    if branch_point is None:
        return None, f"the branch point (frame {branch_frame}) is outside the range recorded in the latent file (1..{total_frames})"
    warnings = latent_io.identity_warnings(entry, {"app_version": ctx.WanGP_version, "model_type": "", "base_model_type": "", "vae_sha256": ""})
    if video_present:
        # The latent file may not cover the whole selected video: a picked
        # file can belong to a different job, or record fewer frames than
        # the video has. Either way the branch starts from the latent
        # file's last recorded frame, so flag the mismatch instead of
        # failing the job.
        try:
            video_frame_count = get_video_info(video_source)[3]
        except Exception:
            video_frame_count = None
        if video_frame_count is not None and total_frames > 0 and int(video_frame_count) != int(total_frames):
            _same_job = "; they may not be the same job" if len(explicit_latent) > 0 else ""
            warnings = list(warnings) + [f"the latent file records {int(total_frames)} frames but the selected video has {int(video_frame_count)}, so the branch starts from the last frame recorded in the file{_same_job}"]
    else:
        # No companion video: the file's records are the truth (there is no
        # advisory frame cross-check without a video to check against), so
        # say so.
        warnings = list(warnings) + [f"no companion video was found for the latent file; the branch point is positioned from the {int(total_frames)} frames recorded in the file"]
    info = {
        "path": str(sidecar_path),
        "video": video_source,
        "sidecar_obj": sidecar_obj,
        "entry": entry,
        "branch": branch_point,
        "branch_frame": branch_frame,
        "video_present": video_present,
        "prefill_prompt": latent_io.entry_window_prompt(entry, branch_point["window_no"]),
        "prefill_seed": int(entry.get("seed") or 0),
        "warnings": warnings,
    }
    return info, ""


def branch_conditioning_support(base_model_type, model_def):
    """Which conditioning paths a *From latent* branch can carry.

    LTX2 carries Control Video, its paired mask and reference images on the
    new segment; these force the full freeze because their conditioning grids
    start after the frozen guide. MiniMax H3 Ref2VA carries reference images
    through the pipeline's reference rows without forcing the freeze. LongCat
    Avatar carries its one identity reference image through the separate
    ref-latent path without forcing the freeze. H3 control video, masks and
    audio refinement, and conditioning on other families, remain refused.
    """
    base_model_type = str(base_model_type or "")
    model_def = model_def or {}
    if _is_ltx2_family(base_model_type, model_def) and base_model_type in _BRANCH_PREFIX_LAYOUTS:
        return {
            "reference_images": True,
            "control_video": True,
            "mask": True,
            "requires_full_freeze": True,
            "conditioning_start_frame": True,
        }
    if (_is_h3_family(base_model_type, model_def)
            and base_model_type in _H3_REFERENCE_BRANCH_TYPES
            and bool(model_def.get("reference_image_enabled", False))):
        return {
            "reference_images": True,
            "control_video": False,
            "mask": False,
            "requires_full_freeze": False,
            "conditioning_start_frame": False,
        }
    if (base_model_type in _LONGCAT_AVATAR_BRANCH_TYPES
            and bool(model_def.get("reference_image_enabled", True))):
        return {
            "reference_images": True,
            "control_video": False,
            "mask": False,
            "requires_full_freeze": False,
            "conditioning_start_frame": False,
        }
    return {
        "reference_images": False,
        "control_video": False,
        "mask": False,
        "requires_full_freeze": False,
        "conditioning_start_frame": False,
    }


def branch_conditioning_requires_full_freeze(base_model_type, model_def, inputs):
    """Whether the branch's carried conditioning requires the full freeze.

    Only the LTX2 conditioning path does: its Control Video / reference / mask
    grids are laid out after the frozen guide. The H3 Ref2VA and LongCat Avatar
    reference paths condition the new segment through their model-side rows and
    keep the selected head mode (pixel_rule by default).
    """
    if not branch_conditioning_requested(inputs):
        return False
    return bool(branch_conditioning_support(base_model_type, model_def).get("requires_full_freeze"))


def branch_conditioning_requested(inputs):
    """Whether a branch job carries a conditioning input on its new segment.

    Start images are refused outright; a mask is counted only when paired with
    the Control Video it masks. Reference images, Control Video files and the
    paired mask are the conditioning inputs that the branch gate inspects.
    """
    return bool(
        inputs.get("image_refs")
        or inputs.get("video_guide")
        or inputs.get("video_guide2")
        or inputs.get("video_guide3")
        or inputs.get("video_mask")
    )


def _branch_conditioning_conflict(ctx, model_type, inputs, branch_info=None):
    """The conditioning gate for a *From latent* branch job.

    A branch keeps the source run's frames as its head, so a Start Image
    cannot be a new condition: frame 0 is the kept run's own start image or
    decoded frame. LTX2 carries reference images and Control Video into the
    *new* segment only: the model-side branch guide stays the kept pixels, the
    control/reference entries start at the first new frame (the branch head's
    ``guide_frames``), and the head is the full freeze rather than the pixel
    rule's re-denoised bridge. H3 Ref2VA carries reference images through its
    model-side reference rows, and LongCat Avatar carries its one identity
    reference image through the separate ref-latent path; neither forces the
    full freeze. H3 control video, masks and audio refinement, and conditioning
    on families without a wired model-side path, remain refused. The families
    that rebuild a per-window guide (MSR, EditAnything, JoyAI) are refused until
    their branch path is implemented.

    Returns a user-facing refusal string, or "" when the conditioning is
    supported (a branch of an i2v source carries its start image as sidecar
    content, not as a new conditioning).
    """
    if not inputs.get("branch_from_latent"):
        return ""
    if int(inputs.get("image_mode", 0) or 0) > 0:
        return ""
    if len(filter_letters(str(inputs.get("image_prompt_type") or ""), "VL")) == 0:
        return ""
    conflicts = []
    image_start = inputs.get("image_start")
    if image_start is not None and image_start not in ([], [None]):
        conflicts.append("a Start Image cannot be used on a branch: frame 0 is the kept run's own start image or decoded frame, and the source file's image is carried automatically")
    model_def = ctx.get_model_def(model_type) or {}
    base_model_type = str(ctx.get_base_model_type(model_type) or "")
    heavy_branch = (
        base_model_type in ("ltx2_22B_edit_anything", "ltx2_22B_msr", "joyai_echo")
        or bool(model_def.get("ltx2_edit_anything"))
        or bool(model_def.get("ltx2_msr"))
        or bool(model_def.get("joyai_echo"))
    )
    if heavy_branch:
        conflicts.append("this model's reference/control conditioning rebuilds a per-window guide that the branch head does not carry")
    if conflicts:
        return ("From latent: " + "; ".join(conflicts)
                + ". Run the job without the latent file, or remove that conditioning.")

    if not branch_conditioning_requested(inputs):
        return ""
    support = branch_conditioning_support(base_model_type, model_def)
    video_prompt_type = str(inputs.get("video_prompt_type") or "")
    audio_prompt_type = str(inputs.get("audio_prompt_type") or "")
    controls = bool(inputs.get("video_guide") or inputs.get("video_guide2") or inputs.get("video_guide3"))
    refs = bool(inputs.get("image_refs"))
    masks = bool(inputs.get("video_mask") or inputs.get("image_mask") or inputs.get("image_guide"))

    if controls and not support["control_video"]:
        if _is_h3_family(base_model_type, model_def):
            conflicts.append("a Control Video is not carried by a MiniMax H3 branch yet; only the Ref2VA reference-image path conditions its new segment")
        elif base_model_type in _LONGCAT_AVATAR_BRANCH_TYPES:
            conflicts.append("LongCat Avatar's branch conditioning carries only its identity reference image; Control Video and masks are not carried yet")
        else:
            conflicts.append("a Control Video is not carried by this model's branch path; it does not condition the new segment")

    if masks and not support["mask"]:
        if _is_h3_family(base_model_type, model_def):
            conflicts.append("a Video Mask / image mask is not carried by a MiniMax H3 branch yet; only the Ref2VA reference-image path conditions its new segment")
        elif base_model_type in _LONGCAT_AVATAR_BRANCH_TYPES:
            conflicts.append("a mask is not carried by a LongCat Avatar branch; only its identity reference image is carried")
        else:
            conflicts.append("a Video Mask / image mask is not carried by this model's branch path; it does not condition the new segment")

    if refs and not support["reference_images"]:
        if _is_h3_family(base_model_type, model_def):
            conflicts.append("MiniMax H3 reference-image conditioning requires a Ref2VA branch; the FL2VA/control variants' branch path does not condition the new segment with reference images")
        elif base_model_type in _LONGCAT_AVATAR_BRANCH_TYPES:
            conflicts.append("LongCat Avatar's branch reference path carries only its identity reference image through the separate ref latent; this model's branch path does not condition the new segment with reference images")
        else:
            conflicts.append("reference images are carried only by an LTX2 branch that supports the frozen kept-latent prefix; this model's branch path does not condition the new segment")

    if controls and refs and support["control_video"] and support["reference_images"]:
        conflicts.append("a Control Video and reference images cannot both condition the branch's new segment; use one conditioning path")
    if masks and support["mask"] and not controls:
        conflicts.append("a Video Mask needs the Control Video it masks on a branch")
    if "T" in video_prompt_type and (controls or refs):
        conflicts.append("the 'Aligned to the beginning of the Source Video' mode cannot be used on a branch: the branch starts at the cut, so conditioning must be aligned to the first new frame")
    if controls and support["control_video"] and inputs.get("video_guide_outpainting") not in (None, "", "#"):
        conflicts.append("spatial outpainting on a branch would merge the Control Video with the kept guide; it is not carried by the branch")
    if controls and support["control_video"] and "2" in audio_prompt_type:
        conflicts.append("audio-from-control-video rebuilds a frozen control video and is not carried by a branch yet")

    if refs and base_model_type in _LONGCAT_AVATAR_BRANCH_TYPES:
        if len(inputs.get("image_refs") or []) > 1:
            conflicts.append("LongCat Avatar carries one identity reference image on a branch; extra reference images are not supported")

    if _is_h3_family(base_model_type, model_def):
        audio_refinement = str((inputs.get("custom_settings") or {}).get("audio_refinement", "none") or "none").strip().lower()
        if audio_refinement not in ("", "none"):
            conflicts.append("audio refinement is not carried by a MiniMax H3 branch yet; remove it or run the job without the latent file")
    if refs:
        positions = str(inputs.get("frames_positions") or "").strip()
        if positions and branch_info:
            # Numeric positions are branch-shifted (1 = the first new frame), so the
            # resolver places them after the kept prefix. A malformed value is left
            # to the generation-time resolver, which already refuses it.
            kept = int((branch_info.get("branch") or {}).get("kept_frames") or 0)
            if kept > 0:
                for token in positions.replace(",", " ").split():
                    if token.upper() in ("L", "X"):
                        continue
                    try:
                        value = int(token)
                    except ValueError:
                        continue
                    if value < 1:
                        conflicts.append("injected reference frame positions must start at 1 on a branch (the branch shift places 1 at the first new frame)")
                        break
    if not conflicts:
        return ""
    return ("From latent: " + "; ".join(conflicts)
            + ". Run the job without the latent file, or remove that conditioning.")



def validate_latent_branch_task(ctx, state, model_type, inputs):
    """Queue-time validation for a *From latent* branch job.

    Returns an error string to reject the task, or "" when the job is fine
    (the job itself re-resolves the branch point at run time). Outside the
    Continue locations the mode is dormant — the checkbox may sit hidden
    but on, and it neither refuses nor affects such a job (the job
    pipeline is gated on the same condition). The same dormancy applies to
    models whose family does not write latent files: the mode is hidden
    for them (the stored value is preserved), and a job started with it on
    runs as a normal job, never a refusal.
    """
    if not inputs.get("branch_from_latent"):
        return ""
    if int(inputs.get("image_mode", 0) or 0) > 0 or len(filter_letters(str(inputs.get("image_prompt_type") or ""), "VL")) == 0:
        return ""
    base_model_type = ctx.get_base_model_type(model_type)
    model_def = ctx.get_model_def(model_type)
    if not _is_all_latent_family(ctx, base_model_type, model_def):
        # The family does not write latent files: the mode is dormant
        # (treated as off), never a refusal.
        return ""
    _mode, mode_error = validate_branch_head_mode(base_model_type, model_def, inputs.get("branch_head_mode"))
    if mode_error:
        # An explicit, unsupported mode is refused here and again at job start;
        # it is never converted silently to another head shape.
        return f"From latent: {mode_error}"
    image_prompt_type = str(inputs.get("image_prompt_type") or "")
    _info, error = resolve_latent_branch(ctx, image_prompt_type, inputs.get("video_source"), state, model_type, keep_frames=inputs.get("keep_frames_video_source", ""), fit=bool(inputs.get("branch_fit_latent")), base_model_type=ctx.get_base_model_type(model_type), model_def=ctx.get_model_def(model_type), latent_file=inputs.get("branch_latent_file"))
    if error == "no source video was found for the branch job" \
            and len(str(inputs.get("video_source") or "").strip()) == 0 \
            and len(str(inputs.get("branch_latent_file") or "").strip()) == 0:
        return "From latent: select a source video or a latent file"
    if error:
        return f"From latent: {error}"
    return _branch_conditioning_conflict(ctx, model_type, inputs, branch_info=_info)


# ---------------------------------------------------------------------------
# Latent Branch: the branch job reuses the sidecar's kept latents instead
# of re-encoding the source pixels. With the full freeze, the head window's
# denoised tensor is [the kept latents (verbatim from the sidecar) | new
# latents], and the kept portion stays bit-identical through the whole run
# (the model re-freezes it at every denoise step). With the default pixel
# rule, the kept run is decoded from the file and the handoff overlap is
# re-denoised; for an encoded-head family (the Wan text-to-video classes,
# Ovi, Magi Human and MiniMax H3) that overlap tail is decoded and re-encoded as the
# frozen head. The sidecar's kept windows carry over into the branch job's
# own companion file. The model-side substitution is per family (Wan: the
# i2v guide latents or the ti2v source latents; LongCat: the cond latents run;
# H3: the 5/17 bridge re-encoded onto the 2+5k head grid).
# The frame math lives in shared/utils/latent_io.branch_head_window for the
# linear families and latent_io.h3_pixel_branch_head_plan for the 5/17 grid.
# ---------------------------------------------------------------------------

# The actual prefix support is the per-family layout table below. A base type
# outside it cannot carry the kept latents and rebuilds its prefix instead.


# The branch-prefix substitution is VAE-specific: the kept latents must
# decode with the job's own VAE, so each family pins the temporal layout,
# the spatial divisor and (when the channel count is family-stable) the
# latent channel count it accepts.
_BRANCH_PREFIX_LAYOUTS = {
    "i2v": (4, 1, 8, 16),
    "i2v_2_2": (4, 1, 8, 16),
    # The 5B class's Wan 2.2 VAE divides space by 16 (not the 14B class's 8)
    # and carries a 48-channel latent (not the 14B class's 16): the two VAE
    # generations are different checkpoints, so the VAE identity check on
    # top decides between them.
    "ti2v_2_2": (4, 1, 16, 48),
    # The t2v class shares the 14B i2v VAE (the Wan 2.1 8x 16-channel 4/1
    # one): same layout, the frozen head enters through the timestep-0
    # injection instead of the i2v guide latents.
    "t2v": (4, 1, 8, 16),
    "t2v_1.3B": (4, 1, 8, 16),
    "t2v_2_2": (4, 1, 8, 16),
    "shotplan_t2v": (4, 1, 8, 16),
    "shotplan_t2v_2_2": (4, 1, 8, 16),
    "longcat_video": (4, 1, 8, 16),
    "longcat_avatar": (4, 1, 8, 16),
    "longcat_avatar_v1_5": (4, 1, 8, 16),
    "ltx2_19B": (8, 1, 32, None),
    "ltx2_22B": (8, 1, 32, None),
    "ltx2_25_22B": (8, 1, 32, None),
    # MiniMax H3: the piecewise 5/17 latent-to-pixel layout cannot
    # be expressed as stride/offset, so (0, 0) is the sentinel that makes
    # _prepare_branch_prefix skip the linear layout check; the canvas
    # rounds up to the 16x grid and the 24 channel count is
    # family-stable (the VAE identity is checked on top of it).
    "minimax_h3_fl2va": (0, 0, 16, 24),
    "minimax_h3_fl2va_pruned": (0, 0, 16, 24),
    "minimax_h3_control": (0, 0, 16, 24),
    "minimax_h3_control_pruned": (0, 0, 16, 24),
    "minimax_h3_ref2va": (0, 0, 16, 24),
    "minimax_h3_ref2va_pruned": (0, 0, 16, 24),
    "minimax_h3_tts_ref2va_pruned": (0, 0, 16, 24),
    "viggle_animate": (0, 0, 16, 24),
    # Magi Human: the Turbo VAED divides time by 4 (4/1) and space
    # by 16, with a 48-channel latent - the same linear layout the
    # Wan 2.2 5B class uses (the VAE identity check on top keeps the
    # checkpoints apart).
    "magi_human": (4, 1, 16, 48),
    "magi_human_distill": (4, 1, 16, 48),
    # Ovi (the Wan 2.2 5B-class audio-video model): the same 5B VAE the
    # ti2v_2_2 class uses (4/1, 16x spatial, 48-channel latent); the
    # 16 kHz mono soundtrack rides the sidecar's audio entry.
    "ovi": (4, 1, 16, 48),
}


# The per-generation branch-head choice labels are intent-based: what the
# choice does to the join and to the frames before the cut, not the engine's
# internal setting name.
BRANCH_HEAD_MODE_LABELS = {
    "pixel_rule": "Rebuild overlap for continuous motion",
    "full_freeze": "Keep pre-cut latents exact (motion restarts at the cut)",
}


def branch_head_modes(base_model_type, model_def):
    """The branch-head modes this model family actually supports.

    A carried-prefix branch can freeze the pre-cut latents verbatim or rebuild
    the handoff pixels. Both are offered only where the family has a
    ``branch_pixel_rule``; LTX2 is rebuilt-guide only (no verbatim freeze), and
    a carried-prefix family that declares no rule is exact-freeze only.
    Families without a carried-prefix layout have no head-mode choice at all:
    their pre-cut section is rebuilt by re-compression.
    """
    base_model_type = str(base_model_type or "")
    if base_model_type not in _BRANCH_PREFIX_LAYOUTS:
        return []
    if branch_pixel_rule_capability(base_model_type, model_def) is None:
        return ["full_freeze"]
    if _is_ltx2_family(base_model_type, model_def):
        # The carried-prefix LTX2 classes always build a decoded guide; their
        # legacy full-freeze plan is not a verbatim freeze.
        return ["pixel_rule"]
    return ["pixel_rule", "full_freeze"]


def default_branch_head_mode(base_model_type, model_def):
    """The model-derived default for a job whose ``branch_head_mode`` is absent.

    Rebuild overlap is the default wherever it is supported; exact freeze is
    the only mode for families with no pixel rule. ``None`` means the family
    has no carried-prefix head mode.
    """
    modes = branch_head_modes(base_model_type, model_def)
    return modes[0] if modes else None


def branch_head_mode_choices(base_model_type, model_def):
    """The filtered dropdown choices, each labelled by its intent."""
    modes = branch_head_modes(base_model_type, model_def)
    capability = branch_pixel_rule_capability(base_model_type, model_def)
    choices = []
    for mode in modes:
        if mode == "pixel_rule":
            label = BRANCH_HEAD_MODE_LABELS["pixel_rule"]
            if capability == "encoded_head":
                label += " (re-encoded head)"
            elif capability == "guide_pixels":
                label += " (decoded guide)"
        else:
            label = BRANCH_HEAD_MODE_LABELS["full_freeze"]
        choices.append((label, mode))
    return choices


def validate_branch_head_mode(base_model_type, model_def, mode):
    """Validate an explicit branch head mode against the model's capability.

    Returns ``(resolved_mode, error)``. An absent mode resolves to the
    model-derived default; an explicit mode that this model does not support is
    refused rather than silently converted. A family with no carried prefix
    accepts no explicit mode (the job rebuilds its pre-cut section).
    """
    modes = branch_head_modes(base_model_type, model_def)
    mode_text = str(mode or "").strip()
    if not modes:
        if len(mode_text) > 0:
            return None, (
                f"this model has no carried-prefix branch head mode; "
                f"branch_head_mode {mode_text!r} is not available"
            )
        return None, ""
    if len(mode_text) == 0:
        return default_branch_head_mode(base_model_type, model_def), ""
    if mode_text not in modes:
        return None, (
            f"branch head mode {mode_text!r} is not available for this model; "
            f"available mode(s): {', '.join(modes)}"
        )
    return mode_text, ""


def branch_head_mode_note(base_model_type, model_def, mode=None, blockers=None):
    """The persistent availability note beside the selector.

    It says which mode(s) exist and what the current choice does. For H3 it
    names the job modes that prevent a carried prefix; those jobs still run and
    rebuild the pre-cut section instead of being refused.
    """
    modes = branch_head_modes(base_model_type, model_def)
    if not modes:
        return ""
    mode = str(mode or "").strip() or default_branch_head_mode(base_model_type, model_def)
    if mode not in modes:
        return f"Branch head mode {mode!r} is not available for this model; available mode(s): {', '.join(modes)}."
    blockers = [str(blocker) for blocker in (blockers or []) if str(blocker).strip()]
    if mode == "full_freeze" and blockers and _is_h3_family(base_model_type, model_def):
        return ("Exact freeze copies the pre-cut latents unchanged; motion restarts at the cut. "
                "This job cannot freeze the carried prefix because of "
                + " and ".join(blockers)
                + "; it still runs and rebuilds the pre-cut section (the job log names it).")
    if len(modes) == 1:
        if mode == "pixel_rule":
            if _is_ltx2_family(base_model_type, model_def):
                return ("Only the rebuild mode is available: LTX2 decodes the kept region into its "
                        "branch guide; it has no verbatim freeze path.")
            capability = branch_pixel_rule_capability(base_model_type, model_def)
            if capability == "encoded_head":
                return ("Only the rebuild mode is available: the handoff tail is decoded and "
                        "re-encoded as the branch head; the verbatim freeze is not available.")
            if capability == "guide_pixels":
                return ("Only the rebuild mode is available: the kept run is decoded into the "
                        "branch guide and the handoff overlap is re-denoised; the verbatim freeze "
                        "is not available.")
            return ("Only the rebuild mode is available: the handoff overlap is re-denoised; "
                    "the verbatim freeze is not available.")
        if _is_h3_family(base_model_type, model_def):
            text = "Only the exact freeze mode is available: MiniMax H3 freezes the kept latents where its prefix can be frozen."
            if blockers:
                text += (" This job cannot freeze the carried prefix because of "
                         + " and ".join(blockers)
                         + "; it still runs and rebuilds the pre-cut section (the job log names it).")
            else:
                text += (" Job modes that block the frozen prefix (PDD, two-phase tiling, "
                         "control-video audio/refinement, outpainting) rebuild the pre-cut section "
                         "instead; the job log names the blocker.")
            return text
        return ("Only the exact freeze mode is available: this model has no pixel rule; "
                "the pre-cut latents are copied unchanged and motion restarts at the cut.")
    if mode == "pixel_rule":
        capability = branch_pixel_rule_capability(base_model_type, model_def)
        if capability == "encoded_head":
            return ("Rebuild overlap keeps motion continuous across the cut; the handoff tail "
                    "is decoded and re-encoded as the branch head, so the handoff is not "
                    "bit-identical. Exact freeze copies the pre-cut latents and restarts motion at the cut.")
        if capability == "guide_pixels":
            return ("Rebuild overlap keeps motion continuous across the cut; the kept run is "
                    "decoded into the branch guide, so the handoff is not bit-identical. Exact "
                    "freeze copies the pre-cut latents and restarts motion at the cut.")
        return ("Rebuild overlap keeps motion continuous across the cut; the handoff is not "
                "bit-identical. Exact freeze copies the pre-cut latents and restarts motion at the cut.")
    return ("Exact freeze copies the pre-cut latents unchanged; motion restarts at the cut. "
            "Rebuild overlap is available for a continuous handoff (not bit-identical).")


def h3_branch_blockers(base_model_type, model_def, guidance_phases=1,
                       video_prompt_type="", audio_prompt_type="",
                       denoising_strength=1.0, outpainting_dims=None):
    """The H3 job modes that prevent the carried prefix from being frozen.

    These are not a refusal: the branch still runs and rebuilds the pre-cut
    section, and the job log names the blockers. They are used by the UI note
    and the runtime warning so both say the same thing.
    """
    model_def = model_def or {}
    if not _is_h3_family(base_model_type, model_def):
        return []
    blockers = []
    try:
        phases = int(guidance_phases or 1)
    except (TypeError, ValueError):
        phases = 1
    if phases > 1:
        try:
            from models.minimax_h3.pipeline import H3_PHASE_2_TILING_FLAG
        except Exception:
            H3_PHASE_2_TILING_FLAG = "~"
        if H3_PHASE_2_TILING_FLAG in str(video_prompt_type or ""):
            blockers.append("two-phase with tiling")
    if model_def.get("pdd", False):
        blockers.append("PDD")
    _h3_ref2va = str(base_model_type or "") in (
        "minimax_h3_ref2va", "minimax_h3_ref2va_pruned",
        "minimax_h3_tts_ref2va_pruned", "viggle_animate",
    )
    if "2" in str(audio_prompt_type or "") and not _h3_ref2va:
        blockers.append("the control-video audio mode")
    try:
        strength = float(denoising_strength if denoising_strength is not None else 1.0)
    except (TypeError, ValueError):
        strength = 1.0
    if "G" in str(video_prompt_type or "") and strength < 1.0:
        blockers.append("the control-video refinement mode")
    if outpainting_dims is not None:
        blockers.append("outpainting")
    return blockers


def _branch_prefix_advisory(ctx, model_type, head_mode=None):
    """The one-line advisory for the branch info box, read from the selected
    head mode. The model-derived default is used when the job carries no mode.
    The default rebuild mode re-denoises the handoff overlap; on an
    ``encoded_head`` family it decodes the kept tail and re-encodes it as the
    frozen head, so the handoff is not bit-identical. ``full_freeze`` copies
    the kept latents verbatim where the family has a full-freeze path; LTX2
    has no such path. A mode the model does not support is named as unavailable
    and refused, never converted silently. A family whose base type is not in
    ``_BRANCH_PREFIX_LAYOUTS`` keeps the pre-cut section by re-compression
    regardless of the mode. Returns "" for a supported full-freeze branch or a
    family that does not write latent files at all.
    """
    base_model_type = str(ctx.get_base_model_type(model_type) or "")
    model_def = ctx.get_model_def(model_type)
    if not _is_all_latent_family(ctx, base_model_type, model_def):
        return ""
    if base_model_type not in _BRANCH_PREFIX_LAYOUTS:
        return "Note: this model keeps the pre-cut section by re-compression, not bit-identically."
    modes = branch_head_modes(base_model_type, model_def)
    mode = str(head_mode or "").strip() or default_branch_head_mode(base_model_type, model_def)
    is_ltx2 = _is_ltx2_family(base_model_type, model_def)
    capability = branch_pixel_rule_capability(base_model_type, model_def)
    if mode not in modes:
        if is_ltx2 and mode == "full_freeze":
            return ("Note: LTX2 has no full-freeze path; full_freeze is not available for this "
                    "model. Only pixel_rule is supported: the kept run is decoded into the branch "
                    "guide, not copied verbatim.")
        if capability is None and mode == "pixel_rule":
            return ("Note: this model has no pixel_rule; pixel_rule is not available and the "
                    "job is refused. Only full_freeze is supported: the kept latents are copied "
                    "verbatim where the prefix can be frozen.")
        return (f"Note: branch head mode {mode!r} is not available for this model; "
                f"available mode(s): {', '.join(modes)}. The branch job is refused.")
    if len(modes) == 1:
        if mode == "full_freeze":
            if is_ltx2:
                return ("Note: LTX2 has no full-freeze path; full_freeze is not available for this "
                        "model. Only pixel_rule is supported: the kept run is decoded into the "
                        "branch guide, not copied verbatim.")
            if _is_h3_family(base_model_type, model_def):
                return ("Note: MiniMax H3 freezes the kept latents where its prefix can be frozen; "
                        "PDD, tiled two-phase, control-video audio/refinement, or outpainting "
                        "rebuild the pre-cut section instead (the job log names the blocker).")
            return ""
        if is_ltx2:
            return "Note: LTX2 uses the decoded kept run as the branch guide (pixel_rule); it has no full-freeze path."
        if capability == "encoded_head":
            return ("Note: only pixel_rule is available; the handoff tail is decoded and re-encoded "
                    "as the branch head, so the handoff is not bit-identical.")
        if capability == "guide_pixels":
            return ("Note: only pixel_rule is available; the kept run is decoded into the branch "
                    "guide and the handoff overlap is re-denoised, so the handoff is not bit-identical.")
        return ("Note: only pixel_rule is available; the handoff overlap is re-denoised, so the "
                "handoff is not bit-identical.")
    if mode == "pixel_rule":
        if capability == "encoded_head":
            return ("Note: with pixel_rule, this model re-encodes the handoff tail as the branch "
                    "head; full_freeze keeps the pre-cut latents verbatim.")
        if capability == "guide_pixels":
            return ("Note: with pixel_rule, this model decodes the kept run into the branch guide "
                    "and re-denoises the handoff overlap; full_freeze keeps the pre-cut latents "
                    "verbatim.")
        return ("Note: with pixel_rule, this model re-denoises the handoff overlap; full_freeze "
                "keeps the pre-cut latents verbatim.")
    return ""


def _runtime_model_def(ctx, model_type, model_def, config_id):
    """The model definition as the job's model load resolves it (mirrors
    ``load_models``): the raw definition with the selected config-group
    values merged in, then the family's ``resolve_runtime_model_def``
    applied (the *Auto* choices resolve from the runtime settings — the H3
    Video VAE follows the transformer quantization). The branch VAE
    identity checks must use this form: the sidecar recorded the VAE the
    original job actually loaded, and comparing it against the raw
    definition's default would refuse the branch on a VAE both runs use.
    """
    resolved = dict(model_def) if isinstance(model_def, dict) else {}
    if config_id is not None and len(str(config_id)):
        config_groups = ctx.get_model_config_groups(model_type, resolved)
        for _, _, current_config in model_config_groups.selected_model_configs(config_groups, config_id):
            resolved.update(current_config)
    base_model_type = ctx.get_base_model_type(model_type)
    handler = ctx.model_types_handlers.get(base_model_type) if base_model_type is not None else None
    resolver = getattr(handler, "resolve_runtime_model_def", None) if handler is not None else None
    if resolver is not None:
        resolved = resolver(resolved, dict(ctx.server_config, transformer_quantization=ctx.transformer_quantization,
                                           text_encoder_quantization=ctx.text_encoder_quantization,
                                           mixed_precision=ctx.server_config.get("mixed_precision", "0"),
                                           vae_precision=ctx.server_config.get("vae_precision", "16")))
    return resolved


def _ltx2_video_vae_identity(model_def, base_model_type):
    """The job's LTX2 video VAE identity: (checkpoint filename, sha256).

    The sha is empty when the checkpoint cannot be located (the fit check
    then falls back to the filename comparison); the filename comes from the
    model definition's override or the architecture spec.
    """
    from models.ltx2 import ltx2_handler
    names = ltx2_handler._get_multi_file_names(model_def, base_model_type) or {}
    vae_file = str(names.get("video_vae") or "")
    vae_sha = ""
    if vae_file:
        path = fl.locate_file(vae_file, error_if_none=False)
        if path is not None and os.path.isfile(str(path)):
            try:
                vae_sha = latent_io.sha256_file(str(path))
            except Exception:
                vae_sha = ""
    return vae_file, vae_sha


def _h3_video_vae_identity(model_def, base_model_type, vae_upsampling=None):
    """The job's MiniMax H3 video VAE identity: (checkpoint basename, sha256).

    The file is the one this job's pipeline decodes with: the model
    definition's Video VAE (the caller passes the runtime-resolved
    definition, so the *Auto* choice already follows the transformer
    quantization), or the X2 decoder's ``x2_vae_file`` when the X2 VAE
    upscaling replaces it — the same file the pipeline records in its
    latent companion. The sha is empty when the checkpoint cannot be
    located (the fit check then falls back to the filename comparison);
    the returned name is the basename the sidecar records (the int8 and
    X2 checkpoints live in a subfolder the raw setting carries).
    """
    from models.minimax_h3.minimax_h3_main import VIDEO_VAE_FILE
    from models.minimax_h3.vae_upsampler import X2_VAE_FILE, X2_VAE_VALUE
    model_def = model_def or {}
    if vae_upsampling == X2_VAE_VALUE:
        # the X2 decoder of the selected Video VAE replaces it for the decode
        vae_file = str(model_def.get("x2_vae_file") or X2_VAE_FILE)
    else:
        vae_file = str(model_def.get("video_vae_file") or VIDEO_VAE_FILE)
    vae_sha = ""
    path = fl.locate_file(vae_file, error_if_none=False)
    if path is not None and os.path.isfile(str(path)):
        try:
            vae_sha = latent_io.sha256_file(str(path))
        except Exception:
            vae_sha = ""
    return os.path.basename(vae_file), vae_sha


def _wan_video_vae_identity(model_def, base_model_type):
    """The job's Wan video VAE identity: (checkpoint filename, sha256).

    Mirrors models/wan/any2video.py's VAE selection: a model definition
    VAE_URLs override wins, the 5B class loads the Wan 2.2 VAE (16x
    spatial), the alpha variants their RGB-channel checkpoints, everything
    else the Wan 2.1 VAE. The sha is empty when the checkpoint cannot be
    located (the fit check then falls back to the filename comparison).
    """
    vae_urls = (model_def or {}).get("VAE_URLs", None)
    if isinstance(vae_urls, str) and len(vae_urls) > 0:
        vae_file = vae_urls
    elif isinstance(vae_urls, list) and len(vae_urls) > 0:
        vae_urls = [u for u in vae_urls if str(u).endswith((".pt", ".pth", ".safetensors"))]
        vae_file = vae_urls[0] if len(vae_urls) > 0 else ""
    elif (model_def or {}).get("wan_5B_class", False):
        vae_file = "Wan2.2_VAE.safetensors"
    elif (model_def or {}).get("alpha_class", False):
        vae_file = "wan_alpha_2.1_vae_rgb_channel_v2.safetensors" if str(base_model_type or "") == "alpha2" else "wan_alpha_2.1_vae_rgb_channel.safetensors"
    else:
        vae_file = "Wan2.1_VAE.safetensors"
    vae_file = os.path.basename(str(vae_file or ""))
    vae_sha = ""
    path = fl.locate_file(vae_file, error_if_none=False)
    if path is not None and os.path.isfile(str(path)):
        try:
            vae_sha = latent_io.sha256_file(str(path))
        except Exception:
            vae_sha = ""
    return vae_file, vae_sha


def _ovi_video_vae_identity(model_def, base_model_type):
    """The job's Ovi video VAE identity: (checkpoint filename, sha256).

    Mirrors models/wan/ovi_fusion_engine.py's fixed selection: the Ovi
    engine always loads the Wan 2.2 5B-class VAE from its single fixed
    checkpoint (there is no model-definition override), so this returns
    that filename for the branch fit check's identity comparison. The sha
    is empty when the checkpoint cannot be located (the fit check then
    falls back to the filename comparison).
    """
    vae_file = "Wan2.2_VAE.safetensors"
    vae_sha = ""
    path = fl.locate_file(vae_file, error_if_none=False)
    if path is not None and os.path.isfile(str(path)):
        try:
            vae_sha = latent_io.sha256_file(str(path))
        except Exception:
            vae_sha = ""
    return vae_file, vae_sha


def _longcat_video_vae_identity(model_def, base_model_type):
    """The job's LongCat video VAE identity: (checkpoint filename, sha256).

    Mirrors models/longcat/longcat_main.py's VAE selection: a model
    definition ``vae_URL`` override wins, otherwise the first available
    of the Wan 2.1 VAE family (the LongCat VAE is the Wan 2.1 VAE: 16
    channels, 4/1 temporal, 8x spatial, a different checkpoint than the
    2.2 one the 5B Wan class loads). The sha is empty when the
    checkpoint cannot be located (the fit check then falls back to the
    filename comparison).
    """
    candidates = []
    override = str((model_def or {}).get("vae_URL") or "")
    if len(override) > 0:
        candidates.append(os.path.basename(override))
    candidates += ["Wan2.1_VAE_bf16.safetensors", "Wan2.1_VAE.safetensors",
                  "longcat_vae_bf16.safetensors"]
    vae_file = ""
    for candidate in candidates:
        path = fl.locate_file(candidate, error_if_none=False)
        if path is not None and os.path.isfile(str(path)):
            vae_file = candidate
            break
    vae_sha = ""
    if len(vae_file) > 0:
        path = fl.locate_file(vae_file, error_if_none=False)
        if path is not None and os.path.isfile(str(path)):
            try:
                vae_sha = latent_io.sha256_file(str(path))
            except Exception:
                vae_sha = ""
    return vae_file, vae_sha


def _magi_video_vae_identity(model_def, base_model_type):
    """The job's Magi Human video VAE identity: (relative path, sha256).

    Mirrors models/magi_human/magi_human_model.py's selection: the Turbo
    VAED checkpoint is fixed by the model (there is no model-definition
    VAE override), and the sidecar records its relative path (the
    ``turbo_vae/`` subfolder included), so this returns the same relative
    path for the fit check's filename comparison. The sha is empty when
    the checkpoint cannot be located (the fit check then falls back to
    the filename comparison).
    """
    vae_file = "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.safetensors"
    vae_sha = ""
    path = fl.locate_file(vae_file, error_if_none=False)
    if path is not None and os.path.isfile(str(path)):
        try:
            vae_sha = latent_io.sha256_file(str(path))
        except Exception:
            vae_sha = ""
    return vae_file, vae_sha


def _prepare_branch_prefix(entry, branch_point, carried, *, base_model_type, video_length, height=None, width=None, fit_canvas=None, audio_entry=None, vae_file="", vae_sha256="", model_def=None, head_mode="full_freeze", reuse_frames=None, conditioning=False):
    """Fit check + head-window plan for a sidecar-sourced branch prefix.

    Returns ``(prefix, error)``. ``prefix`` is None unless the job's model can take the
    sidecar's kept latents in the shape its layout and VAE identity support - the
    family's spatial grid, a matching checkpoint, a head window that fits the kept run -
    and the error then names the fresh-encode fallback the job keeps. A returned prefix
    carries the kept latents (the tail under the pixel rule), the head window geometry
    and the bookkeeping the new sidecar needs.

    MiniMax H3 plans through :func:`latent_io.h3_pixel_branch_head_plan` for the
    encoded-head rule and :func:`latent_io.h3_branch_head_plan` for the full freeze, so
    the plan and the decode job's own arithmetic cannot drift; every other family uses
    ``branch_head_window``. H3's pixel rule is continuous-motion parity on the 5/17 grid,
    not the 18-frame classic overlap.

    ``audio_entry`` gives the head window a frozen audio prefix instead of a waveform
    re-encode, in the layout the family stores it in; the pixel rule slices the bridge's
    share and records it as ``audio_bridge_latents``. ``vae_file`` / ``vae_sha256`` are
    the job's video VAE identity.

    ``head_mode`` picks the freeze shape: "full_freeze" freezes the whole kept run, video
    and audio; "pixel_rule" freezes the tail N latents and re-encodes/re-denoises the O-frame bridge
    around them (N and O from :func:`latent_io.tail_latents_for_overlap` for the linear
    families, :func:`latent_io.h3_tail_latents_for_overlap` for H3, on ``reuse_frames``).
    A family gets the rule only when it declares ``branch_pixel_rule``
    (see :func:`branch_pixel_rule_capability`), and the prefix's ``head_mode`` says which
    shape this job got. A cut at the window's committed end also returns
    ``head_frame_num`` / ``head_output`` / ``head_trim_new`` whenever the plan derives
    them, and the request is then the segment on top of the kept run.

    ``conditioning`` forces the full freeze for the LTX2 conditioning path: its
    Control Video, mask or reference grids condition only the new segment, so the
    re-denoised pixel-rule bridge is not combined with them. The returned prefix
    then carries ``conditioning_start_frame`` — the first model-window frame after
    the branch's guide — for the model to start those inputs at. H3 Ref2VA and
    LongCat Avatar reference images use their own model-side paths and are passed
    without this flag, so they keep the selected head mode.
    """
    layout = _BRANCH_PREFIX_LAYOUTS.get(str(base_model_type or ""))
    if layout is None:
        return None, f"model family '{base_model_type}' does not (yet) accept prefix latents carried over from the source latent file"
    expected_stride, expected_offset, spatial_divisor, expected_channels = layout
    # MiniMax H3: (0, 0) is the sentinel for the piecewise 5/17
    # latent-to-pixel layout, which the linear stride/offset check below
    # cannot express (the sidecar carries per-window frame metadata
    # instead); the channel check and the VAE identity check still apply.
    is_h3 = expected_stride == 0
    is_ltx2 = str(base_model_type or "").startswith("ltx2")
    # The rule applies where the family says how its head takes pixels; families
    # that say nothing keep their existing plan (the full freeze).
    pixel_rule = (str(head_mode) == "pixel_rule"
                  and not conditioning
                  and branch_pixel_rule_capability(base_model_type, model_def) is not None)
    specs = latent_io.entry_window_specs(entry)
    try:
        k = latent_io.branch_window_position(entry, branch_point, specs)
    except ValueError:
        return None, "the source latent file has no readable window for the branch point"
    if not 1 <= k <= len(specs) or carried is None:
        return None, "the source latent file has no readable window for the branch point"
    spec = specs[k - 1]
    stride = int(entry.get("latent_stride") or 4)
    offset = int(entry.get("frame_offset") or 1)
    if not is_h3 and (stride, offset) != (expected_stride, expected_offset):
        return None, (f"the {stride}/{offset} temporal layout recorded in the source latent file does not match the "
                      f"{expected_stride}/{expected_offset} layout the '{base_model_type}' prefix substitution supports")
    prefix_latents = carried["video_prefix"]["latents"]
    if expected_channels is not None:
        if int(prefix_latents.shape[0]) != expected_channels:
            return None, f"the latent channel count recorded in the source latent file ({int(prefix_latents.shape[0])}) does not match the VAE of this job ({expected_channels})"
    if is_h3 or expected_channels is None or (vae_file or vae_sha256):
        # The checkpoint identity decides whether the kept latents belong
        # to this job's VAE (the frozen prefix would decode with the wrong
        # VAE otherwise): the LTX2 VAE's channel count varies with the
        # version, the H3 fp16 and fp8-mixed video VAEs are different
        # checkpoints behind the same 24-channel shape, and the Wan 2.1
        # and 2.2 VAEs are different checkpoints behind an overlapping
        # 16-channel 4/1 shape. The sha comparison wins; the filenames
        # stand in when neither side recorded / has one.
        sidecar_sha = str(entry.get("vae_sha256") or "")
        sidecar_vae_file = str(entry.get("vae_file") or "")
        if str(vae_sha256 or "") and sidecar_sha and sidecar_sha != str(vae_sha256):
            return None, "the video VAE checkpoint of the source latent file does not match the video VAE of this job; the frozen prefix would decode with the wrong VAE"
        if not (str(vae_sha256 or "") and sidecar_sha) and str(vae_file or "") and sidecar_vae_file and sidecar_vae_file != str(vae_file):
            return None, "the video VAE checkpoint of the source latent file does not match the video VAE of this job; the frozen prefix would decode with the wrong VAE"
    # The sizing mode decides whether the job's output canvas is the
    # entered one: Exact output (2) keeps it (so does a direct None, the
    # no-size-check caller); the pixel-budget (0) and max-box (1) modes
    # resize it, so the size check applies only to the stable ones.
    if fit_canvas in (None, 2) and height is not None and width is not None:
        # H3 rounds its canvas up to the 16x grid; the other families sit
        # on the grid, so plain division applies to them.
        _latent_h = (int(height) + spatial_divisor - 1) // spatial_divisor if is_h3 else int(height) // spatial_divisor
        _latent_w = (int(width) + spatial_divisor - 1) // spatial_divisor if is_h3 else int(width) // spatial_divisor
        if int(prefix_latents.shape[2]) != _latent_h or int(prefix_latents.shape[3]) != _latent_w:
            return None, (f"the latent size recorded in the source latent file ({int(prefix_latents.shape[2])}x{int(prefix_latents.shape[3])}) does not match the canvas of this job "
                          f"({_latent_h}x{_latent_w})")
    if is_h3:
        # MiniMax H3: its own piecewise plan. The pixel rule slices the source
        # tail on the 2+5k grid and decodes/re-encodes the 5+17k bridge; the
        # full freeze keeps the committed-totals arithmetic. Both reject points
        # the shared helper would have planned silently (a cut claimed outside
        # the containing window's committed range, a kept run off the grid).
        window_defaults = (model_def or {}).get("sliding_window_defaults") or {}
        min_frames = int(window_defaults.get("window_min") or 124)
        max_frames = int(window_defaults.get("window_max") or 481)
        try:
            if pixel_rule:
                head = latent_io.h3_pixel_branch_head_plan(
                    entry, branch_point, int(video_length or 0),
                    overlap_frames=reuse_frames,
                    min_frames=min_frames, max_frames=max_frames)
            else:
                head = latent_io.h3_branch_head_plan(entry, branch_point, int(video_length or 0))
        except ValueError as err:
            return None, str(err)
    else:
        head = latent_io.branch_head_window(entry, branch_point, int(video_length or 0), stride=stride, offset=offset,
                                            head_mode="pixel_rule" if pixel_rule else "full_freeze",
                                            overlap_frames=reuse_frames)
    kept = int(head["prefix_latents"])
    if is_h3 and head["cut_at_window_end"] and int(spec["latents"].shape[1]) != int(prefix_latents.shape[1]):
        # MiniMax H3: the committed end can sit inside the
        # latent run (a h3_target_frames cap trims the window's tail
        # share), and the Case B substitution freezes the window's full
        # latent run, which decodes to the capped length — not the
        # shorter kept-prefix slice the branch point records.
        prefix_latents = spec["latents"]
        kept = int(spec["latents"].shape[1])
    if kept < 1 or kept != int(prefix_latents.shape[1]):
        return None, "the branch point keeps no latents"
    if pixel_rule:
        # The rule hands the model the kept latents' tail N; only this tensor shrinks. The kept
        # count in K keeps its meaning, so the canvas and channel checks read the same values.
        _n = int(head["head_prefix_latents"])
        prefix_latents = prefix_latents[:, -_n:]
    head_trim_k = int(spec.get("head_trim") or 0)
    tail_trim_k = int(spec.get("tail_trim") or 0)
    if head["cut_at_window_end"]:
        # The whole containing window is kept and the new portion is a fresh
        # standard window. Under the full freeze that is clean only when the
        # window commits its full decoded run minus at most a one-frame head
        # share: the head window re-denoises the whole kept run, so a larger
        # head share would land uncommitted frames inside the new segment. The
        # pixel rule decouples the frozen head (the kept run's tail N) from the
        # window's own decoded head, so a head trim of any size is clean there;
        # the kept region the assembly splices is the window's committed run,
        # which already excludes its head share. Either way a tail trim drops
        # committed frames from the kept decode, so it always rejects.
        # For H3 the full freeze keeps its ``clean_window_end`` test; the pixel
        # rule decouples the frozen tail from the window's own decoded head, so
        # any head share is clean there. Both still reject a tail trim, which
        # drops committed frames from the kept decode.
        if is_h3:
            if tail_trim_k > 0 or (not pixel_rule and not head["clean_window_end"]):
                return None, f"the branch point ends a window trimmed by {head_trim_k} head / {tail_trim_k} tail frame(s); the prefix substitution only supports clean window ends"
        elif tail_trim_k > 0 or (not pixel_rule and head_trim_k > 1):
            return None, f"the branch point ends a window trimmed by {head_trim_k} head / {tail_trim_k} tail frame(s); the prefix substitution only supports clean window ends"
        decoded_window = int(head["decoded_window"])
        if is_h3:
            # The plan's Case B values: for H3 pixel_rule these are the
            # encoded bridge O (the assembly drops it); the source kept region
            # is committed from its own cut block.
            assembly_overlap = int(head["assembly_overlap"])
            guide_frames = int(head["guide_frames"])
        else:
            if pixel_rule:
                # The frozen head is the kept run's tail N: the overlap the assembly drops and the
                # guide are both the re-denoised overlap O.
                assembly_overlap = int(head["assembly_overlap"])
                guide_frames = int(head["assembly_overlap"])
            else:
                # The window starts at the sidecar window's own start frame: the decoded head that
                # duplicates what precedes it is the head share, so the overlap is the run without it.
                assembly_overlap = max(1, decoded_window - head_trim_k)
                guide_frames = decoded_window
        if pixel_rule and int(head.get("frame_num") or 0) > 0:
            # The plan's own head geometry: the encoded/re-denoised overlap plus
            # the request rounded up to the latent grid, the overshoot trimmed.
            # The request rides on top of the frozen head instead of spending
            # the window's own budget.
            head_frame_num = int(head["frame_num"])
            head_output = max(1, int(head["new_frames"]))
            head_trim_new = int(head["tail_trim_new"])
        else:
            # The full freeze (and the H3 committed-totals Case A/B) keep the
            # caller's first-window geometry: the frozen prefix fills the
            # window, so the tail windows make up the request.
            head_frame_num = None
            head_output = None
            head_trim_new = 0
    else:
        # The cut falls inside the window: the new latents complete it up to
        # its committed end (clamped to the requested length, the overshoot
        # absorbed as a tail trim so the output ends on the boundary).
        if is_h3:
            # The plan's Case A values: the overlap and the guide are the
            # kept latents' decoded length (the model's conditioning
            # region, capped at the committed end); the head window keeps
            # the containing window's own geometry (its recorded frame
            # count, the request clamped to the cut's committed tail, the
            # overshoot absorbed as the new block's tail trim).
            assembly_overlap = int(head["assembly_overlap"])
            guide_frames = int(head["guide_frames"])
            head_frame_num = int(head["head_frame_num"])
            head_output = int(head["head_output"])
            head_trim_new = int(head["head_trim_new"])
        else:
            if pixel_rule:
                # The frozen head is the tail N's decoded length, so the overlap and the guide are both
                # O; the window's own geometry comes from the plan.
                assembly_overlap = int(head["assembly_overlap"])
                guide_frames = int(head["assembly_overlap"])
            else:
                decoded_prefix = int(head["decoded_prefix"])
                assembly_overlap = max(1, decoded_prefix)
                guide_frames = decoded_prefix
            head_frame_num = int(head["frame_num"])
            head_output = int(head["new_frames"])
            head_trim_new = int(head["tail_trim_new"])
    # The head window's audio prefix is the source file's own audio latents sliced by time
    # ratio, so the waveform is not re-encoded: the bridge only under the pixel rule, the
    # whole kept run under the full freeze, in each family's stored layout.
    prefix_audio = None
    if pixel_rule:
        if audio_entry is not None:
            if is_h3:
                prefix_audio = latent_io.h3_branch_audio_prefix_latents(
                    audio_entry, entry, branch_point, bridge_frames=int(assembly_overlap))
            else:
                prefix_audio = latent_io.branch_audio_prefix_latents(
                    audio_entry, entry, branch_point, bridge_frames=int(assembly_overlap))
    elif str(base_model_type or "").startswith("ltx2") and audio_entry is not None:
        prefix_audio = latent_io.branch_audio_prefix_latents(audio_entry, entry, branch_point)
    elif is_h3 and audio_entry is not None:
        prefix_audio = latent_io.h3_branch_audio_prefix_latents(audio_entry, entry, branch_point)
    elif _is_magi_human_family(base_model_type, model_def) and audio_entry is not None:
        prefix_audio = latent_io.magi_branch_audio_prefix_latents(audio_entry, entry, branch_point)
    elif _is_ovi_family(base_model_type, model_def) and audio_entry is not None:
        prefix_audio = latent_io.ovi_branch_audio_prefix_latents(audio_entry, entry, branch_point)
    if conditioning and head["cut_at_window_end"] and head_trim_k > 0:
        # A window-end full freeze keeps the containing window's head share
        # inside the frozen prefix; the conditioning grid would then start
        # after that share and the Control Video's own first frame would be
        # misaligned. Refuse until the conditioning path can account for it.
        return None, ("conditioning cannot cut at a window end whose frozen head still covers a trimmed "
                      "head share; move the branch point to a clean window end or inside the window")
    # The all-latent sidecar (LTX2 / Wan / Ovi / LongCat / MiniMax H3 /
    # Magi Human) carries two head-side values in the prefix, each named for what it is.
    # ``containing_window_head_trim`` is the containing window's own
    # recorded head trim (0 for an all-latent t2v window 1, the i2v image
    # slot for an i2v window 1, the window's own overlap for k > 1) — the
    # shared field every family's writer records for a mid-window cut
    # (H3's Case B anchor head overrides it with the one-frame
    # shared-frame trim; the writer applies it to a frozen-head branch).
    # ``assembly_overlap`` (above) is the prefix of the head window's
    # decoded output that the assembly drops for a cut on a window
    # boundary: the non-H3 writer records it as the branch head block's
    # head trim (so the decode reassembles the written video), while H3
    # never consumes it (its one-shot slice is positional, derived from
    # the plan's committed totals).
    containing_window_head_trim = int(head_trim_k)
    # The LTX2 i2v start image is content, not a pointer: it
    # propagates verbatim through every branch so a descendant's
    # frame 0 stays the exact image (the new sidecar's decode splices
    # it back in; the branch job itself never needs the original
    # image file). A Wan / LongCat / H3 i2v sidecar embeds no image
    # (its frame 0 is a decoded latent), so there is nothing to
    # propagate for them.
    carried_image = carried.get("i2v_image") if is_ltx2 and isinstance(carried, dict) else None
    if not (isinstance(carried_image, dict)
            and str(carried_image.get("kind")) == "image_png"
            and isinstance(carried_image.get("data"), (bytes, bytearray))
            and len(carried_image["data"]) > 0):
        carried_image = None
    else:
        carried_image = {"kind": "image_png", "data": bytes(carried_image["data"])}
    prefix = {
        "prefix_latents": prefix_latents,
        "prefix_audio_latents": prefix_audio,
        "assembly_overlap": int(assembly_overlap),
        "guide_frames": int(guide_frames),
        "head_frame_num": head_frame_num,
        "head_output": head_output,
        "head_trim_new": int(head_trim_new),
        "cut_at_window_end": bool(head["cut_at_window_end"]),
        # The frame the cut stands on (pixel-rule window-end only): the head window delivers one
        # frame less, so the job lands on the length a video-file continuation reaches.
        "shared_cut_frame": int(head.get("shared_cut_frame") or 0),
        "kept_frames": int(branch_point.get("kept_frames") or 0),
        "sidecar_window_no": int(k),
        "sidecar_start_frame": int(spec.get("start_frame") or 0),
        "containing_window_head_trim": int(containing_window_head_trim),
        # MiniMax H3: the plan's anchor marker — the cut sits at
        # a capped window's committed end, so the fresh branch window's
        # first decoded frame re-anchors the carried window's last frame
        # (False for every other family).
        "anchor_head": bool(head.get("anchor_head") or False),
        "carried_image": carried_image,
        # The head window's freeze shape (the sidecar writer records it on
        # the head block as ``branch_head_mode``; absent on legacy files,
        # which the reader reads as full freeze).
        "head_mode": "pixel_rule" if pixel_rule else "full_freeze",
        # The model-window frame where the new segment begins, after the branch guide.
        # Conditioning inputs (Control Video / reference images / mask) start here;
        # they never condition the kept run.
        "conditioning_start_frame": int(guide_frames),
    }
    if pixel_rule:
        # The re-denoised bridge: the tail N handed to the model and its decoded length O.
        # ``kept_frames`` above stays the full kept count; only the model's head is the tail.
        prefix["prefix_source"] = "tail"
        prefix["head_prefix_latents"] = int(head["head_prefix_latents"])
        prefix["overlap_latents"] = int(head["overlap_latents"])
        prefix["overlap_decoded"] = int(head["overlap_decoded"])
        # The frozen audio bridge in audio latent steps: the writer drops the
        # same steps from the head window's recording, because the cut block
        # already carries them. H3's splice stores the bridge in the batched
        # [1, 32, 2, N] tensor; the linear families store it in one tensor.
        _bridge_count = 0
        if torch.is_tensor(prefix_audio) and prefix_audio.dim() == 4:
            _bridge_count = int(prefix_audio.shape[2])
        elif isinstance(prefix_audio, dict):
            _batched = prefix_audio.get("batched")
            if torch.is_tensor(_batched) and _batched.dim() == 4:
                _bridge_count = int(_batched.shape[-1])
        prefix["audio_bridge_latents"] = _bridge_count
    return prefix, ""


def _branch_kept_window_specs(source_entry, branch_point):
    """The source sidecar's kept windows (1..K, the branch cut's containing
    window included) as decode-ready specs, plus the cut and the i2v flag —
    the inputs to the branch job's kept-region decode, for every
    latent-writing family.

    ``source_entry`` is the branch source's ``wgp_latent/1`` entry and
    ``branch_point`` the resolved branch point
    (:func:`latent_io.branch_point_for_frame`: it carries the containing
    window number and the resolved cut). Returns a tuple ``(specs,
    kept_frames, is_i2v)`` where ``specs`` are the first K of the entry's
    window specs (each with its full latents, the decode job's own
    per-window bookkeeping intact) and ``is_i2v`` mirrors the Latent Decode
    job's i2v test (the decode's window-1 image-slot handling follows it).
    ``(None, 0, False)`` when the kept windows cannot be resolved (the job
    keeps the source-pixel path).
    """
    if not isinstance(branch_point, dict) or not isinstance(source_entry, dict):
        return None, 0, False
    specs = latent_io.entry_window_specs(source_entry)
    k = int(branch_point.get("window_no") or 0)
    if not 1 <= k <= len(specs):
        return None, 0, False
    kept_frames = int(branch_point.get("kept_frames") or 0)
    if kept_frames < 1:
        return None, 0, False
    # The same i2v test the Latent Decode job applies (the window-1 head
    # trim exemption follows it).
    is_i2v = bool(source_entry.get("image_source")) and len(str(source_entry.get("video_source") or "")) == 0
    return specs[:k], kept_frames, is_i2v


def _branch_kept_decode_compatible(entry, kept_specs, base_model_type, model_def, *, height, width, fit_canvas, vae_file="", vae_sha256=""):
    """Whether the job's VAE can decode the sidecar's kept windows onto the
    job's canvas — the canvas-compatibility test for the kept-region decode.
    It is the fit check's VAE-identity and latent-size checks
    minus the per-family prefix plan: the decode only needs the kept
    latents to belong to the job's VAE and to land on the job's latent
    grid, not the head window's willingness to freeze them, so it decides
    the decode even when the branch prefix itself is rejected. A job that
    fits the canvas (``fit_canvas`` set) would resize the decode off its
    grid, so it is never compatible.

    Returns ``(True, "")`` when compatible, else ``(False, reason)`` with
    a plain sentence naming the setting at fault (the refusal message,
    Gate 1, is built from it).
    """
    layout = _BRANCH_PREFIX_LAYOUTS.get(str(base_model_type or ""))
    if layout is None:
        return False, f"model family '{base_model_type}' cannot decode the kept windows of the latent file"
    stride, _offset, spatial_divisor, _channels = layout
    if not spatial_divisor:
        return False, f"model family '{base_model_type}' cannot decode the kept windows of the latent file"
    if not kept_specs or height is None or width is None:
        return False, "the kept windows could not be resolved from the latent file"
    # The sizing mode decides whether the job's output canvas is the
    # entered one: Exact output (2) keeps it (so does a direct None, the
    # no-size-check caller); the pixel-budget (0) and max-box (1) modes
    # resize it, which would take the kept latents off the job's grid.
    if fit_canvas not in (None, 2):
        return False, "this job resizes the canvas (Fit Canvas), so the kept latents would decode off the canvas grid of this job"
    # The checkpoint identity decides whether the kept latents belong to
    # this job's VAE (the decode would run with the wrong VAE otherwise):
    # the sha comparison wins, the filenames stand in when neither side
    # has one (the same tests the fit check applies to the prefix).
    sidecar_sha = str(entry.get("vae_sha256") or "")
    sidecar_vae_file = str(entry.get("vae_file") or "")
    if str(vae_sha256 or "") and sidecar_sha and sidecar_sha != str(vae_sha256):
        return False, "the video VAE checkpoint of the source latent file does not match the video VAE of this job"
    if not (str(vae_sha256 or "") and sidecar_sha) and str(vae_file or "") and sidecar_vae_file and sidecar_vae_file != str(vae_file):
        return False, "the video VAE checkpoint of the source latent file does not match the video VAE of this job"
    # Every kept window sits on the sidecar's own grid; the first kept
    # window's latent size is that grid. H3 rounds its canvas up to the
    # 16x grid; the other families sit on the grid, so plain division
    # applies to them (the same expressions the fit check uses).
    _latent_h = (int(height) + spatial_divisor - 1) // spatial_divisor if stride == 0 else int(height) // spatial_divisor
    _latent_w = (int(width) + spatial_divisor - 1) // spatial_divisor if stride == 0 else int(width) // spatial_divisor
    lat = kept_specs[0]["latents"]
    if int(lat.shape[-2]) != _latent_h or int(lat.shape[-1]) != _latent_w:
        return False, (f"the resolution recorded in the source latent file does not match the canvas of this job "
                       f"(the latents are {int(lat.shape[-2])}x{int(lat.shape[-1])}, the grid of this job is {_latent_h}x{_latent_w})")
    return True, ""


def _build_cumulative_audio_payload(audio_entries):
    """Combine the per-window audio payloads of a multi-window job into one
    ``wgp_latent/audio/1`` entry with all windows stacked on time (the same
    layout a single-window job records, just with more windows), so the
    decode job can reassemble the full audio track.
    """
    first = audio_entries[0]
    latents = []
    window_metas = []
    for audio_entry in audio_entries:
        entry_latents = latent_io.payload_latents(audio_entry)
        entry_windows = audio_entry.get("windows") or []
        if entry_windows:
            for window in entry_windows:
                start = int(window.get("latent_start") or 0)
                length = int(window.get("latent_len") or 0)
                latents.append(entry_latents[:, start:start + length].clone())
                window_metas.append({k: window[k] for k in ("window_no", "start_sample", "samples") if k in window})
        else:
            latents.append(entry_latents)
            window_metas.append({})
    if not latents:
        return None
    total_samples = sum(int(m.get("samples") or 0) for m in window_metas)
    if total_samples <= 0:
        total_samples = int(first.get("samples") or 0)
    return latent_io.build_audio_latent_payload(
        latents,
        window_metas,
        app_version=str(first.get("app_version") or ""),
        model_type=str(first.get("model_type") or ""),
        base_model_type=str(first.get("base_model_type") or ""),
        model_filename=str(first.get("model_filename") or ""),
        loras=first.get("loras") or (),
        audio_vae_file=str(first.get("audio_vae_file") or ""),
        audio_vae_sha256=str(first.get("audio_vae_sha256") or ""),
        audio_vae_dtype=str(first.get("audio_vae_dtype") or ""),
        sample_rate=int(first.get("sample_rate") or 0),
        channels=int(first.get("channels") or 0),
        samples=total_samples,
        seed=int(first.get("seed") or 0),
        prompt=str(first.get("prompt") or ""),
        denoising_strength=float(first.get("denoising_strength") or 1.0),
        steps=int(first.get("steps") or 0),
        total_windows=len(latents),
        vocoder_file=str(first.get("vocoder_file") or ""),
        mel_bins=int(first.get("mel_bins") or 0),
        audio_kind=str(first.get("audio_kind") or ""),
    )


def _recorded_branch_head_mode(branch_prefix):
    """The head mode this branch job records on its sidecar entry.

    "pixel_rule" when the plan cut this job under the rule, None otherwise (a file
    without the field reads as a full freeze). The plan decides it, never the window's
    latents: a rule window is guided by a decode or encoded from the kept run's tail and
    matches the source latents only by accident.
    """
    if branch_prefix is None or str(branch_prefix.get("head_mode") or "") != "pixel_rule":
        return None
    return "pixel_rule"


def carried_audio_end_sample(latent_audio_windows):
    """Where the carried (kept-region) audio run ends on the written track, in
    samples: the furthest ``start_sample + samples`` among the carried window
    blocks. 0 when the job carries no soundtrack (a fresh job, or a source
    latent file written without audio)."""
    return max(
        (int(w.get("start_sample") or 0) + int(w.get("samples") or 0)
         for entry in (latent_audio_windows or []) for w in (entry.get("windows") or [])),
        default=0,
    )


def _commit_carried_audio_to_join(latent_audio_windows, join_samples):
    """Move the end of the carried (kept-region) audio run onto the join the mux was handed.

    A job that continues a run writes its soundtrack through
    ``combine_and_concatenate_video_with_audio_tracks``, which force-fits the kept
    half to the length it is handed — ``apad=pad_dur=D`` then ``atrim=0:D``, with
    ``D = source_audio_duration = continued frames / fps - the repair margin``. The
    join is therefore a *video-derived* duration, never the length the source's
    audio latents decode to, and the two part as soon as the source's soundtrack
    runs short of or past its continued frames. The carried run in the accumulator
    records that decoded length, so left alone it places every later block early
    (or late) by the difference: measured at 2,080 samples / 43 ms on a 241-frame
    branch cut, where the written file plays the new scene on the join while a
    Latent Decode of the same latents played it 43 ms early.

    The correction lands on the last carried window block (the kept region's own
    committed run — the cut block for an accepted branch) and is a *committed*
    length, the same kind of number the video side already records: the whole
    decoded run plus its trim, not the latents' share. ``merge_audio_window_chunks``
    pads a decode that comes back shorter than this to it, which is what keeps the
    later blocks on their recorded positions.

    Returns the samples added (negative when the mux cut the kept half shorter than
    its latents run), 0 when there is nothing to correct. Idempotent: a second pass
    finds the run already on the join. The block is corrected in place because the
    accumulator is the job's own list and every later rebuild of the sidecar is
    built from it; the caller applies it once, on the job's head window.
    """
    join_samples = int(join_samples or 0)
    if join_samples <= 0 or not latent_audio_windows:
        return 0
    carried_end = carried_audio_end_sample(latent_audio_windows)
    if carried_end <= 0:
        return 0
    windows = latent_audio_windows[-1].get("windows") or []
    if not windows:
        return 0
    last = windows[-1]
    recorded = int(last.get("samples") or 0)
    delta = join_samples - carried_end
    if delta == 0 or recorded + delta < 0:
        return 0
    last["samples"] = recorded + delta
    return delta


def _rebase_head_audio(latent_audio_entry, join_samples):
    """A copy of this window's audio entry with its recorded positions laid on the
    written track: the first window block starts where the kept region's audio ends
    and the rest keep their offsets from it. A branch's generated window is written
    after the kept half, so whatever position the pipeline recorded for it (its own
    timeline, usually frame 0) is not where the file plays it. Returns the entry
    untouched when there is no kept run to follow (``join_samples`` 0) or the
    position already holds.
    """
    join_samples = int(join_samples or 0)
    windows = latent_audio_entry.get("windows") or []
    if join_samples <= 0 or not windows:
        return latent_audio_entry
    shift = join_samples - int(windows[0].get("start_sample") or 0)
    if shift == 0:
        return latent_audio_entry
    moved = dict(latent_audio_entry)
    moved["windows"] = [
        {**w, "start_sample": max(0, int(w.get("start_sample") or 0) + shift)}
        for w in windows
    ]
    return moved


def _all_latent_sidecar(ctx, latent_entry, latent_audio_entry, window_no, latent_windows, latent_audio_windows, *,
                        branch_prefix, sliding_window, reuse_frames, post_decode_pre_trim, trim_first_frames,
                        source_video_overlap_frames_count, discard_last_frames, automatic_trim_last_frames,
                        window_prefix_is_image, fake_start_image, sample_is_hdr, image_start_tensor,
                        written_frame_count, model_def,
                        model_type="", base_model_type="", width=0, height=0,
                        splices_exact_image=True, branch_carried_image=None,
                        branch_cut_video_block=None, branch_cut_audio_block=None,
                        branch_entry_head_mode=None, branch_audio_join_seconds=0.0):
    """Build the all-latent sidecar for one LTX2 / Wan / Ovi / LongCat / MiniMax H3 / Magi Human job window.

    The all-latent sidecar is the sole content source of the video: one
    block per window with its own prompt/seed/steps/denoising strength, the
    pixel-space trims and the decoded frame count, stacked on one time
    dimension. ``splices_exact_image`` distinguishes the families: LTX2
    splices the exact preprocessed start image into frame 0 of the written
    video, so the sidecar embeds that image as lossless PNG bytes (a branch
    job propagates the source sidecar's embedded image verbatim — content,
    not a pointer) and its i2v head trim drops the decoded round-trip frame
    the splice replaces; Wan, Ovi, LongCat, MiniMax H3 and Magi Human keep
    the decoded latent frame instead (the start image is a model condition,
    never spliced into the video), so their sidecars embed no image block and
    their i2v head trim keeps that frame. ``branch_carried_image`` is the same propagated block
    for a branch whose prefix this run rejected (``branch_prefix`` is None):
    the kept region's fresh decode spliced the source sidecar's image into
    frame 0 of the written video, so the new sidecar carries the same block
    for the decode to splice back in. ``branch_entry_head_mode`` mirrors
    the head mode this job's branch recorded on its head window
    (``"pixel_rule"``) onto the sidecar entry, so decoders, branches and
    inspection can tell the rule apart without walking the window blocks;
    ``None`` (a full-freeze or non-branch job) records nothing.

    ``latent_windows`` / ``latent_audio_windows`` are the repeat's
    accumulators (they already hold the branch's carried windows); this
    window's block is appended and the whole sidecar is rebuilt. Returns the
    sidecar file bytes, or ``None`` only when the sidecar cannot be written at
    all (an i2v start image that could not be embedded). A committed length
    that does not match the written video is not a drop: the file is written
    flagged (``length_verified: false`` with the actual written length) so the
    decode and branch flows can handle it, instead of destroying the only copy
    of the model's latent view of the video.

    ``branch_audio_join_seconds`` is the audio join this job's soundtrack was
    written at — the ``source_audio_duration`` handed to the mux, in seconds,
    0 when the job writes no kept soundtrack. On the head window it commits the
    carried region's audio run to that position and lays the generated window's
    audio after it, so the file describes the track as written rather than the
    length the carried latents happen to decode to.
    """
    is_h3 = _is_h3_family(str(base_model_type or ""), model_def)
    layout = latent_io.latent_layout_for(model_def, base_model_type)
    branch_sidecar = branch_prefix if (branch_prefix is not None and window_no == 1) else None
    # Pixel-space trims applied to this window's decoded sample in the
    # assembly (they must be recorded exactly so the decode job can
    # re-assemble the original video).
    head_trim = int(post_decode_pre_trim) + int(trim_first_frames)
    # The H3 branch head window's mode, or None: "frozen" (a full-freeze mid-cut
    # keeps the kept latents at the tensor head), "pixel_rule" (the encoded-head
    # bridge is frozen and the assembly drops it), "anchor" (the full-freeze
    # window-end substitution re-anchors frame 0), or "rejected-end" (the grid
    # check rejected the kept run, so the head is a fresh encode).
    #
    # Beside it the linear-family head mode (LTX2, Wan): "pixel_rule" when the
    # plan cut this job under the rule, else None. The plan decides it, not the
    # latents the window returns: an H3 rule window is an encode of the decoded
    # kept tail, and a linear rule window is guided by a decode; neither holds
    # the source kept latents themselves.

    _h3_branch_mode = None
    _branch_head_mode = None
    if window_no == 1 and branch_sidecar is not None:
        if is_h3:
            if str(branch_sidecar.get("head_mode") or "") == "pixel_rule":
                # The H3 pipeline decoded the kept region's tail and re-encoded it
                # as the frozen head, so the head is not the file's tail verbatim.
                _h3_branch_mode = "pixel_rule"
                _branch_head_mode = "pixel_rule"
            else:
                # H3 full freeze keeps the carried latents in its own working
                # dtype; the comparison tolerates that dtype round trip.
                _prefix = branch_sidecar.get("prefix_latents")
                _head_latents = latent_io.payload_latents(latent_entry)
                _prefix_honored = (
                    _prefix is not None and _head_latents is not None
                    and int(_head_latents.shape[1]) >= int(_prefix.shape[1])
                    and torch.allclose(_head_latents[:, :int(_prefix.shape[1])].float(), _prefix.float(), rtol=2e-2, atol=1e-2))
                if int(latent_entry.get("h3_anchor_head") or 0) == 1:
                    _h3_branch_mode = "anchor"
                elif _prefix_honored:
                    _h3_branch_mode = "frozen"
                elif branch_sidecar.get("cut_at_window_end"):
                    _h3_branch_mode = "rejected-end"
        elif str(branch_sidecar.get("head_mode") or "") == "pixel_rule":
            _branch_head_mode = "pixel_rule"
    if window_no == 1 and branch_sidecar is not None:
        # The decoded head is the source window's own decoded head, so the block records the head
        # trim that lets the decode re-assemble the video the job wrote. The carried kept latents
        # are the kept region itself and are not an overlap to trim.
        if is_h3:
            if _h3_branch_mode == "pixel_rule":
                # The encoded-head window freezes the O-frame bridge the guide
                # was held on; the assembly drops it, so the block's head share
                # is O. The clamped shape (kept == overlap) is the exception:
                # that head is the whole kept region, no cut block is inserted,
                # and the window keeps its own trim.
                _kept = int(branch_sidecar.get("kept_frames") or 0)
                _overlap = int(branch_sidecar.get("assembly_overlap") or 0)
                if _kept != _overlap:
                    head_trim = _overlap
                else:
                    head_trim = int(branch_sidecar.get("containing_window_head_trim") or 0)
            elif _h3_branch_mode == "frozen":
                # The frozen head decodes the kept latents at its own head, where the assembly splices a
                # fresh decode in, so the head trim is the rebuilt history plus the plan's assembly
                # overlap and the block commits only the new latents' run.
                head_trim = int(latent_entry.get("h3_history_frames") or 0) + int(branch_sidecar.get("assembly_overlap") or 0)
            elif _h3_branch_mode == "anchor":
                # A Case B anchor head (the pipeline's h3_anchor_head: a
                # branch at a window end whose kept run decodes past the
                # committed region) is a pure-new window whose first decoded
                # frame re-anchors the carried window's last frame (a shared
                # frame), so the block records a one-frame head trim that
                # drops that shared frame and no re-decoded history.
                head_trim = 1
            else:
                # ``rejected-end`` records the containing window's own block instead; when that block is
                # unavailable, the block keeps the containing window's recorded head trim.
                head_trim = int(branch_sidecar.get("containing_window_head_trim") or 0)
        elif _branch_head_mode is not None:
            # Pixel-rule head window: its head is the O-frame bridge the guide is held on, not
            # the kept region, so the block's head share is the overlap both for a window-end cut
            # and for a mid-cut. The clamped shape (kept == overlap) is the exception: that head
            # is the whole kept region, no cut block is inserted, and the window keeps its own trim.
            _kept = int(branch_sidecar.get("kept_frames") or 0)
            _overlap = int(branch_sidecar.get("assembly_overlap") or 0)
            if _kept != _overlap:
                head_trim = _overlap
            else:
                head_trim = int(branch_sidecar.get("containing_window_head_trim") or 0)
        else:
            # The full freeze (Wan, Ovi, LongCat, Magi Human): the kept latents are frozen at the
            # head of this window's own run, so the block carries the kept region and records the
            # containing window's own head trim. The exception is a window-end cut whose kept run
            # is longer than that frozen head: those frames come from a stand-alone decode, so the
            # block records the assembly overlap it is trimmed by. LTX2's legacy full_freeze
            # planner shape is not a true frozen head; its engine decodes the kept run into a guide.
            _kept = int(branch_sidecar.get("kept_frames") or 0)
            _overlap = int(branch_sidecar.get("assembly_overlap") or 0)
            if bool(branch_sidecar.get("cut_at_window_end")) and _kept != _overlap:
                head_trim = _overlap
            else:
                head_trim = int(branch_sidecar.get("containing_window_head_trim") or 0)
    elif window_no == 1:
        # The first window's decoded head overlaps the region the assembly
        # keeps before it: the source prefix's trailing frames
        # (continuation) or the frozen prefix's decoded run (branch: the
        # overlap _prepare_branch_prefix resolved for this job).
        if splices_exact_image:
            # LTX2 i2v: the overlap is the one decoded image frame the
            # spliced start image replaces, so the head trim is exactly the
            # overlap and the decode splices the image back into frame 0.
            head_trim += int(source_video_overlap_frames_count)
        elif not window_prefix_is_image:
            # Video prefix (a continuation): the decoded overlap is dropped
            # in the assembly, as for LTX2. (A fresh Wan t2v has no prefix,
            # so the overlap is 0.)
            head_trim += int(source_video_overlap_frames_count)
        # Wan i2v: frame 0 of the written video is the decoded latent (the
        # start image's VAE round-trip); the assembly drops the image, not
        # the decoded frame, so no overlap is trimmed here.
    head_trim += int(reuse_frames) if (sliding_window and window_no > 1 and reuse_frames > 0) else 0
    tail_trim = int(discard_last_frames) + int(automatic_trim_last_frames)
    window_latents = latent_io.payload_latents(latent_entry)
    i2v_image = None
    if splices_exact_image and branch_prefix is not None:
        # A branch job never owns the original start image: when the source
        # sidecar is i2v-derived the embedded image propagates verbatim
        # (those bytes are exactly the video's frame 0). It must be
        # re-embedded on EVERY per-window rebuild of the sidecar, not only
        # the first: a later window's rebuild would otherwise drop the
        # block — and with it the +1 image slot in the committed total —
        # leaving the sidecar one frame short of the written video. The
        # branch head's recorded head trim keeps the image slot, so the
        # decode job splices the propagated image back into frame 0.
        i2v_image = branch_prefix.get("carried_image")
    elif splices_exact_image and branch_carried_image is not None:
        # The same propagation for a branch whose prefix this run rejected
        # (no branch_prefix): the kept region's fresh decode spliced the
        # source sidecar's image into frame 0 of the written video, so the
        # new sidecar embeds the same block on every rebuild (the decode
        # splices it back into the first window's run, the way it does for
        # the source sidecar).
        i2v_image = branch_carried_image
    elif (splices_exact_image and window_no == 1 and window_prefix_is_image and not fake_start_image
            and not sample_is_hdr and int(source_video_overlap_frames_count) == 1):
        if image_start_tensor is not None:
            try:
                image_pil = convert_tensor_to_image(image_start_tensor)
                image_buffer = io.BytesIO()
                image_pil.save(image_buffer, format="PNG")
                i2v_image = {"kind": "image_png", "data": image_buffer.getvalue()}
            except Exception as exc:
                print(f"Latent save: the i2v start image could not be embedded ({exc}); the latent file is not written.")
                return None
    window_meta = {
        "prompt": str(latent_entry.get("prompt") or ""),
        "seed": int(latent_entry.get("seed") or 0),
        "steps": int(latent_entry.get("steps") or 0),
        "denoising_strength": float(latent_entry.get("denoising_strength") or 1.0),
        "head_trim": int(head_trim),
        "tail_trim": int(tail_trim),
        "frame_count": latent_io.window_pixel_frames(window_latents, layout["stride"], layout["offset"]),
    }
    if is_h3:
        # The H3 VAE's piecewise 5/17 layout cannot be expressed by
        # latent_stride/frame_offset, so the per-window bookkeeping the
        # pipeline recorded travels with the window block. ``frame_count``
        # keeps the pipeline's own output length (the decode's audio
        # bookkeeping measures the window's full output, history included)
        # while the committed arithmetic below applies the piecewise layout
        # to the latents and caps it by the recorded target.
        window_meta["frame_count"] = int(latent_entry.get("frames") or 0)
        window_meta["h3_history_frames"] = int(latent_entry.get("h3_history_frames") or 0)
        window_meta["h3_target_frames"] = int(latent_entry.get("h3_target_frames") or 0)
        if int(latent_entry.get("h3_anchor_head") or 0) == 1:
            window_meta["h3_anchor_head"] = 1
            # The anchor-head window records no re-decoded history: its
            # one-frame head trim drops the shared frame instead.
            window_meta["h3_history_frames"] = 0
    if _branch_head_mode == "pixel_rule":
        # The rule's head block carries its own record: the guide tail the plan was cut on and the
        # decoded bridge at its head. Every other block leaves the field absent, which reads as
        # the full freeze.
        window_meta["branch_head_mode"] = "pixel_rule"
        window_meta["overlap_latents"] = int(branch_sidecar.get("overlap_latents") or 0)
        window_meta["overlap_decoded"] = int(branch_sidecar.get("overlap_decoded") or 0)
    _pixel_head = (_h3_branch_mode == "pixel_rule" or _branch_head_mode == "pixel_rule")
    if branch_cut_video_block is not None and (
            _h3_branch_mode in ("frozen", "anchor")
            or (_pixel_head
                and int(branch_sidecar.get("kept_frames") or 0) != int(branch_sidecar.get("assembly_overlap") or 0))):
        # The kept region commits from its own block: the containing
        # window's cut block (its kept latents, the decoded run capped at
        # the cut — the full window itself for a window-end cut), whose
        # stand-alone decode is exactly the kept region the assembly
        # spliced into the written video. It is inserted ahead of this
        # head window's block, which commits the new portion only. The rule
        # takes the same insertion, except in the clamped shape (kept ==
        # overlap), where a cut block would duplicate the head.
        latent_windows.append(dict(branch_cut_video_block))
    if _h3_branch_mode == "rejected-end" and branch_cut_video_block is not None:
        # The fresh head window's decoded region is not in the written
        # video (the assembly spliced the containing window's own decode
        # in its place), so the sidecar records the containing window's
        # block instead of this fresh window — the sidecar stays
        # self-contained and its committed tiling matches the written
        # video.
        latent_windows.append(dict(branch_cut_video_block))
    elif _h3_branch_mode in (None, "frozen", "anchor", "pixel_rule"):
        latent_windows.append({"latents": window_latents, **window_meta})
    if latent_audio_entry is not None:
        # Where the written track joins: the kept region's audio ends here and this
        # window's generated audio begins. The job knows that position as the
        # duration it handed the mux, which force-fits the kept half to it; the
        # sidecar counts in the audio entry's own sample rate, and both are
        # positions on the output timeline. Only the head window can
        # carry a kept run — a later window follows its predecessor and keeps the
        # position the pipeline recorded for it.
        _audio_join = 0
        if window_no == 1 and branch_audio_join_seconds:
            _audio_rate = int(latent_audio_entry.get("sample_rate") or 0) or next(
                (int(_carried.get("sample_rate") or 0) for _carried in latent_audio_windows
                 if int(_carried.get("sample_rate") or 0) > 0), 0)
            if _audio_rate > 0:
                _audio_join = int(round(float(branch_audio_join_seconds) * _audio_rate))
        # Commit the kept run to the join (its latents can decode short of or past
        # it) and read back where it ends; 0 when this job carries no soundtrack.
        _audio_join_delta = _commit_carried_audio_to_join(latent_audio_windows, _audio_join)
        _carried_audio_end = carried_audio_end_sample(latent_audio_windows) if window_no == 1 else 0
        if _h3_branch_mode == "anchor" and branch_cut_audio_block is not None:
            # The anchor's generated audio starts where the kept region's
            # audio ends (the decoded shared frame's samples are dropped
            # with its one-frame head trim), so the head entry's recorded
            # window starts are rebased onto the cut block's span (the
            # kept region's own audio rides in the preseeded carried entry).
            _rebased = dict(latent_audio_entry)
            _rebased["windows"] = [dict(_w) for _w in (latent_audio_entry.get("windows") or [])]
            _cut_end = (int(branch_cut_audio_block.get("start_sample") or 0)
                        + int(branch_cut_audio_block.get("samples") or 0) + _audio_join_delta)
            for _w in _rebased["windows"]:
                _head_start = int(_w.get("start_sample") or 0)
                _w["start_sample"] = _head_start + (_cut_end - _head_start)
            latent_audio_windows.append(_rebased)
        elif (_branch_head_mode == "pixel_rule" and branch_cut_audio_block is not None
                and int((branch_sidecar or {}).get("audio_bridge_latents") or 0) > 0):
            # The rule freezes the bridge's audio at the head of the audio tensor, so the recording
            # starts after it: the cut block already holds those steps.
            _bridge_cols = int((branch_sidecar or {}).get("audio_bridge_latents") or 0)
            # The mel layout stores one mel_bins-wide column per audio latent
            # step; the flat families store one column.
            _bridge_cols *= max(1, int(latent_audio_entry.get("mel_bins") or 0))
            _head_audio = dict(latent_audio_entry)
            _head_audio["windows"] = [dict(_w) for _w in (latent_audio_entry.get("windows") or [])]
            if _head_audio["windows"]:
                _head0 = _head_audio["windows"][0]
                _stored = int(_head0.get("latent_len") or 0)
                _window_samples = int(_head0.get("samples") or 0)
                _bridge_cols = min(max(0, _bridge_cols), _stored)
                _drop = int(round(_window_samples * _bridge_cols / _stored)) if _stored > 0 else 0
                _head0["latent_start"] = int(_head0.get("latent_start") or 0) + _bridge_cols
                _head0["latent_len"] = _stored - _bridge_cols
                _head0["samples"] = max(0, _window_samples - _drop)
                # Whatever position the pipeline recorded for the window, its
                # audio now follows the kept region's on the new track — the
                # committed end of the carried run, which the head window just
                # moved onto the join the mux was handed.
                _head0["start_sample"] = carried_audio_end_sample(latent_audio_windows)
            latent_audio_windows.append(_head_audio)
        elif _h3_branch_mode != "rejected-end":
            # ``rejected-end``: the fresh head window's generated audio is
            # not in the written video (the containing window's own audio
            # covers the kept region, in the preseeded carried entry), so
            # its audio entry is dropped with its video block. Every other
            # shape writes this window's audio right after the kept run, so
            # that is the position it records.
            latent_audio_windows.append(_rebase_head_audio(latent_audio_entry, _carried_audio_end))
    try:
        payload = latent_io.build_latent_sidecar(
            [window["latents"] for window in latent_windows],
            [window for window in latent_windows],
            app_version=ctx.WanGP_version,
            model_type=str(model_type or ""),
            base_model_type=str(base_model_type or ""),
            model_filename=str(latent_entry.get("model_filename") or ""),
            loras=list(latent_entry.get("loras") or []),
            vae_file=str(latent_entry.get("vae_file") or ""),
            vae_sha256=str(latent_entry.get("vae_sha256") or ""),
            vae_z_dim=int(latent_entry.get("vae_z_dim") or 0),
            vae_dtype=str(latent_entry.get("vae_dtype") or ""),
            width=int(width or 0),
            height=int(height or 0),
            fps=float(latent_entry.get("fps") or 0.0),
            latent_stride=int(layout["stride"]),
            frame_offset=int(layout["offset"]),
            is_hdr=bool(sample_is_hdr),
            i2v_start_image=i2v_image,
            **({"branch_head_mode": str(branch_entry_head_mode)} if branch_entry_head_mode else {}),
        )
    except Exception as exc:
        print(f"Latent save: the latent file could not be built ({exc}); it is not written.")
        return None
    file_obj = payload
    if len(latent_audio_windows) > 0:
        # The builder returns the format-tagged payload ({audio_id: entry});
        # unpack it (the same merge the v2 writer uses) so the file object
        # carries the entry itself - a doubly nested tag would be invisible
        # to latent_io.audio_latent_payload and the decode job would drop
        # the soundtrack.
        audio_payload = _build_cumulative_audio_payload(latent_audio_windows)
        if audio_payload is not None:
            file_obj = {**payload, **audio_payload}
    # Verify the committed length against the written video before the file
    # goes out. A mismatch means a miscount by the app (the recorded total is
    # what a decode and a branch cut are measured against), not user error -
    # and the file holds the only unrecoverable copy of the model's latent
    # view of this video. Write it anyway, flagged: the entry records the
    # actual written length beside the recorded total (length_verified:
    # false), a decode proceeds but says the decoded video has the recorded
    # length, and a branch cut is refused on it.
    committed_total = latent_io.sidecar_total_frames(file_obj[latent_io.LATENT_FORMAT_ID])
    if int(written_frame_count) > 0 and committed_total != int(written_frame_count):
        video_entry = file_obj[latent_io.LATENT_FORMAT_ID]
        video_entry["length_verified"] = False
        video_entry["written_frame_count"] = int(written_frame_count)
        print(f"Latent save: the length recorded in the latent file ({committed_total} frames) does not match the written video "
              f"({int(written_frame_count)} frames); the file is written but flagged (length_verified: false) - a decode "
              f"will reproduce the recorded length, not the video's, and a branch cut is refused on it.")
    return latent_io.build_latent_file_bytes(file_obj)

def _ltx2_i2v_prefix_to_frames_space(entry, block, is_hdr, device):
    """The all-latent sidecar's embedded i2v start image in the decoded
    frames' pixel space (uint8 for SDR, the HDR linear mapping for HDR),
    matching how the job's assembly wrote frame 0 from the preprocessed
    image."""
    from models.ltx2.ltx2 import LTX2_HDR_TRANSFORM
    try:
        image = Image.open(io.BytesIO(bytes(block["data"])))
        if image.mode not in ("L", "RGB"):
            image = image.convert("RGB")
        prefix = convert_image_to_tensor(image).unsqueeze(1)
        if torch.is_floating_point(prefix):
            prefix = convert_video_tensor_to_uint8_chunked(prefix)
        return _prefix_to_frames_space(entry, prefix, "linear" if is_hdr else "uint8",
                                       str(entry.get("hdr_transform") or LTX2_HDR_TRANSFORM), device)
    except Exception as exc:
        print(f"Latent decode: the embedded i2v start image could not be read: {exc}")
        return None


def _ltx2_latent_decode_windows(send_cmd, gen, model_def, entry, window_specs, audio_entry, audio_windows, is_hdr, vae_dtype, decode_models, tiling_config):
    """Decode every video (and matching audio) window of a saved LTX-2 latent.

    Returns ``(window_frames_list, audio_waveform_chunks)``; sends the error
    itself and returns ``None`` when the decode fails or is aborted.
    """
    from models.ltx2.ltx2 import LTX2_HDR_TRANSFORM
    from models.ltx2.ltx_core.model.audio_vae import decode_audio
    from models.ltx2.ltx_core.model.video_vae import decode_video_to_tensor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fps = float(entry.get("fps") or 0) or float(model_def.get("fps") or 24)
    interrupt_check = lambda: gen.get("abort", False)
    # The video VAE only works in bfloat16 (ltx2_video_vae_dtype): hand it its own
    # dtype, not the sidecar's vae_dtype (O6). The audio VAE and vocoder were
    # loaded at the precision the audio entry recorded (O7), so read each half's
    # dtype off the module that decodes it rather than assuming one dtype.
    _video_param = next(iter(decode_models.video_decoder.parameters()), None)
    video_dtype = _video_param.dtype if _video_param is not None else vae_dtype
    _audio_decoder = getattr(decode_models, "audio_decoder", None)
    _audio_param = next(iter(_audio_decoder.parameters()), None) if _audio_decoder is not None else None
    audio_dtype = _audio_param.dtype if _audio_param is not None else vae_dtype
    window_frames_list = []
    audio_waveform_chunks = []
    # The all-latent i2v sidecar splices the embedded start image into frame
    # 0 of the video (content, not a pointer — no source re-extraction).
    is_all_latent = latent_io.is_all_latent_entry(entry)
    i2v_image = latent_io.entry_i2v_image(entry) if is_all_latent else None
    try:
        for idx, spec in enumerate(window_specs):
            # The sidecar stores the canonical unbatched [c, t, h, w] layout;
            # the LTX-2 VAE decoder (both tiled and full) expects the batched
            # 5D [1, c, t, h, w] layout the generation pipelines feed it.
            latent = spec["latents"].to(device=device, dtype=video_dtype)
            if latent.dim() == 4:
                latent = latent.unsqueeze(0)
            video = decode_video_to_tensor(
                latent,
                decode_models.video_decoder,
                tiling_config,
                interrupt_check=interrupt_check,
                hdr_transform=str(entry.get("hdr_transform") or LTX2_HDR_TRANSFORM) if is_hdr else None,
                output_dtype=torch.float16 if is_hdr else None,
            )
            latent = None
            if video is None:
                if gen.get("abort", False):
                    return None
                raise ValueError(f"window {spec['window_no']} could not be decoded")
            frames = video.permute(3, 0, 1, 2).contiguous()
            video = None
            # Re-apply the exact pixel trims of the original assembly so the
            # decoded windows re-assemble into the original video unchanged.
            head_trim = int(spec["head_trim"])
            tail_trim = int(spec["tail_trim"])
            if head_trim > 0 or tail_trim > 0:
                frames = frames[:, head_trim:max(head_trim, frames.shape[1] - tail_trim)]
            if is_all_latent and i2v_image is not None and idx == 0:
                # The all-latent i2v sidecar splices the embedded start image
                # into frame 0: the recorded head trim already dropped the
                # decoded round-trip the image replaces, so the exact image
                # is placed in front of the trimmed decoded run (the way the
                # job wrote it).
                prefix = _ltx2_i2v_prefix_to_frames_space(entry, i2v_image, is_hdr, device)
                if prefix is None:
                    raise ValueError(
                        f"window {int(spec.get('window_no') or idx + 1)}: the embedded i2v start image could not be read; "
                        f"the decoded output would lose the video's first frame."
                    )
                # The decoded frames come back in the decoder's accumulation
                # buffer (CPU for tiled decode) while the image helper
                # materializes on ``device``: align the prefix to the
                # frames' device before concatenating.
                frames = torch.cat([prefix.to(device=frames.device, dtype=frames.dtype), frames], dim=1)
            window_frames_list.append(frames)
            if idx < len(audio_windows):
                # The 2D [c, t*mel] stored latent goes back to the 4D
                # [1, c, t, mel] layout the audio VAE expects (mel_bins was
                # recorded at save time; 16 is the LTX-2 default).
                mel_bins = int((audio_entry or {}).get("mel_bins") or 16)
                audio_latent = audio_windows[idx]["latents"].to(device=device, dtype=audio_dtype)
                if audio_latent.dim() == 2:
                    audio_latent = audio_latent.reshape(1, audio_latent.shape[0], audio_latent.shape[1] // max(1, mel_bins), max(1, mel_bins))
                waveform = decode_audio(audio_latent, decode_models.audio_decoder, decode_models.vocoder)
                audio_latent = None
                if waveform is not None and waveform.numel() > 0:
                    audio_waveform_chunks.append(waveform.cpu())
    except Exception as exc:
        send_cmd("error", gr.Error(f"The saved latent could not be decoded: {exc}"))
        return None
    finally:
        for module in (decode_models.video_decoder, getattr(decode_models, "audio_decoder", None), getattr(decode_models, "vocoder", None)):
            if module is not None:
                module.to("cpu")
    return window_frames_list, audio_waveform_chunks


def _edit_latent_job_ltx2(ctx, send_cmd, state, video_source, client_id, plugin_data, sidecar_obj, entry, model_def, window_specs,
                          api_return_video_uint8, api_return_audio, api_suppress_metadata_images):
    """Decode a saved LTX-2 latent back to pixels.

    LTX-2 uses a different VAE stack than Wan/LongCat (separate video and
    audio VAEs plus an optional vocoder, with HDR support), so the decode
    job takes a family-specific path: load only the VAE components, decode
    each window and hand the result to ``_save_ltx2_decoded_video``.
    """
    gen = ctx.get_gen_info(state)
    if gen.get("abort", False):
        return
    model_type = str(entry.get("model_type") or "")
    base_model_type = str(entry.get("base_model_type") or "") or str(model_def.get("architecture") or "")
    fps = float(entry.get("fps") or 0) or float(model_def.get("fps") or 24)
    is_hdr = bool(entry.get("is_hdr"))
    # The sidecar records the dtype the VAE ran with at generation; decode
    # with the same dtype (decoding with a different precision than the
    # generation changes the decoded pixels slightly). The server config
    # is the fallback for sidecars that do not record it.
    _recorded_dtype = _DTYPE_MAP.get(str(entry.get("vae_dtype") or ""))
    vae_dtype = _recorded_dtype if _recorded_dtype is not None else (
        torch.float16 if str(ctx.server_config.get("vae_precision", "16")) == "16" else torch.float)

    from models.ltx2 import ltx2_handler
    from models.ltx2.ltx2 import build_decode_tiling_config, ltx2_audio_decode_dtype, load_ltx2_decode_models

    audio_entry = latent_io.audio_latent_payload(sidecar_obj)
    audio_windows = latent_io.audio_window_specs(audio_entry) if audio_entry is not None else []
    needs_audio = len(audio_windows) > 0
    # The audio VAE and vocoder run at the precision recorded on the audio entry:
    # the generation decodes audio at the model's compute precision, which need not
    # be the configured VAE precision the latents themselves are stored in, and the
    # vocoder is sensitive to the difference (issues.md O7). A file written before
    # the field carried that precision restates the video VAE's dtype in it - the
    # legacy value, not a decision the generation made - so that restatement is
    # re-derived from the rule. Re-deriving cannot contradict a file written today:
    # the two entries agree exactly when the rule leaves the recorded dtype alone.
    _recorded_audio = str((audio_entry or {}).get("audio_vae_dtype") or "")
    if _recorded_audio and _recorded_audio == str(entry.get("vae_dtype") or ""):
        _recorded_audio = str(ltx2_audio_decode_dtype(vae_dtype)).replace("torch.", "")
    _recorded_audio_dtype = _DTYPE_MAP.get(_recorded_audio)
    audio_decode_dtype = _recorded_audio_dtype if _recorded_audio_dtype is not None else vae_dtype

    # The VAE names recorded in the sidecar take precedence (they are the
    # ones that produced this latent); the model definition provides the
    # fallback (and the config files all-in-one checkpoints need).
    resolved = {}
    try:
        resolved = ltx2_handler._resolve_multi_file_paths(model_def, base_model_type, include_spatial_upsampler=False) or {}
    except Exception as exc:
        print(f"Latent decode: the LTX2 model definition could not be fully resolved ({exc}); relying on the VAE names recorded in the latent file.")
    vae_urls = model_def.get("VAE_URLs", None)
    if isinstance(vae_urls, str) and len(vae_urls) > 0:
        default_video_vae = vae_urls
    elif isinstance(vae_urls, list) and len(vae_urls) > 0:
        default_video_vae = vae_urls[0]
    else:
        default_video_vae = os.path.basename(str(resolved.get("video_vae") or ""))
    video_vae_file = os.path.basename(str(entry.get("vae_file") or "")) or default_video_vae
    if not video_vae_file:
        send_cmd("error", gr.Error("Unable to determine which LTX2 video VAE is required to decode this latent."))
        return
    audio_vae_file = os.path.basename(str((audio_entry or {}).get("audio_vae_file") or ""))
    if needs_audio and not audio_vae_file:
        audio_vae_file = os.path.basename(str(resolved.get("audio_vae") or ""))
    vocoder_file = os.path.basename(str((audio_entry or {}).get("vocoder_file") or ""))
    if needs_audio and not vocoder_file:
        vocoder_file = os.path.basename(str(resolved.get("vocoder") or ""))
    config_fallback = str(resolved.get("video_vae_config") or resolved.get("model_config") or "")

    try:
        # Decode on the GPU when available (the latents are decoded there);
        # the VAE/vocoder components are small and get moved back to CPU
        # after the decode in _ltx2_latent_decode_windows.
        decode_device = "cuda" if torch.cuda.is_available() else "cpu"
        decode_models = load_ltx2_decode_models(
            video_vae_file,
            audio_vae_file if needs_audio else "",
            vocoder_file if needs_audio else "",
            VAE_dtype=vae_dtype,
            device=decode_device,
            config_fallback_path=config_fallback,
            audio_dtype=audio_decode_dtype,
        )
    except Exception as exc:
        send_cmd("error", gr.Error(f"Unable to load the VAE components required to decode this LTX2 latent: {exc}"))
        return
    if needs_audio and (not hasattr(decode_models, "audio_decoder") or not hasattr(decode_models, "vocoder")):
        send_cmd("error", gr.Error("The LTX2 audio VAE and/or vocoder required to decode the audio part of this latent could not be loaded."))
        return

    device_mem_capacity = int(torch.cuda.get_device_properties(0).total_memory / 1048576) if torch.cuda.is_available() else 0
    # Mirror the generation call exactly (same capacity, same
    # vae_config, and the mixed-precision flag derived from the VAE
    # precision the same way the generation derives it): a different
    # tiling than the generation's decodes the same latents to slightly
    # different pixels (the overlap blending differs), so the decode
    # must use the generation's tiling to reproduce the video.
    tiling_config = build_decode_tiling_config(
        decode_models.video_decoder,
        int(ctx.server_config.get("vae_config", 0) or 0),
        device_mem_capacity,
        str(ctx.server_config.get("vae_precision", "16")) == "32",
        fps,
        output_height=int(entry.get("height") or 0) or None,
        output_width=int(entry.get("width") or 0) or None,
    )

    decoded = _ltx2_latent_decode_windows(send_cmd, gen, model_def, entry, window_specs, audio_entry, audio_windows, is_hdr, vae_dtype, decode_models, tiling_config)
    del decode_models
    if decoded is None:
        return
    window_frames_list, audio_waveform_chunks = decoded
    if not window_frames_list:
        send_cmd("error", gr.Error("The saved latent does not contain any decodable window."))
        return
    frames = torch.cat(window_frames_list, dim=1) if len(window_frames_list) > 1 else window_frames_list[0]
    sample_rate = int((audio_entry or {}).get("sample_rate") or 0)
    _save_ltx2_decoded_video(ctx, send_cmd, state, video_source, client_id, plugin_data, frames, audio_waveform_chunks, sample_rate, entry, audio_entry, fps, is_hdr,
                             api_return_video_uint8, api_return_audio, api_suppress_metadata_images)


def _save_ltx2_decoded_video(ctx, send_cmd, state, video_source, client_id, plugin_data, frames, audio_waveform_chunks, sample_rate, entry, audio_entry, fps, is_hdr,
                             api_return_video_uint8, api_return_audio, api_suppress_metadata_images):
    """Save a decoded LTX-2 latent: SDR goes through ``save_video`` (uint8),
    HDR through ``save_hdr_video`` (HDR-linear float), and the decoded audio
    waveform (when present) is muxed into the output container.
    """
    gen = ctx.get_gen_info(state)
    source_dir = os.path.dirname(str(video_source or ""))
    if len(source_dir) == 0:
        source_dir = str(ctx.save_path)
    source_stem = os.path.splitext(os.path.basename(str(video_source or "")))[0]
    if len(source_stem) == 0:
        source_stem = "latent_decode"
    container = str(ctx.server_config.get("video_container", "mp4")).lstrip(".")
    new_video_path = ctx.get_available_filename(source_dir, f"{source_stem}_latent_decode", force_extension=f".{container}")

    audio_data = None
    if audio_waveform_chunks:
        if sample_rate <= 0:
            sample_rate = 16000
        windows = (audio_entry or {}).get("windows") or []
        if len(windows) == len(audio_waveform_chunks):
            # Multi-window job: mirror the generation-time assembly. The
            # writer commits window 1 in full and, for every later window,
            # drops its first reuse-frames (int(reuse_frames * sr / fps)
            # samples, the same arithmetic as truncate_audio) before
            # concatenating at the accumulated position — the written track
            # has no inter-window overlap at all. Placing each decoded chunk
            # at its recorded start_sample (the window's own timeline
            # origin, one overlap earlier) instead shifts every post-first
            # window by the overlap and re-adds the dropped head. For a
            # post-first window the overlap frame count is its video block's
            # recorded head_trim, capped by the job's sliding overlap (a
            # zero-overlap job trimmed no audio head, and a window's head
            # trim can carry video-only trims the audio never received).
            video_windows = (entry or {}).get("windows") or []
            overlap_frames = int((entry or {}).get("sliding_window_overlap") or 0)
            head_trims = [0] * len(audio_waveform_chunks)
            for _idx in range(1, len(audio_waveform_chunks)):
                if _idx >= len(video_windows) or fps <= 0:
                    continue
                _vwin = video_windows[_idx] or {}
                if _vwin.get("branch_head_mode") == "pixel_rule":
                    # The writer already dropped the bridge's audio from this
                    # block, so its video head trim is not an audio head trim.
                    continue
                _drop_frames = min(int(_vwin.get("head_trim") or 0), overlap_frames)
                if _drop_frames > 0:
                    head_trims[_idx] = int(_drop_frames * sample_rate / fps)
            waveform = latent_io.merge_audio_window_chunks(
                audio_waveform_chunks, windows, int((audio_entry or {}).get("samples") or 0),
                head_trims=head_trims)
        else:
            waveform = torch.cat([c.unsqueeze(0) if c.dim() == 1 else c for c in audio_waveform_chunks], dim=1)
        video_duration = frames.shape[1] / fps if fps > 0 else 0
        max_samples = int(round(video_duration * sample_rate)) if video_duration > 0 else 0
        if max_samples > 0 and waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]
        if waveform.numel() > 0:
            # .numpy() needs a CPU tensor (the decode models run on the
            # accelerator and hand back accelerator tensors).
            audio_data = waveform.float().t().cpu().numpy()
    if audio_data is not None:
        # Muxing reads the video from a separate file, so the decoded video
        # is first written to a temp path, then combined with the audio into
        # the final file.
        time_flag = int(time.time())
        temp_video_path = ctx.get_available_filename(ctx.save_path, f"tmp{time_flag}_ltx2_latent_decode", force_extension=f".{container}")
        temp_audio_path = ctx.get_available_filename(ctx.save_path, f"tmp{time_flag}_ltx2_latent_audio", force_extension=".wav")
        if is_hdr:
            save_hdr_video(tensor=frames, save_file=temp_video_path, fps=fps, codec_type=ctx.server_config.get("hdr_video_crf", 8), container=container)
        else:
            save_video(tensor=frames, save_file=temp_video_path, fps=fps, codec_type=ctx.server_config.get("video_output_codec", None), container=container, nrow=1, normalize=False, value_range=(0, 255))
        write_wav_file(temp_audio_path, audio_data, sample_rate)
        combine_and_concatenate_video_with_audio_tracks(
            new_video_path,
            temp_video_path,
            [],
            [temp_audio_path],
            0,
            sample_rate,
            new_audio_from_start=True,
            audio_codec_key=ctx.server_config.get("audio_output_codec", "aac_128"),
            verbose=ctx.verbose_level >= 2,
        )
        os.remove(temp_video_path)
        os.remove(temp_audio_path)
    else:
        if is_hdr:
            save_hdr_video(tensor=frames, save_file=new_video_path, fps=fps, codec_type=ctx.server_config.get("hdr_video_crf", 8), container=container)
        else:
            save_video(tensor=frames, save_file=new_video_path, fps=fps, codec_type=ctx.server_config.get("video_output_codec", None), container=container, nrow=1, normalize=False, value_range=(0, 255))
    print(f"Latent decoded video saved to Path: {new_video_path}")

    configs = {"type": ctx.get_model_record("Latent Decode"), "prompt": str(entry.get("prompt") or "")}
    with ctx.lock:
        gen["file_list"].append(new_video_path)
        gen["file_settings_list"].append(configs)
    if not api_suppress_metadata_images:
        from shared.utils.video_metadata import save_video_metadata
        save_video_metadata(new_video_path, configs, None, allow_inplace_update=True, verbose_level=ctx.verbose_level)
    notifications.record_generation(ctx.server_config, gen, new_video_path, configs)
    if api_return_video_uint8 or api_return_audio:
        # Same layout as the generation flow's sample tensor ([c, f, h, w]).
        store_api_output_artifact(gen, client_id, new_video_path, "video", frames if api_return_video_uint8 else None, audio_data if api_return_audio else None, sample_rate if audio_data is not None else None, fps, hdr=is_hdr)
    gen["last_was_audio"] = False
    send_cmd("output")
    ctx.clear_status(state)


def _h3_sidecar_vae_file(recorded, default):
    """Resolve the VAE name a MiniMax H3 sidecar records back to the loader's
    checkpoint path.

    The sidecar keeps the checkpoint's bare file name (the identity the model
    list shows), while the H3 loaders compare the name they are handed against
    their own constants — several of which carry the family's ``minimax_h3/``
    folder prefix — to decide the model's shape: the light VAE's shallow
    decoder, the X2 VAE's upsampling path. Matching on the basename keeps the
    recorded identity and the loader's expectations in step; an unrecognised
    name is handed through untouched for ``fl.locate_file`` to search.
    """
    from models.minimax_h3.minimax_h3_main import (AUDIO_VAE_FILE, VIDEO_VAE_FILE, VIDEO_VAE_FP8MIX_FILE,
                                                   VIDEO_VAE_INT8_FILE, VIDEO_VAE_LIGHT_FILE,
                                                   VIDEO_VAE_LIGHT_INT8_FILE, X2_VAE_FILE, X2_VAE_INT8_FILE)
    recorded = str(recorded or "").strip()
    if not recorded:
        return str(default or "")
    if os.path.sep in recorded:
        return recorded
    for candidate in (VIDEO_VAE_FILE, VIDEO_VAE_FP8MIX_FILE, VIDEO_VAE_INT8_FILE, VIDEO_VAE_LIGHT_FILE,
                      VIDEO_VAE_LIGHT_INT8_FILE, X2_VAE_FILE, X2_VAE_INT8_FILE, AUDIO_VAE_FILE):
        if os.path.basename(str(candidate)) == recorded:
            return str(candidate)
    return recorded


def _h3_fit_audio_samples(audio, sample_count):
    """Pad or truncate a waveform to exactly ``sample_count`` samples on its
    last dimension (the H3 pipeline's ``_fit_audio_samples``, kept local so
    the decode job never imports the generation pipeline)."""
    count = int(sample_count or 0)
    if count <= 0:
        return audio[..., :0]
    length = int(audio.shape[-1])
    if length >= count:
        return audio[..., :count]
    pad = torch.zeros(*audio.shape[:-1], count - length, dtype=audio.dtype, device=audio.device)
    return torch.cat([audio, pad], dim=-1)


def _edit_latent_job_h3(ctx, send_cmd, state, video_source, client_id, plugin_data, sidecar_obj, entry, model_def, window_specs,
                        api_return_video_uint8, api_return_audio, api_suppress_metadata_images):
    """Decode a saved MiniMax H3 latent back to pixels.

    H3 decodes through two independent VAEs (video ``[1, 24, t, h, w]`` with
    a piecewise 5/17 temporal layout, audio ``[1, 32, 2, t]`` to 32 kHz
    stereo), so the job takes a family-specific path: load only the VAE
    components (no diffusion transformer), decode every window, and re-apply
    the generation pipeline's exact per-window assembly (decoded target
    region plus the re-encoded history prefix and the recorded pixel
    trims) so the decoded output matches the generated video, soundtrack
    included.

    Placement is fully positional: every
    length comes from the window's own recorded fields (``h3_target_frames``,
    ``h3_history_frames``, ``frame_count``, the head/tail trims) and the
    windows tile in sidecar order — video by concatenation, audio on the
    running cursor — so no derived offset or prefix bookkeeping is read
    here. A branch
    anchor window (``h3_anchor_head``: a Case B window whose first decoded
    frame re-anchors the carried window's last frame) is the first sidecar
    window after the carried ones (window 1 itself when nothing is carried),
    so its one-frame head trim drops the re-decoded shared frame and its
    audio starts exactly where the carried (committed) region's audio ends
    — the prefix's tail, positionally.
    """
    gen = ctx.get_gen_info(state)
    if gen.get("abort", False):
        return
    fps = float(entry.get("fps") or 0) or float(model_def.get("fps") or 24)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from models.minimax_h3.minimax_h3_main import (AUDIO_VAE_FILE, VIDEO_VAE_FILE, X2_VAE_FILE, X2_VAE_INT8_FILE,
                                                   _load_audio_vae, _load_video_vae)
    from models.minimax_h3.pipeline import _video_to_uint8_cpu

    audio_entry = latent_io.audio_latent_payload(sidecar_obj)
    audio_windows = latent_io.audio_window_specs(audio_entry) if audio_entry is not None else []
    needs_audio = len(audio_windows) > 0
    sample_rate = int((audio_entry or {}).get("sample_rate") or 32000)

    # The VAE names recorded in the sidecar take precedence (they produced
    # this latent); the model definition and the family defaults fall back.
    video_vae_file = _h3_sidecar_vae_file(entry.get("vae_file"), model_def.get("video_vae_file") or VIDEO_VAE_FILE)
    audio_vae_file = _h3_sidecar_vae_file((audio_entry or {}).get("audio_vae_file"),
                                          model_def.get("audio_vae_file") or AUDIO_VAE_FILE)
    # The sidecar records the dtype each VAE ran with (the default video
    # checkpoint is fp16, the audio VAE is locked to fp32); loading with the
    # same dtype reproduces the generation decode.
    vae_dtype = {"float16": torch.float16, "16": torch.float16, "bfloat16": torch.bfloat16}.get(str(entry.get("vae_dtype") or "float32"), torch.float32)
    stored_vae_hash = str(entry.get("vae_sha256") or "")
    stored_audio_hash = str((audio_entry or {}).get("audio_vae_sha256") or "")

    # The H3 VAE's decoder blocks dispatch through the shared attention
    # helper, which reads the job's attention mode from the offload state;
    # a decode-only job (no prior generation in this process) must set it.
    offload.shared_state["_attention"] = get_default_attention_mode()
    try:
        # The loader takes the checkpoint name and the offload layout flags —
        # its compute dtype comes from the checkpoint itself (fp16 / bf16
        # native, an fp32 checkpoint lowered to fp16), which is the dtype the
        # generation recorded in the sidecar. qkv_splitting only re-partitions
        # the official VAE's linear layers for offloading; the decode runs one
        # un-offloaded forward pass, so the plain layout is loaded either way.
        # The X2 VAEs decode through their upsampling path, the flag that
        # builds that model shape.
        video_vae = _load_video_vae(
            video_vae_file, qkv_splitting=False,
            upsampling=os.path.basename(video_vae_file) in (os.path.basename(X2_VAE_FILE), os.path.basename(X2_VAE_INT8_FILE)))
        audio_vae = _load_audio_vae(audio_vae_file) if needs_audio else None
    except Exception as exc:
        send_cmd("error", gr.Error(f"The VAE checkpoint(s) required to decode this latent could not be loaded ({exc})."))
        return
    # The latents are cast to the dtype the loaded video VAE computes in (the
    # sidecar's recorded dtype is the same one, the checkpoint being the
    # identity that produced them); the audio VAE is always fp32.
    loaded_vae_dtype = getattr(video_vae, "_model_dtype", None)
    if loaded_vae_dtype is not None and loaded_vae_dtype != vae_dtype:
        print(f"Latent decode identity warning: the video VAE computes in {loaded_vae_dtype}, "
              f"the sidecar recorded {vae_dtype}; the latents follow the loaded VAE.")
        vae_dtype = loaded_vae_dtype
    if len(stored_vae_hash) > 0:
        video_vae_pth = fl.locate_file(video_vae_file, error_if_none=False)
        if os.path.isfile(video_vae_pth) and latent_io.sha256_file(video_vae_pth) != stored_vae_hash:
            print("Latent decode identity warning: the video VAE checkpoint on disk differs from the one used at save time.")
    if needs_audio and len(stored_audio_hash) > 0:
        audio_vae_pth = fl.locate_file(audio_vae_file, error_if_none=False)
        if os.path.isfile(audio_vae_pth) and latent_io.sha256_file(audio_vae_pth) != stored_audio_hash:
            print("Latent decode identity warning: the audio VAE checkpoint on disk differs from the one used at save time.")
    # Same spatial tiling the generation pipeline configures: it lowers the
    # peak memory of one full-size decode pass.
    video_vae.enable_tiling(tile_sample_min_height=256, tile_sample_min_width=256)
    video_vae.to(device)
    if audio_vae is not None:
        audio_vae.to(device)

    window_frames_list = []
    audio_canvas_chunks = []  # (start_sample, [2, samples] waveform) per window
    audio_cursor = 0  # next tiling position on the canvas (the production job
                      # appends each window's trimmed audio in order)
    prev_video = None  # previous window's [H | D] sample after the tail trim (float [-1, 1])
    prev_audio = None  # previous window's decoded audio after the tail trim ([2, samples])
    # i2v jobs never trimmed the audio (the start image carries no samples),
    # unlike their video head trim, so window 1's recorded trim needs one
    # frame back for the audio only.
    image_source = entry.get("image_source")
    is_i2v = bool(image_source) and len(str(entry.get("video_source") or "")) == 0
    aborted = False
    try:
        for idx, spec in enumerate(window_specs):
            if gen.get("abort", False):
                aborted = True
                break
            window_no = int(spec["window_no"])
            h3 = int(spec.get("h3_history_frames") or 0)
            target = int(spec.get("h3_target_frames") or 0)
            frame_count = int(spec.get("frame_count") or 0)
            head_trim = int(spec["head_trim"])
            tail_trim = int(spec["tail_trim"])

            latent = spec["latents"].to(device=device, dtype=vae_dtype)
            if latent.dim() == 4:
                latent = latent.unsqueeze(0)
            decoded = video_vae.decode(latent)
            latent = None
            if decoded is None or decoded.numel() == 0:
                raise ValueError(f"window {window_no} could not be decoded")
            frames = decoded[0].float().clamp_(-1.0, 1.0)  # [3, D, h, w]
            decoded = None
            if target > 0 and frames.shape[1] > target:
                frames = frames[:, :target]
            history_cat = False
            if h3 > 0:
                # The latent covers the target region only; the window's
                # history frames are the continuation the generation job was
                # handed, so they must be rebuilt here for the head trim and
                # for the next window to chain its history from. Window 1
                # has no earlier window to re-extract its history from: a
                # branch head that is the sidecar's own window 1 re-decodes
                # the carried region as its own head, so its block records
                # no external history.
                if window_no > 1 and prev_video is not None:
                    history = prev_video[:, -(h3 + 1):-1].to(frames.device)
                    frames = torch.cat([history, frames], dim=1)
                    history_cat = True
                elif window_no > 1:
                    print(f"Latent decode: window {window_no} records a history prefix but no earlier window decoded; continuing without it.")
                else:
                    print("Latent decode: the history of window 1 came from the source video, which the latent file no longer records; the decoded window starts at its first decoded frame.")
            # Tail trim first: the next window's history (video and audio) is
            # taken from the tail-trimmed sample, before the head trim, like
            # the original assembly.
            if tail_trim > 0:
                frames = frames[:, :max(0, frames.shape[1] - tail_trim)]
            prev_video = frames.cpu()
            # The recorded head trim counts the history frames too; when the
            # history was not rebuilt it has to come off the target region
            # only (the overlap minus what the decoded sample does not hold).
            # The i2v window 1 trim belongs to the start-image prefix (which
            # the original assembly dropped from itself), not to the decoded
            # sample, so it is not applied here.
            if head_trim > 0 and not (window_no == 1 and is_i2v):
                frames = frames[:, head_trim:] if history_cat else frames[:, max(0, head_trim - h3):]
            window_frames_list.append(_video_to_uint8_cpu(frames))

            # ---- Audio for this window (same assembly as the pipeline) ----
            if idx < len(audio_windows):
                a_latent = audio_windows[idx]["latents"]
                if a_latent.dim() == 3:
                    a_latent = a_latent[0]
                # The stored [64, t] flatten is the [32, 2, t] latent
                # (channels, stereo, time) read row-major.
                a_latent = a_latent.reshape(1, 32, 2, int(a_latent.shape[-1]))
                a_decoded = audio_vae.decode(a_latent.to(device=device, dtype=torch.float32))[0]  # [2, samples]
                a_latent = None
                a_decoded = a_decoded.cpu().float()
                target_samples = int(round(target / fps * sample_rate)) if (target > 0 and fps > 0) else int(a_decoded.shape[-1])
                a_decoded = _h3_fit_audio_samples(a_decoded, target_samples)
                if h3 > 0:
                    # The latent covers the target region only, so the
                    # window's [H | D] audio sample is rebuilt like the
                    # pipeline does: the history region from the previous
                    # window (silence for window 1, whose history came from
                    # the source and is dropped by the head trim below).
                    prefix_samples = int(round(h3 / fps * sample_rate)) if fps > 0 else 0
                    overlap_samples = int(round((h3 + 1) / fps * sample_rate)) if fps > 0 else prefix_samples
                    if window_no > 1 and prev_audio is not None:
                        prefix_a = _h3_fit_audio_samples(prev_audio[:, -overlap_samples:][:, :prefix_samples], prefix_samples)
                    else:
                        prefix_a = a_decoded.new_zeros(2, prefix_samples)
                    a_decoded = torch.cat([prefix_a, a_decoded], dim=1)
                total_samples = int(round(frame_count / fps * sample_rate)) if (frame_count > 0 and fps > 0) else int(a_decoded.shape[-1])
                a_decoded = a_decoded[:, :total_samples]
                if tail_trim > 0 and fps > 0:
                    tail_samples = int(round(tail_trim * sample_rate / fps))
                    a_decoded = a_decoded[:, :max(0, a_decoded.shape[-1] - tail_samples)]
                prev_audio = a_decoded
                # The original flow trimmed the audio by the full head trim
                # (history frames plus the anchor frame) except for i2v jobs,
                # where the start image carries no samples.
                audio_head_frames = head_trim - (1 if (window_no == 1 and is_i2v) else 0)
                head_samples = int(round(max(0, audio_head_frames) * sample_rate / fps)) if fps > 0 else 0
                final_audio = a_decoded[:, head_samples:]
                if final_audio.shape[-1] > 0:
                    # The production job appends each window's trimmed audio to
                    # the running track in order, so the chunks tile the
                    # canvas; the sidecar's per-window start_sample tracks the
                    # job's guide position (which drifts for later windows),
                    # not the assembled track, so it is not used here.
                    # An H3 branch anchor window (h3_anchor_head)
                    # is the first sidecar window after the carried ones
                    # (window 1 itself when nothing is carried), so the cursor
                    # places its audio at the tail of the carried (committed)
                    # region; its one-frame head trim (above) drops the
                    # re-decoded shared frame's samples, so the committed
                    # contribution starts at the committed end, positionally.
                    audio_canvas_chunks.append((audio_cursor, final_audio))
                    audio_cursor += int(final_audio.shape[-1])
    except Exception as exc:
        send_cmd("error", gr.Error(f"The saved latent could not be decoded: {exc}"))
        return
    finally:
        if video_vae is not None:
            video_vae.to("cpu")
        if audio_vae is not None:
            audio_vae.to("cpu")
        del video_vae
        del audio_vae
    if aborted:
        return
    if len(window_frames_list) == 0:
        send_cmd("error", gr.Error("The saved latent does not contain any decodable window."))
        return
    frames = torch.cat(window_frames_list, dim=1) if len(window_frames_list) > 1 else window_frames_list[0]

    source_dir = os.path.dirname(str(video_source or ""))
    if len(source_dir) == 0:
        source_dir = str(ctx.save_path)
    source_stem = os.path.splitext(os.path.basename(str(video_source or "")))[0]
    if len(source_stem) == 0:
        source_stem = "latent_decode"
    container = str(ctx.server_config.get("video_container", "mp4")).lstrip(".")
    codec_type = str(ctx.server_config.get("video_output_codec", "libx264_8"))
    new_video_path = ctx.get_available_filename(source_dir, f"{source_stem}_latent_decode", force_extension=f".{container}")

    # Place the decoded chunks on a canvas the way the production job built
    # the track: window 1's trimmed audio starts at sample 0 (silence only
    # where the original output had none, as for a continuation's source
    # prefix) and each following window starts where the previous one ended.
    audio_data = None
    if len(audio_canvas_chunks) > 0:
        canvas_end = max(offset + waveform.shape[1] for offset, waveform in audio_canvas_chunks)
        video_samples = int(round(frames.shape[1] / fps * sample_rate)) if fps > 0 else 0
        canvas_length = max(video_samples, canvas_end) if video_samples > 0 else canvas_end
        canvas = torch.zeros(2, max(0, canvas_length), dtype=torch.float32)
        for offset, waveform in audio_canvas_chunks:
            offset = max(0, min(int(offset), canvas.shape[1]))
            count = min(int(waveform.shape[1]), canvas.shape[1] - offset)
            if count > 0:
                canvas[:, offset:offset + count] = waveform[:, :count]
        if video_samples > 0 and canvas.shape[1] > video_samples:
            canvas = canvas[:, :video_samples]
        if canvas.shape[1] > 0:
            audio_data = canvas.t().cpu().numpy()  # sample-major [samples, 2]
    if audio_data is not None:
        # Muxing reads the video from a separate file, so the decoded video
        # is first written to a temp path, then combined with the audio into
        # the final file.
        time_flag = int(time.time())
        temp_video_path = ctx.get_available_filename(ctx.save_path, f"tmp{time_flag}_h3_latent_decode", force_extension=f".{container}")
        temp_audio_path = ctx.get_available_filename(ctx.save_path, f"tmp{time_flag}_h3_latent_audio", force_extension=".wav")
        save_video(tensor=frames, save_file=temp_video_path, fps=fps, codec_type=codec_type, container=container, nrow=1, normalize=False, value_range=(0, 255))
        write_wav_file(temp_audio_path, audio_data, sample_rate)
        combine_and_concatenate_video_with_audio_tracks(
            new_video_path,
            temp_video_path,
            [],
            [temp_audio_path],
            0,
            sample_rate,
            new_audio_from_start=True,
            audio_codec_key=ctx.server_config.get("audio_output_codec", "aac_128"),
            verbose=ctx.verbose_level >= 2,
        )
        os.remove(temp_video_path)
        os.remove(temp_audio_path)
    else:
        save_video(tensor=frames, save_file=new_video_path, fps=fps, codec_type=codec_type, container=container, nrow=1, normalize=False, value_range=(0, 255))
    print(f"Latent decoded video saved to Path: {new_video_path}")

    configs = {"type": ctx.get_model_record("Latent Decode"), "prompt": str(entry.get("prompt") or "")}
    with ctx.lock:
        gen["file_list"].append(new_video_path)
        gen["file_settings_list"].append(configs)
    if not api_suppress_metadata_images:
        from shared.utils.video_metadata import save_video_metadata
        save_video_metadata(new_video_path, configs, None, allow_inplace_update=True, verbose_level=ctx.verbose_level)
    notifications.record_generation(ctx.server_config, gen, new_video_path, configs)
    if api_return_video_uint8 or api_return_audio:
        # Same layout as the generation flow's sample tensor ([c, f, h, w]).
        store_api_output_artifact(gen, client_id, new_video_path, "video", frames if api_return_video_uint8 else None, audio_data if api_return_audio else None, sample_rate if audio_data is not None else None, fps)
    gen["last_was_audio"] = False
    send_cmd("output")
    ctx.clear_status(state)



def _edit_latent_job_magi(ctx, send_cmd, state, video_source, client_id, plugin_data, sidecar_obj, entry, model_def, window_specs,
                          api_return_video_uint8, api_return_audio, api_suppress_metadata_images):
    """Decode a saved Magi Human latent back to pixels.

    Magi Human uses a different VAE stack than the Wan family (the Turbo
    VAED video VAE — 48 channels, the 4/1 latent layout, 16x spatial — and
    one 64-channel SA audio latent per pixel frame at 44.1 kHz), so the
    decode job takes a family-specific path: load only the two VAEs, decode
    each window the way the model's own decode does and hand the result to
    ``_save_ltx2_decoded_video``.
    """
    gen = ctx.get_gen_info(state)
    if gen.get("abort", False):
        return
    from models.magi_human.magi_human_model import SAAudioFeatureExtractor, get_turbo_vaed, resample_audio_sinc
    from models.minimax_h3.pipeline import _video_to_uint8_cpu

    fps = float(entry.get("fps") or 0) or float(model_def.get("fps") or 25)
    decode_device = "cuda" if torch.cuda.is_available() else "cpu"

    audio_entry = latent_io.audio_latent_payload(sidecar_obj)
    audio_windows = latent_io.audio_window_specs(audio_entry) if audio_entry is not None else []
    needs_audio = len(audio_windows) > 0
    sample_rate = int((audio_entry or {}).get("sample_rate") or 44100)

    # The VAE names recorded in the sidecar take precedence (they produced
    # this latent); the family defaults fall back. The Turbo VAED loads its
    # architecture from the config JSON that sits next to the checkpoint.
    turbo_default = "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.safetensors"
    turbo_vae_file = str(entry.get("vae_file") or "") or turbo_default
    turbo_vae_pth = fl.locate_file(turbo_vae_file, error_if_none=False)
    if not turbo_vae_pth or not os.path.isfile(str(turbo_vae_pth)):
        send_cmd("error", gr.Error(f"The video VAE checkpoint required to decode this latent could not be located: {os.path.basename(str(turbo_vae_file))}"))
        return
    turbo_vae_json = os.path.splitext(str(turbo_vae_pth))[0] + ".json"
    if not os.path.isfile(turbo_vae_json):
        # A custom checkpoint without its config next to it: the default
        # config is the family's, the only one the loader knows.
        default_pth = fl.locate_file(turbo_default, error_if_none=False)
        turbo_vae_json = os.path.splitext(str(default_pth))[0] + ".json" if default_pth is not None else ""
        if not turbo_vae_json or not os.path.isfile(turbo_vae_json):
            send_cmd("error", gr.Error(f"The video VAE config required to decode this latent could not be located next to {os.path.basename(str(turbo_vae_file))}."))
            return

    # The sidecar's recorded dtype is the one the VAE ran with at
    # generation; decode with the same dtype (the server config is the
    # fallback for sidecars that do not record it).
    vae_dtype = _DTYPE_MAP.get(str(entry.get("vae_dtype") or ""))
    if vae_dtype is None:
        vae_dtype = torch.float16 if str(ctx.server_config.get("vae_precision", "16")) == "16" else torch.float
    stored_vae_hash = str(entry.get("vae_sha256") or "")
    if len(stored_vae_hash) > 0 and latent_io.sha256_file(str(turbo_vae_pth)) != stored_vae_hash:
        print("Latent decode identity warning: the video VAE checkpoint on disk differs from the one used at save time.")

    try:
        # Same construction as the model (the VAE loads on the CPU and the
        # decode moves the latents to the accelerator, the way the
        # generation does).
        turbo_vae = get_turbo_vaed(turbo_vae_json, str(turbo_vae_pth), device="cpu", weight_dtype=vae_dtype)
    except Exception as exc:
        send_cmd("error", gr.Error(f"The video VAE required to decode this latent could not be loaded ({exc})."))
        return

    audio_vae = None
    if needs_audio:
        # The extractor loads the whole model folder; the sidecar records
        # the checkpoint inside it, so the folder is its parent path.
        audio_vae_file = str((audio_entry or {}).get("audio_vae_file") or "stable-audio-open-1.0/model.safetensors")
        audio_folder = audio_vae_file.rsplit("/", 1)[0] if "/" in audio_vae_file else "stable-audio-open-1.0"
        audio_model_path = fl.locate_folder(audio_folder, error_if_none=False)
        if audio_model_path is None:
            send_cmd("error", gr.Error(f"The audio VAE model required to decode this latent could not be located: {audio_folder}"))
            return
        stored_audio_hash = str((audio_entry or {}).get("audio_vae_sha256") or "")
        if len(stored_audio_hash) > 0:
            audio_vae_pth = fl.locate_file(audio_vae_file, error_if_none=False)
            if audio_vae_pth is not None and os.path.isfile(str(audio_vae_pth)) and latent_io.sha256_file(str(audio_vae_pth)) != stored_audio_hash:
                print("Latent decode identity warning: the audio VAE checkpoint on disk differs from the one used at save time.")
        try:
            audio_vae = SAAudioFeatureExtractor(device="cpu", model_path=audio_model_path)
        except Exception as exc:
            send_cmd("error", gr.Error(f"The audio VAE required to decode this latent could not be loaded ({exc})."))
            return

    turbo_dtype = next(turbo_vae.parameters()).dtype
    audio_dtype = next(audio_vae.vae_model.parameters()).dtype if audio_vae is not None else None
    window_frames_list = []
    audio_waveform_chunks = []
    try:
        for idx, spec in enumerate(window_specs):
            if gen.get("abort", False):
                return
            window_no = int(spec["window_no"])
            latents = spec["latents"].to(device=decode_device, dtype=turbo_dtype)
            if latents.dim() == 4:
                # The sidecar stores the unbatched [c, t, h, w] layout; the
                # decoder takes the batched layout the generation feeds it.
                latents = latents.unsqueeze(0)
            sample_h = int(latents.shape[-2]) * 16
            sample_w = int(latents.shape[-1]) * 16
            # Tile only when the window's decoded canvas exceeds the tile
            # threshold (spatial tiling is a memory measure and its overlap
            # blending shifts the pixels, so it is used only when needed —
            # the same heuristic the generic decode path applies, scaled to
            # the Turbo VAED's 16x spatial compression).
            tile_size = 256 if (sample_h > 256 or sample_w > 256) else 0
            output_offload = tile_size > 0 or sample_h * sample_w > 832 * 480
            decoded = turbo_vae.decode(latents, output_offload=output_offload, tile_size=tile_size, temporal_chunk_size=0)
            latents = None
            if decoded is None or decoded.numel() == 0:
                if gen.get("abort", False):
                    return
                raise ValueError(f"window {window_no} could not be decoded")
            frames = decoded[0].float().clamp(-1, 1)  # [3, D, h, w]
            decoded = None
            # Re-apply the exact pixel trims of the original assembly so the
            # decoded windows re-assemble into the original video unchanged.
            head_trim = int(spec["head_trim"])
            tail_trim = int(spec["tail_trim"])
            if head_trim > 0 or tail_trim > 0:
                frames = frames[:, head_trim:max(head_trim, frames.shape[1] - tail_trim)]
            window_frames_list.append(_video_to_uint8_cpu(frames))
            frames = None
            # The audio latent is one 64-channel frame per pixel frame, so
            # the window's decoded span needs no frame-to-sample fitting:
            # the 51.2 kHz output resamples to the recorded rate with the
            # per-frame proportion kept exact, like the generation decode.
            if idx < len(audio_windows) and audio_vae is not None:
                a_latent = audio_windows[idx]["latents"]
                if a_latent.dim() == 3:
                    a_latent = a_latent[0]
                a_decoded = audio_vae.decode(a_latent.T.to(dtype=audio_dtype))  # [1, 2, samples] @ 51.2 kHz
                a_latent = None
                if a_decoded is None or a_decoded.numel() == 0:
                    raise ValueError(f"window {window_no} audio could not be decoded")
                a_waveform = a_decoded.float().squeeze(0).T.detach().cpu().numpy()  # [samples, 2]
                a_waveform = resample_audio_sinc(a_waveform, sample_rate / 51200)
                audio_waveform_chunks.append(torch.from_numpy(np.ascontiguousarray(a_waveform.T)).float())
    except Exception as exc:
        send_cmd("error", gr.Error(f"The saved latent could not be decoded: {exc}"))
        return
    finally:
        turbo_vae.to("cpu")
        if audio_vae is not None:
            audio_vae.vae_model.to("cpu")
        del turbo_vae
        if audio_vae is not None:
            del audio_vae
    if len(window_frames_list) == 0:
        send_cmd("error", gr.Error("The saved latent does not contain any decodable window."))
        return
    frames = torch.cat(window_frames_list, dim=1) if len(window_frames_list) > 1 else window_frames_list[0]
    _save_ltx2_decoded_video(ctx, send_cmd, state, video_source, client_id, plugin_data, frames, audio_waveform_chunks, sample_rate, entry, audio_entry, fps, False,
                             api_return_video_uint8, api_return_audio, api_suppress_metadata_images)


def _edit_latent_job_ovi(ctx, send_cmd, state, video_source, client_id, plugin_data, sidecar_obj, entry, model_def, window_specs,
                         api_return_video_uint8, api_return_audio, api_suppress_metadata_images):
    """Decode a saved Ovi latent back to pixels and its soundtrack.

    Ovi decodes through two independent VAEs (the video's Wan 2.2
    5B-class VAE — 48 channels, the 4/1 latent layout, 16x spatial — and
    the 16 kHz mmaudio/BigVGAN audio VAE — a 20-channel latent per audio
    step), so the job takes a family-specific path: load only the VAE
    components (no diffusion transformer), decode every window the way
    the model's own decode does, and hand the result to
    ``_save_ltx2_decoded_video`` (the decoded mono waveforms are
    assembled with the generation's per-window trims and muxed back into
    the video; a window whose audio latent runs short leaves silence at
    the tail instead of shifting the track). A sidecar without an audio
    entry decodes the video only, like the other families.
    """
    gen = ctx.get_gen_info(state)
    if gen.get("abort", False):
        return
    from models.wan.modules.vae2_2 import Wan2_2_VAE
    from models.wan.ovi_fusion_engine import init_mmaudio_vae

    fps = float(entry.get("fps") or 0) or float(model_def.get("fps") or 24)
    decode_device = "cuda" if torch.cuda.is_available() else "cpu"

    audio_entry = latent_io.audio_latent_payload(sidecar_obj)
    audio_windows = latent_io.audio_window_specs(audio_entry) if audio_entry is not None else []
    needs_audio = len(audio_windows) > 0
    sample_rate = int((audio_entry or {}).get("sample_rate") or 16000)

    # The VAE name recorded in the sidecar takes precedence (it produced
    # this latent); the family default is the fallback.
    vae_file = str(entry.get("vae_file") or "") or "Wan2.2_VAE.safetensors"
    vae_pth = fl.locate_file(vae_file, error_if_none=False)
    if not vae_pth or not os.path.isfile(str(vae_pth)):
        send_cmd("error", gr.Error(f"The VAE checkpoint required to decode this latent could not be located: {os.path.basename(str(vae_file))}"))
        return

    # The sidecar's recorded dtype is the one the VAE ran with at
    # generation; decode with the same dtype (the server config is the
    # fallback for sidecars that do not record it).
    vae_dtype = _DTYPE_MAP.get(str(entry.get("vae_dtype") or ""))
    if vae_dtype is None:
        vae_dtype = torch.float16 if str(ctx.server_config.get("vae_precision", "16")) == "16" else torch.float
    stored_vae_hash = str(entry.get("vae_sha256") or "")
    if len(stored_vae_hash) > 0 and latent_io.sha256_file(str(vae_pth)) != stored_vae_hash:
        print("Latent decode identity warning: the video VAE checkpoint on disk differs from the one used at save time.")

    try:
        # Same construction as the model (the VAE loads on the CPU and the
        # decode moves the latents to the accelerator, the way the
        # generation does).
        vae = Wan2_2_VAE(vae_pth=str(vae_pth), dtype=vae_dtype, device="cpu")
        vae.device = decode_device
        vae.model.to(decode_device)
    except Exception as exc:
        send_cmd("error", gr.Error(f"The video VAE required to decode this latent could not be loaded ({exc})."))
        return

    audio_vae = None
    if needs_audio:
        # The mmaudio VAE loads its two checkpoints (the encoder weights
        # and the BigVGAN vocoder) from the mmaudio/ folder; the sidecar
        # records the encoder's file name, and the vocoder travels with
        # it.
        audio_vae_file = str((audio_entry or {}).get("audio_vae_file") or "v1-16.pth")
        try:
            audio_vae = init_mmaudio_vae().to(decode_device).bfloat16()
        except Exception as exc:
            send_cmd("error", gr.Error(f"The audio VAE required to decode this latent's soundtrack could not be loaded ({exc})."))
            return
        stored_audio_hash = str((audio_entry or {}).get("audio_vae_sha256") or "")
        if len(stored_audio_hash) > 0:
            audio_vae_pth = fl.locate_file(os.path.join("mmaudio", audio_vae_file), error_if_none=False)
            if audio_vae_pth and os.path.isfile(str(audio_vae_pth)) and latent_io.sha256_file(str(audio_vae_pth)) != stored_audio_hash:
                print("Latent decode identity warning: the audio VAE checkpoint on disk differs from the one used at save time.")

    # Defensive: Ovi latents are SDR today, but if a sidecar ever records
    # an HDR sample, decode it in VAE range (float) and save it as tagged
    # HDR10 instead of clamping to 8 bits.
    entry_is_hdr = bool(entry.get("is_hdr"))
    window_frames_list = []
    audio_waveform_chunks = []
    try:
        for idx, spec in enumerate(window_specs):
            if gen.get("abort", False):
                return
            window_no = int(spec["window_no"])
            latents = spec["latents"].to(device=decode_device, dtype=vae_dtype)
            # Tile only when the window's decoded canvas exceeds the tile
            # threshold (spatial tiling is a memory measure and its overlap
            # blending shifts the pixels, so it is used only when needed —
            # the same heuristic the generic decode path applies, scaled to
            # the 5B VAE's 16x spatial compression).
            tile_size = 256 if (latents.shape[-1] * 16 > 256 or latents.shape[-2] * 16 > 256) else 0
            videos = vae.decode([latents], tile_size) if entry_is_hdr else vae.decode_to_cpu_uint8([latents], tile_size)
            latents = None
            if len(videos) == 0 or videos[0] is None:
                raise ValueError(f"window {window_no} could not be decoded")
            frames = videos[0]
            videos = None
            # Re-apply the exact pixel trims of the original assembly so the
            # decoded windows re-assemble into the original video unchanged.
            head_trim = int(spec["head_trim"])
            tail_trim = int(spec["tail_trim"])
            if head_trim > 0 or tail_trim > 0:
                frames = frames[:, head_trim:max(head_trim, frames.shape[1] - tail_trim)]
            window_frames_list.append(frames)
            # The audio latent is a 20-channel step per audio position; the
            # vocoder decodes it straight to the entry's 16 kHz mono rate,
            # so the waveform needs no resampling (the generation decode is
            # the same call).
            if needs_audio and idx < len(audio_windows) and audio_vae is not None:
                a_latent = audio_windows[idx]["latents"]
                if a_latent.dim() == 3:
                    a_latent = a_latent[0]
                a_decoded = audio_vae.wrapped_decode(a_latent.to(device=decode_device, dtype=torch.bfloat16).unsqueeze(0))
                a_latent = None
                if a_decoded is None or a_decoded.numel() == 0:
                    raise ValueError(f"window {window_no} audio could not be decoded")
                audio_waveform_chunks.append(a_decoded.reshape(-1).float().cpu())
                a_decoded = None
    except Exception as exc:
        send_cmd("error", gr.Error(f"The saved latent could not be decoded: {exc}"))
        return
    finally:
        vae.model.to("cpu")
        if audio_vae is not None:
            audio_vae.to("cpu")
        del vae
        if audio_vae is not None:
            del audio_vae
    if len(window_frames_list) == 0:
        send_cmd("error", gr.Error("The saved latent does not contain any decodable window."))
        return
    frames = torch.cat(window_frames_list, dim=1) if len(window_frames_list) > 1 else window_frames_list[0]
    _save_ltx2_decoded_video(ctx, send_cmd, state, video_source, client_id, plugin_data, frames, audio_waveform_chunks, sample_rate, entry, audio_entry, fps, entry_is_hdr,
                             api_return_video_uint8, api_return_audio, api_suppress_metadata_images)


def edit_latent_job(ctx, send_cmd, state, video_source, client_id="", plugin_data=None):
    """Decode a saved pre-decode latent (Media Flow 'Latent Decode') back to pixels.

    The latent companion file (``*_latent.pt``) was written next to the media
    file when 'Save Latents' was enabled; this job re-decodes it with the same
    VAE and writes a new video next to the source.
    """
    gen = ctx.get_gen_info(state)
    if gen.get("abort", False):
        return
    api_options = plugin_data.get("api", {}) if isinstance(plugin_data, dict) and isinstance(plugin_data.get("api"), dict) else {}
    api_return_video_uint8, api_return_audio = get_api_output_options(plugin_data)
    api_suppress_metadata_images = bool(api_options.get("suppress_metadata_images"))
    latent_action = str(api_options.get("latent_action") or "decode").strip().lower()
    if latent_action != "decode":
        send_cmd("error", gr.Error(f"Unsupported latent action: {latent_action}. Latent Decode supports only 'decode'."))
        return

    latent_source = str(api_options.get("latent_source") or "")
    if len(latent_source) == 0:
        latent_source = latent_io.find_latent_file(video_source) or ""
    if len(latent_source) == 0 or not os.path.isfile(latent_source):
        send_cmd("error", gr.Error("No saved latent companion file was found for this media. Latent decoding only works on media generated with the 'Save Latents' option enabled."))
        return
    try:
        sidecar_obj = latent_io.load_latent_file(latent_source)
        entry = latent_io.latent_payload(sidecar_obj)
    except Exception as exc:
        send_cmd("error", gr.Error(f"Unable to read the latent companion file {os.path.basename(latent_source)}: {exc}"))
        return
    if entry is None:
        send_cmd("error", gr.Error(f"{os.path.basename(latent_source)} is not a WanGP latent companion file."))
        return
    # The latent decode reads the all-latent layout only (every kept frame
    # stored as latents): a sidecar in any other layout cannot be
    # faithfully decoded, so it is refused up front with the one generic
    # message instead of writing a subtly wrong video.
    if not latent_io.is_all_latent_entry(entry):
        send_cmd("error", gr.Error(latent_io.non_current_latent_message(f"{os.path.basename(latent_source)}")))
        return

    for warning in latent_io.identity_warnings(entry, {"app_version": ctx.WanGP_version, "model_type": "", "base_model_type": "", "vae_sha256": ""}):
        print(f"Latent decode identity warning: {warning}")
    # A flagged sidecar (its recorded length differs from the written
    # video's length) still decodes: say up front that the decoded video
    # will have the file's recorded length, not the neighboring video's.
    _mismatch = latent_io.sidecar_length_mismatch(entry)
    if _mismatch is not None:
        print(f"Latent decode: the file's recorded length ({_mismatch[0]} frames) differs from the video it was written for "
              f"({_mismatch[1]} frames); the decoded video will have the file's recorded length, not the neighboring video's.")

    model_type = str(entry.get("model_type") or "")
    model_def = ctx.get_model_def(model_type) if len(model_type) > 0 else None
    if model_def is None:
        send_cmd("error", gr.Error(f"The model '{model_type}' that produced this latent is not available in this build."))
        return

    window_specs = latent_io.entry_window_specs(entry)
    if not window_specs:
        send_cmd("error", gr.Error(f"{os.path.basename(latent_source)} does not contain any readable latent windows."))
        return
    if len(window_specs) > 1:
        print(f"Latent decode: reconstructing {len(window_specs)} windows from {os.path.basename(latent_source)}.")

    # LongCat Avatar carries the supplied guide waveform, not a generated
    # audio latent: its audio entry is marked waveform and is muxed directly
    # after the video VAE decode, without loading an audio VAE.
    audio_entry = latent_io.audio_latent_payload(sidecar_obj)
    audio_windows = latent_io.audio_window_specs(audio_entry) if audio_entry is not None else []
    audio_is_waveform = (
        _is_longcat_family(ctx, str(entry.get("base_model_type") or ""), model_def)
        and audio_entry is not None
        and str(audio_entry.get("audio_kind") or "") == "waveform"
    )

    if _is_h3_family(str(entry.get("base_model_type") or ""), model_def):
        _edit_latent_job_h3(ctx, send_cmd, state, video_source, client_id, plugin_data, sidecar_obj, entry, model_def, window_specs,
                            api_return_video_uint8, api_return_audio, api_suppress_metadata_images)
        return
    if _is_ltx2_family(str(entry.get("base_model_type") or ""), model_def):
        _edit_latent_job_ltx2(ctx, send_cmd, state, video_source, client_id, plugin_data, sidecar_obj, entry, model_def, window_specs,
                              api_return_video_uint8, api_return_audio, api_suppress_metadata_images)
        return
    if _is_magi_human_family(str(entry.get("base_model_type") or ""), model_def):
        _edit_latent_job_magi(ctx, send_cmd, state, video_source, client_id, plugin_data, sidecar_obj, entry, model_def, window_specs,
                              api_return_video_uint8, api_return_audio, api_suppress_metadata_images)
        return
    if _is_ovi_family(str(entry.get("base_model_type") or ""), model_def):
        _edit_latent_job_ovi(ctx, send_cmd, state, video_source, client_id, plugin_data, sidecar_obj, entry, model_def, window_specs,
                             api_return_video_uint8, api_return_audio, api_suppress_metadata_images)
        return

    # Resolve the VAE the same way the model loader does (the stored VAE name
    # takes precedence over the current model definition, so a latent keeps
    # decoding with the VAE that produced it).
    from models.wan.modules.vae import WanVAE
    from models.wan.modules.vae2_2 import Wan2_2_VAE
    vae_candidate = None
    vae_urls = model_def.get("VAE_URLs", None)
    if isinstance(vae_urls, str) and len(vae_urls) > 0:
        vae_candidate = vae_urls
    elif isinstance(vae_urls, list) and len(vae_urls) > 0:
        vae_urls = [u for u in vae_urls if str(u).endswith((".pt", ".pth", ".safetensors"))]
        vae_candidate = vae_urls[0] if len(vae_urls) > 0 else None
    if vae_candidate is None:
        vae_candidate = "Wan2.2_VAE.safetensors" if model_def.get("wan_5B_class", False) else "Wan2.1_VAE.safetensors"
    stored_vae_file = str(entry.get("vae_file") or "")
    if len(stored_vae_file) > 0 and os.path.basename(str(vae_candidate)) != stored_vae_file:
        vae_candidate = stored_vae_file
    # The 2.2 (5B) VAE is a 16x-spatial checkpoint and the 2.1 VAE is 8x, and
    # the two classes have different architectures: pick the class from the
    # checkpoint actually loaded (its recorded name) so a latent keeps decoding
    # with the VAE that produced it, even if the current model definition no
    # longer matches it; the model definition is the fallback for custom VAE
    # names that do not identify their generation. LongCat rides this path
    # too: its sidecar stores the loop's normalized latents (the Wan family
    # convention, the same Wan 2.1 VAE), so the wrapper's built-in
    # latents_mean/latents_std rescale is the exact inverse of the writer's
    # denormalize and no separate family branch is needed.

    vae_basename = os.path.basename(str(vae_candidate)).lower()
    if "2.2" in vae_basename:
        vae_class = Wan2_2_VAE
    elif "2.1" in vae_basename:
        vae_class = WanVAE
    else:
        vae_class = Wan2_2_VAE if model_def.get("wan_5B_class", False) else WanVAE
    vae_scale = 16 if vae_class is Wan2_2_VAE else 8
    vae_pth = fl.locate_file(vae_candidate, error_if_none=False)
    if not os.path.isfile(vae_pth):
        send_cmd("error", gr.Error(f"The VAE checkpoint required for this latent is missing: {os.path.basename(str(vae_candidate))}"))
        return
    stored_vae_hash = str(entry.get("vae_sha256") or "")
    if len(stored_vae_hash) > 0:
        current_vae_hash = latent_io.sha256_file(vae_pth)
        if current_vae_hash != stored_vae_hash:
            print("Latent decode identity warning: the VAE checkpoint on disk differs from the one used at save time.")

    # The sidecar records the dtype the VAE ran with at generation; decode
    # with the same dtype (decoding with a different precision than the
    # generation changes the decoded pixels slightly). The server config is
    # the fallback for sidecars that predate the field.
    _recorded_dtype = _DTYPE_MAP.get(str(entry.get("vae_dtype") or ""))
    vae_dtype = _recorded_dtype if _recorded_dtype is not None else (
        torch.float16 if str(ctx.server_config.get("vae_precision", "16")) == "16" else torch.float)
    vae = vae_class(vae_pth=vae_pth, dtype=vae_dtype, device="cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae.device = device
    vae.model.to(device)
    # Defensive: Wan/LongCat latents are SDR today, but if a sidecar ever
    # records an HDR sample, decode it in VAE range (float) and save it as
    # tagged HDR10 instead of clamping to 8 bits.
    entry_is_hdr = bool(entry.get("is_hdr"))
    window_frames_list = []
    try:
        for spec in window_specs:
            latents = spec["latents"].to(device=device, dtype=vae_dtype)
            # Tile only when the window's decoded canvas exceeds the tile
            # threshold (spatial tiling is a memory measure and its overlap
            # blending shifts the pixels, so it is used only when needed).
            # The threshold is in pixel space, so it scales with the VAE's
            # spatial compression (8x for the 2.1 VAE, 16x for the 2.2 / 5B VAE).
            tile_size = 256 if (latents.shape[-1] * vae_scale > 256 or latents.shape[-2] * vae_scale > 256) else 0
            videos = vae.decode([latents], tile_size) if entry_is_hdr else vae.decode_to_cpu_uint8([latents], tile_size)
            latents = None
            if len(videos) == 0 or videos[0] is None:
                raise ValueError(f"window {spec['window_no']} could not be decoded")
            frames = videos[0]
            videos = None
            # Re-apply the exact pixel trims of the original assembly so the
            # decoded windows re-assemble into the original video unchanged.
            head_trim = int(spec["head_trim"])
            tail_trim = int(spec["tail_trim"])
            if head_trim > 0 or tail_trim > 0:
                frames = frames[:, head_trim:max(head_trim, frames.shape[1] - tail_trim)]
            window_frames_list.append(frames)
    except Exception as exc:
        send_cmd("error", gr.Error(f"The saved latent could not be decoded: {exc}"))
        return
    finally:
        vae.model.to("cpu")
        del vae
    if len(window_frames_list) == 0:
        send_cmd("error", gr.Error("The saved latent does not contain any decodable window."))
        return
    frames = torch.cat(window_frames_list, dim=1) if len(window_frames_list) > 1 else window_frames_list[0]
    fps = float(entry.get("fps") or 0) or float(model_def.get("fps") or 24)

    if audio_is_waveform and audio_windows:
        audio_chunks = [spec["latents"] for spec in audio_windows]
        _save_ltx2_decoded_video(
            ctx, send_cmd, state, video_source, client_id, plugin_data,
            frames, audio_chunks, int(audio_entry.get("sample_rate") or 0),
            entry, audio_entry, fps, bool(entry_is_hdr),
            api_return_video_uint8, api_return_audio, api_suppress_metadata_images,
        )
        return

    source_dir = os.path.dirname(str(video_source or ""))
    if len(source_dir) == 0:
        source_dir = str(ctx.save_path)
    source_stem = os.path.splitext(os.path.basename(str(video_source or "")))[0]
    if len(source_stem) == 0:
        source_stem = "latent_decode"
    container = str(ctx.server_config.get("video_container", "mp4")).lstrip(".")
    codec_type = str(ctx.server_config.get("video_output_codec", "libx264_8"))
    new_video_path = ctx.get_available_filename(source_dir, f"{source_stem}_latent_decode", force_extension=f".{container}")
    if entry_is_hdr:
        # Tagged 10-bit HEVC HDR10 file, like the generation flow: the decoded
        # VAE-range floats go straight into the HDR pipe without clamping.
        save_hdr_video(tensor=frames, save_file=new_video_path, fps=fps, codec_type=ctx.server_config.get("hdr_video_crf", 8), container=container)
    else:
        save_video(tensor=frames, save_file=new_video_path, fps=fps, codec_type=codec_type, container=container, nrow=1, normalize=False, value_range=(0, 255))
    print(f"Latent decoded video saved to Path: {new_video_path}")

    configs = {"type": ctx.get_model_record("Latent Decode"), "prompt": str(entry.get("prompt") or "")}
    with ctx.lock:
        gen["file_list"].append(new_video_path)
        gen["file_settings_list"].append(configs)
    if not api_suppress_metadata_images:
        from shared.utils.video_metadata import save_video_metadata
        save_video_metadata(new_video_path, configs, None, allow_inplace_update=True, verbose_level=ctx.verbose_level)
    notifications.record_generation(ctx.server_config, gen, new_video_path, configs)
    if api_return_video_uint8 or api_return_audio:
        store_api_output_artifact(gen, client_id, new_video_path, "video", frames, None, None, fps)
    gen["last_was_audio"] = False
    send_cmd("output")
    ctx.clear_status(state)


def validate_latent_decode(inputs, api_options=None):
    """Validate a *Latent Decode* job's inputs (moved from ``wgp``'s
    ``validate_task``); returns the error message, or "" when the job is
    runnable. ``api_options`` is the task's ``_api`` dictionary when the job
    comes through the API: ``latent_source`` can name a companion file that is
    not next to ``video_source``, and ``latent_action`` must be ``decode``."""
    video_source = inputs.get("video_source")
    if not media_source_exists(video_source):
        return "Selected video or image file is missing"
    if not has_video_file_extension(video_source):
        return "Latent decoding is only available with Videos"
    api_options = api_options if isinstance(api_options, dict) else {}
    latent_action = str(api_options.get("latent_action") or "decode").strip().lower()
    if latent_action != "decode":
        return f"Unsupported latent action: {latent_action}. Latent Decode supports only 'decode'."
    latent_source = str(api_options.get("latent_source") or "").strip()
    if len(latent_source) == 0:
        latent_source = latent_io.find_latent_file(video_source) or ""
    if len(latent_source) == 0 or not os.path.isfile(latent_source):
        return "No saved latent companion file was found next to this video. Latent decoding only works on media generated with the 'Save Latents' option enabled."
    return ""


def compute_fit_canvas(model_def, server_config, outpainting_dims):
    """The job's fit_canvas / fit_crop pair (moved from ``wgp``'s
    ``generate_media``): *lock resolutions* models force the canvas fit,
    and an outpainting job never fits (its canvas is the outpainting box)."""
    fit_canvas = 2 if model_def.get("lock_resolutions", False) else server_config.get("fit_canvas", 0)
    fit_crop = fit_canvas == 2
    if fit_crop and outpainting_dims is not None:
        fit_crop = False
        fit_canvas = 0
    return fit_canvas, fit_canvas == 2


# ---------------------------------------------------------------------------
# generate_media integration: the branch head-window plan and the per-window
# latent sidecar write, moved out of wgp.generate_media
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowPlan:
    """The default-window plan inputs the branch head-window reshaping
    reads (injected from ``wgp.generate_media``): the window-size budget,
    the reuse/overlap defaults, the frame-count rounding knobs, whether
    the family supports sliding windows and the model definition's plan
    options (the closure pair of the Case B reshaping captured them as
    free variables in ``wgp``)."""
    sliding_window_size: int
    default_reuse_frames: int
    frames_minimum: int
    frames_steps: int
    frames_offset: int
    sliding_window_defaults: dict
    any_sliding_window: bool
    model_def: dict


def plan_branch_head_window(ctx, *, branch_latent_info, branch_prefix, branch_decode,
                            branch_carried, prefix_error, decode_reason, all_latent_job,
                            base_model_type, scheduler_active, seed, prompt, prompts,
                            video_length, current_video_length, video_source,
                            video_continuation_frames,
                            sliding_window_discard_last_frames, sliding_window,
                            frame_scheduler, scheduled_windows_template,
                            default_windows_template, window_plan, image_start=None) -> dict:
    """The branch job's determinism + head-window plan, moved out of
    ``wgp.generate_media``.

    The seed and the prompt are prefilled from the sidecar (only when the
    fields are empty / random) so the branch reuses the source job's
    conditioning, and the first window is reshaped into the branch head
    window: Case A (the head window is [the frozen prefix | the new
    latents that complete the containing window]) or Case B (the standard
    first window keeps its geometry; its overlap becomes the frozen
    prefix's decoded length). ``Gate 1`` refuses a latent-writing branch
    job whose kept region genuinely cannot come from the latent file, and
    the one-line plan receipt says what the job will produce.

    The templates and the scheduler are mutated in place (and returned);
    ``branch_prefix`` is returned (it is None when a reshaping rejects
    the prefix for this run); ``refusal`` carries the Gate-1 message
    (``wgp`` raises it as ``gr.Error``). ``video_continuation_frames`` is
    the kept length of a classic video continuation (``wgp`` computes it:
    its estimator is a ``wgp`` function, and a shared module must not
    import ``wgp``).
    """
    refusal = None
    _is_ltx2 = _is_ltx2_family(base_model_type, window_plan.model_def)
    if image_start is not None and (branch_prefix is not None or branch_decode is not None):
        refusal = ("From latent: a Start Image cannot be used on a branch: frame 0 is "
                   "the kept run's own start image or decoded frame. Run the job without "
                   "the Start Image, or without the latent file.")
    if branch_prefix is not None and branch_latent_info is not None:
        _prefill_seed = int(branch_latent_info.get("prefill_seed") or 0)
        if seed is None and _prefill_seed > 0:
            seed = _prefill_seed
            print(f"From latent: the seed is prefilled from the source job ({seed}).")
        _prefill_prompt = str(branch_latent_info.get("prefill_prompt") or "").strip()
        if len(str(prompt or "").strip()) == 0 and len(_prefill_prompt) > 0:
            prompt = _prefill_prompt
            if scheduler_active:
                if len(scheduled_windows_template) > 0:
                    scheduled_windows_template[0]["prompt"] = _prefill_prompt
                    frame_scheduler["prompts"] = [w.get("prompt", "") for w in scheduled_windows_template]
            else:
                prompts = [_prefill_prompt]
        _head_discard = int(sliding_window_discard_last_frames) if sliding_window else 0
        _prefix_latent_count = int(branch_prefix["prefix_latents"].shape[1])
        # The sidecar's temporal layout: the frozen prefix decodes to
        # 1 + stride * (P - 1) frames (4/1 for Wan/LongCat, 8/1 for LTX2).
        _branch_stride = int((branch_latent_info.get("entry") or {}).get("latent_stride") or 4)
        # The user's requested new frames (the scheduler replaced video_length
        # with its own predicted total, so the request is read back from it).
        _request = int(frame_scheduler.get("requested_total_frames") or current_video_length or video_length or 0) if scheduler_active else int(current_video_length or video_length or 0)
        # The frame the cut stands on: the pixel-rule window-end plan hands one frame of the
        # request to the cut, so the total is one frame shorter - the length a classic video
        # continuation reaches. A cut inside the window spends nothing and reports 0.
        _request = max(0, _request - int(branch_prefix.get("shared_cut_frame") or 0))
        if not branch_prefix["cut_at_window_end"]:
            # Case A: the head window is [the frozen prefix | the new
            # latents that complete the containing window]; its frame
            # count is fixed by the cut and the later windows keep the
            # standard shape (the remaining ones make up the request).
            _head_window = {
                "prompt": "",
                "output_frames": int(branch_prefix["head_output"] or 1),
                "overlap_frames": int(branch_prefix["assembly_overlap"]),
                "discard_last_frames": _head_discard,
                "trim_last_frames": int(branch_prefix["head_trim_new"]),
                "frame_num": int(branch_prefix["head_frame_num"]),
                "new_shot": False,
                "requested_output_frames": _request,
            }
            if scheduler_active:
                if len(scheduled_windows_template) == 0:
                    branch_prefix = None
                else:
                    _w0 = dict(scheduled_windows_template[0])
                    _w0.update({
                        "output_frames": int(branch_prefix["head_output"] or 1),
                        "overlap_frames": int(branch_prefix["assembly_overlap"]),
                        "discard_last_frames": _head_discard,
                        "trim_last_frames": int(branch_prefix["head_trim_new"]),
                        "frame_num": int(branch_prefix["head_frame_num"]),
                        "new_shot": False,
                        "requested_output_frames": _request,
                    })
                    scheduled_windows_template[0] = _w0
                    # The request is the new segment after the kept region
                    # (the classic continuation's reading of the frame
                    # count): the head window's new frames consume the first
                    # part of it, the remaining windows make up the rest,
                    # and the kept region is on top of the request (zero
                    # collapses the plan to the head window alone).
                    _remaining = max(0, int(_request) - int(_w0["output_frames"]))
                    if _remaining <= 0:
                        scheduled_windows_template = [_w0]
                    else:
                        _sub = build_default_window_plan(
                            total_frames=_remaining,
                            window_size=window_plan.sliding_window_size,
                            default_overlap=window_plan.default_reuse_frames,
                            discard_last_frames=sliding_window_discard_last_frames,
                            minimum=window_plan.frames_minimum,
                            step=window_plan.frames_steps,
                            frame_offset=window_plan.frames_offset,
                            overlap_offset=window_plan.sliding_window_defaults.get("overlap_offset", 1),
                            max_overlap=window_plan.sliding_window_defaults.get("overlap_max"),
                            first_window_overlap=window_plan.default_reuse_frames,
                            first_window_available_overlap=None,
                            initial_shared_frames=0,
                            preserve_exact_output_frames=window_plan.model_def.get("image_end_frame_position", False),
                            output_frame_policy=window_plan.model_def.get("frame_scheduler_output_policy"),
                        )
                        scheduled_windows_template = [_w0] + _sub
                    frame_scheduler["predicted_total_frames"] = int(branch_prefix["kept_frames"]) + sum(int(w.get("output_frames") or 0) for w in scheduled_windows_template)
                    print(f"From latent: the window containing the cut contributes {int(_w0['output_frames'])} new frames of the requested {_request}; the remaining {max(0, len(scheduled_windows_template) - 1)} window(s) make up the rest (the kept {int(branch_prefix['kept_frames'])} frames are on top).")
            elif window_plan.any_sliding_window:
                # The request is the new segment after the kept region
                # (the classic continuation's reading of the frame count):
                # the head window's new frames consume the first part of
                # it, the remaining windows make up the rest, and the kept
                # region is on top of the request (zero collapses the plan
                # to the head window alone).
                _remaining = max(0, int(_request) - int(_head_window["output_frames"]))
                if _remaining <= 0:
                    default_windows_template = [_head_window]
                    print(f"From latent: the window containing the cut covers the whole request ({int(_request)} new frames) after the {int(branch_prefix['kept_frames'])} kept frames; no further windows.")
                else:
                    _sub = build_default_window_plan(
                        total_frames=_remaining,
                        window_size=window_plan.sliding_window_size,
                        default_overlap=window_plan.default_reuse_frames,
                        discard_last_frames=sliding_window_discard_last_frames,
                        minimum=window_plan.frames_minimum,
                        step=window_plan.frames_steps,
                        frame_offset=window_plan.frames_offset,
                        overlap_offset=window_plan.sliding_window_defaults.get("overlap_offset", 1),
                        max_overlap=window_plan.sliding_window_defaults.get("overlap_max"),
                        first_window_overlap=window_plan.default_reuse_frames,
                        first_window_available_overlap=None,
                        initial_shared_frames=0,
                        preserve_exact_output_frames=window_plan.model_def.get("image_end_frame_position", False),
                        output_frame_policy=window_plan.model_def.get("frame_scheduler_output_policy"),
                    )
                    default_windows_template = [_head_window] + _sub
                    print(f"From latent: the window containing the cut contributes {int(_head_window['output_frames'])} new frames of the requested {_request}; the remaining {len(_sub)} window(s) make up the rest (the kept {int(branch_prefix['kept_frames'])} frames are on top).")
            else:
                default_windows_template = [_head_window]
            default_windows = [dict(window) for window in default_windows_template]
            if not scheduler_active:
                sliding_window = len(default_windows) > 1 or default_windows[0]["overlap_frames"] > 0
        else:
            # Case B: the cut sits at the containing window's committed end, so the head window is
            # fresh and its frozen head is the kept run's tail (the pixel rule) or the kept run
            # itself (the full freeze). With head geometry from the plan the window is that overlap
            # plus the request; without it the standard first window keeps its geometry and its new
            # share is what its budget still leaves. Either way the tail windows make up the rest.
            def _branch_case_b_window(w, discard, grow=False):
                _w = dict(w)
                _w["overlap_frames"] = int(branch_prefix["assembly_overlap"])
                _w["discard_last_frames"] = discard if not window_plan.any_sliding_window else int(_w.get("discard_last_frames") or 0)
                if branch_prefix.get("head_frame_num"):
                    # The plan's head geometry survived (the pixel rule): the
                    # frozen overlap plus the request, the overshoot trimmed.
                    _w["frame_num"] = int(branch_prefix["head_frame_num"])
                    _w["output_frames"] = max(1, int(branch_prefix.get("head_output") or 0))
                    _w["trim_last_frames"] = int(branch_prefix.get("head_trim_new") or 0)
                elif grow and _branch_stride > 0 and not _is_h3_family(base_model_type, window_plan.model_def):
                    # One window is the whole output here (no sliding window, no scheduler), so the
                    # window grows: the frozen head plus the new latents on the same grid, the
                    # rounding overshoot trimmed. The request is not charged against the head's share.
                    _new_latents = max(1, -(-(_request + int(_w["discard_last_frames"])) // _branch_stride))
                    _w["frame_num"] = int(_w["overlap_frames"]) + _branch_stride * _new_latents
                    _w["trim_last_frames"] = max(0, int(_w["frame_num"]) - int(_w["overlap_frames"])
                                                 - int(_w["discard_last_frames"]) - _request)
                    _w["output_frames"] = max(1, int(_w["frame_num"]) - int(_w["overlap_frames"])
                                              - int(_w["discard_last_frames"]) - int(_w["trim_last_frames"]))
                    print(f"From latent: the frozen prefix of {int(_w['overlap_frames'])} frames and the requested {_request} new frames fit one window: the first window becomes {int(_w['frame_num'])} frames"
                          + (f", {int(_w['trim_last_frames'])} of them trimmed to land on the request." if int(_w["trim_last_frames"]) else "."))
                else:
                    _sliver = (int(_w.get("frame_num") or 0) - int(_w["overlap_frames"])
                               - int(_w["discard_last_frames"]))
                    _w["output_frames"] = max(1, _sliver)
                    if _sliver < int(window_plan.frames_minimum or 0):
                        # The frozen prefix already fills the window, so the head window can only contribute its
                        # minimum new block; say so rather than let a handful of frames read as the request.
                        print(f"From latent: the frozen prefix already fills the first window, so it contributes {int(_w['output_frames'])} new frame(s) of the requested {_request}; the following window(s) make up the rest (the kept {int(branch_prefix['kept_frames'])} frames are on top).")
                _w["new_shot"] = False
                return _w
            def _branch_case_b_tail(w0):
                _remaining = max(0, int(_request) - int(w0["output_frames"]))
                if _remaining <= 0:
                    return []
                return build_default_window_plan(
                    total_frames=_remaining,
                    window_size=window_plan.sliding_window_size,
                    default_overlap=window_plan.default_reuse_frames,
                    discard_last_frames=sliding_window_discard_last_frames,
                    minimum=window_plan.frames_minimum,
                    step=window_plan.frames_steps,
                    frame_offset=window_plan.frames_offset,
                    overlap_offset=window_plan.sliding_window_defaults.get("overlap_offset", 1),
                    max_overlap=window_plan.sliding_window_defaults.get("overlap_max"),
                    first_window_overlap=window_plan.default_reuse_frames,
                    first_window_available_overlap=None,
                    initial_shared_frames=0,
                    preserve_exact_output_frames=window_plan.model_def.get("image_end_frame_position", False),
                    output_frame_policy=window_plan.model_def.get("frame_scheduler_output_policy"),
                )
            _case_b_ok = True
            if _is_h3_family(base_model_type, window_plan.model_def):
                # The piecewise 5/17 H3 layout decodes the kept run to
                # 17k + 5 frames, not a linear stride/offset length; the
                # capped window decodes to its target length, which the
                # fit check already folded into guide_frames.
                _prefix_decoded_frames = int(branch_prefix["guide_frames"])
            else:
                _prefix_decoded_frames = 1 + _branch_stride * (_prefix_latent_count - 1)
            if scheduler_active:
                if len(scheduled_windows_template) == 0 or int(scheduled_windows_template[0].get("frame_num") or 0) < _prefix_decoded_frames:
                    _case_b_ok = False
                else:
                    scheduled_windows_template[0] = _branch_case_b_window(scheduled_windows_template[0], _head_discard)
                    scheduled_windows_template = [scheduled_windows_template[0]] + _branch_case_b_tail(scheduled_windows_template[0])
                    frame_scheduler["predicted_total_frames"] = int(branch_prefix["kept_frames"]) + sum(int(w.get("output_frames") or 0) for w in scheduled_windows_template)
            elif window_plan.any_sliding_window:
                if len(default_windows_template) == 0 or int(default_windows_template[0].get("frame_num") or 0) < _prefix_decoded_frames:
                    _case_b_ok = False
                else:
                    default_windows_template[0] = _branch_case_b_window(default_windows_template[0], _head_discard)
                    default_windows_template = [default_windows_template[0]] + _branch_case_b_tail(default_windows_template[0])
            else:
                if len(default_windows_template) == 0 or int(default_windows_template[0].get("frame_num") or 0) < _prefix_decoded_frames:
                    _case_b_ok = False
                else:
                    # No sliding window and no scheduler: this job writes one window as one video, so the
                    # head window grows to hold the frozen run plus the whole request.
                    default_windows_template = [_branch_case_b_window(default_windows_template[0], _head_discard, grow=True)]
            if not _case_b_ok:
                branch_prefix = None
                print("From latent: the first window is too small to hold the carried prefix, so it uses a fresh encode for this run (the pre-cut part of the output video is rebuilt from the kept windows of the source latent file).")
            else:
                if str(branch_prefix.get("head_mode") or "") != "pixel_rule":
                    if _is_ltx2:
                        # LTX2 has no full-freeze path: the request still plans a
                        # legacy prefix, but the LTX2 engine decodes it into the
                        # head window's guide instead of carrying it verbatim.
                        print(f"From latent: LTX2 has no full-freeze path; the first {_prefix_latent_count} latents are decoded into the first window's guide, not carried verbatim; the new branch is generated after the cut.")
                    else:
                        # The full freeze copies the kept latents into the head window
                        # verbatim; the pixel rule rebuilds them from the decoded guide
                        # frames, so it has nothing carried unchanged to announce.
                        print(f"From latent: the first {_prefix_latent_count} latents of the first window keep the values of the source latent file unchanged, the branch point being the committed end of the contained window.")
            default_windows = [dict(window) for window in default_windows_template]
            if not scheduler_active:
                sliding_window = len(default_windows) > 1 or default_windows[0]["overlap_frames"] > 0
    # Gate 1 is the safety net here: wgp refuses an undecodable kept region before the model
    # loads, so this only fires when a rejected prefix lands on such a region.
    if all_latent_job and branch_carried is not None and branch_prefix is None and branch_decode is None:
        _refusal_reason = str(prefix_error or "").strip() or str(decode_reason or "").strip() or "the branch cannot use the kept region of the source latent file"
        _option = ", or run the job without the latent file" if (branch_latent_info or {}).get("video_present", True) else ""
        refusal = f"From latent: {_refusal_reason} The kept region cannot be reproduced from the latent file with this job's settings, so the branch is refused; change the setting{_option}."
    # The plan receipt: what this job will produce, in one line. Printed
    # only for jobs with a kept prefix (continuation and branch):
    # "From latent:" when the kept region comes from the sidecar,
    # "From video:" when it comes from the source video (including the
    # latent-file fallback, whose reason the line above announced). The
    # final length is the kept prefix plus the new frames the windows
    # generate (the plan's output totals).
    if video_source is not None or branch_prefix is not None or branch_decode is not None:
        if branch_prefix is not None:
            _plan_prefix = "From latent"
            _plan_kept = int(branch_prefix["kept_frames"])
            _plan_mode = str(branch_prefix.get("head_mode") or "full_freeze")
            if _is_ltx2 and _plan_mode != "pixel_rule":
                _plan_kept_part = f"kept {_plan_kept} (LTX2 decoded guide, not verbatim)"
            else:
                _plan_kept_part = f"kept {_plan_kept} ({'pixel rule' if _plan_mode == 'pixel_rule' else 'verbatim'})"
        elif branch_decode is not None:
            _plan_prefix = "From latent"
            _plan_kept = int(branch_decode[1])
            _plan_kept_part = f"kept {_plan_kept} (from the latent file)"
        else:
            _plan_prefix = "From video"
            _plan_kept = int(video_continuation_frames)
            _plan_kept_part = f"{_plan_kept} source"
        _plan_windows = scheduled_windows_template if scheduler_active else default_windows_template
        _plan_new = sum(int(w.get("output_frames") or 0) for w in _plan_windows)
        _plan_units = "window" if len(_plan_windows) == 1 else "windows"
        _plan_history = int(_plan_windows[0].get("overlap_frames") or 0) if len(_plan_windows) > 0 else 0
        # The frames the first window reads again as its history; one of them carries no
        # motion at all, which is what the Continuation Overlap setting lifts.
        _plan_history_part = "" if _plan_history <= 0 else (
            f", carrying {_plan_history} frame{'s' if _plan_history != 1 else ''} of history into the first window")
        print(f"{_plan_prefix}: plan: {_plan_kept_part} + {_plan_new} new in {len(_plan_windows)} {_plan_units} = {_plan_kept + _plan_new} frames{_plan_history_part}")
    return {
        "seed": seed,
        "prompt": prompt,
        "prompts": prompts,
        "default_windows_template": default_windows_template,
        "scheduled_windows_template": scheduled_windows_template,
        "frame_scheduler": frame_scheduler,
        "branch_prefix": branch_prefix,
        "sliding_window": sliding_window,
        "refusal": refusal,
    }


class LatentWindowRecorder:
    """The per-window latent sidecar write, moved out of
    ``wgp.generate_media``.

    The latent companion file is always written to disk (it is the
    handoff for Latent Decode) but never echoed in API responses, so it
    is kept out of the side-files dict. The all-latent sidecar is
    rebuilt from the accumulated window blocks after every window, so it
    is always decodable even mid-run; it is the file every latent-writing
    job produces. The branch state and the model identity are fixed for
    the job (the constructor — ``wgp`` builds the recorder once before
    the window loop); the per-window values ride in with each
    :meth:`on_window` call.
    """

    def __init__(self, ctx, *, branch_prefix=None, branch_decode=None,
                 branch_carried=None, model_def, model_type, base_model_type,
                 fake_start_image=False, branch_cut_video_block=None,
                 branch_cut_audio_block=None):
        self._ctx = ctx
        self._branch_prefix = branch_prefix
        self._branch_decode = branch_decode
        self._branch_carried = branch_carried
        self._model_def = model_def
        self._model_type = str(model_type or "")
        self._base_model_type = str(base_model_type or "")
        self._fake_start_image = bool(fake_start_image)
        # The accepted branch's cut block: the containing window's kept run capped at the cut,
        # inserted ahead of the head window. Every shape whose head window does not contain the
        # kept region carries one (H3's frozen or anchor head, and the pixel rule); else None.
        self._branch_cut_video_block = branch_cut_video_block
        self._branch_cut_audio_block = branch_cut_audio_block
        # The head mode this job records on the entry, decided once when its head window is first
        # written and carried by every later rebuild of the file.
        self._branch_entry_head_mode = None

    def on_window(self, latent_file_obj, side_files, media_path, window_no, *,
                  sliding_window, latent_windows, latent_audio_windows,
                  reuse_frames, post_decode_pre_trim, trim_first_frames,
                  source_video_overlap_frames_count, discard_last_frames,
                  automatic_trim_last_frames, window_prefix_is_image,
                  sample_is_hdr, image_start_tensor, written_frame_count,
                  branch_audio_join_seconds=0.0):
        """Rebuild and write the window's latent companion file (the block
        moved verbatim from the end of ``wgp.generate_media``'s window
        loop). ``side_files`` is mutated in place: the latent suffix is
        popped out of it (when the pipeline wrote a classic sidecar)
        before the other side files are written by ``wgp``.
        ``branch_audio_join_seconds`` is the ``source_audio_duration`` the
        window's mux was handed; it commits the kept region's audio run to
        the position that mux joined at, and is only used by
        the job's head window."""
        latent_side_bytes = None
        if latent_file_obj is not None:
            latent_entry = latent_file_obj.get(latent_io.LATENT_FORMAT_ID)
            latent_audio_entry = latent_file_obj.get(latent_io.LATENT_FORMAT_ID_AUDIO)
            if latent_entry is not None:
                # The all-latent writer: the sidecar is the sole
                # content source of the video, so every latent-writing
                # job writes the all-latent file. That is a fresh job
                # (no source video; an i2v start image is inside the
                # first window's latents, not an external prefix) or a
                # branch job — the latter whether its prefix was
                # accepted (the kept latents are carried) or rejected
                # with a kept-region decode (branch_decode set: the
                # head window is a fresh encode over the decoded
                # prefix, recorded like any i2v head, and the cut
                # window's kept portion rides in the accumulator as
                # its own stand-alone block, so the sidecar's
                # committed total matches the written video and the
                # file stays self-contained). A branch whose kept
                # region cannot come from the latents is refused
                # before generation (Gate 1), so it never reaches this
                # decision (with Save Latents on, a continuation is
                # turned into a branch before this point).
                # ``splices_exact_image`` is the only family
                # difference: True for LTX2 (the exact start image is
                # spliced into frame 0 and embedded) and False for
                # Wan / Ovi / LongCat / MiniMax H3 / Magi Human (the decoded
                # latent frame is kept, no image block).
                _all_latent_splices = _is_ltx2_family(str(self._base_model_type or ""), self._model_def)
                # The i2v start image is embedded, the trims are
                # recorded per window, and the committed length
                # is validated against the written video. A
                # branch whose prefix this run rejected
                # (branch_prefix None) propagates the source
                # sidecar's embedded start image the same way
                # an accepted branch does: its kept region's
                # fresh decode spliced the image into frame 0
                # of the written video, so the new sidecar
                # embeds the block for the decode to splice
                # back in (the block only exists on LTX2
                # i2v-derived sidecars — None for every other
                # family, where the writer ignores it).
                _branch_carried_image = None
                if self._branch_prefix is None and self._branch_decode is not None:
                    _branch_carried_image = (self._branch_carried or {}).get("i2v_image")
                    if not (isinstance(_branch_carried_image, dict)
                            and str(_branch_carried_image.get("kind")) == "image_png"
                            and isinstance(_branch_carried_image.get("data"), (bytes, bytearray))
                            and len(_branch_carried_image["data"]) > 0):
                        _branch_carried_image = None
                    else:
                        _branch_carried_image = {"kind": "image_png", "data": bytes(_branch_carried_image["data"])}
                # The sidecar's canvas: the generation's out_width/out_height
                # are not in scope in this block (the post-processing paths
                # rewrite them), so derive the canvas from the latent grid the
                # entry carries and the family's spatial factor (8 for the
                # Wan-VAE families, 16 for the 5B Wan 2.2 VAE families
                # including Ovi, MiniMax H3 and Magi Human, 32 for LTX2 — the
                # _BRANCH_PREFIX_LAYOUTS table, with the family predicate as
                # the fallback for a sidecar whose base type is not in it).
                _latent_layout = _BRANCH_PREFIX_LAYOUTS.get(str(self._base_model_type or ""))
                if _latent_layout is not None:
                    _latent_canvas_factor = int(_latent_layout[2])
                elif _is_magi_human_family(str(self._base_model_type or ""), self._model_def):
                    # The Turbo VAED's spatial compression, for a Magi sidecar
                    # whose base type is not in the prefix table.
                    _latent_canvas_factor = 16
                else:
                    _latent_canvas_factor = 0
                _latent_shape = [int(u) for u in (latent_entry.get("shape") or [])]
                if len(_latent_shape) < 4:
                    _latent_shape = list(latent_io.payload_latents(latent_entry).shape)
                _latent_grid_ok = len(_latent_shape) >= 4 and _latent_canvas_factor > 0
                _latent_width = int(_latent_shape[-1] * _latent_canvas_factor) if _latent_grid_ok else 0
                _latent_height = int(_latent_shape[-2] * _latent_canvas_factor) if _latent_grid_ok else 0
                if window_no == 1 and self._branch_prefix is not None and self._branch_entry_head_mode is None:
                    # The entry-level mirror of the head mode: read from the
                    # branch plan (the window's own latents say nothing about
                    # the rule it was cut under).
                    self._branch_entry_head_mode = _recorded_branch_head_mode(self._branch_prefix)
                latent_side_bytes = _all_latent_sidecar(self._ctx,
                    latent_entry, latent_audio_entry, window_no, latent_windows, latent_audio_windows,
                    branch_prefix=self._branch_prefix,
                    branch_carried_image=_branch_carried_image,
                    sliding_window=sliding_window,
                    reuse_frames=reuse_frames,
                    post_decode_pre_trim=post_decode_pre_trim,
                    trim_first_frames=trim_first_frames,
                    source_video_overlap_frames_count=source_video_overlap_frames_count,
                    discard_last_frames=discard_last_frames,
                    automatic_trim_last_frames=automatic_trim_last_frames,
                    window_prefix_is_image=window_prefix_is_image,
                    fake_start_image=self._fake_start_image,
                    sample_is_hdr=sample_is_hdr,
                    image_start_tensor=image_start_tensor,
                    written_frame_count=written_frame_count,
                    model_def=self._model_def,
                    model_type=self._model_type,
                    base_model_type=self._base_model_type,
                    width=_latent_width,
                    height=_latent_height,
                    splices_exact_image=_all_latent_splices,
                    branch_cut_video_block=self._branch_cut_video_block,
                    branch_cut_audio_block=self._branch_cut_audio_block,
                    branch_entry_head_mode=self._branch_entry_head_mode,
                    branch_audio_join_seconds=branch_audio_join_seconds)
        else:
            latent_side_bytes = side_files.pop(latent_io.LATENT_SIDECAR_SUFFIX, None) if isinstance(side_files, dict) else None
        if latent_side_bytes is not None:
            latent_io.write_latent_file_bytes(latent_io.latent_sidecar_path(media_path), latent_side_bytes)
            print(f"Latent file saved to Path: {os.path.abspath(latent_io.latent_sidecar_path(media_path))}", flush=True)
