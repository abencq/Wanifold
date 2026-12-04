# WanGP Settings

WanGP generation settings are JSON-serializable values consumed by `wgp.py` and by the Python API in `shared/api.py`.

Topics: [model selection](#model-selection), [prompts](#prompt-settings), [output dimensions and duration](#output-shape), [sampling](#core-sampling), [guidance](#guidance), [image and video inputs](#image-and-video-inputs), [audio inputs](#audio-inputs), [acceleration and caching](#acceleration-and-cache), [audio post-processing](#post-processing-audio), [advanced sampling](#advanced-sampling), [sliding windows](#sliding-window), [LoRAs](#loras), and [flag settings](#flag-settings).

The baseline schema lives in `models/_settings.json`. Model defaults in `defaults/*.json` and `finetunes/*.json` override those values, then handler code can update or hide settings according to the selected model definition. In practice, an exported settings file is the safest template for a specific model.

## Model Selection

| Setting | Type | Meaning |
| --- | --- | --- |
| `model_type` | string | Model definition id, for example `ltx2_22B_distilled`. Required for API tasks. |
| `model_mode` | string, number, or null | Optional model-specific mode selected from `model_def["model_modes"]`. Some image edit and TTS models use it for edit method, language, speaker, or scheduler variants. |
| `settings_version` | number | Saved settings schema version. WanGP uses this to migrate older saved settings in `fix_settings(...)`. |
| `client_id` | string | Optional API correlation id. Required only when an API caller wants returned in-memory artifacts for a specific submitted task. |

## Prompt Settings

| Setting | Type | Meaning |
| --- | --- | --- |
| `prompt` | string | Main text prompt, lyrics, speech text, or task instruction. |
| `negative_prompt` | string | Negative prompt when the model supports it. Ignored or removed for models with `no_negative_prompt`. |
| `alt_prompt` | string | Model-specific secondary prompt, such as music caption, emotion instruction, or alternate conditioning prompt. |
| `prompt_enhancer` | string flags | Prompt enhancer mode. Empty disables enhancement unless explicitly enabled elsewhere. See flag details below. |
| `multi_prompts_gen_type` | string flags | How multiline prompts are split into queue tasks or sliding-window prompts. See flag details below. |
| `multi_images_gen_type` | integer | For models that can treat multiple images as text prompts. `0` generally means one queue task per image; other values are model/UI dependent. |
| `custom_settings` | object or null | Model-specific settings keyed by custom setting id. WanGP supports the first six custom setting slots in the UI. |

## Output Shape

Click the small switch icon to the left of the resolution controls to alternate between familiar presets and a megapixel slider with an **Aspect Ratio** selector. One megapixel is 1,000,000 pixels. When all high resolutions are unlocked, the model header shows **Max Recommended Res.** for the selected phase. The **Resolution Budget (MP)** slider label previews the actual dimensions after alignment to the model's block size; changing views preserves the current size, including custom sizes. The current view is remembered with the next resolution save or model switch, independently of generation settings.

In the finetune editor, **Maximum Resolution**, **Maximum With Tiling** (when supported), and **Minimum Resolution** accept either a pixel count or dimensions such as `4096x4096`. These dimensions describe pixel area, so they do not force a square image. The maximum supplies the predefined presets; **Custom Resolutions** adds more choices. The minimum hides smaller presets and sets the ordinary slider minimum. Existing imported sizes remain available for unlocked models, with a warning during submission validation when outside the recommended range.

Enable **Lock Resolutions** to allow only that model's custom list. Locked models show the category picker without a mode switch, and API/Deepy requests must use an allowed size. Switching back to an unlocked model restores your preferred picker mode. An incompatible imported size requires an explicit choice; it is not silently replaced. Older exclusive preset lists retain their restriction when migrated, while old category expressions are expanded into additional presets. Saved dimensions are preserved.

Categories are approximate pixel-area groups. **4.2 MP** combines the former 1440p-area presets with 2048×2048, so square and wide formats share a useful group. **4K UHD** contains the familiar UHD-sized choices; **16.8 MP** covers larger presets including 4096×4096. Exact dimensions remain visible on each preset. Existing saved dimensions are preserved.

When no clear maximum is declared, WanGP uses a 1080p recommendation (1920x1088 to include VAE-aligned presets). Enable **3K/4K+ Resolutions are available for all models** to expose the full resolution catalog and allow sizes outside the recommended range in the UI. A nonblocking message warns about possible quality loss during submission validation, never when changing resolutions. **Lock Resolutions** still restricts a model to its custom list. Python API, Deepy and external agents receive a validation error when submitting sizes above the active maximum or below the declared minimum, independently of this UI option. Input fitting and optional upscaling can change the final media dimensions from the requested canvas.

A start image or reference image can set the canvas shape. With a start image, or when the first reference image is the main subject or landscape (`K` in `video_prompt_type`, shown as "Conditional Image is first Main Subject / Landscape"), WanGP keeps the requested resolution's pixel budget but follows that image's aspect ratio: a 1024x1024 request with a 1280x720 landscape reference produces 1360x768. When reference images are only people or objects (`I` alone), the requested resolution is kept, which suits a portrait poster built from a landscape reference.

| Setting | Type | Meaning |
| --- | --- | --- |
| `image_mode` | integer | `0` for video/audio-generation mode, `1` for image mode, `2` for image inpainting mode. The available tabs depend on `image_outputs`, `v2i_switch_supported`, and `inpaint_support` in the model definition. Deepy omits a fixed normal-image value from image-only model defaults, templates, and profiles; mode `2` remains explicit. |
| `resolution` | string | Requested canvas as `WIDTHxHEIGHT`, for example `1280x720`. Exact sizes can be requested independently of the picker mode; models with **Lock Resolutions** require a listed size. WanGP aligns each dimension down to the model's block size (at least one block); input fitting and postprocessing may change final dimensions. |
| `batch_size` | integer | Number of images for image-output models. For some special image models this may have model-specific meaning. Video and audio paths usually force one sample per repeat. |
| `video_length` | integer or seconds string | Requested output frames. Settings files, queue imports, and API/MCP requests may use a value such as `"10s"`; WanGP converts it using numeric `force_fps` when supplied, otherwise the model FPS, then selects the nearest frame count valid for the model. For audio-only models this is usually `0`; duration may come from `duration_seconds`. In a continuation or branch job this is the length of the new segment generated after the kept prefix, not the total output length: the final video is the kept part plus this many frames (the job log prints the planned total before generation). |
| `duration_seconds` | number | Requested duration for audio models or models exposing `duration_slider`. |
| `pause_seconds` | number | Pause inserted between multi-speaker or multi-sentence audio segments when supported. |
| `force_fps` | string | Output FPS policy. Empty uses the model default. Accepts `auto`, `control`, `source`, or a numeric string such as `24`. |
| `repeat_generation` | integer | Number of generated videos/audio files per prompt. Image models use `batch_size` instead. |
| `output_filename` | string | Optional output file name override. |

## Core Sampling

| Setting | Type | Meaning |
| --- | --- | --- |
| `seed` | integer | Random seed. `-1` means random. |
| `num_inference_steps` | integer | Denoising or generation step count when the model exposes inference steps. |
| `sample_solver` | string | Optional scheduler/solver selected from `model_def["sample_solvers"]`. |
| `flow_shift` | number | Flow matching shift scale when the model exposes `flow_shift`. |
| `temperature` | number | Sampling temperature for audio/TTS models that expose it. |
| `top_p` | number | Nucleus sampling limit for supported audio/TTS models. |
| `top_k` | integer | Top-k sampling limit for supported audio/TTS models. `0` usually disables top-k. |

## Guidance

| Setting | Type | Meaning |
| --- | --- | --- |
| `guidance_phases` | integer | Number of active CFG/guidance phases when a model supports phased guidance. |
| `model_switch_phase` | integer | Phase where a multi-submodel pipeline switches model, when applicable. |
| `switch_threshold` | integer | Phase 1 to 2 switch step/threshold, or model switch threshold for multi-submodel pipelines. |
| `switch_threshold2` | integer | Phase 2 to 3 switch step/threshold. |
| `guidance_scale` | number | CFG guidance for phase 1. |
| `guidance2_scale` | number | CFG guidance for phase 2. |
| `guidance3_scale` | number | CFG guidance for phase 3. |
| `audio_guidance_scale` | number | Audio guidance scale when `audio_guidance` is exposed by the model. |
| `embedded_guidance_scale` | number | Embedded guidance scale for models with embedded guidance. |
| `alt_guidance_scale` | number | Alternate-condition guidance scale for models exposing `alt_guidance`. |
| `alt_scale` | number | Alternate-condition strength for models exposing `alt_scale`. |
| `audio_scale` | number | Audio prompt/source strength when the model exposes `audio_scale_name`. |
| `control_net_weight` | number | Primary control weight for model families with control modules. |
| `control_net_weight2` | number | Secondary control weight when the model exposes two control weights. |
| `control_net_weight_alt` | number | Alternate control weight, for example Lynx or another named side condition. |

## Image And Video Inputs

| Setting | Type | Meaning |
| --- | --- | --- |
| `image_prompt_type` | string flags | Start/end/source continuation mode. See flag details below. |
| `image_start` | image or list | Start image(s) for image-to-video or image-conditioned generation. MCP accepts Gallery media IDs or authorized paths, including returned output paths. |
| `image_end` | image or list | End image(s) when the model supports end frames. MCP accepts Gallery media IDs or authorized paths; sliding-window anchors are an ordered list, one per window. |
| `image_refs` | image or list | Reference images or frames to inject, according to the model's declared mode; MCP accepts a list of Gallery media IDs or authorized paths. Use the complete model/template `video_prompt_type` choice, such as `KI` for references or `KFI` with `frames_positions` for frame injection. These are separate capabilities: H3 FL2VA supports frame injection, while H3 REF2VA supports general references. |
| `image_refs_relative_size` | integer | Relative internal size for reference images on models exposing `any_image_refs_relative_size`. |
| `remove_background_images_ref` | integer | Background-removal mode for reference images. Usually `0` off, `1` auto/on, with older values migrated by `fix_settings`. |
| `frames_positions` | string | Comma-separated frame positions: `1` = first frame, `L` = window end, `X` = skip a window without consuming an image. Repeat `X` to skip multiple windows. `L,L,X,L,L` uses four images at the ends of windows 1, 2, 4, and 5. |
| `image_guide` | image | Control image used in image mode. WanGP maps this into `video_guide` internally for generation. |
| `image_mask` | image | Image mask used in image inpainting/control modes. |
| `video_source` | video | Source video for continuation (`image_prompt_type` `V`) or post-processing edit tasks. With *From WanGP latent file* enabled it becomes the latent file's optional *companion video* (selected automatically when found next to the file or in a search directory). The branch reads the latent file, so the video is a preview of the cut. When the latent file cannot be decoded for the job, the branch stops and says why instead of continuing on the video's frames; run the job without the latent file to continue from the video. |
| `keep_frames_video_source` | string | Truncation for source video after resampling. Empty keeps all; negative truncates from the end. With *From WanGP latent file* enabled it becomes the branch point: the branch lands on the latent boundary before the latent containing the frame (that latent is regenerated whole), or on the boundary after it when *Round branch frame up to a latent boundary* is checked. |
| `branch_from_latent` | boolean | With *Continue Video* / *Continue Last Video* (the *From WanGP latent file* checkbox): branch from the latent file saved with the source video (`*_latent.pt`). The latent file is the primary input: picked with the *Select \*_latent.pt file* control it validates the branch on its own (the branch point is positioned from the frames recorded in the file), and its companion video (the video the file was saved from) is looked up next to it (or in the search directories): exactly one candidate is selected into the video control automatically, several are listed for the user to pick, and none is a note merged into the branch-point detail (the branch proceeds from the frames recorded in the file). Without a picked file the latent file is still found next to the selected video as before (or by name across the search directories). The `keep_frames_video_source` field becomes the branch point and the prompt/seed pre-fill from the latent file. The head mode is chosen per job from the model-filtered `branch_head_mode` selector: `pixel_rule` rebuilds the handoff (decoded guide or re-encoded head), `full_freeze` keeps the saved latents verbatim where the family has that path, and a family without a carried prefix rebuilds the pre-cut part. A model that cannot carry the prefix has no selector, and an explicit mode it does not support is refused at queue validation and job start. H3 job modes that block the frozen prefix (PDD, two-phase tiling, control-video audio/refinement, outpainting) are named in the selector note; the job still runs and rebuilds the pre-cut section. The mode persists across Location tabs; leaving the Continue domain only hides it, and a job started elsewhere runs as a normal job. Default `false`. |
| `branch_fit_latent` | boolean | With *From WanGP latent file* enabled: keep the latent containing the branch frame unchanged and branch at the next latent boundary (by default that latent is regenerated whole and is the branch's first new latent). Also snaps the branch-point field to that boundary up front, so the value shown is the exact cut. Default `false`. |
| `branch_latent_file` | file (`.pt`) | With *From WanGP latent file* enabled (the primary input): the source video's `*_latent.pt` latent file. Picking it validates the branch from the file alone and looks up the file's companion video in the file's own directory and in the search directories: exactly one candidate is selected into the video control automatically, several are listed (the user picks one through the video control), and none is a note merged into the branch-point detail (the branch proceeds from the file's records). A frame-count mismatch between the file and the companion video is flagged. For LTX2, a branch with no companion video generates its soundtrack from the file's audio latents instead of muxing a source waveform. Keep the companion video when the original soundtrack is needed. Default `null`. |
| `branch_head_mode` | string, generation-form dropdown *Branch head mode* (model-filtered) | How a *From WanGP latent file* branch joins its kept frames. `pixel_rule` (*Rebuild overlap for continuous motion*) decodes the kept tail and re-denoises or re-encodes the handoff; the motion carries across the cut but the handoff is not bit-identical. `full_freeze` (*Keep pre-cut latents exact (motion restarts at the cut)*) copies the kept latents verbatim where the family has a full-freeze path. The dropdown is shown only for a carried-prefix family in a Continue location; its choices come from the selected model's capability, and a single available mode is locked. Families without a carried prefix have no selector and rebuild their pre-cut section. An absent value uses the model's default; an explicit unsupported value is refused at queue validation and job start, never silently converted. A stored value from another model is normalized to this model's default in the form. The default is `pixel_rule` where available; MiniMax H3 and LongCat Avatar both declare a pixel rule and default to it, with `full_freeze` optional. LTX2 (19B / 22B / 2.5) is `pixel_rule` only. For MiniMax H3 the rebuild choice is labeled `(re-encoded head)`; for LongCat Avatar it is labeled `(decoded guide)`. |
| `branch_anchor_strength` | number, generation-form slider *Branch anchor strength* (LTX2 pixel_rule branches) | Optional anchor token: `0` off (default), `1.0` on. When on, the decoded branch guide's last frame, taken from the latent file, is added as a keyframe at the first fresh frame of the pixel-rule head window. The companion video is preview-only and does not supply the anchor. An empty guide adds no anchor. It is conditioning-only and does not change the frozen latents or the companion file's layout. It is ignored outside LTX2 pixel-rule branches. A fixed-source multi-seed test at 448x256 lowered the absolute cut pop but gave a mixed normalized seam ratio and mostly higher brightness, so the anchor is not promoted; `0.0` remains the default. |

| `branch_latent_search_dirs` | list of strings | With *From WanGP latent file* enabled (optional): extra folders to search when a `*_latent.pt` latent file is matched by name, in both directions: the latent file of the selected video, and the companion video of a picked latent file. The app's save directories are always searched, and this setting adds more (for example the save folder of another WanGP instance, when the media was selected from there). The latent file is checked as soon as the source video or the latent file is selected and again at the start of a *continue* job, before the model is loaded; the path of the resolved file is reported in the UI and in the job log. Default `[]`. |
| `input_video_strength` | number | Strength of the source/start input when the selected model exposes this setting. |
| `video_prompt_type` | string flags | Main control/reference/mask mode. See flag details below. |
| `video_guide` | video | Control video for video mode, or control image after internal mapping in image mode. |
| `video_guide2` | video | Second control or reference video. Used when `+` is present in `video_prompt_type`. |
| `video_guide3` | video | Third reference video. Used when `*` is present in `video_prompt_type`. |
| `keep_frames_video_guide` | string | Truncation for control video after resampling. Empty keeps all. |
| `denoising_strength` | number | Control strength for guide-based generation. Visible when `G` is present in `video_prompt_type`. |
| `save_latents` | boolean | Configuration option (Config tab). When enabled, Wan, LongCat, LTX2, MiniMax H3, Magi Human and Ovi models also write their final pre-decode latent next to each generated video as a companion `*_latent.pt` file (LTX2, MiniMax H3, Magi Human and Ovi additionally write the pre-decode audio latent — 32 kHz stereo for H3, 44.1 kHz stereo for Magi Human, 16 kHz mono for Ovi; LongCat Avatar writes its supplied guide waveform as an audio-guide payload). Written to disk, never returned in API side-files. Consumed by the Media Flow *Latent Decode* process. The *Misc.* tab of the generate form overrides it for a single generation (`save_latents_choice`). |
| `save_latents_choice` | integer | The *Misc.* tab of the generate form: the per-generation *Save Latents* choice. `0` *Configuration* follows the *Configuration* option (the default, and also what Deepy and API jobs use), `1` *On* writes the companion file for that generation, `2` *Off* skips it. Stored with the generation's settings, so it keeps its value across form refreshes. Default `0`. |
| `masking_strength` | number | Masked-control duration/strength. Used when a mask is active or the model always enables mask strength. |
| `video_mask` | video | Video mask for video control/inpainting. |
| `mask_expand` | integer | Expands or shrinks mask area for mask-enabled guide modes. |
| `custom_guide` | file | Model-specific guide file, for example trajectory or camera data. |
| `video_guide_outpainting` | string | Four-part outpainting expansion percentages encoded as `top;bottom;left;right`, or `#` for disabled/default. |
| `video_guide_outpainting_ratio` | string | Preset target ratio for guide outpainting, for example `16:9`; empty means manual expansion. |
| `min_frames_if_references` | integer | Image-mode workaround for v2i-capable models: generate one or more frames to preserve reference identity. Values above `1000` mean always generate that many frames minus `1000`. |

The older global `latent_branch_head_mode` configuration key is retired. Existing configuration files drop it, and old queues/settings that still carry it are treated as a deprecated name: they are ignored, never used as a global fallback. A job carries its own model-filtered `branch_head_mode` from the generation form and uses the model default when absent. Explicit unsupported values are refused instead of converted.

## Audio Inputs

| Setting | Type | Meaning |
| --- | --- | --- |
| `audio_prompt_type` | string flags | Audio conditioning/source mode. See flag details below. |
| `audio_guide` | audio | Primary audio prompt, source, reference voice, or soundtrack depending on model. |
| `audio_guide2` | audio | Secondary audio reference for two-speaker, emotion, or timbre modes. |
| `audio_guide3` | audio | Third audio reference, for example a third voice. Used when `D` is present in `audio_prompt_type`. |
| `audio_source` | audio | External audio used by post-processing mode `custom`. |
| `speakers_locations` | string | Speaker ranges for multi-speaker audio/video models, for example `0:45 55:100`. |
| `replace_voice_sample` | audio | Primary reference voice for a voice-replacement audio processor. |
| `replace_voice_sample2` | audio | Secondary reference voice for two-speaker voice-replacement processors. |

## Acceleration And Cache

| Setting | Type | Meaning |
| --- | --- | --- |
| `skip_steps_cache_type` | string | Step-skipping cache type. Empty disables. Known values are `tea` and `mag` when the model exposes TeaCache or MagCache. |
| `skip_steps_multiplier` | number | Cache speed/skip multiplier. The meaning is model/cache dependent. |
| `skip_steps_start_step_perc` | integer | Percentage of denoising steps before cache skipping starts. |
| `temporal_upsampling` | string | Temporal post-processing method and multiplier encoded as `<method>*<multiplier>`, for example `rife*2`, `dlssg*4` or `dlssg_native*4`. The former concatenated format remains accepted when loading older settings. |
| `spatial_upsampling` | string | Spatial post-processing method and multiplier encoded as `<method>*<multiplier>`, for example `vae*2`, `lanczos*2`, or `dlss5*1`. Empty disables; refiners without a multiplier retain their bare method id. The former concatenated format remains accepted when loading older settings. |
| `film_grain_intensity` | number | Film grain amount. `0` disables. |
| `film_grain_saturation` | number | Saturation of generated film grain. |
| `RIFLEx_setting` | integer | RIFLEx long-video policy. `0` auto, `1` always on, `2` always off. |
| `overrides` | string | Configuration choices replaced for this task, written as `name=value` pairs separated by commas, for example `attention_mode='sage2', memory_profile=4`. Empty uses the WanGP configuration for all of them. `memory_profile`: memory/offload profile `0`, `1`, `2`, `3`, `3.5`, `4`, `4.5` or `5` instead of the Video, Image or Audio profile of the configuration; it controls RAM/VRAM placement and speed only, is not a saved settings/accelerator profile and does not accept a `setting_id`. `compilation`: `'disabled'`, `'cudagraph'` or `'transformer'`. `attention_mode`: an attention backend such as `'sdpa'` or `'sage2'`, or a model-specific mode. `transformer_quantization`: `'int8'`, `'fp8'` or `'bf16'`; `text_encoder_quantization`: `'bf16'` or `'int8'`; when the model has no weights in that format, the closest available ones are used. A change of profile, compilation or quantization reloads the model. |

## Post-Processing Audio

| Setting | Type | Meaning |
| --- | --- | --- |
| `postprocess_audio` | string | Audio post-processing method. Empty disables. Built-ins include `custom`, `mmaudio`, `control`, `seedvc_one_speaker`, `seedvc_two_speakers`, and for audio edit tasks `remove_background`; Plugins may register more methods. |
| `postprocess_audio_prompt` | string | Positive prompt for audio processors that request a prompt. |
| `postprocess_audio_neg_prompt` | string | Negative prompt for audio processors that request a negative prompt. |
| `replace_voice_method` | string | Voice-replacement processor used after generated or remuxed audio. Empty disables. |

## Advanced Sampling

| Setting | Type | Meaning |
| --- | --- | --- |
| `perturbation_switch` | integer | Enables perturbation/skip-layer guidance mode when supported. Model definitions provide the displayed choices. |
| `perturbation_layers` | list[int] | Transformer layers affected by perturbation. |
| `perturbation_start_perc` | integer | Start percentage for perturbation. |
| `perturbation_end_perc` | integer | End percentage for perturbation. |
| `apg_switch` | integer | Adaptive Projected Guidance. Usually requires guidance greater than 1. |
| `cfg_star_switch` | integer | CFG Star switch for models exposing `cfg_star`. |
| `cfg_zero_step` | integer | CFG Zero layer cutoff. `-1` disables. |
| `NAG_scale` | number | Normalized Attention Guidance scale. |
| `NAG_tau` | number | NAG tau value. |
| `NAG_alpha` | number | NAG alpha value. |
| `self_refiner_setting` | integer | Self-refiner mode. `0` disables; other values select the normalization strategy. |
| `self_refiner_plan` | list or string | Self-refiner rules as comma-separated `start-end:iterations` entries on steps counted from 0, for example `2-8:3`. Empty means automatic: each generation picks its steps from its noise schedule (3 iterations on steps starting at noise 0.97-0.995, 2 at 0.92-0.97) and its saved settings record the plan used; models with two denoising stages take a second plan after `;`. An optional `@strength` (above 0, at most 1, default 1) sets how much new noise each refinement pass draws: `1` replaces the noise, lower values keep part of it, for gentler refinement (`2-5:3,6-12:2@0.5`). In list form, each rule is `{"start", "end", "steps"}` with an optional `"strength"`. |
| `self_refiner_f_uncertainty` | number | Self-refiner uncertainty threshold. |
| `self_refiner_certain_percentage` | number | Self-refiner certainty skip percentage. |
| `motion_amplitude` | number | Motion acceleration/intensity multiplier for models exposing motion amplitude. |

## Sliding Window

| Setting | Type | Meaning |
| --- | --- | --- |
| `sliding_window_size` | integer | Number of frames in each sliding-window generation chunk. |
| `sliding_window_overlap` | integer | Frames overlapped between consecutive windows. |
| `sliding_window_continuation_overlap` | integer | Motion history handed to a video you continue or branch from (`video_source`, or *From WanGP latent file*): the frames each window takes into its own block and re-generates before it makes anything new, so it carries on the movement of the frames it continues instead of restarting from a single frame's appearance. They are not merely read — re-generating them is what carries the motion, and that is why a wider handoff is paid for in window capacity rather than for free: the window's own size bounds it, and the job's window count grows as the handoff eats into the window. The slider steps in this model's whole latent frames, because a handoff is stored that way (Wan 2.2 hands off 1, 5, 9, 13 …; LTX2 counts by 8; an offset-0 family by 4 from zero), so a number between those steps is not something the model can denoise. A value at or below `sliding_window_overlap` lifts nothing, which is what `0` used to state explicitly: `0` still means that to the engine, so a settings file written before the slider was bound to the grid keeps working and is shown as the smallest value on it. The lift reaches the classic continuation and the windows after a latent branch's head window, since the head inherits the kept region of the latent file instead. The job log now reports the handoff that will really run, and says so when the model's grid, the length of the footage being continued, or the window's size moved it. Measured on a Wan 2.2 image-to-video branch (81 kept frames, one seed): `5` takes the brightness step at the cut from 9.3 gray levels to 6.8 and keeps the generated part's sharpness and grain matched to the part it continues, which is why it is the default; `13` and `17` smooth the cut further (5.3 levels at 17), but every window after the cut comes out sharper and grainier than the frames it continues, and by the end of a long run the generated part carries up to three times the texture of the part it continues. A two-join classic continuation at 81 frames (kept 33, two 24-frame windows, one seed) keeps both junctions continuous with `5`; this remains one-seed evidence. The late-run texture trend is an open finding: on the small-head arms the measured grain/detail falls down the run (the model's own smoothing), while wider-head arms show the accumulation described above; it is not an unshipped setting, no hand-off width closes it, and the evidence remains one-seed. Default `5`. |
| `sliding_window_color_correction_strength` | number | Color matching strength between windows. It acts only when the window already has a frame to match to — a start image, a reference image, a guide video below full denoise, or a mask/inpaint prefix. A plain continuation (a *Video Source*, or a latent branch whose head is an encode) hands over frames but claims no reference, so this setting is without effect there and the job log says so: use `continuation_color_strength`. |
| `continuation_color_strength` | number | Color matching strength for the **join** between a video and the footage it continues (*Video Source* or *From WanGP latent file*). The reference is the last kept frame — the frame the new window continues — and only the frames the model generates are matched: the frames of the hand-off keep the colors of the source footage, so the setting brings the new segment to the footage rather than moving the footage. It acts on every window of a continuation job, and `continuation_color_anchor` says which frame each window is pulled onto. `0` disables the match; what ships is `0.5`. It is silent on a job that starts from an image. It does nothing on an HDR input nor when the job ends on an image, for the same reasons the window-to-window match is silent there. This re-states a window's overall light, so it is a per-window operation like `sliding_window_color_correction_strength` rather than a one-off blend of the two segments. Measured on a Wan 2.2 image-to-video continuation (81 kept frames, one seed): `0.5` takes the brightness step at the join from 5.3 gray levels to 2.6 and `1.0` to 0.2, and the generated segment stops sitting 16 levels darker than the footage it continues. A full match also flattens the brightness changes *inside* the new segment — frame-to-frame change there falls to about 1% of what it was at `1.0` — which is why a full match is not what ships: `0.5` takes three quarters of the pop out of the cut and leaves the window's own movement of light alone. `0` returns the untouched behaviour, which is not a neutral choice either: unmatched, this clip's join steps 6.5 gray levels and the run drifts 2.8 levels dark. Rendered over three windows — the same continuation stretched to 321 new frames, so two junctions sit behind the join — `0.5` with the footage anchor keeps those junctions at 0.34 and 1.30 gray levels against 0.58 and 3.68 with nothing matched, and the correction does not accumulate down the run: the last window ends 1.9 levels off the footage it continues at `0.5`, and between 5.7 and 6.0 at `1.0`, whether the job passes one junction or two. |
| `continuation_color_anchor` | integer, shown as a dropdown | Which frame supplies the brightness, contrast and color balance that `continuation_color_strength` pulls new frames onto. *The last frame of the video being continued* — the shipped default — matches every window to one frame, the one the first window was matched to, so the whole run holds the light of the footage it started from. *The last frame of the previous window* matches each window to its neighbour, so a long run follows the light it moves into. Measured on three renderings of one two-window continuation (81 kept frames, then 112 and 48 generated; the same seed, the same three steps, strength `0.5`): the step where the second window meets the first is 2.80 Lab levels with only the join matched, 1.44 with the neighbour anchor and 0.98 with the footage anchor — against 1.35 when nothing is matched at all, which is why matching the join and stopping there is the one shape that leaves the junction worse than leaving it alone. The end of the run sits 1.38, 1.52 and 0.95 levels from the footage it continues in those three shapes. A matched junction is not automatically quieter than an untouched one: with the join matched and the window after it left alone, the model carried 1.4× the join's own correction into that window by itself, and it is that which a later match has to undo. The neighbour anchor is the one to choose when a scene's light legitimately changes mid-run: inside the second window it keeps 85% of the frame-to-frame brightness change the untouched window had, where the footage anchor keeps 82% — a small difference, and it is paid for at every junction the run crosses. Over a long run the two part company: the same frames re-cut into six junctions of 32 frames, measured through the operator rather than rendered, walk 2.23 levels away from the footage with the neighbour anchor and 1.42 with the footage anchor. Whatever the anchor, a match at `1.0` re-states a whole window's light rather than nudging it — the operator assigns the window's brightness, contrast and color balance instead of pulling it part way, so frame-to-frame change inside a window matched at `1.0` falls to about 1% of what it was, which is why `0.5`, not `1.0`, is what ships. Rendered over three windows the anchor is what orders the junctions: at `0.5`, the seam where a window begins is 3.88 gray levels and 19 times the ordinary frame-to-frame step with the neighbour anchor, 1.30 with the footage anchor; at `1.0`, 0.29 and 0.39 against 0.01 and 0.01. Chaining does not walk the run away — it ends 5.70 levels off the footage where locking ends 5.99 — so what ships is `0.5` with the footage anchor: the seam is the one thing this setting can make worse, and holding every window to the footage's own frame is the only shape measured not to make it worse. |
| `sliding_window_discard_last_frames` | integer | Discarded tail frames per window. |
| `sliding_window_trim_first_frames` | integer | Leading frames trimmed when a sliding window has no overlap frames. |
| `keep_intermediate_sliding_windows` | integer | Saved in server config, but exported settings may include it for traceability. Controls whether intermediate windows are retained. |

## LoRAs

| Setting | Type | Meaning |
| --- | --- | --- |
| `activated_loras` | list[string] | LoRA file names, URLs, or cached local entries. WanGP resolves them under the model's LoRA directory. |
| `loras_multipliers` | string | Per-LoRA multipliers. Space/newline separated; lines starting with `#` are ignored. Phase multipliers use semicolon syntax such as `0;1`. |

## Flag Settings

WanGP stores several UI selections as compact strings of letters. These are not free-form tags. Each model definition supplies allowed choices through keys such as `image_prompt_types_allowed`, `guide_preprocessing`, `mask_preprocessing`, `guide_custom_choices`, `image_ref_choices`, `audio_prompt_type_sources`, and `prompt_enhancer_def`.

### `image_prompt_type`

`image_prompt_type` describes the source/start/end media for the main generation path.

| Flag | Meaning |
| --- | --- |
| empty | Text-only/new generation. |
| `S` | Use `image_start` as starting image(s). |
| `E` | Use `image_end` as end image(s), if the selected source mode supports end frames. |
| `V` | Continue from `video_source`. The returned video contains the source video followed by the newly generated continuation; it is the merged result, not only the new continuation segment. |
| `L` | Continue from the last generated video. |
| `T` | Model definition sentinel for text/new-video availability. The stored value is usually empty rather than `T`. |

Only flags listed in `model_def["image_prompt_types_allowed"]` survive settings migration.

### `video_prompt_type`

`video_prompt_type` is the main control, mask, reference-image, and guide mode string. Model handlers build the visible UI choices, so not every flag is legal for every model.

| Flag | Meaning |
| --- | --- |
| `V` | A control video or control image is used (`video_guide` in video mode, `image_guide` in image mode). |
| `+` | A second control or reference video is used (`video_guide2`). |
| `*` | A third reference video is used (`video_guide3`), with `+`. |
| `-` | The guide videos are reference videos (appearance or motion references) rather than control videos, for example H3 Ref2VA `V-U` for one reference video, `V+-U` for two and `V+*-U` for three. H3 Ref2VA `V1-U` takes up to three excerpts from one reference video instead. With sliding windows, every window receives the whole reference video; without `-`, a control video is split so that each window receives its own section. |
| `\|` | Cap the video length at the control video's length (**Capped By: Control Length**). |
| `G` | Guide/denoise against the control media. Enables `denoising_strength`. |
| `U` | Keep/use the guide unchanged, identity/raw format, or bypass preprocessing depending on the model choice. |
| `A` | A mask is active. Uses `video_mask` in video mode or image mask data in image mode. |
| `N` | Non-masked-area variant when paired with mask choices such as `NA`, `XNA`, `YNA`, `WNA`, or `ZNA`. |
| `P` | Pose preprocessing. |
| `O` | Aligned pose preprocessing. |
| `D` | Depth preprocessing. |
| `E` | Canny edge preprocessing. |
| `S` | Scribble/shapes preprocessing. |
| `L` | Optical flow preprocessing. |
| `C` | Grayscale/recolor preprocessing. |
| `M` | Inpaint-mask preprocessing. |
| `B` | Face movement/control preprocessing. |
| `H` | Bounding-box preprocessing. |
| `X` | Inpaint outside the selected mask area. |
| `Y` | Depth outside the selected mask area. |
| `W` | Shapes/scribble outside the selected mask area. |
| `Z` | Flow outside the selected mask area. |
| `I` | Reference image(s) are used through `image_refs`. |
| `K` | Landscape, background, main subject, or first reference image role, depending on the model's `image_ref_choices`. |
| `F` | Positioned-frame reference images. Uses `frames_positions`. |
| `J` | Style image role used by Flux USO-style definitions. |
| `T` | Align control media/audio/positioned frames to the first generated sliding-window sample instead of the beginning of the source video. |
| `Q` | Hidden/model-forced special option used by specific handlers. Do not set manually unless the model definition selects it. |
| `&` | LTX-2 HDR-output option in the IC-LoRA control choices. |
| `#` | Shows the model's extra custom option when present in the selected choice, for example Wan Animate's **Apply Relighting** checkbox (value `1`) on its "Replace Person" choices. SCAIL instead writes the number of people between two `#`, for example `V#2#` for two people. |
| `0`–`9` | Model-specific options, for example InfiniteTalk's `0` to start a new shot. |

The same letter can have slightly different labels in different handlers. For example, `V` in `video_prompt_type` means "Control Video" in video mode and "Control Image" in image mode. Do not confuse it with `V` in `image_prompt_type`: there it selects video continuation, and WanGP returns the source video merged with the generated continuation. Always prefer a value from the selected model's exposed choices instead of composing a string by hand.

### Latent companion files (`*_latent.pt`)

With the *Save Latents* configuration option enabled, Wan, LongCat, LTX2, MiniMax H3, Magi Human and Ovi models write their final pre-decode latent(s) next to each generated video as `<output>_latent.pt` (fp16 storage, zlib/lzma/none payload, atomic writes). LTX2, MiniMax H3, Magi Human and Ovi jobs additionally write the pre-decode audio latent in the same file. The file records enough identity to be decoded later: app version, model type/filename, LoRA list, the VAE that produced the latents (file + SHA-256, and the precision it ran with), latent shape/dtype, frame count, fps, and — per window — seed, prompt, steps, denoising strength and the exact pixel-space trims. Mismatches against the current app state are logged as warnings at decode time.

The entry formats:

- `wgp_latent/1` (the all-latent layout — the layout every latent-writing job uses: LTX2, Wan, LongCat, MiniMax H3, Magi Human and Ovi): every window's video latents stacked in one block, with a metadata block per window (prompt, seed, steps, denoising strength, the pixel-space head/tail trims and the decoded frame count), the VAE identity and the file's total committed frame count. The latent file is the sole content source of its video: the decode never reads the source video (for start-image jobs the preprocessed start image is embedded in the file as lossless PNG bytes).
- Latent files written by earlier versions of the app (development-era layouts that were never released) are **refused** by *Latent Decode* and by a *From WanGP latent file* branch, with a clear message: re-run the job in the current app to get a compatible file.
- `wgp_latent/audio/1` (LTX2, MiniMax H3, Magi Human and Ovi jobs): the pre-decode audio latent(s), stored flattened — `[channels, time * mel]` with the original mel width recorded for LTX2, `[64, time]` (the `[32, 2, time]` 32 kHz stereo latent read row-major) for H3, `[64, time]` (one 44.1 kHz latent per pixel frame) for Magi Human, `[20, time]` (the 16 kHz mono latent) for Ovi — with the same per-window stacking as the all-latent video layout (windows aligned one-to-one with the video windows, sample offsets and total sample count recorded, audio VAE + vocoder file names recorded). Sliding-window jobs accumulate every window's audio into this single entry.

A Media Flow video process consumes these latent files:

- **Latent Decode** (`edit_latent`): re-runs only the VAE that produced the latent(s) and writes `<source>_latent_decode.<ext>` next to the source video. Multi-window latent files are decoded window by window and re-assembled with the original trims. No diffusion model is loaded. For LTX2 latent files it loads the video VAE plus the audio VAE and vocoder, decodes the audio latents back into a waveform, and muxes it into the output video. For MiniMax H3 latent files it loads the video VAE and the 32 kHz audio VAE only, decodes every window's video and audio latents, re-applies the generation pipeline's per-window assembly (the re-decoded history prefix, the recorded pixel trims, window 1's source prefix) and muxes the rebuilt 32 kHz stereo soundtrack into the output video. For Magi Human latent files it loads the Turbo VAED video VAE and the stable-audio-open audio VAE, decodes every window's video and audio latents (the 51.2 kHz audio output resampled to the recorded 44.1 kHz rate), re-applies the recorded pixel trims and muxes the rebuilt 44.1 kHz stereo soundtrack into the output video. For Ovi latent files it loads the Wan 2.2 5B-class video VAE and, when the file has an audio entry, the 16 kHz mmaudio/BigVGAN audio VAE; it decodes every window's video and audio latents, re-applies the recorded pixel trims, and muxes the rebuilt 16 kHz mono soundtrack into the output video. For LongCat Avatar latent files the companion carries the supplied aligned guide waveform as an audio-guide payload, not a generated audio latent; Latent Decode muxes that waveform into the output video. A file without an audio entry decodes the video only. HDR latent files are written as tagged 10-bit HEVC. For LTX2, Wan, Magi Human and Ovi the decode uses the video VAE checkpoint and precision recorded in the file (not the current settings), so the result matches the original generation decode. The process accepts `_api.latent_source` to choose the companion file; `_api.latent_action` must be `decode`, and other actions are refused.

Latent saving is a Wan, LongCat, LTX2, MiniMax H3, Magi Human and Ovi feature. The older LTX (0.9 / 1.0) is not supported: it builds a video in two stages, and its VAE may add noise while decoding, so a re-decode would only be an approximation of the original. Hunyuan is not in yet, because on its image-driven models a branch would not keep the starting image exactly; other model families do not produce latent files.

### Latent file support

The *From WanGP latent file* mode is offered only for the latent-writing families (LTX2, Wan, LongCat, MiniMax H3, Magi Human and Ovi, all of their model definitions). Every other model family never writes a latent file, so the mode is hidden for them: a stored *From WanGP latent file* value stays dormant on such a model (a job started with it on runs as a normal job, never a refusal), and the setup is intact when you come back to a latent-writing model.

Within the latent-writing families, the branch head mode is chosen per job from the generation form's *Branch head mode* dropdown, filtered by the selected model. The dropdown appears only for a carried-prefix family in a Continue location; a single available mode is locked, and families without a carried prefix have no selector (their pre-cut part is rebuilt). An absent value uses the model default; an explicit unsupported value is refused at queue validation and job start, never converted. LTX2 (19B / 22B / 2.5) is `pixel_rule` only and has no full-freeze path. MiniMax H3 and LongCat Avatar both declare a pixel rule and default to `pixel_rule`, with `full_freeze` optional. H3 job modes that block the frozen prefix (PDD, two-phase tiling, control-video audio/refinement, outpainting) are named in the selector note; the job still runs and rebuilds the pre-cut section. H3's rebuild is continuous-motion parity on the 5/17 grid, not exact 18-frame classic geometry. LongCat Avatar's audio follows the supplied aligned guide waveform; its companion stores that waveform as an audio-guide payload, so Latent Decode muxes the same soundtrack. It is a guide waveform, not a generated audio latent. A stored value from another model is normalized to this model's default in the form.

| Head mode | Models (all of their model definitions) | What a branch keeps |
| --- | --- | --- |
| `pixel_rule` (*Rebuild overlap for continuous motion*; default where available) | Families whose model definition declares a branch pixel rule: the Wan `i2v` / `i2v_2_2` / `ti2v_2_2` classes, the Wan text-to-video and ShotPlan classes (`t2v`, `t2v_1.3B`, `t2v_2_2`, `shotplan_t2v`, `shotplan_t2v_2_2`), the carried-prefix LTX2 classes (19B / 22B / 2.5 22B), LongCat Video / Avatar / Avatar 1.5, MiniMax H3 FL2VA/Ref2VA (including the pruned variants) and the control variants, Ovi and Magi Human. Families with a carried prefix but no declared rule are `full_freeze` only. | The kept run before the cut is decoded from the latent file, and the overlap frames at the handoff are re-denoised. For the `encoded_head` families (the Wan text-to-video/ShotPlan classes, Ovi, Magi Human and MiniMax H3), the overlap tail is decoded and re-encoded as the new window's frozen head; none of the file's latents are frozen for that head. The handoff is therefore not bit-identical. For the `guide_pixels` families (the Wan i2v/ti2v classes, the carried-prefix LTX2 classes, LongCat Video / Avatar / Avatar 1.5), the decoded tail feeds the guide door. |
| `full_freeze` (*Keep pre-cut latents exact; motion restarts at the cut*) | Families with a carried prefix layout and a full-freeze path: the Wan i2v/t2v/ShotPlan/ti2v classes, LongCat Video / Avatar / Avatar 1.5, MiniMax H3 (FL2VA/Ref2VA, their pruned and TTS-ref2va variants, the control variants, and Viggle Animate), Magi Human (base / distill) and Ovi. LTX2 is not in this row; it has no full-freeze path. | The kept latents are copied unchanged into the branch job and re-frozen at every denoise step, so the pre-cut part of the output video is bit-identical to the original generation's, where the VAE and canvas checks pass. For an H3 job mode that blocks the prefix, the branch still runs and rebuilds the pre-cut section; the selector note and the job log name the blocker. |
| No carried prefix | The remaining latent-writing families: the other Wan variants (VACE, Phantom, SkyReels2, multitalk, infinitetalk, animate, alpha, Bernini and their companions), JoyAI-Echo, LTX2 EditAnything and LTX2 MSR. | The latent file is still the branch source, but the pre-cut section is rebuilt from a fresh decode and re-encode; it is not bit-identical. There is no head-mode selector; the branch info box notes this. |
| Not supported | Every other model family (Hunyuan, LTX Video 13B, Krea 2, Flux, Qwen Image, Kandinsky 5, all music / TTS / image models). | No latent file is written, so the mode cannot work; it is hidden, never a refusal. |

LTX2 (19B / 22B / 2.5 22B) is pixel_rule only: its engine decodes the kept latents into the branch guide and never freezes them verbatim. Choosing `full_freeze` does not create a verbatim LTX2 prefix.

### Branch conditioning

A *From WanGP latent file* branch conditions only the frames it generates after the cut, never the kept prefix. LTX2's carried-prefix classes are the full branch-conditioning path: Control Video, its paired Video Mask and reference images are accepted on the new segment, start at the first new frame after the kept prefix (`branch_conditioning_start_frame`), and force the `full_freeze` head shape because LTX2's conditioning grids start after the frozen guide; LTX2 still realizes that shape as its decoded guide, not a verbatim latent freeze. The pixel-rule bridge is not combined with LTX2 conditioning, and a trimmed window-end frozen head with conditioning is refused.

The branch also refuses a Start Image (frame 0 is the kept run's own start image or decoded frame), a mask without the Control Video it masks, Control Video together with reference images, spatial outpainting, audio taken from the Control Video (`2` in `audio_prompt_type`), the "Aligned to the beginning of the Source Video" mode (`T`), and injected reference-frame positions below 1. LTX2 Edit Anything/MSR and JoyAI-Echo are refused for this conditioning because their per-window guide is not carried by the branch head; other non-LTX2 families without a wired model-side path refuse the conditioning rather than silently converting it.

The narrower model-side paths are MiniMax H3 Ref2VA, which accepts reference images on the new segment without forcing `full_freeze` (H3 FL2VA and control variants refuse reference images; H3 Control Video, masks and audio refinement are refused), and LongCat Avatar, which carries exactly one identity reference image through its separate ref latent (extra reference images, Control Video and masks are refused).

Two caveats apply whenever the pre-cut part of the output video comes from the latent file:

- **VAE identity**: the kept latents decode with the job's VAE, so a branch job must run the same VAE as the original job; a mismatch is named in the refusal.
- **Canvas**: the kept latents decode on the grid the file recorded, so the branch job's canvas must match the file's; a canvas-resizing sizing mode or a different resolution is named in the refusal.

When the latent file cannot be decoded for the new job (VAE mismatch, canvas resize, or an unreadable file), the branch stops and the job log says why. The kept part of a branch is rebuilt from the latent file and never copied from the video, which is only a viewing copy of what the file holds. Run the job without the latent file to continue from the video.

In a branch job the frame count keeps the classic continuation's meaning: it is the new segment generated after the cut, and the final video is the kept part plus that many frames. The part before the cut is on top of the count, not inside it. Before the first window generates, the job log prints the planned result as one line — `From latent: plan: kept 65 (pixel rule) + 80 new (2 window(s)) = 145 frames` for a default branch, `From latent: plan: kept 65 (verbatim) + 80 new (2 window(s)) = 145 frames` for a full-freeze branch, and `From video: plan: 210 source + 80 new (1 window(s)) = 290 frames` for a classic continuation — so the final length is never a guess.

### `audio_prompt_type`

`audio_prompt_type` combines model-specific source choices with shared audio option flags.

The source part is defined by `model_def["audio_prompt_type_sources"]`. Common patterns are:

| Flag | Common meaning |
| --- | --- |
| empty | Text-only audio/video generation, or no audio source. |
| `A` | Primary audio source, reference voice, soundtrack, or source audio. |
| `B` | Secondary audio reference, second speaker, emotion reference, or timbre reference. |
| `D` | Third audio reference (`audio_guide3`), with `A` and `B`, for example `ABD` for three voices in H3 and in multi-speaker TTS models (Qwen3 Base, OmniVoice, KugelAudio, DramaBox, Scenema `ABD2`, IndexTTS2 `ABD2`). |
| `X` | Auto-separate two speakers from one primary audio source. |
| `C` | Treat two audio sources as consecutive, played in a row. Stable Audio 3 uses it, with `A`, to continue the supplied audio. |
| `E` | Stable Audio 3: edit the supplied audio (audio-to-audio), with `A`. |
| `I` | Stable Audio 3: inpaint part of the supplied audio, with `A`. |
| `P` | Treat two audio sources as parallel speaker/audio tracks. |
| `K` | Use the control video's audio track as the audio prompt. Requires a control video mode. |
| `O` | Output/generated-audio selector for models that otherwise reuse the input audio as the soundtrack. |
| `S` | Keep the input audio (from `A` or `K`) as the output soundtrack: the video follows it and WanGP puts the original audio in the final file, in sync across sliding windows. H3 Ref2VA `AS` and `KS` need it, as its `A` and `K` are references whose voice it imitates; H3 FL2VA and LTX-2 use `AS` and `KS` too, their earlier `A` and `K` alone still keeping the soundtrack. `O` still keeps the generated audio. |
| `F` | Use the full audio guide instead of per-window audio slices. |
| `0`, `1`, `2` | Model-specific source modes. For example, LTX-2 uses `1` inside `A1OF` for an ID-LoRA reference voice path and `2` for audio generation from control video plus text; DramaBox uses `0` to remove unexpected words. |
| `T` | Recorded in saved media settings when a post-processing soundtrack used a separate audio source. Not a generation choice. |

Shared option flags can be appended:

| Flag | Meaning |
| --- | --- |
| `V` | Remove or ignore background music/noise in every audio source (`audio_guide`, `audio_guide2`, `audio_guide3`), keeping the voices. |
| `L` | Allow video length to continue beyond the audio end when the model supports it. |
| `N` | Bring two or three audio sources (`A`, `B`, `D`) to the same loudness. With `V`, the voices are isolated first, so their levels are matched. |
| custom | A one-letter model-defined option from `audio_prompt_type_custom_option`, when present. |

### `prompt_enhancer`

`prompt_enhancer` selects what the prompt enhancer receives and which model-specific instruction set it uses.

| Flag | Meaning |
| --- | --- |
| empty | Disabled. |
| `T` | Use the existing text prompt. |
| `I` | Include the start/source image when the selected model supports image-aware enhancement. |
| `K` | Enable "Think" mode for supported prompt enhancer backends. |
| `1` | Use the model's alternate enhancer instruction set, often a relayed/dialogue prompt mode. |

Examples: `T`, `TI`, `T1`, `TI1`, and MOSS `T1` (`T1K` with Think). Older saved values `I` and `IK` are migrated to `TI` and `TIK`.

Enhancer system instructions can insert generation values with double-brace placeholders. For example, `Compose for {{width}}x{{height}} pixels` becomes `Compose for 1536x896 pixels` at that selected resolution. This works with manual and automatic enhancement, local and external enhancers, and each instruction set in a chain. No extra flag is needed: values enter the instructions only where a placeholder requests them. The user's prompt and ordinary JSON braces are unchanged.

| Placeholder | Value |
| --- | --- |
| `{{width}}`, `{{height}}`, `{{resolution}}` | Selected canvas dimensions in pixels, or `WIDTHxHEIGHT`. These precede reference-image fitting and postprocessing. Available for images and videos. |
| `{{aspect_ratio}}` | Selected canvas ratio, such as `12:7`. |
| `{{half_width}}`, `{{half_height}}` | Half the selected dimensions, useful for layouts with a centered pixel origin. |
| `{{duration_seconds}}` | Video duration, or the selected positive audio duration. For video windows, each prompt receives its own window duration. Unavailable for still images or automatic audio duration. |
| `{{fps}}`, `{{frame_count}}` | Video frame rate and number of frames; for video windows, the frame count belongs to that window. |

Templates keep the model's coordinate convention: MOSS uses centered pixels, while models with normalized layouts retain their normalized units. Unknown or unavailable placeholders produce an error rather than guessed values. To include a literal placeholder in system instructions, escape it as `\{{width}}`.

Automatic duration guidance keeps its existing behavior unless the model definition sets `prompt_enhancer_video_duration` to `false`. This is a model declaration, not a generation setting. Explicit `false` disables the generic duration sentence for both whole videos and individual windows; `true` enables it, and omitting the declaration preserves the existing workflow. A template can still request `{{duration_seconds}}` when automatic insertion is disabled. When the selected system instructions already use that placeholder, WanGP omits the generic sentence to avoid duplication. An escaped literal placeholder does not suppress it. Start/end image roles, reference labels, injected-frame positions and timestamps remain available in either case.

### `multi_prompts_gen_type`

| Value | Meaning |
| --- | --- |
| `G` | Each non-empty line creates a new generation queue task. |
| `PG` | Each paragraph separated by an empty line creates a new generation queue task. |
| `W` | Each line becomes a prompt for a sliding window of the same video. |
| `PW` | Each paragraph becomes a prompt for a sliding window of the same video. |
| `FG` | Full prompt. All lines belong to one prompt. |

If the selected model does not support sliding windows, `W` modes are migrated to queue-task modes.

## API Metadata About Models

This appendix describes internal Python/model-definition records, not the shape of every Deepy tool response. Compact model capabilities expose supported `capabilities` and `media_inputs` roles as lists and omit `setting_values`; use the returned contract and the relevant model-definition property for exact choices. The generation setting names documented above are shared across these presentations.

Each in-memory model definition now includes a `metadata` object inferred after handler initialization:

```json
{
  "metadata": {
    "model_type": "ltx2_22B_distilled",
    "family": "ltx2",
    "family_label": "LTX-2",
    "base_model_type": "ltx2_22B",
    "finetune": false,
    "main_output": ["video"],
    "outputs": ["video", "audio"],
    "inputs": ["text", "image", "video", "audio"],
    "media_inputs": {
      "image": {
        "start": true,
        "end": true,
        "reference": true,
        "single_reference": false,
        "multiple_references": true,
        "background": false,
        "injected_frames": false,
        "control": false,
        "mask": false
      },
      "video": {
        "continue": true,
        "last": false,
        "control": true,
        "mask": false
      },
      "audio": {
        "prompt": true,
        "output": true
      }
    },
    "capabilities": {
      "text_to_video": true,
      "image_to_video": true,
      "audio_output": true
    },
    "setting_values": {
      "image_prompt_type": {"allowed": "TVSE"},
      "video_prompt_type": {"image_ref_choices": {"choices": []}}
    }
  }
}
```

Inference rules:

- `finetune` is true when the model definition comes from `finetunes/`.
- `main_output` is `["audio"]` for `audio_only` models.
- `main_output` includes `image` for `image_outputs` models.
- `main_output` includes both `image` and `video` for models with `v2i_switch_supported` or `inpaint_support`; this includes Vace image generation.
- otherwise `main_output` defaults to `["video"]`.
- `outputs` starts from `main_output`, then adds `audio` for models with intrinsic audio output or audio-track generation (`returns_audio`), such as LTX-2, OVI, InfiniteTalk, Fantasy, LongCat Avatar, Hunyuan Avatar/Custom Audio, Magi Human, and Cosmos3. It does not include audio created later by `postprocess_audio`.
- `inputs` always includes `text`.
- `inputs` includes `audio` when `any_audio_prompt` is true.
- `inputs` includes `image` when start images, image references, alternate guide references, or inpainting are supported.
- `inputs` includes `video` when source-video or control-video choices are supported.
- `media_inputs.image` describes optional image attachment roles: start image, end image, one or more reference images, background image (`K` choices), injected frames (`F` choices), control image, and mask image.
- `media_inputs.video` describes optional video roles: continuation/source video, last generated video continuation, control video, and mask video.
- `media_inputs.audio.prompt` describes audio input support. It is not audio output; output audio is indicated by `outputs` containing `audio` or `capabilities.audio_output`.
- `capabilities` provides common text/image/video/audio workflow booleans derived from the model definition.
- `setting_values` exposes normalized allowed values for agent-facing settings, especially letter-flag settings such as `image_prompt_type`, `video_prompt_type`, `audio_prompt_type`, `prompt_enhancer`, and model-specific selectors such as `model_mode`.
- For models whose outputs include video, compact model-schema metadata exposes `frames_maximum` as the suggested maximum for one generation window, including the first window of models without sliding-window support. WanGP first calls the model handler's `update_default_settings(...)` with an empty dictionary and uses its `sliding_window_size`; if absent, it uses `model_def["sliding_window_defaults"]["window_default"]`; if that is also absent, it selects the model-valid frame count closest to 97 using `frames_minimum`, `frames_steps`, and `frames_offset`. It is not the total-frame UI limit. Model definitions may use `frames_selection_maximum` to cap the total `video_length` selector. Non-video model schemas omit `frames_maximum`.

---

> Applies to: Generation setting meanings: image_mode, image_start/image_end, image_refs, video duration, audio inputs, flags, sampling, LoRAs and sliding windows. The API metadata appendix describes model declarations rather than generation parameters.
