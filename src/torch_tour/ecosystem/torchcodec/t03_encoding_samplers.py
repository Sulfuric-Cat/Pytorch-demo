"""torchcodec/03 · Video encoding, clip samplers and decoder transforms.

Video models train on short clips, not whole files, and on small frames, not
full resolution. This topic covers both ends of that pipeline: VideoEncoder and
the multi-stream Encoder turn frame tensors into compressed files (where the
codec, the quality setting and the pixel format decide size and fidelity), the
samplers pick clips by index or by time, and decoder transforms resize or crop
inside the decoder, before the full-size frame is ever materialised.

Docs: https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.VideoEncoder.html
      https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.Encoder.html
      https://meta-pytorch.org/torchcodec/stable/api_ref_samplers.html
      https://meta-pytorch.org/torchcodec/stable/api_ref_transforms.html
      https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/sampling.html
"""

from __future__ import annotations

import io
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from torch_tour import data
from torch_tour.env import missing, optional_import
from torch_tour.registry import Api, Topic, demo

dec = optional_import("torchcodec.decoders")
enc = optional_import("torchcodec.encoders")
samplers = optional_import("torchcodec.samplers")
tct = optional_import("torchcodec.transforms")

_DOCS = "https://meta-pytorch.org/torchcodec/stable"
_VE = "torchcodec.encoders.VideoEncoder"
_EN = "torchcodec.encoders.Encoder"

TOPIC = Topic(
    id="torchcodec/03",
    title="Video encoding, clip samplers and decoder transforms",
    summary=(
        "VideoEncoder with codec, crf, preset and pixel format (file size against PSNR), the "
        "multi-stream Encoder writing video and audio incrementally, the four clip samplers "
        "with their timestamps on a timeline and their out-of-range policies, and Resize, "
        "CenterCrop and RandomCrop applied by the decoder versus after decoding."
    ),
    requires=("lib:torchcodec", "ffmpeg"),
    apis=(
        Api(_VE),
        Api(f"{_VE}.to_tensor"),
        Api(f"{_VE}.to_file"),
        Api(f"{_VE}.to_file_like"),
        Api(_EN),
        Api(f"{_EN}.add_video"),
        Api(f"{_EN}.add_audio"),
        Api(f"{_EN}.open_file"),
        Api(f"{_EN}.open_file_like"),
        Api(f"{_EN}.close"),
        Api("torchcodec.encoders.VideoStream"),
        Api("torchcodec.encoders.VideoStream.add_frames"),
        Api("torchcodec.encoders.AudioStream"),
        Api("torchcodec.encoders.AudioStream.add_samples"),
        Api("torchcodec.samplers.clips_at_random_indices"),
        Api("torchcodec.samplers.clips_at_regular_indices"),
        Api("torchcodec.samplers.clips_at_random_timestamps"),
        Api("torchcodec.samplers.clips_at_regular_timestamps"),
        Api("torchcodec.transforms.DecoderTransform"),
        Api("torchcodec.transforms.Resize"),
        Api("torchcodec.transforms.CenterCrop"),
        Api("torchcodec.transforms.RandomCrop"),
    ),
    docs=(
        f"{_DOCS}/generated_examples/encoding/video_encoding.html",
        f"{_DOCS}/generated_examples/encoding/multi_stream_encoding.html",
        f"{_DOCS}/generated_examples/decoding/sampling.html",
        f"{_DOCS}/generated_examples/decoding/transforms.html",
    ),
)

# Codecs to try for the quality sweep, with a container that accepts them.
CODECS = {"libx264": "mp4", "libvpx-vp9": "webm", "libaom-av1": "mp4", "mpeg4": "mp4"}


def textured_video(frames: int = 48, size: int = 96) -> torch.Tensor:
    """The moving square over a gradient, plus drifting stripes in the green channel.

    The plain moving square compresses to almost nothing; the stripes give
    the encoder fine detail to spend (or save) bits on, so quality settings
    make a visible difference.
    """
    video = data.moving_square_video(frames=frames, size=size)
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    for f in range(frames):
        stripes = 0.5 + 0.5 * torch.sin(2 * math.pi * (x + y + 2 * f) / 12)
        video[f, 1] = (90 * stripes).round().to(torch.uint8)
    return video


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in dB for uint8 images; inf when identical."""
    mse = (a.float() - b.float()).pow(2).mean()
    return math.inf if mse == 0 else float(10 * torch.log10(255**2 / mse))


def _short(err: Exception) -> str:
    return str(err).strip().splitlines()[-1][-100:]


@demo("Quality (crf) against file size", slow=True, requires=("ffmpeg",), fast={"crfs": "0,30,51"})
def crf_sweep(codec: str = "libx264", crfs: str = "0,10,18,23,28,35,42,51") -> dict[str, Any]:
    """Encode the same clip at several crf values, in 4:2:0 and 4:4:4 chroma.

    crf (constant rate factor) asks for a constant perceived quality: lower
    is better and larger, 0 is lossless for x264. With yuv420p the PSNR stops
    rising long before crf 0, because 4:2:0 keeps color at half resolution
    in both directions: that loss happens before the codec even starts.
    Encoders that do not use crf (mpeg4 here) ignore it, and the curve is flat.
    """
    video = textured_video()
    # VP9 only goes in WebM/MKV; MKV is the fallback that takes almost anything.
    container = CODECS.get(codec, "mkv")
    curves: dict[str, dict[str, list]] = {}
    worst: torch.Tensor | None = None
    for pixel_format in ("yuv420p", "yuv444p"):
        curve: dict[str, list] = {"crf": [], "bytes": [], "PSNR (dB)": [], "encode (ms)": []}
        for crf in [int(c) for c in crfs.split(",")]:
            start = time.perf_counter()
            try:
                encoded = enc.VideoEncoder(video, frame_rate=24).to_tensor(
                    container, codec=codec, crf=crf, pixel_format=pixel_format
                )
            except RuntimeError as err:
                # Some builds lack a codec or reject a pixel format: record it, go on.
                curve.setdefault("errors", []).append(f"crf {crf}: {_short(err)}")
                continue
            elapsed = time.perf_counter() - start
            decoded = dec.VideoDecoder(encoded)[:]
            curve["crf"].append(crf)
            curve["bytes"].append(encoded.numel())
            curve["PSNR (dB)"].append(round(psnr(decoded, video), 2))
            curve["encode (ms)"].append(round(1000 * elapsed, 1))
            if pixel_format == "yuv420p":
                worst = decoded
        curves[pixel_format] = curve
    return {
        "codec": codec,
        "curves": curves,
        "raw bytes": video.numel(),
        "original vs highest crf (frame 24)": torch.stack(
            [video[24], worst[24] if worst is not None else video[24]]
        ),
    }


@demo("Pixel formats, presets and containers", slow=True, requires=("ffmpeg",), fast={"frames": 8})
def encoder_options(frames: int = 48) -> dict[str, Any]:
    """The other knobs of VideoEncoder and the three ways to write the result.

    `pixel_format` sets how color is stored (yuv420p is what every player
    supports), `preset` trades encoding time for size at the same quality,
    and `extra_options` passes any FFmpeg codec option, here the keyframe
    interval "g". The container comes from the file extension or `format`.
    """
    video = textured_video(frames=frames)
    rows = []
    for label, codec, pixel_format in (
        ("x264 yuv420p", "libx264", "yuv420p"),
        ("x264 yuv422p", "libx264", "yuv422p"),
        ("x264 yuv444p", "libx264", "yuv444p"),
        # libx264rgb codes the RGB planes directly, so lossless means exact.
        ("x264rgb rgb24", "libx264rgb", "rgb24"),
    ):
        try:
            encoded = enc.VideoEncoder(video, frame_rate=24).to_tensor(
                "mkv", codec=codec, pixel_format=pixel_format, crf=0
            )
        except RuntimeError as err:
            rows.append({"setting": label, "error": _short(err)})
            continue
        decoder = dec.VideoDecoder(encoded)
        rows.append(
            {
                "setting": label + ", crf 0",
                "stored as": decoder.metadata.pixel_format,
                "bytes": encoded.numel(),
                "PSNR (dB)": psnr(decoder[:], video),
            }
        )
    for preset in ("ultrafast", "medium", "veryslow"):
        start = time.perf_counter()
        encoded = enc.VideoEncoder(video, frame_rate=24).to_tensor(
            "mp4", codec="libx264", crf=23, preset=preset
        )
        rows.append(
            {
                "setting": f"x264 crf 23, preset {preset}",
                "stored as": "yuv420p",
                "bytes": encoded.numel(),
                "PSNR (dB)": round(psnr(dec.VideoDecoder(encoded)[:], video), 2),
                "encode (ms)": round(1000 * (time.perf_counter() - start), 1),
            }
        )
    encoder = enc.VideoEncoder(video, frame_rate=24)
    with tempfile.TemporaryDirectory() as folder:
        sizes = {}
        for ext in ("mp4", "mkv", "webm", "avi"):
            path = Path(folder) / f"clip.{ext}"
            try:
                # The extension picks the container and its default codec.
                encoder.to_file(path, extra_options={"g": 12})
                meta = dec.VideoDecoder(path).metadata
                sizes[f"to_file clip.{ext}"] = f"{path.stat().st_size} bytes, {meta.codec}"
            except RuntimeError as err:
                sizes[f"to_file clip.{ext}"] = _short(err)
    buffer = io.BytesIO()
    encoder.to_file_like(buffer, "mkv")
    sizes["to_file_like(BytesIO, 'mkv')"] = f"{len(buffer.getvalue())} bytes"
    sizes["to_tensor('mkv')"] = f"{encoder.to_tensor('mkv').numel()} bytes"
    return {"rows": rows, "destinations": sizes, "raw bytes": video.numel()}


@demo(
    "Multi-stream Encoder: video and audio, written incrementally",
    slow=True,
    requires=("ffmpeg",),
    fast={"chunks": 2, "frames_per_chunk": 6},
)
def multi_stream(chunks: int = 4, frames_per_chunk: int = 12) -> dict[str, Any]:
    """The Encoder adds streams first, then takes frames and samples in pieces.

    VideoEncoder and AudioEncoder need the whole signal up front. Encoder
    accepts it as it is produced (a renderer, a simulator, a live source)
    and can mux several streams into one container.
    """
    video = textured_video(frames=chunks * frames_per_chunk)
    rate, fps = 16000, 24
    samples_per_chunk = rate * frames_per_chunk // fps
    t = torch.arange(chunks * samples_per_chunk) / rate
    tone = (0.4 * torch.sin(2 * math.pi * 440 * t)).unsqueeze(0)
    buffer = io.BytesIO()
    encoder = enc.Encoder()
    video_stream = encoder.add_video(height=96, width=96, frame_rate=fps, codec="libx264", crf=18)
    audio_stream = encoder.add_audio(sample_rate=rate, num_channels=1)
    # The with-block calls close(), which flushes the codecs and writes the
    # container trailer; without it the file is truncated.
    with encoder.open_file_like(buffer, format="mkv"):
        for i in range(chunks):
            video_stream.add_frames(video[i * frames_per_chunk : (i + 1) * frames_per_chunk])
            audio_stream.add_samples(tone[:, i * samples_per_chunk : (i + 1) * samples_per_chunk])
    blob = buffer.getvalue()
    # The same steps without a with-block, to a path.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "video_only.mp4"
        second = enc.Encoder()
        stream = second.add_video(height=96, width=96, frame_rate=fps)
        second.open_file(path)
        stream.add_frames(video)
        second.close()
        path_frames = len(dec.VideoDecoder(path))
    meta = dec.get_container_metadata(blob)
    return {
        "streams": [
            {
                "index": s.stream_index,
                "media_type": s.media_type,
                "codec": s.codec,
                "duration_seconds_from_header": s.duration_seconds_from_header,
            }
            for s in meta.streams
        ],
        "facts": {
            "bytes": len(blob),
            "decoded video frames": len(dec.VideoDecoder(blob)),
            "decoded audio shape": tuple(dec.AudioDecoder(blob).get_all_samples().data.shape),
            "frames via open_file + close": path_frames,
            "VideoStream type": type(video_stream).__name__,
            "is an encoders.VideoStream": isinstance(video_stream, enc.VideoStream),
            "is an encoders.AudioStream": isinstance(audio_stream, enc.AudioStream),
        },
    }


@demo("The four clip samplers", requires=("ffmpeg",))
def clip_samplers(
    num_clips: int = 3,
    frames_per_clip: int = 4,
    index_spacing: int = 2,
    seconds_spacing: float = 0.25,
    seconds_between_clip_starts: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Index samplers step in frames; timestamp samplers step in seconds.

    "regular" spreads clip starts evenly; "random" draws them uniformly. The
    random samplers use torch's global generator (they take no generator
    argument), so the seed is set inside fork_rng to leave the caller's
    random state untouched.
    """
    clip = enc.VideoEncoder(data.moving_square_video(frames=96, size=48), frame_rate=24).to_tensor(
        "mp4"
    )
    decoder = dec.VideoDecoder(clip)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        results = {
            "clips_at_regular_indices": samplers.clips_at_regular_indices(
                decoder,
                num_clips=num_clips,
                num_frames_per_clip=frames_per_clip,
                num_indices_between_frames=index_spacing,
            ),
            "clips_at_random_indices": samplers.clips_at_random_indices(
                decoder,
                num_clips=num_clips,
                num_frames_per_clip=frames_per_clip,
                num_indices_between_frames=index_spacing,
            ),
            # Without num_clips: as many clips as fit at this spacing.
            "clips_at_regular_timestamps": samplers.clips_at_regular_timestamps(
                decoder,
                seconds_between_clip_starts=seconds_between_clip_starts,
                num_frames_per_clip=frames_per_clip,
                seconds_between_frames=seconds_spacing,
            ),
            "clips_at_random_timestamps": samplers.clips_at_random_timestamps(
                decoder,
                num_clips=num_clips,
                num_frames_per_clip=frames_per_clip,
                seconds_between_frames=seconds_spacing,
            ),
        }
    pts = {name: batch.pts_seconds for name, batch in results.items()}
    first = results["clips_at_regular_indices"]
    return {
        "pts": pts,
        "duration": decoder.metadata.duration_seconds,
        "shapes": {name: tuple(batch.data.shape) for name, batch in results.items()},
        # (clips, frames per clip, C, H, W): the first clip, frame by frame.
        "first clip": first.data[0],
    }


@demo("Out-of-range policies", requires=("ffmpeg",))
def policies(start: int = 30, spacing: int = 6) -> dict[str, Any]:
    """What a sampler does when a clip would run past the end of the video.

    With `sampling_range_end` set to the last frame, late clips run out of
    frames. "repeat_last" pads with the last valid frame, "wrap" restarts
    from the clip's first frame, "error" raises.
    """
    clip = enc.VideoEncoder(data.moving_square_video(frames=48, size=32), frame_rate=24).to_tensor(
        "mp4"
    )
    decoder = dec.VideoDecoder(clip)
    rows = []
    for policy in ("repeat_last", "wrap", "error"):
        try:
            batch = samplers.clips_at_regular_indices(
                decoder,
                num_clips=2,
                num_frames_per_clip=5,
                num_indices_between_frames=spacing,
                sampling_range_start=start,
                sampling_range_end=48,
                policy=policy,
            )
            # Frame indices recovered from timestamps (24 fps).
            frames = (batch.pts_seconds * 24).round().int().tolist()
            rows.append({"policy": policy, "clip 0 frames": frames[0], "clip 1 frames": frames[1]})
        except ValueError as err:
            rows.append({"policy": policy, "clip 0 frames": f"ValueError: {str(err)[:90]}"})
    return {"rows": rows}


@demo("Decoder transforms versus transforming after decoding", slow=True, requires=("ffmpeg",))
def decoder_transforms(
    height: int = 48, width: int = 64, crop: int = 40, seed: int = 0
) -> dict[str, Any]:
    """Resize and crop inside the decoder, then the same after a full decode.

    A decoder transform runs in FFmpeg's filter graph on each frame as it is
    decoded, so a batch of full-size frames never exists: less memory and
    usually less time for big videos. The result is close to, not exactly
    equal to, resizing afterwards: the interpolation and the color
    conversion happen in a different order. The first decoder with a
    transform in a process pays a one-time setup cost (about a second
    here), so each decode below runs twice and the second run is timed.
    """
    video = textured_video(frames=48, size=96)
    clip = enc.VideoEncoder(video, frame_rate=24).to_tensor("mp4", crf=18)
    start = time.perf_counter()
    full = dec.VideoDecoder(clip)[:]
    full_ms = round(1000 * (time.perf_counter() - start), 1)
    rows, frames = [], {"full decode": full[10]}
    transforms = {
        "Resize": tct.Resize((height, width)),
        "CenterCrop": tct.CenterCrop((crop, crop)),
        "RandomCrop": tct.RandomCrop((crop, crop)),
    }
    with torch.random.fork_rng():
        # RandomCrop draws one crop position per decoder from torch's
        # global generator, the same for every frame of the clip.
        torch.manual_seed(seed)
        for name, transform in transforms.items():
            dec.VideoDecoder(clip, transforms=[transform])[:]
            start = time.perf_counter()
            decoded = dec.VideoDecoder(clip, transforms=[transform])[:]
            elapsed = time.perf_counter() - start
            frames[f"decoder {name}"] = decoded[10]
            row = {
                "transform": name,
                "is a DecoderTransform": isinstance(transform, tct.DecoderTransform),
                "output shape": tuple(decoded.shape),
                "decode (ms)": round(1000 * elapsed, 1),
                "bytes held": decoded.numel(),
                "full decode bytes": full.numel(),
            }
            if name == "Resize":
                # Same thing after decoding: torch's bilinear with antialias.
                after = torch.nn.functional.interpolate(
                    full.float(), size=(height, width), mode="bilinear", antialias=True
                )
                after = after.round().clamp(0, 255).to(torch.uint8)
                row["mean abs diff to doing it after (0-255)"] = round(
                    float((decoded.float() - after.float()).abs().mean()), 2
                )
            if name == "CenterCrop":
                top, left = (96 - crop) // 2, (96 - crop) // 2
                after = full[..., top : top + crop, left : left + crop]
                row["mean abs diff to doing it after (0-255)"] = round(
                    float((decoded.float() - after.float()).abs().mean()), 2
                )
            rows.append(row)
    torchvision_note = "torchvision is not installed"
    if missing("lib:torchvision") is None:
        # The decoder also accepts torchvision.transforms.v2 objects and
        # translates the ones it supports into its own filters.
        from torchvision.transforms import v2

        mixed = dec.VideoDecoder(clip, transforms=[v2.Resize((height, width)), v2.CenterCrop(32)])
        torchvision_note = f"v2.Resize + v2.CenterCrop inside the decoder: {tuple(mixed[0].shape)}"
    return {
        "rows": rows,
        "frames": frames,
        "full decode (ms)": full_ms,
        "torchvision": torchvision_note,
    }
