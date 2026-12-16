"""torchcodec/01 · Video decoding.

A video file holds compressed frames plus timestamps, and a model wants a
uint8 or float tensor of frames. torchcodec's VideoDecoder is that bridge: it
reads any container FFmpeg can read and hands back frames by index or by time,
with the timestamps attached, so sampling a clip at "two frames per second" does
not need any guessing about frame rates. Every clip here is generated and encoded
first, so nothing is downloaded.

Docs: https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.VideoDecoder.html
      https://meta-pytorch.org/torchcodec/stable/api_ref_decoders.html
      https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/basic_example.html
      https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/approximate_mode.html
"""

from __future__ import annotations

import dataclasses
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from torch_tour import data
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tc = optional_import("torchcodec")
dec = optional_import("torchcodec.decoders")
enc = optional_import("torchcodec.encoders")

_DOCS = "https://meta-pytorch.org/torchcodec/stable"
_VD = "torchcodec.decoders.VideoDecoder"
_META = "torchcodec.decoders.VideoStreamMetadata"

TOPIC = Topic(
    id="torchcodec/01",
    title="Video decoding",
    summary=(
        "VideoDecoder on a generated clip: indexing and slicing, the six frame-access "
        "methods by index and by time, Frame and FrameBatch with their timestamps, exact "
        "versus approximate seeking (and custom frame mappings), decoder options, and the "
        "metadata read from the header versus scanned from the content."
    ),
    requires=("lib:torchcodec", "ffmpeg"),
    apis=(
        Api(_VD),
        Api(f"{_VD}.__getitem__"),
        Api(f"{_VD}.get_frame_at"),
        Api(f"{_VD}.get_frames_at"),
        Api(f"{_VD}.get_frames_in_range"),
        Api(f"{_VD}.get_frame_played_at"),
        Api(f"{_VD}.get_frames_played_at"),
        Api(f"{_VD}.get_frames_played_in_range"),
        Api(f"{_VD}.get_all_frames"),
        Api("torchcodec.Frame"),
        Api("torchcodec.Frame.data"),
        Api("torchcodec.Frame.pts_seconds"),
        Api("torchcodec.Frame.duration_seconds"),
        Api("torchcodec.FrameBatch"),
        Api("torchcodec.FrameBatch.data"),
        Api("torchcodec.FrameBatch.pts_seconds"),
        Api("torchcodec.FrameBatch.duration_seconds"),
        Api("torchcodec.decoders.get_container_metadata"),
        Api("torchcodec.decoders.ContainerMetadata"),
        Api("torchcodec.decoders.ContainerMetadata.streams"),
        Api("torchcodec.decoders.ContainerMetadata.best_video_stream_index"),
        Api("torchcodec.decoders.ContainerMetadata.best_audio_stream_index"),
        Api("torchcodec.decoders.ContainerMetadata.duration_seconds_from_header"),
        Api("torchcodec.decoders.ContainerMetadata.bit_rate_from_header"),
        Api("torchcodec.decoders.StreamMetadata"),
        Api("torchcodec.decoders.VideoStreamHeaderMetadata"),
        Api(_META),
        Api(f"{_META}.num_frames"),
        Api(f"{_META}.num_frames_from_header"),
        Api(f"{_META}.num_frames_from_content"),
        Api(f"{_META}.average_fps"),
        Api(f"{_META}.average_fps_from_header"),
        Api(f"{_META}.duration_seconds"),
        Api(f"{_META}.begin_stream_seconds"),
        Api(f"{_META}.end_stream_seconds"),
        Api(f"{_META}.begin_stream_seconds_from_content"),
        Api(f"{_META}.end_stream_seconds_from_content"),
        Api(f"{_META}.codec"),
        Api(f"{_META}.pixel_format"),
        Api(f"{_META}.width"),
        Api(f"{_META}.height"),
        Api(f"{_META}.time_base"),
        Api("torchcodec.decoders.CpuFallbackStatus"),
        Api("torchcodec.decoders.CpuFallbackStatus.status_known"),
        Api("torchcodec.encoders.VideoEncoder"),
        Api("torchcodec.encoders.VideoEncoder.to_tensor"),
    ),
    docs=(
        f"{_DOCS}/api_ref_decoders.html",
        f"{_DOCS}/generated_examples/decoding/basic_example.html",
        f"{_DOCS}/generated_examples/decoding/approximate_mode.html",
        f"{_DOCS}/generated_examples/decoding/custom_frame_mappings.html",
        f"{_DOCS}/generated_examples/decoding/file_like.html",
    ),
)


def make_clip(
    frames: int = 48, size: int = 64, fps: int = 24, keyframe_every: int = 12
) -> torch.Tensor:
    """Encode the synthetic moving-square video into MP4 bytes (a 1-D uint8 tensor).

    `keyframe_every` sets the GOP size (FFmpeg's "g" option): a decoder can
    only start decoding at a keyframe, so this decides how far a seek may have
    to decode before it reaches the frame you asked for.
    """
    video = data.moving_square_video(frames=frames, size=size)
    # crf 18 is close to visually lossless for H.264, so the decoded frames
    # are recognisably the frames that went in.
    return enc.VideoEncoder(video, frame_rate=fps).to_tensor(
        "mp4", crf=18, extra_options={"g": keyframe_every}
    )


def _plain(value: Any) -> Any:
    # Fractions (time bases) and None read better as text in a table.
    return value if isinstance(value, int | float | str | bool) else str(value)


@demo("Container and stream metadata", requires=("ffmpeg",))
def metadata(frames: int = 48, fps: int = 24) -> dict[str, Any]:
    """What a file says about itself (the header) and what a scan of its packets finds.

    `get_container_metadata` reads only the header, so it is cheap and works
    before you know which stream to decode. A `VideoDecoder` in the default
    exact mode also scans every packet once, which fills in the
    `*_from_content` fields. The fields without a suffix are what you should
    use: they prefer the content and fall back to the header.
    """
    clip = make_clip(frames=frames, fps=fps)
    container = dec.get_container_metadata(clip)
    header = container.streams[container.best_video_stream_index]
    decoder = dec.VideoDecoder(clip)
    meta = decoder.metadata
    return {
        "frames": data.moving_square_video(frames=frames, size=64)[:: max(1, frames // 8)],
        "encoded bytes": clip.numel(),
        "container": {
            "duration_seconds_from_header": container.duration_seconds_from_header,
            "bit_rate_from_header": container.bit_rate_from_header,
            "best_video_stream_index": container.best_video_stream_index,
            # None: the clip has no audio stream.
            "best_audio_stream_index": container.best_audio_stream_index,
            "is a ContainerMetadata": isinstance(container, dec.ContainerMetadata),
            "number of streams": len(container.streams),
            "header metadata class": type(header).__name__,
            "is a StreamMetadata": isinstance(header, dec.StreamMetadata),
            "is a VideoStreamHeaderMetadata": isinstance(header, dec.VideoStreamHeaderMetadata),
        },
        # Every field of the decoder's VideoStreamMetadata, as a table.
        "stream": [
            {"field": f.name, "value": _plain(getattr(meta, f.name))}
            for f in dataclasses.fields(meta)
        ],
        "summary": {
            "codec": meta.codec,
            "pixel_format": meta.pixel_format,
            "width x height": f"{meta.width} x {meta.height}",
            # pts are integers counted in units of the time base; seconds are
            # pts * time_base. MP4 muxers pick a fine time base on purpose.
            "time_base": str(meta.time_base),
            "num_frames (header / content)": (
                f"{meta.num_frames_from_header} / {meta.num_frames_from_content}"
            ),
            "average_fps (header / used)": f"{meta.average_fps_from_header} / {meta.average_fps}",
            "begin / end (content)": (
                f"{meta.begin_stream_seconds_from_content} / {meta.end_stream_seconds_from_content}"
            ),
            "num_frames": meta.num_frames,
            "duration_seconds": meta.duration_seconds,
            "begin_stream_seconds": meta.begin_stream_seconds,
            "end_stream_seconds": meta.end_stream_seconds,
        },
    }


@demo("Indexing and slicing", requires=("ffmpeg",))
def indexing(index: int = 5, start: int = 0, stop: int = 48, step: int = 6) -> dict[str, Any]:
    """A decoder behaves like a read-only sequence of frames.

    `decoder[i]` (VideoDecoder.__getitem__) returns a bare uint8 tensor of
    shape (C, H, W); a slice returns a stacked (N, C, H, W) tensor. Neither
    carries timestamps: use the get_* methods when you need them.
    """
    clip = make_clip()
    decoder = dec.VideoDecoder(clip)
    one = decoder[index]
    many = decoder[start:stop:step]
    last = decoder[-1]
    return {
        "frames": many,
        "titles": [f"[{i}]" for i in range(start, min(stop, len(decoder)), step)],
        "facts": {
            "len(decoder)": len(decoder),
            f"decoder[{index}]": f"{type(one).__name__} {tuple(one.shape)} {one.dtype}",
            f"decoder[{start}:{stop}:{step}]": f"{tuple(many.shape)}",
            "decoder[-1] equals decoder[len - 1]": bool(
                torch.equal(last, decoder[len(decoder) - 1])
            ),
            # FFmpeg produces HWC pixels; NCHW is a permuted view of them, so
            # no copy is made but the tensor is not contiguous.
            "decoder[0].is_contiguous()": decoder[0].is_contiguous(),
            "decoder[0].stride()": tuple(decoder[0].stride()),
        },
    }


@demo("Frames by index and by time", requires=("ffmpeg",))
def access_methods(
    index: int = 10, seconds: float = 1.0, start: float = 0.5, stop: float = 1.0, fps: float = 6.0
) -> dict[str, Any]:
    """The six ways to ask for frames, and the timestamps that come back.

    Index methods count frames; time methods ask "which frame is on screen at
    t", i.e. the frame whose interval [pts, pts + duration) contains t. That
    is why `get_frame_played_at(0.99)` returns the frame that started at 0.958.
    """
    clip = make_clip()
    decoder = dec.VideoDecoder(clip)
    calls: dict[str, Any] = {
        f"get_frame_at({index})": decoder.get_frame_at(index),
        f"get_frames_at([0, {index}, 47])": decoder.get_frames_at([0, index, 47]),
        "get_frames_in_range(0, 12, step=3)": decoder.get_frames_in_range(0, 12, step=3),
        f"get_frame_played_at({seconds})": decoder.get_frame_played_at(seconds),
        f"get_frames_played_at([0.0, {seconds}, 1.99])": decoder.get_frames_played_at(
            [0.0, seconds, 1.99]
        ),
        f"get_frames_played_in_range({start}, {stop})": decoder.get_frames_played_in_range(
            start, stop
        ),
        # With fps the decoder resamples time: it returns the frame on screen
        # at each tick of a 1 / fps clock, repeating or skipping frames.
        f"get_frames_played_in_range({start}, {stop}, fps={fps})": (
            decoder.get_frames_played_in_range(start, stop, fps=fps)
        ),
        f"get_all_frames(fps={fps})": decoder.get_all_frames(fps=fps),
    }
    rows, timeline = [], {}
    for name, result in calls.items():
        # A single Frame holds floats; a FrameBatch holds float64 tensors.
        pts = torch.atleast_1d(torch.as_tensor(result.pts_seconds, dtype=torch.float64))
        duration = torch.atleast_1d(torch.as_tensor(result.duration_seconds, dtype=torch.float64))
        rows.append(
            {
                "call": name,
                "returns": type(result).__name__,
                "data shape": tuple(result.data.shape),
                "pts_seconds": [round(float(p), 3) for p in pts],
                "duration_seconds": round(float(duration[0]), 4),
            }
        )
        timeline[name] = (pts.tolist(), duration.tolist())
    one = calls[f"get_frame_at({index})"]
    batch = calls[f"get_frames_at([0, {index}, 47])"]
    return {
        "rows": rows,
        "timeline": timeline,
        "duration": decoder.metadata.duration_seconds,
        "facts": {
            "Frame is a torchcodec.Frame": isinstance(one, tc.Frame),
            "FrameBatch is a torchcodec.FrameBatch": isinstance(batch, tc.FrameBatch),
            # Indexing a FrameBatch gives a FrameBatch again (with 0-d pts),
            # not a Frame, so code written for batches keeps working.
            "type(batch[0])": type(batch[0]).__name__,
            "get_frame_at(i).data equals decoder[i]": bool(torch.equal(one.data, decoder[index])),
        },
    }


@demo("Seek modes: exact, approximate and custom frame mappings", requires=("ffmpeg",))
def seek_modes(frames: int = 240, keyframe_every: int = 24) -> dict[str, Any]:
    """Three ways for the decoder to learn where frame i lives in the file.

    exact (default) scans all packets once when the decoder is built, so
    frame i is always frame i. approximate trusts the header (frame rate and
    duration) and computes positions, which skips the scan; on a constant
    frame rate file like this one both return identical frames, while on a
    variable frame rate file or one with a wrong header approximate can be
    off. custom_frame_mappings supplies the scan result yourself (for example
    precomputed with ffprobe), so you get exact seeking without the scan.
    """
    clip = make_clip(frames=frames, keyframe_every=keyframe_every)
    wanted = [0, frames // 3, frames - 1]

    # Build the mapping that ffprobe would print, from a Demuxer scan:
    # one entry per frame with integer pts and duration in time-base units.
    stream = dec.Demuxer(clip).streams[0]
    index = stream.scan()
    time_base = stream.metadata.time_base
    mapping = {
        "frames": [
            {"pts": round(p / time_base), "duration": round(d / time_base), "key_frame": int(k)}
            for p, d, k in zip(
                index.pts_seconds.tolist(),
                index.duration_seconds.tolist(),
                index.is_key_frame.tolist(),
                strict=True,
            )
        ]
    }
    rows, decoded = [], {}
    for mode in ("exact", "approximate", "custom_frame_mappings"):
        start = time.perf_counter()
        if mode == "custom_frame_mappings":
            decoder = dec.VideoDecoder(clip, custom_frame_mappings=json.dumps(mapping))
        else:
            decoder = dec.VideoDecoder(clip, seek_mode=mode)
        built = time.perf_counter() - start
        start = time.perf_counter()
        batch = decoder.get_frames_at(wanted)
        decoded[mode] = batch.data
        meta = decoder.metadata
        rows.append(
            {
                "mode": mode,
                "construct (ms)": round(1000 * built, 2),
                "decode 3 frames (ms)": round(1000 * (time.perf_counter() - start), 2),
                "num_frames": meta.num_frames,
                # None unless the decoder scanned the file itself.
                "num_frames_from_content": meta.num_frames_from_content,
                "pts of frames": [round(float(p), 3) for p in batch.pts_seconds],
            }
        )
    return {
        "rows": rows,
        "keyframes": index.key_frame_indices.tolist(),
        "same frames in all modes": all(
            torch.equal(decoded["exact"], other) for other in decoded.values()
        ),
    }


@demo("Decoder options and sources", requires=("ffmpeg",))
def options() -> dict[str, Any]:
    """dimension_order, output_dtype, num_ffmpeg_threads, the accepted sources, cpu_fallback."""
    clip = make_clip()
    nchw = dec.VideoDecoder(clip)
    # NHWC is FFmpeg's native layout: contiguous, and what PIL or matplotlib want.
    nhwc = dec.VideoDecoder(clip, dimension_order="NHWC")
    rows = [
        {
            "option": 'dimension_order="NCHW" (default)',
            "frame shape": tuple(nchw[0].shape),
            "contiguous": nchw[0].is_contiguous(),
            "dtype": str(nchw[0].dtype),
        },
        {
            "option": 'dimension_order="NHWC"',
            "frame shape": tuple(nhwc[0].shape),
            "contiguous": nhwc[0].is_contiguous(),
            "dtype": str(nhwc[0].dtype),
        },
    ]
    for dtype in (torch.float32, "auto"):
        # float32 is scaled to [0, 1]; "auto" picks uint8 for 8-bit (SDR)
        # video and float32 for HDR, so it never loses precision.
        frame = dec.VideoDecoder(clip, output_dtype=dtype)[0]
        rows.append(
            {
                "option": f"output_dtype={dtype}",
                "frame shape": tuple(frame.shape),
                "contiguous": frame.is_contiguous(),
                "dtype": str(frame.dtype),
                "max value": float(frame.max()),
            }
        )
    # More FFmpeg threads help one big decoder; with many decoders running in
    # parallel (DataLoader workers) 1 thread each avoids oversubscription.
    threads = {}
    for n in (1, 2, 0):
        start = time.perf_counter()
        dec.VideoDecoder(clip, num_ffmpeg_threads=n)[:]
        threads[f"num_ffmpeg_threads={n}" + (" (FFmpeg decides)" if n == 0 else "")] = round(
            1000 * (time.perf_counter() - start), 2
        )
    # Any of these sources gives the same frames.
    raw = bytes(clip.numpy())
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.mp4"
        path.write_bytes(raw)
        sources = {
            "pathlib.Path": path,
            "str path": str(path),
            "bytes": raw,
            "uint8 tensor": clip,
            # File-like objects are read on demand: only the needed bytes are
            # fetched, which matters for large remote files.
            "file-like (io.BytesIO)": io.BytesIO(raw),
        }
        same = {
            name: bool(torch.equal(dec.VideoDecoder(src)[7], nchw[7]))
            for name, src in sources.items()
        }
    fallback = nchw.cpu_fallback
    return {
        "rows": rows,
        "decode all frames (ms)": threads,
        "same frame from every source": same,
        "cpu_fallback": {
            "type": type(fallback).__name__,
            "is a CpuFallbackStatus": isinstance(fallback, dec.CpuFallbackStatus),
            # Only meaningful for CUDA decoding (NVDEC may fall back to CPU
            # for unsupported codecs); on a CPU decoder it is known at once.
            "status_known": fallback.status_known,
            "bool (fell back)": bool(fallback),
            "str": str(fallback),
        },
        "stream_index": nchw.stream_index,
    }
