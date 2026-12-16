"""torchcodec/05 · Demuxing and packet-level decoding.

New in torchcodec 1.0: the building blocks VideoDecoder and AudioDecoder are
made of, exposed one by one. A Demuxer reads compressed packets from a
container; a packet decoder turns packets into raw frames in the codec's own
pixel or sample format; a converter turns those into RGB frames or float
samples. Taking the pipeline apart shows what a "frame" costs: packets arrive
in decoding order, not display order, a decoder holds some back, and reaching
a frame means starting at the keyframe before it. It also lets packets travel
between processes and come from sources that are not files.

Docs: https://meta-pytorch.org/torchcodec/stable/api_ref_decoders.html
      https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.Demuxer.html
      https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.VideoPacketDecoder.html
      https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.FrameIndex.html
"""

from __future__ import annotations

import dataclasses
import io
import math
import pickle
from typing import Any

import torch

from torch_tour import data
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

dec = optional_import("torchcodec.decoders")
enc = optional_import("torchcodec.encoders")

_DOCS = "https://meta-pytorch.org/torchcodec/stable"
_D = "torchcodec.decoders"

TOPIC = Topic(
    id="torchcodec/05",
    title="Demuxing and packet-level decoding",
    summary=(
        "Demuxer, Packet, VideoPacketDecoder and AudioPacketDecoder, RawFrame and "
        "RawAudioSamples, ColorConverter and AudioConverter: a packet table with pts, dts, "
        "size and keyframes, decoder delay and drain, YUV planes, an exact seek built from a "
        "FrameIndex scan, interleaved audio and video, codec parameters, and packets that "
        "travel by pickle or come from raw bytes."
    ),
    requires=("lib:torchcodec", "ffmpeg"),
    apis=(
        Api(f"{_D}.Demuxer"),
        Api(f"{_D}.Demuxer.__next__"),
        Api(f"{_D}.Demuxer.seek"),
        Api(f"{_D}.DemuxerMetadata"),
        Api(f"{_D}.DemuxerMetadata.best_video_stream_index"),
        Api(f"{_D}.DemuxerMetadata.best_audio_stream_index"),
        Api(f"{_D}.DemuxerMetadata.duration_seconds_from_header"),
        Api(f"{_D}.DemuxerMetadata.bit_rate_from_header"),
        Api(f"{_D}.VideoStream"),
        Api(f"{_D}.VideoStream.metadata"),
        Api(f"{_D}.VideoStream.codec_parameters"),
        Api(f"{_D}.VideoStream.scan"),
        Api(f"{_D}.AudioStream"),
        Api(f"{_D}.AudioStream.metadata"),
        Api(f"{_D}.AudioStream.codec_parameters"),
        Api(f"{_D}.VideoStreamHeaderMetadata"),
        Api(f"{_D}.AudioStreamHeaderMetadata"),
        Api(f"{_D}.FrameIndex"),
        Api(f"{_D}.FrameIndex.pts_seconds"),
        Api(f"{_D}.FrameIndex.duration_seconds"),
        Api(f"{_D}.FrameIndex.is_key_frame"),
        Api(f"{_D}.FrameIndex.key_frame_indices"),
        Api(f"{_D}.FrameIndex.num_frames_from_content"),
        Api(f"{_D}.FrameIndex.begin_stream_seconds_from_content"),
        Api(f"{_D}.FrameIndex.end_stream_seconds_from_content"),
        Api(f"{_D}.FrameIndex.average_fps_from_content"),
        Api(f"{_D}.FrameIndex.index_at"),
        Api(f"{_D}.FrameIndex.key_frame_seconds_for"),
        Api(f"{_D}.Packet"),
        Api(f"{_D}.Packet.data"),
        Api(f"{_D}.Packet.pts"),
        Api(f"{_D}.Packet.dts"),
        Api(f"{_D}.Packet.duration"),
        Api(f"{_D}.Packet.flags"),
        Api(f"{_D}.Packet.side_data"),
        Api(f"{_D}.Packet.stream_index"),
        Api(f"{_D}.Packet.from_bytes"),
        Api(f"{_D}.Packet.from_tensor"),
        Api(f"{_D}.VideoCodecParameters"),
        Api(f"{_D}.VideoCodecParameters.codec"),
        Api(f"{_D}.VideoCodecParameters.video_delay"),
        Api(f"{_D}.AudioCodecParameters"),
        Api(f"{_D}.AudioCodecParameters.frame_size"),
        Api(f"{_D}.AudioCodecParameters.initial_padding"),
        Api(f"{_D}.VideoPacketDecoder"),
        Api(f"{_D}.VideoPacketDecoder.decode"),
        Api(f"{_D}.VideoPacketDecoder.drain"),
        Api(f"{_D}.VideoPacketDecoder.reset"),
        Api(f"{_D}.AudioPacketDecoder"),
        Api(f"{_D}.AudioPacketDecoder.decode"),
        Api(f"{_D}.AudioPacketDecoder.drain"),
        Api(f"{_D}.AudioPacketDecoder.reset"),
        Api(f"{_D}.RawFrame"),
        Api(f"{_D}.RawFrame.planes"),
        Api(f"{_D}.RawFrame.pixel_format"),
        Api(f"{_D}.RawFrame.color_space"),
        Api(f"{_D}.RawFrame.color_range"),
        Api(f"{_D}.RawFrame.color_primaries"),
        Api(f"{_D}.RawFrame.color_transfer_characteristic"),
        Api(f"{_D}.RawFrame.bit_depth"),
        Api(f"{_D}.RawFrame.width"),
        Api(f"{_D}.RawFrame.height"),
        Api(f"{_D}.RawFrame.rotation"),
        Api(f"{_D}.RawFrame.pts"),
        Api(f"{_D}.RawFrame.pts_seconds"),
        Api(f"{_D}.RawFrame.duration_seconds"),
        Api(f"{_D}.RawFrame.storage_cuda"),
        Api(f"{_D}.RawAudioSamples"),
        Api(f"{_D}.RawAudioSamples.data"),
        Api(f"{_D}.RawAudioSamples.num_channels"),
        Api(f"{_D}.RawAudioSamples.num_samples"),
        Api(f"{_D}.RawAudioSamples.sample_rate"),
        Api(f"{_D}.RawAudioSamples.pts"),
        Api(f"{_D}.RawAudioSamples.pts_seconds"),
        Api(f"{_D}.RawAudioSamples.duration_seconds"),
        Api(f"{_D}.ColorConverter"),
        Api(f"{_D}.ColorConverter.convert"),
        Api(f"{_D}.AudioConverter"),
        Api(f"{_D}.AudioConverter.convert"),
        Api(f"{_D}.AudioConverter.drain"),
        Api(f"{_D}.AudioConverter.reset"),
    ),
    docs=(
        f"{_DOCS}/api_ref_decoders.html",
        f"{_DOCS}/generated_examples/index.html",
    ),
)


def video_file(frames: int = 48, keyframe_every: int = 12) -> torch.Tensor:
    """An H.264 MP4 of the moving square. x264 uses B-frames by default, which
    is what makes decoding order differ from display order."""
    video = data.moving_square_video(frames=frames, size=64)
    return enc.VideoEncoder(video, frame_rate=24).to_tensor(
        "mp4", codec="libx264", crf=18, extra_options={"g": keyframe_every}
    )


def av_file(seconds: float = 2.0) -> bytes:
    """An MP4 file with one video and one AAC audio stream, written by the multi-stream Encoder."""
    fps, rate = 24, 16000
    frames = int(seconds * fps)
    t = torch.arange(int(seconds * rate)) / rate
    tone = 0.5 * torch.sin(2 * math.pi * 440 * t)
    stereo = torch.stack([tone, 0.5 * torch.sin(2 * math.pi * 660 * t)])
    buffer = io.BytesIO()
    encoder = enc.Encoder()
    video = encoder.add_video(height=64, width=64, frame_rate=fps, codec="libx264", crf=18)
    audio = encoder.add_audio(sample_rate=rate, num_channels=2)
    with encoder.open_file_like(buffer, format="mp4"):
        video.add_frames(data.moving_square_video(frames=frames, size=64))
        audio.add_samples(stereo)
    return buffer.getvalue()


def _fields(obj: Any) -> list[dict[str, str]]:
    """Every dataclass field as a row; long binary values are summarised."""
    rows = []
    for field in dataclasses.fields(obj):
        if field.name.startswith("_"):
            continue
        value = getattr(obj, field.name)
        text = f"{len(value)} bytes" if isinstance(value, bytes) else str(value)
        rows.append({"field": field.name, "value": text})
    return rows


@demo("Packets: decoding order, display order and keyframes", requires=("ffmpeg",))
def packets(frames: int = 48, keyframe_every: int = 12) -> dict[str, Any]:
    """Iterate a Demuxer and tabulate every compressed packet.

    pts says when a frame is shown, dts when it must be decoded. With
    B-frames (frames predicted from a later frame too) the later frame has
    to be decoded first, so pts jumps around while dts rises steadily.
    Keyframes (flags & 1) are self-contained and much larger.
    """
    blob = video_file(frames, keyframe_every)
    demuxer = dec.Demuxer(blob, streams="video")
    (stream,) = demuxer.streams
    time_base = stream.metadata.time_base
    rows = []
    # Iterating calls Demuxer.__next__ until the container ends.
    for order, packet in enumerate(demuxer):
        rows.append(
            {
                "decode order": order,
                "stream_index": packet.stream_index,
                "pts": packet.pts,
                "dts": packet.dts,
                "pts (s)": round(float(packet.pts * time_base), 4),
                "duration": packet.duration,
                "size (bytes)": packet.data.numel(),
                "keyframe": bool(packet.flags & 1),
                "side_data": list(packet.side_data),
            }
        )
    meta = demuxer.metadata
    return {
        "rows": rows,
        "container": {
            "metadata type": type(meta).__name__,
            "is a DemuxerMetadata": isinstance(meta, dec.DemuxerMetadata),
            "duration_seconds_from_header": meta.duration_seconds_from_header,
            "bit_rate_from_header": meta.bit_rate_from_header,
            "best_video_stream_index": meta.best_video_stream_index,
            "best_audio_stream_index": meta.best_audio_stream_index,
            "stream": repr(stream),
            "stream.metadata type": type(stream.metadata).__name__,
            "is a VideoStreamHeaderMetadata": isinstance(
                stream.metadata, dec.VideoStreamHeaderMetadata
            ),
            "time_base": str(time_base),
            "pts in decode order is sorted": [r["pts"] for r in rows]
            == sorted(r["pts"] for r in rows),
            "dts in decode order is sorted": [r["dts"] for r in rows]
            == sorted(r["dts"] for r in rows),
        },
        "codec parameters": _fields(stream.codec_parameters),
    }


@demo("Packet decoder: delay, drain, raw YUV planes and color conversion", requires=("ffmpeg",))
def decode_packets(frames: int = 24) -> dict[str, Any]:
    """Feed packets one at a time and record what comes out of the decoder.

    A decoder may need several packets before it can output anything (the
    codec parameters' video_delay says how many) and keeps the last frames
    until drain() says the stream has ended. What it returns are RawFrames:
    planes in the codec's pixel format (here Y at full size, U and V at half
    width and height) whose rows are padded, so they are strided views.
    ColorConverter turns them into the same RGB tensor VideoDecoder gives.
    """
    blob = video_file(frames)
    demuxer = dec.Demuxer(blob)
    (stream,) = demuxer.streams
    params = stream.codec_parameters
    decoder = dec.VideoPacketDecoder(params)
    converter = dec.ColorConverter()
    timeline, raw_frames = [], []
    for i, packet in enumerate(demuxer):
        out = decoder.decode(packet)
        raw_frames += out
        timeline.append({"packet in": i, "pts in": packet.pts, "frames out": [f.pts for f in out]})
    # Nothing more will come; the decoder hands back what it was holding.
    tail = decoder.drain()
    raw_frames += tail
    timeline.append({"packet in": "drain()", "pts in": None, "frames out": [f.pts for f in tail]})
    frame = raw_frames[5]
    y, u, v = frame.planes
    rgb = converter.convert(frame)
    reference = dec.VideoDecoder(blob)[5]
    return {
        "timeline": timeline,
        "facts": {
            "isinstance RawFrame": isinstance(frame, dec.RawFrame),
            "video_delay (codec parameters)": params.video_delay,
            "codec": params.codec,
            "frames before the first output": next(
                i for i, row in enumerate(timeline) if row["frames out"]
            ),
            "frames returned by drain()": len(tail),
            "output pts are in display order": [f.pts for f in raw_frames]
            == sorted(f.pts for f in raw_frames),
        },
        "raw frame 5": {
            "pixel_format": frame.pixel_format,
            "width x height": f"{frame.width} x {frame.height}",
            "bit_depth": frame.bit_depth,
            "color_space": frame.color_space,
            "color_range": frame.color_range,
            "color_primaries": frame.color_primaries,
            "color_transfer_characteristic": frame.color_transfer_characteristic,
            "rotation": frame.rotation,
            "pts (time-base units)": frame.pts,
            "pts_seconds": frame.pts_seconds,
            "duration_seconds": frame.duration_seconds,
            # Only set for frames decoded on a CUDA device.
            "storage_cuda": frame.storage_cuda,
            "planes (shape, stride)": [(tuple(p.shape), p.stride()) for p in frame.planes],
            "Y plane contiguous": y.is_contiguous(),
            "ColorConverter output": f"{type(rgb).__name__} {tuple(rgb.data.shape)}",
            "equals VideoDecoder()[5]": bool(torch.equal(rgb.data, reference)),
        },
        "planes": {"Y (luma)": y.clone(), "U (blue diff)": u.clone(), "V (red diff)": v.clone()},
    }


@demo("Exact seek from a FrameIndex", requires=("ffmpeg",))
def exact_seek(target: float = 1.3, frames: int = 48, keyframe_every: int = 12) -> dict[str, Any]:
    """Reach the frame on screen at `target` seconds the way exact mode does.

    scan() reads every packet header once (no decoding) and returns a
    FrameIndex. index_at finds the frame, key_frame_seconds_for the keyframe
    to seek to; after Demuxer.seek every decoder must be reset(), then frames
    before the target are decoded and dropped. Their number is the hidden
    price of a seek, and it grows with the keyframe interval.
    """
    blob = video_file(frames, keyframe_every)
    demuxer = dec.Demuxer(blob)
    (stream,) = demuxer.streams
    # scan() must come before any packet is read from this demuxer.
    index = stream.scan()
    wanted = index.index_at(target)
    want_pts = float(index.pts_seconds[wanted])
    seek_to = index.key_frame_seconds_for(want_pts)
    decoder = dec.VideoPacketDecoder(stream.codec_parameters)
    demuxer.seek(seek_to)
    decoder.reset()
    decoded: list[float] = []
    found = None

    def take(raw_frames: list) -> Any:
        for raw in raw_frames:
            decoded.append(raw.pts_seconds)
            if math.isclose(raw.pts_seconds, want_pts):
                return raw
        return None

    for packet in demuxer:
        found = take(decoder.decode(packet))
        if found is not None:
            break
    if found is None:
        found = take(decoder.drain())
    frame = dec.ColorConverter().convert(found).data
    step = float(index.duration_seconds[0])
    return {
        "frame": frame,
        # For a timeline figure: (pts list, duration list) per row.
        "timeline": {
            "keyframes": (
                index.pts_seconds[index.key_frame_indices].tolist(),
                [step] * len(index.key_frame_indices),
            ),
            "decoded and dropped": (decoded[:-1], [step] * (len(decoded) - 1)),
            "the wanted frame": ([want_pts], [step]),
        },
        "duration": index.end_stream_seconds_from_content,
        "keyframes (s)": index.pts_seconds[index.key_frame_indices].tolist(),
        "facts": {
            "num_frames_from_content": index.num_frames_from_content,
            "len(index)": len(index),
            "begin / end (s)": (
                f"{index.begin_stream_seconds_from_content} / {index.end_stream_seconds_from_content}"
            ),
            "average_fps_from_content": index.average_fps_from_content,
            "key_frame_indices": index.key_frame_indices.tolist(),
            "is_key_frame (first 14)": index.is_key_frame[:14].int().tolist(),
            "duration_seconds[0]": float(index.duration_seconds[0]),
            f"index_at({target})": wanted,
            "seek to keyframe at (s)": seek_to,
            "frames decoded to get there": len(decoded),
            "equals VideoDecoder.get_frame_played_at": bool(
                torch.equal(frame, dec.VideoDecoder(blob).get_frame_played_at(target).data)
            ),
            "index_at for a tensor of times": index.index_at(
                torch.tensor([0.0, 0.5, 1.0])
            ).tolist(),
        },
    }


@demo("Interleaved audio and video, AudioConverter", requires=("ffmpeg",))
def audio_and_video(sample_rate: int = 8000, num_channels: int = 1) -> dict[str, Any]:
    """Follow both streams of one file and route each packet by stream_index.

    The muxer interleaves the streams roughly in timestamp order, so a player
    never has to read far ahead in either one. Audio packets decode to
    RawAudioSamples in the
    codec's own sample format; an AudioConverter makes float32 in [-1, 1] at
    the rate and channel count you ask for. A resampler keeps a few samples
    of history, so the converter also has a drain().
    """
    blob = av_file()
    demuxer = dec.Demuxer(blob, streams=("video", "audio"))
    video, audio = demuxer.streams
    decoders = {
        video.index: dec.VideoPacketDecoder(video.codec_parameters),
        audio.index: dec.AudioPacketDecoder(audio.codec_parameters),
    }
    converter = dec.AudioConverter(sample_rate=sample_rate, num_channels=num_channels)
    order, raw_audio, chunks, frames = [], [], [], 0
    for packet in demuxer:
        order.append("V" if packet.stream_index == video.index else "A")
        for out in decoders[packet.stream_index].decode(packet):
            if packet.stream_index == audio.index:
                raw_audio.append(out)
                chunks.append(converter.convert(out).data)
            else:
                frames += 1
    for out in decoders[audio.index].drain():
        raw_audio.append(out)
        chunks.append(converter.convert(out).data)
    frames += len(decoders[video.index].drain())
    chunks.append(converter.drain().data)
    samples = torch.cat(chunks, dim=1)
    reference = dec.AudioDecoder(blob, sample_rate=sample_rate, num_channels=num_channels)
    expected = reference.get_all_samples().data
    first = raw_audio[0]
    audio_params = audio.codec_parameters
    # reset() clears the decoder and resampler state, as required after a seek.
    decoders[audio.index].reset()
    converter.reset()
    n = min(samples.shape[1], expected.shape[1])
    return {
        # V = video packet, A = audio packet, in file order.
        "interleaving": "".join(order),
        "samples": samples,
        "sample_rate": sample_rate,
        "facts": {
            "video frames decoded": frames,
            "audio packets": order.count("A"),
            "AudioStream.metadata type": type(audio.metadata).__name__,
            "is an AudioStreamHeaderMetadata": isinstance(
                audio.metadata, dec.AudioStreamHeaderMetadata
            ),
            "is an AudioStream": isinstance(audio, dec.AudioStream),
            "is a VideoStream": isinstance(video, dec.VideoStream),
            "codec": audio_params.codec,
            "frame_size (samples per packet)": audio_params.frame_size,
            "initial_padding": audio_params.initial_padding,
            "RawAudioSamples dtype": str(first.data.dtype),
            "RawAudioSamples num_channels x num_samples": (
                f"{first.num_channels} x {first.num_samples}"
            ),
            "RawAudioSamples sample_rate": first.sample_rate,
            "first pts / pts_seconds / duration_seconds": (
                f"{first.pts} / {first.pts_seconds} / {first.duration_seconds:.4f}"
            ),
            "is a RawAudioSamples": isinstance(first, dec.RawAudioSamples),
            "converted shape": tuple(samples.shape),
            "AudioDecoder shape": tuple(expected.shape),
            "max difference to AudioDecoder": float((samples[:, :n] - expected[:, :n]).abs().max()),
        },
        "audio codec parameters": _fields(audio_params),
    }


@demo("Packets without a demuxer: bytes, tensors and pickles", requires=("ffmpeg",))
def portable_packets(frames: int = 24) -> dict[str, Any]:
    """Packets and codec parameters are plain data, so decoding can happen elsewhere.

    A packet pickles as its bytes plus timestamps, and codec parameters are a
    picklable dataclass, so a reader process can demux and send packets to
    worker processes that decode. Packet.from_bytes and from_tensor build
    packets from compressed data that never was in a container (a network
    stream, a database row).
    """
    blob = video_file(frames)
    demuxer = dec.Demuxer(blob)
    (stream,) = demuxer.streams
    params = stream.codec_parameters
    stored = [(bytes(p.data.numpy()), p.pts, p.dts, p.duration, p.flags) for p in demuxer]
    # As a worker would receive them: rebuilt from bytes or from tensors.
    rebuilt = []
    for i, (payload, pts, dts, duration, flags) in enumerate(stored):
        if i % 2 == 0:
            rebuilt.append(
                dec.Packet.from_bytes(payload, pts=pts, dts=dts, duration=duration, flags=flags)
            )
        else:
            tensor = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
            rebuilt.append(
                dec.Packet.from_tensor(tensor, pts=pts, dts=dts, duration=duration, flags=flags)
            )
    shipped = pickle.loads(pickle.dumps((params, rebuilt)))
    worker_params, worker_packets = shipped
    decoder = dec.VideoPacketDecoder(worker_params)
    converter = dec.ColorConverter()
    out = []
    for packet in worker_packets:
        out += [converter.convert(raw).data for raw in decoder.decode(packet)]
    out += [converter.convert(raw).data for raw in decoder.drain()]
    reference = dec.VideoDecoder(blob)[:]
    return {
        "packets": len(stored),
        "pickled bytes (params + packets)": len(pickle.dumps((params, rebuilt))),
        "encoded file bytes": blob.numel(),
        "codec parameters survive pickling": worker_params == params,
        "is a VideoCodecParameters": isinstance(params, dec.VideoCodecParameters),
        "is an AudioCodecParameters": isinstance(params, dec.AudioCodecParameters),
        "frames decoded from rebuilt packets": len(out),
        "identical to VideoDecoder": len(out) == len(reference)
        and all(torch.equal(a, b) for a, b in zip(out, reference, strict=True)),
        "is a Packet": isinstance(worker_packets[0], dec.Packet),
    }
