"""Check torchcodec/05's claims about demuxing and packet-level decoding."""

from __future__ import annotations

import pytest

pytest.importorskip("torchcodec")

from torch_tour.ecosystem.torchcodec import t05_demuxing as topic
from torch_tour.env import missing

pytestmark = pytest.mark.skipif(missing("ffmpeg") is not None, reason="needs FFmpeg")


def test_packets_arrive_in_decode_order_with_b_frames():
    out = topic.packets(frames=48, keyframe_every=12)
    rows = out["rows"]
    assert len(rows) == 48
    assert out["container"]["dts in decode order is sorted"]
    assert not out["container"]["pts in decode order is sorted"]
    keys = [r["decode order"] for r in rows if r["keyframe"]]
    assert len(keys) == 4
    # Keyframes are the largest packets.
    sizes = [r["size (bytes)"] for r in rows]
    assert max(sizes) == sizes[keys[0]]


def test_decoder_delay_and_drain():
    out = topic.decode_packets(frames=24)
    facts = out["facts"]
    assert facts["frames before the first output"] == facts["video_delay (codec parameters)"]
    assert facts["frames returned by drain()"] == facts["video_delay (codec parameters)"]
    assert facts["output pts are in display order"]
    raw = out["raw frame 5"]
    assert raw["pixel_format"] == "yuv420p"
    assert raw["planes (shape, stride)"][1][0] == (32, 32)
    assert raw["equals VideoDecoder()[5]"]


def test_exact_seek_matches_video_decoder():
    out = topic.exact_seek(target=1.3, frames=48, keyframe_every=12)
    facts = out["facts"]
    assert facts["index_at(1.3)"] == 31
    assert facts["seek to keyframe at (s)"] == 1.0
    # Frames 24 .. 31 are decoded to show frame 31.
    assert facts["frames decoded to get there"] == 8
    assert facts["equals VideoDecoder.get_frame_played_at"]
    assert facts["index_at for a tensor of times"] == [0, 12, 24]


def test_audio_and_video_streams():
    out = topic.audio_and_video(sample_rate=8000, num_channels=1)
    facts = out["facts"]
    assert set(out["interleaving"]) == {"A", "V"}
    assert facts["video frames decoded"] == 48
    assert facts["max difference to AudioDecoder"] == 0.0
    assert facts["frame_size (samples per packet)"] == 1024


def test_packets_survive_bytes_tensors_and_pickle():
    out = topic.portable_packets(frames=24)
    assert out["codec parameters survive pickling"]
    assert out["frames decoded from rebuilt packets"] == 24
    assert out["identical to VideoDecoder"]
