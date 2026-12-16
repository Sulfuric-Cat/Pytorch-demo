"""Check torchcodec/03's claims about encoding quality, samplers and decoder transforms."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("torchcodec")

from torch_tour.ecosystem.torchcodec import t03_encoding_samplers as topic
from torch_tour.env import missing

pytestmark = pytest.mark.skipif(missing("ffmpeg") is not None, reason="needs FFmpeg")


def test_lower_crf_is_larger_and_better_and_444_beats_420():
    out = topic.crf_sweep(codec="libx264", crfs="0,30,51")
    c420, c444 = out["curves"]["yuv420p"], out["curves"]["yuv444p"]
    assert c420["bytes"] == sorted(c420["bytes"], reverse=True)
    assert c420["PSNR (dB)"] == sorted(c420["PSNR (dB)"], reverse=True)
    # At crf 0, 4:2:0 chroma caps quality far below 4:4:4.
    assert c444["PSNR (dB)"][0] > c420["PSNR (dB)"][0] + 10


def test_rgb_is_exactly_lossless_and_presets_trade_size():
    rows = {r["setting"]: r for r in topic.encoder_options(frames=16)["rows"]}
    rgb = rows.get("x264rgb rgb24, crf 0")
    if rgb is not None:
        assert rgb["PSNR (dB)"] == math.inf
    assert (
        rows["x264 crf 23, preset veryslow"]["bytes"]
        < rows["x264 crf 23, preset ultrafast"]["bytes"]
    )


def test_multi_stream_file_has_both_streams():
    out = topic.multi_stream(chunks=2, frames_per_chunk=12)
    assert [s["media_type"] for s in out["streams"]] == ["video", "audio"]
    assert out["facts"]["decoded video frames"] == 24
    # One second of audio; Vorbis may pad the last block by a few hundred samples.
    channels, samples = out["facts"]["decoded audio shape"]
    assert channels == 1 and 16000 <= samples < 16000 + 1024
    assert out["facts"]["frames via open_file + close"] == 24


def test_samplers_shapes_and_spacing():
    out = topic.clip_samplers(num_clips=3, frames_per_clip=4, index_spacing=2, seconds_spacing=0.25)
    assert out["shapes"]["clips_at_regular_indices"] == (3, 4, 3, 48, 48)
    # Two frames apart at 24 fps.
    gaps = out["pts"]["clips_at_regular_indices"].diff(dim=1)
    assert torch.allclose(gaps, torch.full_like(gaps, 2 / 24))
    gaps = out["pts"]["clips_at_random_timestamps"].diff(dim=1)
    assert torch.allclose(gaps, torch.full_like(gaps, 0.25), atol=1 / 24)
    # A 4 s video with a clip start every second: 4 clips.
    assert out["shapes"]["clips_at_regular_timestamps"][0] == 4


def test_random_sampler_is_seeded_and_leaves_global_rng_alone():
    state = torch.get_rng_state()
    a = topic.clip_samplers(seed=1)["pts"]["clips_at_random_indices"]
    b = topic.clip_samplers(seed=1)["pts"]["clips_at_random_indices"]
    assert torch.equal(a, b)
    assert torch.equal(state, torch.get_rng_state())


def test_policies():
    rows = {r["policy"]: r for r in topic.policies(start=30, spacing=6)["rows"]}
    assert rows["repeat_last"]["clip 0 frames"] == [30, 36, 42, 42, 42]
    assert rows["wrap"]["clip 0 frames"] == [30, 36, 42, 30, 36]
    assert str(rows["error"]["clip 0 frames"]).startswith("ValueError")


def test_decoder_transforms_match_doing_it_after():
    out = topic.decoder_transforms(height=48, width=64, crop=40)
    rows = {r["transform"]: r for r in out["rows"]}
    assert rows["Resize"]["output shape"] == (48, 3, 48, 64)
    assert rows["Resize"]["mean abs diff to doing it after (0-255)"] < 2
    assert rows["CenterCrop"]["mean abs diff to doing it after (0-255)"] == 0
    assert rows["RandomCrop"]["bytes held"] < rows["RandomCrop"]["full decode bytes"]
