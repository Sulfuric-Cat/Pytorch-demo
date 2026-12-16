"""Check that torchcodec/01 shows what its comments claim about video decoding."""

from __future__ import annotations

import pytest

pytest.importorskip("torchcodec")

from torch_tour.ecosystem.torchcodec import t01_video_decoding as topic
from torch_tour.env import missing

pytestmark = pytest.mark.skipif(missing("ffmpeg") is not None, reason="needs FFmpeg")


def test_metadata_header_and_content_agree_on_a_clean_clip():
    out = topic.metadata(frames=48, fps=24)
    s = out["summary"]
    assert s["num_frames"] == 48
    assert s["num_frames (header / content)"] == "48 / 48"
    assert s["duration_seconds"] == pytest.approx(2.0)
    assert out["container"]["best_video_stream_index"] == 0
    assert out["container"]["best_audio_stream_index"] is None
    assert out["container"]["is a VideoStreamHeaderMetadata"]


def test_indexing_returns_bare_noncontiguous_tensors():
    out = topic.indexing(index=5, start=0, stop=48, step=6)
    assert tuple(out["frames"].shape) == (8, 3, 64, 64)
    facts = out["facts"]
    assert facts["len(decoder)"] == 48
    assert facts["decoder[-1] equals decoder[len - 1]"]
    # NCHW is a permuted view of FFmpeg's HWC buffer.
    assert facts["decoder[0].is_contiguous()"] is False
    assert facts["decoder[0].stride()"] == (1, 192, 3)


def test_time_methods_return_the_frame_on_screen():
    out = topic.access_methods(index=10, seconds=0.99, start=0.5, stop=1.0, fps=6.0)
    rows = {row["call"]: row for row in out["rows"]}
    # 0.99 s falls inside frame 23 (0.958 s to 1.0 s).
    assert rows["get_frame_played_at(0.99)"]["pts_seconds"] == [0.958]
    assert rows["get_frame_at(10)"]["pts_seconds"] == [0.417]
    # Half a second at 24 fps is 12 frames; resampled at 6 fps it is 3.
    assert rows["get_frames_played_in_range(0.5, 1.0)"]["data shape"][0] == 12
    resampled = rows["get_frames_played_in_range(0.5, 1.0, fps=6.0)"]
    assert resampled["pts_seconds"] == [0.5, 0.667, 0.833]
    assert resampled["duration_seconds"] == pytest.approx(1 / 6, abs=1e-4)
    assert rows["get_all_frames(fps=6.0)"]["data shape"][0] == 12
    assert out["facts"]["type(batch[0])"] == "FrameBatch"
    assert out["facts"]["get_frame_at(i).data equals decoder[i]"]


def test_all_seek_modes_agree_on_constant_frame_rate():
    out = topic.seek_modes(frames=96, keyframe_every=24)
    assert out["same frames in all modes"]
    assert out["keyframes"] == [0, 24, 48, 72]
    by_mode = {row["mode"]: row for row in out["rows"]}
    assert by_mode["exact"]["num_frames_from_content"] == 96
    # Approximate mode never scans, so it knows nothing from the content.
    assert by_mode["approximate"]["num_frames_from_content"] is None


def test_options():
    out = topic.options()
    rows = {row["option"]: row for row in out["rows"]}
    assert rows['dimension_order="NHWC"']["frame shape"] == (64, 64, 3)
    assert rows['dimension_order="NHWC"']["contiguous"]
    assert rows["output_dtype=torch.float32"]["max value"] <= 1.0
    assert rows["output_dtype=auto"]["dtype"] == "torch.uint8"
    assert all(out["same frame from every source"].values())
    assert out["cpu_fallback"]["status_known"] and not out["cpu_fallback"]["bool (fell back)"]
