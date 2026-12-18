# Real-frame fixture for the sensor-profile tests

Frames from the NVARC Field Day 2016 drone video by Nashoba Valley Amateur Radio Club / James Hein,
licensed CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/).
Source: https://archive.org/details/youtube-V0ogJzlli4k (1920x1080 VP9).

Changes: 8 frames picked for their straight edges.
- `sensor_<frame>.jpg`: the frame's 960x540 centre crop at native resolution (stands in for a sensor), JPEG q90.
- `source_<frame>.jpg`: the whole frame downscaled x3 with INTER_AREA (stands in for a sharper curated source), JPEG q95.

Used by tests/test_sensor_real_frames.py.
