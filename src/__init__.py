"""MoodTune AI - Real-Time Mood-Based Music Recommendation System."""

import os
from pathlib import Path

# Compatibility with protobuf >= 4.x and tensorflow 2.10 on Python 3.8+
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Ensure DeepFace has a writable home directory even in restricted environments
if "DEEPFACE_HOME" not in os.environ:
    default_home = Path.home()
    test_dir = default_home / ".deepface"
    try:
        test_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        local_cache = Path(__file__).resolve().parent.parent / "data" / "deepface_cache"
        local_cache.mkdir(parents=True, exist_ok=True)
        os.environ["DEEPFACE_HOME"] = str(local_cache)
