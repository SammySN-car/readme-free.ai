import os
import subprocess
import sys

import pytest

from gdrive_downloader import extract_file_id


@pytest.mark.parametrize("url, expected", [
    ("https://drive.google.com/file/d/1AbC_d-9/view?usp=sharing", "1AbC_d-9"),
    ("https://drive.google.com/open?id=1AbC_d-9", "1AbC_d-9"),
    ("https://drive.google.com/uc?export=download&id=1AbC_d-9", "1AbC_d-9"),
    ("  1AbC_d-9  ", "1AbC_d-9"),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42", "yt_dQw4w9WgXcQ"),
    ("https://youtu.be/dQw4w9WgXcQ?si=xyz", "yt_dQw4w9WgXcQ"),
])
def test_known_forms(url, expected):
    assert extract_file_id(url) == expected


def test_unknown_link_id_is_stable_across_processes():
    url = "https://example.com/recordings/viva 7.mp4"
    code = "import sys; from gdrive_downloader import extract_file_id; print(extract_file_id(sys.argv[1]))"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ids = {
        subprocess.run([sys.executable, "-c", code, url], capture_output=True, text=True, check=True,
                       cwd=root, env={**os.environ, "PYTHONHASHSEED": seed}).stdout.strip()
        for seed in ("1", "2")
    }
    assert len(ids) == 1
    assert ids.pop() == extract_file_id(url)
    assert extract_file_id(url).startswith("video_")
