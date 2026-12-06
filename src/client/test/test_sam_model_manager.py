import io
from urllib.error import URLError

import pytest

from bats_client.utils import sam_model_manager
from bats_client.utils.sam_model_manager import SAMModelManager


class _FakeResponse(io.BytesIO):
    """Minimal stand-in for the object returned by urllib.request.urlopen."""

    def __init__(self, payload: bytes, send_length: bool = True, fail_after: int = None):
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))} if send_length else {}
        self._fail_after = fail_after
        self._reads = 0

    def read(self, size=-1):
        if self._fail_after is not None and self._reads >= self._fail_after:
            raise OSError("connection reset")
        self._reads += 1
        return super().read(size)


@pytest.fixture
def manager(tmp_path, monkeypatch):
    # small chunks so a few bytes produce several progress updates
    monkeypatch.setattr(sam_model_manager, "_DOWNLOAD_CHUNK_SIZE", 4)
    return SAMModelManager(cache_dir=str(tmp_path))


def _patch_urlopen(monkeypatch, response):
    calls = []

    def fake_urlopen(url):
        calls.append(url)
        return response

    monkeypatch.setattr(sam_model_manager.urllib.request, "urlopen", fake_urlopen)
    return calls


def test_download_reports_progress_and_writes_checkpoint(manager, monkeypatch, tmp_path):
    payload = b"0123456789"
    _patch_urlopen(monkeypatch, _FakeResponse(payload))
    progress = []

    path = manager.download_checkpoint("mobilesam", progress_callback=lambda d, t: progress.append((d, t)))

    assert path.read_bytes() == payload
    assert progress[0] == (0, len(payload))
    assert progress[-1] == (len(payload), len(payload))
    downloaded = [d for d, _ in progress]
    assert downloaded == sorted(downloaded)
    # no leftover temporary file
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_download_without_content_length_reports_zero_total(manager, monkeypatch):
    payload = b"abcdefgh"
    _patch_urlopen(monkeypatch, _FakeResponse(payload, send_length=False))
    progress = []

    manager.download_checkpoint("vit_b", progress_callback=lambda d, t: progress.append((d, t)))

    assert all(total == 0 for _, total in progress)
    assert progress[-1][0] == len(payload)


def test_failed_download_leaves_no_partial_checkpoint(manager, monkeypatch, tmp_path):
    _patch_urlopen(monkeypatch, _FakeResponse(b"0123456789", fail_after=1))

    with pytest.raises(URLError):
        manager.download_checkpoint("mobilesam")

    # neither a truncated checkpoint nor the .part file may remain,
    # otherwise the next start would try to load a corrupt model
    assert list(tmp_path.iterdir()) == []
    assert not manager.is_checkpoint_available("mobilesam")


def test_get_checkpoint_path_uses_cached_checkpoint(manager, monkeypatch):
    calls = _patch_urlopen(monkeypatch, _FakeResponse(b"unused"))
    assert not manager.is_checkpoint_available("mobilesam")

    cached = manager.cache_dir / manager._get_checkpoint_filename("mobilesam")
    cached.write_bytes(b"weights")
    progress = []

    path = manager.get_checkpoint_path("mobilesam", progress_callback=lambda d, t: progress.append((d, t)))

    assert path == cached
    assert manager.is_checkpoint_available("mobilesam")
    assert calls == []  # nothing downloaded
    assert progress == []


def test_get_checkpoint_path_downloads_missing_checkpoint(manager, monkeypatch):
    calls = _patch_urlopen(monkeypatch, _FakeResponse(b"weights"))
    progress = []

    path = manager.get_checkpoint_path("mobilesam", progress_callback=lambda d, t: progress.append((d, t)))

    assert path.read_bytes() == b"weights"
    assert calls == [SAMModelManager.CHECKPOINTS["mobilesam"]["url"]]
    assert progress[-1] == (7, 7)


def test_download_invalid_model_type(manager):
    with pytest.raises(ValueError):
        manager.download_checkpoint("vit_h")
