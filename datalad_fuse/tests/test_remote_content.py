from __future__ import annotations

import atexit
import os
from pathlib import Path
from typing import Any

import pytest

from datalad_fuse.adapter import (
    FileState,
    RemoteContent,
    RemoteFilesystemAdapter,
    _get_shared_adapter,
    get_shared_adapter,
)


@pytest.mark.ai_generated
def test_get_remote_content(url_dataset: Any) -> None:
    ds, data_files = url_dataset
    with RemoteFilesystemAdapter(ds.pathobj, caching=False) as adapter:
        for relpath in data_files:
            path = ds.pathobj / relpath
            state, key = adapter.get_file_state(path)
            content = adapter.get_remote_content(path)
            if state is FileState.NO_CONTENT:
                dsap, _ = adapter.resolve_dataset(path)
                urls = list(dsap.get_urls(str(key)))
                assert urls
                assert content == RemoteContent(key=key, urls=urls)
            else:
                assert content is None
        # A file that is not annexed
        assert adapter.get_remote_content(ds.pathobj / ".datalad" / "config") is None


@pytest.mark.ai_generated
def test_get_shared_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    registered: list[tuple[Any, tuple]] = []
    monkeypatch.setattr(
        atexit, "register", lambda func, *args: registered.append((func, args))
    )
    _get_shared_adapter.cache_clear()
    try:
        adapter = get_shared_adapter(caching=False, init_annex=False)
        # The same options, passed differently
        assert get_shared_adapter(False, False, False, None) is adapter
        assert get_shared_adapter(caching=False) is not adapter
        assert adapter.root == Path(os.path.abspath(os.sep))
        assert not adapter.caching
        assert not adapter.init_annex
        assert registered[0] == (adapter.__exit__, (None, None, None))
        assert len(registered) == 2
    finally:
        _get_shared_adapter.cache_clear()
