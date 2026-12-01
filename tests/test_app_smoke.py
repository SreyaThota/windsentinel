"""Smoke tests verifying the Streamlit app and pages render without runtime exceptions."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_entrypoint_and_pages_render_cleanly() -> None:
    root_dir = Path(__file__).resolve().parents[1]
    app_dir = str(root_dir / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)

    for rel_path in [
        "app/streamlit_app.py",
        "app/app_pages/fleet_overview.py",
        "app/app_pages/turbine_detail.py",
        "app/app_pages/alert_inbox.py",
        "app/app_pages/how_it_works.py",
    ]:
        at = AppTest.from_file(root_dir / rel_path, default_timeout=25).run()
        assert len(at.exception) == 0, f"{rel_path} raised: {[e.value for e in at.exception]}"
