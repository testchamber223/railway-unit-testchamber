"""Streamlit script used by tests/test_ui_pages.py: the app's pages, opening the one
named in st.session_state["_page"] (AppTest cannot follow st.navigation URLs)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from ui import kit  # noqa: E402
from ui.views import (airflow_view, designer, home, inputs, results, sensors_view,  # noqa: E402
                      stops_view, view3d)

VIEWS = {"home": home.render, "designer": designer.render, "inputs": inputs.render,
         "results": results.render, "airflow": airflow_view.render, "stops": stops_view.render,
         "sensors": sensors_view.render, "view3d": view3d.render}
want = st.session_state.get("_page", "home")
kit.inject()
pages = {k: st.Page(fn, title=k, url_path=k, default=(k == want)) for k, fn in VIEWS.items()}
st.session_state["pages"] = pages
st.navigation(list(pages.values()), position="hidden").run()
kit.footer()
