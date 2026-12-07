"""Railway HVAC virtual test facility -- user interface (Streamlit).

Run from the project folder:

    streamlit run ui/app.py

and the app opens in the browser at http://localhost:8501. Every screen only
DISPLAYS what the core.* code computes; no physics lives in ui/. The look
(fonts, colours, light and dark theme) is set in .streamlit/config.toml and
ui/kit.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The models solve many small systems; one BLAS thread is the fastest for them.
# Several threads spin on every core between calls (very slow on Windows) and
# starve the web server. Must be set before numpy is first imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # so "import core..." works under streamlit
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from ui import kit, models  # noqa: E402
from ui.views import (airflow_view, designer, history, home, inputs, results,  # noqa: E402
                      sensors_view, stops_view, view3d)

HERE = Path(__file__).parent
st.set_page_config(page_title="Railway HVAC · virtual test facility",
                   page_icon=str(HERE / "static" / "img" / "mark.svg"), layout="wide",
                   initial_sidebar_state="collapsed")
st.logo(str(HERE / "static" / "img" / "mark.svg"), size="large")
kit.inject()

pages = {
    "home": st.Page(home.render, title="Overview", url_path="overview", default=True),
    "designer": st.Page(designer.render, title="Coach designer", url_path="designer"),
    "inputs": st.Page(inputs.render, title="Run a test", url_path="run"),
    "results": st.Page(results.render, title="Results", url_path="results"),
    "airflow": st.Page(airflow_view.render, title="Air distribution", url_path="airflow"),
    "stops": st.Page(stops_view.render, title="Doors & stops", url_path="stops"),
    "sensors": st.Page(sensors_view.render, title="Sensors", url_path="sensors"),
    "view3d": st.Page(view3d.render, title="3D air", url_path="view3d"),
    "history": st.Page(history.render, title="History", url_path="history"),
}
st.session_state["pages"] = pages

st.navigation(list(pages.values()), position="top").run()
kit.footer()
models.warm_up()       # after the first screen is drawn: solve the default set-ups once
