"""Railway HVAC virtual test facility -- user interface (Streamlit).

Run from the project folder:

    streamlit run ui/app.py

and the app opens in the browser at http://localhost:8501. Every screen only
DISPLAYS what the core.* code computes; no physics lives in ui/.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # so "import core..." works under streamlit
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from ui.views import airflow_view, designer, inputs, results, sensors_view, stops_view  # noqa: E402,E501

st.set_page_config(page_title="Railway HVAC virtual test", page_icon="🚆", layout="wide")

pages = {
    "designer": st.Page(designer.render, title="Coach designer", icon="🚃", url_path="designer"),
    "airflow": st.Page(airflow_view.render, title="Air distribution", icon="🌬️",
                       url_path="airflow"),
    "stops": st.Page(stops_view.render, title="Doors and station stops", icon="🚪",
                     url_path="stops"),
    "sensors": st.Page(sensors_view.render, title="Sensors", icon="📍", url_path="sensors"),
    "inputs": st.Page(inputs.render, title="Run a virtual test", icon="🧪",
                      url_path="run", default=True),
    "results": st.Page(results.render, title="Test results", icon="📋", url_path="results"),
}
st.session_state["pages"] = pages

with st.sidebar:
    st.markdown("### 🚆 Railway HVAC\nvirtual test facility")
    st.caption("Senior design project for EOG International. Every number is traced "
               "to a standard, a datasheet or a labelled assumption.")
    st.divider()
    st.caption("Coming next: 3D view with airflow animation · Ansys calibration · "
               "engineering report")

st.navigation(list(pages.values())).run()
