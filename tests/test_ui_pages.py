"""Every screen of the interface renders without an error (Streamlit AppTest).

Runs the real views with their default set-up (the same models the app uses),
so a broken screen fails here before anyone opens it in the browser.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

HARNESS = str(Path(__file__).with_name("ui_harness.py"))
PAGES = ["home", "designer", "inputs", "results", "airflow", "stops", "sensors", "view3d"]


def _open(page: str, **state) -> AppTest:
    at = AppTest.from_file(HARNESS, default_timeout=180)
    at.session_state["_page"] = page
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_screen_renders(page):
    at = _open(page)
    assert not at.exception, [e.value for e in at.exception]


def test_running_the_tests_fills_the_results_screen():
    at = _open("inputs")
    run = [b for b in at.button if b.label.startswith("Run the")]
    assert run and not run[0].disabled
    run[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["result"] is not None
    at.session_state["_page"] = "results"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    html = " ".join(h.proto.body for h in at.get("html"))
    assert html.count('class="ch-test') == len(at.session_state["result"].rows)
