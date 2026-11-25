"""The 3D view in a real browser: the JavaScript reads the model exactly like Python.

Needs Playwright with Chromium (`pip install playwright` then
`python -m playwright install chromium`); skipped when not installed.
"""

import numpy as np
import pytest

from core import cellfield
from core import flowfield as FF
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import build_coach, load_type
from core.control import ControlParams
from core.transient import load_scenario, simulate
from core.unit import DXUnit, load_unit_card
from ui import scene3d

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def page_and_payload(tmp_path_factory):
    card = load_unit_card("demo_roof_unit")
    u = DXUnit.from_card(card, apply_pack(load_pack("demo_pack")))
    sc = load_scenario("metro_peak_hour").model_copy(update={"duration_s": 300.0})
    g = build_coach(load_type(sc.coach_type))
    r = simulate(g, {x.name: u for x in g.units}, sc,
                 controls={x.name: ControlParams.from_card(card) for x in g.units})
    p = scene3d.from_transient(r, n_target=2000)
    path = tmp_path_factory.mktemp("v3d") / "view.html"
    path.write_text(scene3d.html(p), encoding="utf-8")
    try:
        pw = sync_api.sync_playwright().start()
        browser = pw.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    except Exception as exc:                     # browser not installed
        pytest.skip(f"no Chromium for Playwright: {exc}")
    page = browser.new_page(viewport={"width": 1200, "height": 800})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(path.as_uri())
    page.wait_for_function("window.__viewer !== undefined", timeout=60000)
    page.evaluate("window.__viewer.pause && window.__viewer.pause()")
    yield page, p, errors
    browser.close()
    pw.stop()


def _payload_field(p):
    """A FlowField rebuilt from the package (what the browser has)."""
    g, f, nx = p["grid"], p["flow"], p["grid"]["nx"]

    class Geo:
        ext_length, int_length = p["geo"]["L"], p["geo"]["iL"]
        int_width, int_height = p["geo"]["iW"], p["geo"]["iH"]

    ff = FF.FlowField(g=Geo, nx=nx, dx=g["dx"], x0=g["x0"], W=g["W"], H=g["H"], rho=f["rho"],
                      Fx=np.array(f["Fx"]).reshape(nx + 1, 3, 3),
                      Fy=np.array(f["Fy"]).reshape(nx, 4, 3),
                      Fz=np.array(f["Fz"]).reshape(nx, 3, 4),
                      D=np.array(f["D"]).reshape(nx, 3, 3, 3),
                      mass=np.array(f["mass"]).reshape(nx, 3, 3),
                      source=np.array(f["source"]).reshape(nx, 3, 3),
                      sink=np.array(f["sink"]).reshape(nx, 3, 3), jets=[], jet_reach=(1, 0, 0),
                      returns=[])
    return Geo, ff


def test_page_starts_without_errors(page_and_payload):
    page, _p, errors = page_and_payload
    assert page.evaluate("window.__viewer.ready") is True, page.evaluate("window.__viewer.error")
    page.wait_for_timeout(1500)
    assert not [e for e in errors if "willReadFrequently" not in e], errors


def test_javascript_reads_the_model_like_python(page_and_payload):
    page, p, _ = page_and_payload
    geo, ff = _payload_field(p)
    g = p["grid"]
    rng = np.random.default_rng(1)
    pts = np.stack([rng.uniform(g["x0"] - 0.3, g["x0"] + g["nx"] * g["dx"] + 0.3, 250),
                    rng.uniform(-g["W"] / 2 - 0.1, g["W"] / 2 + 0.1, 250),
                    rng.uniform(-0.05, g["H"] + 0.05, 250)], axis=1)
    k = 4
    js = page.evaluate("""([pts, k]) => pts.map(q => [window.__viewer.velocityAt(q[0], q[1], q[2]),
        window.__viewer.diffusivityAt(q[0], q[1], q[2]),
        window.__viewer.sampleField('T', q[0], q[1], q[2], k)])""", [pts.tolist(), k])
    v = np.array([r[0] for r in js])
    d = np.array([r[1] for r in js])
    t = np.array([r[2] for r in js])
    assert np.abs(v - ff.velocity(pts)).max() < 1e-9                   # m/s
    assert np.abs(d - ff.diffusivity(pts)).max() < 1e-6                # m2/s
    T = np.array(p["frames"]["T"][k]).reshape(-1, 3, 3)
    assert np.abs(t - cellfield.sample(geo, T, pts)).max() < 1e-4      # K


def test_sensor_and_colour_agree(page_and_payload):
    """A sensor's reading (core.probes) = the colour under it (JS field), to data rounding."""
    page, p, _ = page_and_payload
    k = 6
    for s in p["sensors"]:
        if s["group"] in ("SUP", "OUT"):
            continue
        v = page.evaluate(f"window.__viewer.sampleField('T', {s['x']}, {s['y']}, {s['z']}, {k})")
        assert v == pytest.approx(s["series"][k], abs=0.011), s["name"]


def test_flow_balance_and_door_exchange(page_and_payload):
    page, p, _ = page_and_payload
    mb = page.evaluate("window.__viewer.massBalance()")
    assert mb["worst"] < 1e-5 * max(mb["supply"], 1.0) + 2e-6
    st = p["stops"][0]
    q = page.evaluate(f"window.__viewer.setTime({st['t'] + 10}) && window.__viewer.doorQ()")
    i = int(np.searchsorted(p["frames"]["t"], st["t"] + 10))
    assert np.allclose(q, p["frames"]["doorQ"][i], atol=1e-6)


def test_particles_keep_the_air_evenly_spread(page_and_payload):
    page, p, _ = page_and_payload
    page.evaluate("window.__viewer.setTime(0)")
    page.evaluate("window.__viewer.stepParticles(400, 0.05)")          # 20 s of air motion
    cnt = np.array(page.evaluate("window.__viewer.counts()"))
    mass = np.array(p["flow"]["mass"])
    exp = mass / mass.sum() * cnt.sum()
    for k in range(3):
        assert cnt[k::3].sum() / exp[k::3].sum() == pytest.approx(1.0, abs=0.12)
    assert cnt.sum() / p["flow"]["nTarget"] == pytest.approx(1.0, abs=0.12)
