# Railway HVAC Virtual Test Facility

An evidence-based simulation of a railway coach HVAC unit inside a climatic test
chamber. Every physical constant is traceable to a source via the evidence
registry — no hard-coded numbers in the physics.

## Layout

| Folder        | Purpose                                                            |
|---------------|--------------------------------------------------------------------|
| `core/`       | Physics library (psychrometrics, coach, unit, chamber, control, sensors, procedures) |
| `evidence/`   | `evidence.csv` + `registry.py` loader/validator                    |
| `data/`       | Coach definitions (every number an evidence ID) and HVAC unit cards (`data/units/`) |
| `procedures/` | Test procedure files (YAML, one standard each) run by `core.procedures.run_procedure` |
| `validation/` | Verification cases, GCI (mesh convergence), Case 0 comparison     |
| `ansys/`      | CFD case files (`cases/<id>/case.yaml`), Case 0 inputs; result CSVs only |
| `web/`        | Future website                                                     |
| `docs/`       | Documentation                                                      |
| `tests/`      | pytest suite                                                       |

## Setup

Requires Python 3.12+.

```bash
python -m venv .venv

# Activate
.venv\Scripts\activate          # Windows (PowerShell / cmd)
source .venv/Scripts/activate   # Windows (Git Bash)
source .venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
pytest
```

Open the interface with `streamlit run ui/app.py` (or double-click
`ui/run_ui.bat` on Windows); see *The interface* in `docs/README.md`.

## Evidence rules

`evidence/evidence.csv` columns:
`id, name, symbol, value, tolerance, unit, source, clause_or_page, status, notes`

- `status` ∈ `standard`, `datasheet`, `literature`, `calculated`, `assumption`
- `source` may be empty **only** when `status` is `assumption`
- `value` may be empty only when `status` is `assumption`; it may be text for definitions (e.g. E-008)
- `tolerance` (optional) is a symmetric ± band in the row's unit
- `id` must be unique (format `E-xxx`)

Physics code must read constants through the registry:

```python
from evidence import registry

q_pax = registry.get("E-001")   # -> Evidence(value=120.0, unit='W/person', record=...)
registry.list_assumptions()     # -> every record still flagged as an assumption
```
