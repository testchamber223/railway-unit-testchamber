"""Learning engine: calibrate the cell model (core.airflow + core.transient)
against reference data (CFD, measurements, manufactured twins).

Phase 1 (foundation) -- no calibration yet:

    params      the tunable values, their priors and transforms
    scenarios   reference scenarios (data/reference/<id>/scenario.yaml +
                observations.csv) and Case 2 CFD results -> scenarios
    supply      PrescribedSupplyUnit (a fixed supply state instead of a DX unit)
    predict     model predictions aligned row by row with the observations
    make_twins  manufactured twins (``python -m core.learn.make_twins``)

core/rom.py is a separate thing: it calibrates the multi-zone coach
(core.coach.MultiZoneCoach); it is left as it is.

This package file imports nothing heavy on purpose: an entry point that starts
worker processes must set the BLAS thread variables before numpy is imported
(see ui/app.py and core.learn.make_twins).
"""
