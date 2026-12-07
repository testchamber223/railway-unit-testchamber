"""History database: saved datasheet cards and test runs (no physics here).

store.db       -- connection: the team Postgres database (Supabase) when its
                  settings are given, otherwise a local SQLite file
store.history  -- save / list / open / compare runs and card versions

The physics in core/ never imports this package; the UI calls it after a run.
"""
