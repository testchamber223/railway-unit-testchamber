-- History database, version 1: datasheet cards, test runs and their results.
-- Applied to the team Supabase project (Postgres 17) on 7 Dec 2026 as the
-- migration "history_v1_cards_runs_results". Kept here so the schema is in git.
-- store/db.py describes the same tables for SQLAlchemy and creates them in the
-- local SQLite fallback; a new Postgres database must be set up with THIS file
-- (it also adds the no-edit trigger and row level security).

create table public.cards (
  id            bigint generated always as identity primary key,
  kind          text not null check (kind in ('coach','unit')),
  card_id       text not null,
  version       int  not null check (version >= 1),
  name          text not null,
  yaml_text     text not null,
  sha256        text not null,
  uploaded_by   text not null,
  uploaded_at   timestamptz not null default now(),
  note          text not null default '',
  unique (kind, card_id, version),
  unique (kind, card_id, sha256)
);

create table public.runs (
  id               bigint generated always as identity primary key,
  created_at       timestamptz not null default now(),
  run_by           text not null,
  title            text not null default '',
  coach_card       bigint not null references public.cards(id),
  unit_card        bigint not null references public.cards(id),
  standards        text[] not null,
  assumption_pack  text,
  pack_yaml        text,
  sensors          text not null,
  software_commit  text not null,
  evidence_sha256  text not null,
  n_pass int not null default 0, n_fail int not null default 0,
  n_invalid int not null default 0, n_not_run int not null default 0
);

create table public.run_results (
  run_id     bigint not null references public.runs(id) on delete cascade,
  position   int  not null,
  procedure  text not null,
  standard   text not null,
  verdict    text not null check (verdict in ('PASS','FAIL','INVALID','NOT RUN')),
  headline   text not null default '',
  reason     text not null default '',
  n_assumed  int  not null default 0,
  detail     text not null default '',
  primary key (run_id, procedure)
);

-- a saved card version can never be changed
create function public.cards_no_update() returns trigger
  language plpgsql set search_path = '' as
$$ begin raise exception 'card versions cannot be edited; upload a new version'; end $$;
create trigger cards_no_update before update on public.cards
  for each row execute function public.cards_no_update();

alter table public.cards       enable row level security;
alter table public.runs        enable row level security;
alter table public.run_results enable row level security;

create index runs_created_at_idx on public.runs (created_at desc);
create index runs_run_by_idx     on public.runs (run_by);
create index runs_coach_card_idx on public.runs (coach_card);
create index runs_unit_card_idx  on public.runs (unit_card);
