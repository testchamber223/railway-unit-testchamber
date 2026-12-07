# Putting the software online (Streamlit Community Cloud + Supabase)

One website for the whole team, with every run kept in the team database.
The physics runs on Streamlit's server; the history lives in Supabase.

Vercel is not used: it runs short-lived functions, while a Streamlit app needs
a Python server that stays on and keeps a live connection to each browser.

## 1. The database (done on 7 Dec 2026)

- Supabase organisation "Railway HVAC Team", Free plan, project ref
  `rxupmcnbxrqsqwggpqye`, region West EU (Ireland).
- Tables created with `store/migrations/001_history.sql`.
- Data API off, row level security on. Only the database password gives access.
- Free plan: the project is paused after about a week with little database
  activity. Resume it in the Supabase dashboard (data is kept).

## 2. Get the connection details (Supabase dashboard)

1. Open the project, click **Connect** in the top bar.
2. Choose **Session pooler** (not "Direct connection": Streamlit's servers
   cannot reach the direct address).
3. Note the **host** (like `aws-0-eu-west-1.pooler.supabase.com`) and the
   **user** (`postgres.rxupmcnbxrqsqwggpqye`). The password is the database
   password saved when the project was created. If it is lost:
   Project Settings -> Database -> Reset database password.

## 3. Try it on a PC first

```bash
git pull
pip install -r requirements.txt          # adds sqlalchemy and psycopg
copy .streamlit\secrets.example.toml .streamlit\secrets.toml
```

Fill host, user and password in `.streamlit/secrets.toml` (git ignores it),
then `streamlit run ui/app.py`, type your name on "Run a test", run, and open
**History**. The chip at the top must say "team database (Supabase)".

## 4. Publish on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with the GitHub account that
   owns the repository (testchamber223).
2. **Create app** -> "Deploy a public app from GitHub":
   - Repository: `testchamber223/railway-unit-testchamber`
   - Branch: `main`
   - Main file path: `ui/app.py`
   - App URL: choose a name, e.g. `railway-hvac`
3. **Advanced settings**:
   - Python version: **3.12**
   - Secrets: paste the whole content of your `.streamlit/secrets.toml`
     (the `[database]` section).
4. **Deploy**. The first start installs the packages and takes several minutes.
5. Make it private: app menu -> **Settings -> Sharing** -> "Only specific
   people can view this app", and add the team's e-mail addresses.

After that, every push to `main` updates the website by itself.

## 5. Check it works

- Open the website, type a name on "Run a test", run the tests.
- The Results screen says "Kept in History as run #n (team database (Supabase))".
- In Supabase -> Table editor -> `runs`, the new row is there.

## If something goes wrong

| Message | Cause | Fix |
|---|---|---|
| "History is unavailable ... password authentication failed" | wrong password or user | copy user from Session pooler; reset the password if needed |
| "... could not translate host name" / timeout | wrong host, or Direct connection host used | use the Session pooler host |
| "... has no table(s) ..." | a new, empty database | run `store/migrations/001_history.sql` in the Supabase SQL editor |
| History works but is "this computer only" | no `[database]` in the secrets | paste the secrets (step 4.3) and reboot the app |
| Supabase project paused | a week with little use | dashboard -> Resume project |
