# GreenPath AI MVP

An intentionally small Streamlit hackathon prototype for the curated walking journey **Federation Square → Melbourne Museum**.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The application attempts to retrieve City of Melbourne Open Data and caches it temporarily. If the API cannot be reached, the route cards still operate with clearly disclosed demo metrics.

## Scope

- Three predefined route alternatives
- Transparent Fast, Green Exposure, and Quietness scores
- Individual mapped-tree and local sensor-activity overlays
- No accounts, backend database, production routing, or parking layer
