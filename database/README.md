# Database

This folder stores the SQLite-backed data layer for the Kamojang LST project.

## Contents

- `prisma/schema.prisma` - Prisma contract for the raw and processed observations.
- `sqlite/` - runtime SQLite storage location.
- `adapter.py` - Python SQLite adapter used by the backend API.

## Data sources

- `dataset/LST-Kamojang-2010-2026-MOD11A1-061-results.csv` - raw source data for long-range storage.
- `lst_kamojang_preprocessed.csv` - model-ready dataset used for EDA, preprocessing summaries, and modelling metrics.

## Runtime behavior

The SQLite file is created and populated on startup by the adapter. The backend reads from the raw and processed tables instead of depending on notebook state.
