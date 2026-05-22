# Frontend Dashboard

This folder contains the React + Vite frontend for the Kamojang LST dashboard. The UI compares only Random Forest and EFS side by side.

## Install dependencies

From this folder:

```bash
npm install
```

## Run the frontend

Start the backend first, then run:

```bash
npm run dev
```

The app runs on `http://localhost:5173` and proxies API requests to `http://localhost:8000`.

## Build for production

```bash
npm run build
npm run preview
```

## What it shows

- EDA of the historical training data
- Dataset description and data sources
- Model quality for H+1, H+3, and H+7 using only Random Forest and EFS
- Realtime prediction from the latest database row for both models
