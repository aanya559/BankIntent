# BankIntent Frontend

React + Vite interface for the BankIntent Banking77 intent-classification API.

## Local development

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Set `VITE_API_URL` to the deployed FastAPI base URL (without a trailing slash). The default is `https://bankintent-api.onrender.com`.

## Deploy on Vercel

1. Import this GitHub repository into Vercel.
2. Set **Root Directory** to `frontend`.
3. Framework preset: **Vite**.
4. Add environment variable `VITE_API_URL=https://bankintent-api.onrender.com`.
5. Deploy.

The FastAPI service enables CORS via `CORS_ORIGINS`. The default is `*` for this public demo API. For a restricted deployment, set it to your exact Vercel origin.

The UI calls `GET /health` and `POST /predict`. Prediction history is kept in browser memory only.
