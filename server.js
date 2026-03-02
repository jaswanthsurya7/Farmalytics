// backend/server.js
const fs = require("fs");
const path = require("path");
const express = require("express");
const compression = require("compression");
const cors = require("cors");
const { parse } = require("csv-parse/sync");
const { createProxyMiddleware } = require("http-proxy-middleware");

const app = express();
const PORT = process.env.PORT || 3000;

// ---- Load CSV once at startup ----------------------------------------------
const CSV_PATH = path.join(__dirname, "data", "farmalytics_dataset.csv");
if (!fs.existsSync(CSV_PATH)) {
  console.error("CSV not found at:", CSV_PATH);
  console.error("Place your CSV at backend/data/farmalytics_dataset.csv");
  process.exit(1);
}

const csvText = fs.readFileSync(CSV_PATH, "utf8");
// Parse CSV into objects (first row = headers)
const rows = parse(csvText, { columns: true, skip_empty_lines: true });
const version = String(fs.statSync(CSV_PATH).mtime.getTime());

console.log(
  `Loaded dataset: ${rows.length} rows from ${path.relative(process.cwd(), CSV_PATH)}`
);

// ---- Middleware -------------------------------------------------------------
app.use(compression());
app.use(cors());

// ---- ML proxy (frontend calls /ml/insights) --------------------------------
// Your FastAPI is running on 127.0.0.1:8000 (change to 8001 if you run uvicorn on 8001)
app.use(
  "/ml",
  createProxyMiddleware({
    target: "http://127.0.0.1:8000",
    changeOrigin: true,
    pathRewrite: { "^/ml": "/" }, // /ml/insights -> /insights
    logLevel: "warn",
  })
);

// ---- Health -----------------------------------------------------------------
app.get("/healthz", (_req, res) =>
  res.json({ ok: true, dataset_rows: rows.length, version })
);

// ---- Dataset APIs -----------------------------------------------------------
app.get("/api/dataset", (_req, res) => {
  res.set("Cache-Control", "public, max-age=3600");
  res.json({ version, count: rows.length, rows });
});

app.get("/api/dataset.csv", (_req, res) => {
  res.set("Cache-Control", "public, max-age=3600");
  res.type("text/csv").send(csvText);
});

// ---- Static site ------------------------------------------------------------
// Ensure index.html is in backend/public/
app.use(express.static(path.join(__dirname, "public")));

// ---- Start ------------------------------------------------------------------
app.listen(PORT, () => {
  console.log(`FARMALYTICS backend http://localhost:${PORT}  rows=${rows.length}  v=${version}`);
});
