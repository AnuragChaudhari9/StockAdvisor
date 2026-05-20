from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from advisor.decision_engine import DecisionEngine
from advisor.short_term_metric_predictor import ShortTermMetricPredictor
from backtesting.recommendation_tester import RecommendationPerformanceTester
from config import DEFAULT_INTERVAL, DEFAULT_PERIOD, LLM_ENABLED_DEFAULT, MODE_SETTINGS, NIFTY_50_TICKERS
from data.market_data import MarketDataClient
from data.market_regime import MarketRegimeAnalyzer
from discovery.opportunity_scanner import OpportunityScanner
from ml.predict_model import ModelPredictor
from research.llm_shortlister import GeminiResearchShortlister
from research.research_collector import ResearchCollector
from risk.risk_engine import RiskEngine


app = FastAPI(title="Stock Advisor", version="1.0.0")


class AdvisorRequest(BaseModel):
    capital: float = Field(default=100000, gt=0)
    mode: str = "short_term"
    risk_level: str = "medium"
    top_n: int = Field(default=10, ge=1, le=20)
    period: str = "auto"
    use_llm: bool = LLM_ENABLED_DEFAULT


class PaperTestRequest(BaseModel):
    recommendations: list[dict[str, Any]]
    selected_tickers: list[str]
    holding_days: int = Field(default=10, ge=1, le=60)
    capital_allocated: float = Field(default=10000, gt=0)


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a dataframe to JSON-safe records."""
    if df.empty:
        return []

    cleaned = df.copy()
    for column in cleaned.columns:
        if pd.api.types.is_datetime64_any_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].astype(str)
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.where(pd.notnull(cleaned), None)
    return cleaned.to_dict(orient="records")


def build_advisor_response(request: AdvisorRequest) -> dict[str, Any]:
    """Run the complete advisor pipeline and return JSON-safe output."""
    mode_settings = MODE_SETTINGS.get(request.mode, MODE_SETTINGS["short_term"])
    period = mode_settings["period"] if request.period == "auto" else request.period
    interval = mode_settings["interval"]
    if request.mode == "intraday" and period not in {"1d", "5d", "1mo", "3mo"}:
        period = mode_settings["period"]

    regime_analyzer = MarketRegimeAnalyzer()
    market_regime = regime_analyzer.analyze(request.mode)
    tester = RecommendationPerformanceTester()
    reliability = tester.reliability_by_ticker()
    research_collector = ResearchCollector()
    research_df, market_news = research_collector.collect_for_universe(NIFTY_50_TICKERS)
    preloaded_research = research_collector.to_preloaded_research(research_df)

    predictor = ModelPredictor()
    short_term_predictor = ShortTermMetricPredictor()
    shortlister = GeminiResearchShortlister(enabled=request.use_llm)
    decision_engine = DecisionEngine()
    risk_engine = RiskEngine()

    pipeline = [
        "1. Research collector: Nifty universe, sector map, Google News RSS, and market regime.",
        "2. Gemini Flash: research shortlist JSON with reasons, catalysts, risks, and pre-ML priority score.",
        "3. Structured data pull and ML: yfinance daily/intraday/fundamentals-style data, technical features, and model probability.",
        "4. Risk engine: stop, target, position size, holding period, and paper tracking.",
    ]

    shortlist_df = shortlister.shortlist(
        research_df=research_df,
        market_news=market_news,
        market_regime=market_regime,
        mode=request.mode,
        top_n=request.top_n,
        allowed_tickers=NIFTY_50_TICKERS,
    )
    shortlist_tickers = shortlist_df["ticker"].dropna().astype(str).tolist()
    if not shortlist_tickers:
        return {
            "recommendations": [],
            "model_warning": predictor.warning,
            "llm_warning": shortlister.warning or "No valid LLM shortlist tickers were produced.",
            "market_regime": market_regime,
            "pipeline": pipeline,
            "research_summary": {
                "universe_size": len(NIFTY_50_TICKERS),
                "research_rows": int(len(research_df)),
                "shortlist_size": 0,
            },
            "shortlist": [],
            "message": "No valid shortlist was produced.",
        }

    scanner = OpportunityScanner(
        tickers=shortlist_tickers,
        period=period,
        interval=interval,
        mode=request.mode,
        preloaded_research=preloaded_research,
        shortlist_metadata=shortlist_df,
    )

    candidates = scanner.scan(top_n=request.top_n)
    if candidates.empty:
        return {
            "recommendations": [],
            "model_warning": predictor.warning,
            "llm_warning": shortlister.warning,
            "market_regime": market_regime,
            "pipeline": pipeline,
            "shortlist": dataframe_to_records(shortlist_df),
            "research_summary": {
                "universe_size": len(NIFTY_50_TICKERS),
                "research_rows": int(len(research_df)),
                "shortlist_size": int(len(shortlist_tickers)),
            },
            "message": "No candidates could be scanned. Check internet connectivity or try later.",
        }

    llm_analysis = shortlist_df.drop(
        columns=["company", "shortlist_rank", "shortlist_reason", "shortlist_source"],
        errors="ignore",
    )
    predictions = predictor.predict(candidates.copy())
    if request.mode == "short_term":
        metric_predictions = short_term_predictor.predict(candidates.copy())
        predictions = predictions.merge(metric_predictions, on="ticker", how="left")
        if predictor.model is None:
            predictions["ml_probability"] = predictions["metric_probability"].fillna(0.5)
            predictions["model_warning"] = None
        else:
            predictions["ml_probability"] = (
                0.65 * predictions["ml_probability"] + 0.35 * predictions["metric_probability"].fillna(0.5)
            )
    scored = decision_engine.rank_recommendations(
        candidates.copy(),
        predictions,
        mode=request.mode,
        market_regime=market_regime,
        reliability=reliability,
        llm_analysis=llm_analysis,
    )

    risk_rows = []
    for _, row in scored.iterrows():
        risk_rows.append(
            risk_engine.calculate_position(
                capital=request.capital,
                risk_level=request.risk_level,
                entry_price=float(row.get("close", 0.0)),
                atr=float(row.get("risk_atr", row.get("atr_14", 0.0)) or 0.0),
                mode=request.mode,
            )
        )

    final_df = pd.concat([scored.reset_index(drop=True), pd.DataFrame(risk_rows)], axis=1)
    final_df = final_df.loc[:, ~final_df.columns.duplicated()]
    display_columns = [
        "ticker",
        "company",
        "shortlist_rank",
        "shortlist_source",
        "shortlist_reason",
        "decision",
        "final_score",
        "llm_action",
        "llm_pre_score",
        "llm_sentiment_score",
        "llm_confidence",
        "llm_summary",
        "llm_catalysts",
        "llm_risks",
        "ml_probability",
        "metric_probability",
        "metric_prediction_reason",
        "opportunity_score",
        "mode_suitability_score",
        "mode_bias",
        "setup_quality",
        "timing_signal",
        "entry_reference",
        "time_stop",
        "strategy_notes",
        "entry_price",
        "stop_loss",
        "target",
        "quantity",
        "capital_used",
        "max_loss",
        "risk_reward_ratio",
        "mode",
        "suggested_holding_days",
        "horizon_label",
        "planned_exit_date",
        "entry_plan",
        "exit_plan",
        "market_regime",
        "market_regime_score",
        "reliability_score",
        "tests",
        "win_rate",
        "average_return",
        "explanation",
        "atr_14",
        "risk_atr",
        "daily_trend_score",
        "daily_support_20d",
        "daily_resistance_20d",
        "distance_to_support",
        "distance_to_resistance",
        "daily_atr_pct",
        "intraday_close",
        "intraday_return",
        "intraday_vwap",
        "intraday_vwap_gap",
        "intraday_volume_ratio",
        "intraday_momentum_score",
        "intraday_gap_from_prev_close",
        "rsi_14",
        "volume_ratio",
        "ema_20_gap",
        "ema_50_gap",
        "news_sentiment_score",
        "llm_model",
        "llm_warning",
    ]
    final_df = final_df[[column for column in display_columns if column in final_df.columns]]
    return {
        "recommendations": dataframe_to_records(final_df),
        "model_warning": None if request.mode == "short_term" and predictor.model is None else predictor.warning,
        "llm_warning": shortlister.warning,
        "market_regime": market_regime,
        "mode_settings": mode_settings,
        "pipeline": pipeline,
        "shortlist": dataframe_to_records(shortlist_df),
        "research_summary": {
            "universe_size": len(NIFTY_50_TICKERS),
            "research_rows": int(len(research_df)),
            "shortlist_size": int(len(shortlist_tickers)),
        },
        "message": "Advisor run completed.",
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the FastAPI-based dashboard UI."""
    return HTMLResponse(INDEX_HTML)


@app.post("/api/run-advisor")
def run_advisor(request: AdvisorRequest) -> dict[str, Any]:
    """Run the advisor and return ranked recommendations."""
    return build_advisor_response(request)


@app.get("/api/chart/{ticker}")
def chart_data(ticker: str, period: str = DEFAULT_PERIOD, mode: str = "short_term") -> dict[str, Any]:
    """Return OHLCV candles for charting."""
    settings = MODE_SETTINGS.get(mode, MODE_SETTINGS["short_term"])
    interval = settings["interval"]
    if period == "auto" or mode == "intraday":
        period = settings["period"]
    market_client = MarketDataClient()
    df = market_client.fetch_stock_history(ticker, period=period, interval=interval)
    return {"ticker": ticker, "candles": dataframe_to_records(df)}


@app.post("/api/paper-tests/start")
def start_paper_test(request: PaperTestRequest) -> dict[str, Any]:
    """Save selected recommendations as open paper tests."""
    tester = RecommendationPerformanceTester()
    recommendations = pd.DataFrame(request.recommendations)
    trades = tester.create_paper_trades(
        recommendations=recommendations,
        selected_tickers=request.selected_tickers,
        holding_days=request.holding_days,
        capital_allocated=request.capital_allocated,
    )
    return {
        "message": "Paper test saved.",
        "summary": tester.summarize(trades),
        "trades": dataframe_to_records(trades),
        "reliability": dataframe_to_records(tester.reliability_by_decision(trades)),
    }


@app.post("/api/paper-tests/evaluate")
def evaluate_paper_tests() -> dict[str, Any]:
    """Evaluate open paper tests where enough future data is available."""
    tester = RecommendationPerformanceTester()
    trades = tester.evaluate_open_trades()
    return {
        "message": "Paper tests evaluated where enough future data was available.",
        "summary": tester.summarize(trades),
        "trades": dataframe_to_records(trades),
        "reliability": dataframe_to_records(tester.reliability_by_decision(trades)),
    }


@app.get("/api/paper-tests")
def get_paper_tests() -> dict[str, Any]:
    """Return saved paper-test history and reliability summary."""
    tester = RecommendationPerformanceTester()
    trades = tester.load_trades()
    return {
        "summary": tester.summarize(trades),
        "trades": dataframe_to_records(trades),
        "reliability": dataframe_to_records(tester.reliability_by_decision(trades)),
    }


INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Stock Advisor</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f8fa;
      --panel: #ffffff;
      --text: #18202a;
      --muted: #64748b;
      --line: #d9e0e8;
      --accent: #0f766e;
      --accent-2: #2563eb;
      --danger: #b91c1c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, Segoe UI, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      background: #101827;
      color: white;
      padding: 22px 32px;
    }
    header h1 { margin: 0 0 8px; font-size: 28px; letter-spacing: 0; }
    header p { margin: 0; color: #cbd5e1; max-width: 980px; line-height: 1.45; }
    main { padding: 24px 32px 40px; }
    .controls, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      margin-bottom: 18px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      align-items: end;
    }
    .controls .grid {
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    }
    .action-cell {
      display: flex;
      align-items: end;
    }
    .action-cell button {
      width: 100%;
    }
    label {
      display: block;
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 6px;
    }
    input, select {
      width: 100%;
      min-height: 38px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 10px;
      font: inherit;
      background: white;
    }
    input[type="checkbox"] {
      width: auto;
      min-height: auto;
      margin-right: 8px;
    }
    .check-row {
      min-height: 38px;
      display: flex;
      align-items: center;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 10px;
      background: white;
    }
    button {
      min-height: 38px;
      border: 0;
      border-radius: 6px;
      padding: 9px 14px;
      background: var(--accent);
      color: white;
      font-weight: 650;
      cursor: pointer;
      white-space: nowrap;
    }
    button.secondary { background: var(--accent-2); }
    button:disabled { opacity: 0.6; cursor: wait; }
    .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
    .tab {
      background: white;
      color: var(--text);
      border: 1px solid var(--line);
    }
    .tab.active {
      background: var(--accent);
      color: white;
      border-color: var(--accent);
    }
    .hidden { display: none; }
    .status { color: var(--muted); margin: 10px 0 0; min-height: 22px; }
    .status-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
      align-items: center;
    }
    .notice {
      display: inline-block;
      border-radius: 6px;
      padding: 8px 10px;
      border: 1px solid var(--line);
      background: #f8fafc;
      color: #334155;
    }
    .warning {
      color: #7c2d12;
      background: #ffedd5;
      border: 1px solid #fed7aa;
      border-radius: 6px;
      padding: 10px;
      display: inline-block;
    }
    .success {
      color: #14532d;
      background: #dcfce7;
      border: 1px solid #bbf7d0;
      border-radius: 6px;
      padding: 8px 10px;
      display: inline-block;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      background: white;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      padding: 9px 8px;
      text-align: left;
      vertical-align: top;
    }
    th {
      color: #334155;
      background: #f1f5f9;
      position: sticky;
      top: 0;
      z-index: 1;
    }
    .table-wrap {
      max-height: 520px;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: 8px;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(5, minmax(120px, 1fr));
      gap: 10px;
      margin: 14px 0;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fbfdff;
    }
    .metric span { color: var(--muted); font-size: 12px; display: block; }
    .metric strong { display: block; margin-top: 6px; font-size: 20px; }
    .regime-card {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      margin-bottom: 14px;
      background: #f8fafc;
      line-height: 1.45;
    }
    .regime-card strong { display: inline-block; margin-right: 12px; }
    #chart { height: 520px; }
    @media (max-width: 980px) {
      main { padding: 16px; }
      .grid, .metrics { grid-template-columns: repeat(2, 1fr); }
    }
  </style>
</head>
<body>
  <header>
    <h1>Personal Indian Stock Advisor</h1>
    <p>For personal research only. This is not financial advice, does not guarantee returns, and does not place trades.</p>
  </header>
  <main>
    <section class="controls">
      <div class="grid">
        <div>
          <label for="capital">Capital</label>
          <input id="capital" type="number" value="100000" min="1000" step="5000">
        </div>
        <div>
          <label for="mode">Mode</label>
          <select id="mode">
            <option value="short_term">short_term</option>
            <option value="intraday">intraday</option>
            <option value="mid_term">mid_term</option>
          </select>
        </div>
        <div>
          <label for="riskLevel">Risk level</label>
          <select id="riskLevel">
            <option value="low">low</option>
            <option value="medium" selected>medium</option>
            <option value="high">high</option>
          </select>
        </div>
        <div>
          <label for="topN">Recommendations</label>
          <input id="topN" type="number" value="10" min="1" max="20">
        </div>
        <div>
          <label for="period">Data window</label>
          <select id="period">
            <option value="auto" selected>auto by mode</option>
            <option value="5d">5d</option>
            <option value="1mo">1mo</option>
            <option value="6mo">6mo</option>
            <option value="1y">1y</option>
            <option value="2y">2y</option>
            <option value="5y">5y</option>
          </select>
        </div>
        <div>
          <label for="useLlm">LLM analysis</label>
          <div class="check-row">
            <input id="useLlm" type="checkbox" checked>
            <span>Gemini Flash</span>
          </div>
        </div>
        <div class="action-cell">
          <button id="runAdvisor">Run Advisor</button>
        </div>
      </div>
      <div id="status" class="status-row"></div>
    </section>

    <div class="tabs">
      <button class="tab active" data-tab="recommendations">Recommendations</button>
      <button class="tab" data-tab="testing">Paper Testing</button>
    </div>

    <section id="recommendations" class="panel">
      <h2>Recommendations</h2>
      <div id="marketRegime" class="regime-card">Run the advisor to see market regime and mode guidance.</div>
      <h3>Gemini Research Shortlist</h3>
      <div id="shortlistTable" class="table-wrap"></div>
      <h3>Final Structured Recommendations</h3>
      <div id="recommendationsTable" class="table-wrap"></div>
      <div style="margin-top: 16px;">
        <label for="chartTicker">Chart ticker</label>
        <select id="chartTicker"></select>
      </div>
      <div id="chart"></div>
    </section>

    <section id="testing" class="panel hidden">
      <h2>Paper Testing</h2>
      <p class="status">Save selected recommendations as paper tests, then evaluate them after the holding period when future data exists.</p>
      <div class="grid">
        <div>
          <label for="paperTickers">Tickers to test</label>
          <select id="paperTickers" multiple size="6"></select>
        </div>
        <div>
          <label for="holdingDays">Holding period in trading days</label>
          <input id="holdingDays" type="number" value="10" min="1" max="60">
        </div>
        <div>
          <label for="paperCapital">Paper capital per stock</label>
          <input id="paperCapital" type="number" value="10000" min="1000" step="1000">
        </div>
        <button id="startPaperTest">Start Paper Test</button>
        <button id="evaluatePaperTests" class="secondary">Evaluate Open Tests</button>
      </div>
      <div id="paperStatus" class="status"></div>
      <div id="paperMetrics" class="metrics"></div>
      <h3>Reliability by decision type</h3>
      <div id="reliabilityTable" class="table-wrap"></div>
      <h3>Paper test history</h3>
      <div id="paperTable" class="table-wrap"></div>
    </section>
  </main>

  <script>
    let latestRecommendations = [];

    const statusEl = document.getElementById("status");
    const paperStatusEl = document.getElementById("paperStatus");
    const runButton = document.getElementById("runAdvisor");

    function value(id) {
      return document.getElementById(id).value;
    }

    function numberValue(id) {
      return Number(document.getElementById(id).value);
    }

    function formatValue(value) {
      if (value === null || value === undefined || value === "") return "";
      if (typeof value === "number") return Number.isInteger(value) ? value : value.toFixed(3);
      return String(value);
    }

    function renderTable(elementId, rows) {
      const target = document.getElementById(elementId);
      if (!rows || rows.length === 0) {
        target.innerHTML = "<p class='status'>No data available.</p>";
        return;
      }
      const columns = Object.keys(rows[0]);
      const head = columns.map(column => `<th>${column}</th>`).join("");
      const body = rows.map(row => {
        const cells = columns.map(column => `<td>${formatValue(row[column])}</td>`).join("");
        return `<tr>${cells}</tr>`;
      }).join("");
      target.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
    }

    function renderMarketRegime(regime, modeSettings, pipeline, researchSummary) {
      const target = document.getElementById("marketRegime");
      if (!regime) {
        target.textContent = "Market regime unavailable.";
        return;
      }
      const pipelineText = pipeline && pipeline.length ? `<div>${pipeline.join("<br>")}</div>` : "";
      const researchText = researchSummary
        ? `<div>Research universe: ${researchSummary.universe_size || 0}; research rows: ${researchSummary.research_rows || 0}; shortlist: ${researchSummary.shortlist_size || 0}.</div>`
        : "";
      target.innerHTML = `
        <strong>Market regime: ${regime.regime || "Unknown"}</strong>
        <strong>Score: ${formatValue(regime.regime_score || 0)}</strong>
        <strong>Allocation multiplier: ${formatValue(regime.allocation_multiplier || 0)}</strong>
        <div>${regime.notes || ""}</div>
        <div>Mode horizon: ${(modeSettings && modeSettings.horizon_label) || ""}. Review style: ${(modeSettings && modeSettings.review_time) || ""}.</div>
        ${researchText}
        ${pipelineText}
      `;
    }

    function populateRecommendationSelectors(rows) {
      const chartTicker = document.getElementById("chartTicker");
      const paperTickers = document.getElementById("paperTickers");
      chartTicker.innerHTML = "";
      paperTickers.innerHTML = "";
      rows.forEach((row, index) => {
        const chartOption = new Option(row.ticker, row.ticker, index === 0, index === 0);
        chartTicker.add(chartOption);
        const paperOption = new Option(row.ticker, row.ticker, index < 3, index < 3);
        paperTickers.add(paperOption);
      });
      if (rows.length > 0) {
        document.getElementById("holdingDays").value = rows[0].suggested_holding_days || 10;
        loadChart(rows[0].ticker);
      }
    }

    async function runAdvisor() {
      runButton.disabled = true;
      statusEl.innerHTML = `<span class="notice">Collecting research, shortlisting with Gemini, then pulling structured data...</span>`;
      try {
        const response = await fetch("/api/run-advisor", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            capital: numberValue("capital"),
            mode: value("mode"),
            risk_level: value("riskLevel"),
            top_n: numberValue("topN"),
            period: value("period"),
            use_llm: document.getElementById("useLlm").checked
          })
        });
        const data = await response.json();
        latestRecommendations = data.recommendations || [];
        renderTable("shortlistTable", data.shortlist || []);
        renderTable("recommendationsTable", latestRecommendations);
        renderMarketRegime(data.market_regime, data.mode_settings, data.pipeline, data.research_summary);
        populateRecommendationSelectors(latestRecommendations);
        const warnings = [data.llm_warning, data.model_warning].filter(Boolean);
        const warningHtml = warnings.map(message => `<span class="warning">${message}</span>`).join("");
        statusEl.innerHTML = `<span class="success">${data.message}</span>${warningHtml}`;
      } catch (error) {
        statusEl.innerHTML = `<span class="warning">Advisor failed: ${error}. Check the VS Code terminal for the backend traceback.</span>`;
      } finally {
        runButton.disabled = false;
      }
    }

    async function loadChart(ticker) {
      if (!ticker) return;
      const response = await fetch(`/api/chart/${ticker}?mode=${encodeURIComponent(value("mode"))}&period=${encodeURIComponent(value("period"))}`);
      const data = await response.json();
      const candles = data.candles || [];
      if (candles.length === 0) {
        document.getElementById("chart").innerHTML = "<p class='status'>No chart data available.</p>";
        return;
      }
      Plotly.newPlot("chart", [{
        x: candles.map(row => row.Date),
        open: candles.map(row => row.Open),
        high: candles.map(row => row.High),
        low: candles.map(row => row.Low),
        close: candles.map(row => row.Close),
        type: "candlestick",
        name: ticker
      }], {
        title: `${ticker} daily price chart`,
        xaxis: { rangeslider: { visible: false } },
        yaxis: { title: "Price" },
        margin: { t: 50, r: 20, b: 40, l: 60 }
      }, { responsive: true });
    }

    function selectedPaperTickers() {
      return Array.from(document.getElementById("paperTickers").selectedOptions).map(option => option.value);
    }

    function renderPaperData(data) {
      const summary = data.summary || {};
      document.getElementById("paperMetrics").innerHTML = `
        <div class="metric"><span>Closed tests</span><strong>${summary.closed_tests || 0}</strong></div>
        <div class="metric"><span>Open tests</span><strong>${summary.open_tests || 0}</strong></div>
        <div class="metric"><span>Win rate</span><strong>${((summary.win_rate || 0) * 100).toFixed(1)}%</strong></div>
        <div class="metric"><span>Average return</span><strong>${((summary.average_return || 0) * 100).toFixed(2)}%</strong></div>
        <div class="metric"><span>Paper P/L</span><strong>${formatValue(summary.total_profit_loss || 0)}</strong></div>
      `;
      renderTable("reliabilityTable", data.reliability || []);
      renderTable("paperTable", data.trades || []);
    }

    async function loadPaperTests() {
      const response = await fetch("/api/paper-tests");
      renderPaperData(await response.json());
    }

    async function startPaperTest() {
      if (latestRecommendations.length === 0) {
        paperStatusEl.textContent = "Run the advisor first, then choose recommendations to paper test.";
        return;
      }
      const response = await fetch("/api/paper-tests/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          recommendations: latestRecommendations,
          selected_tickers: selectedPaperTickers(),
          holding_days: numberValue("holdingDays"),
          capital_allocated: numberValue("paperCapital")
        })
      });
      const data = await response.json();
      paperStatusEl.textContent = data.message;
      renderPaperData(data);
    }

    async function evaluatePaperTests() {
      paperStatusEl.textContent = "Evaluating open paper tests...";
      const response = await fetch("/api/paper-tests/evaluate", { method: "POST" });
      const data = await response.json();
      paperStatusEl.textContent = data.message;
      renderPaperData(data);
    }

    document.querySelectorAll(".tab").forEach(button => {
      button.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach(tab => tab.classList.remove("active"));
        button.classList.add("active");
        document.querySelectorAll("main > section.panel").forEach(panel => panel.classList.add("hidden"));
        document.getElementById(button.dataset.tab).classList.remove("hidden");
      });
    });

    document.getElementById("chartTicker").addEventListener("change", event => loadChart(event.target.value));
    document.getElementById("runAdvisor").addEventListener("click", runAdvisor);
    document.getElementById("startPaperTest").addEventListener("click", startPaperTest);
    document.getElementById("evaluatePaperTests").addEventListener("click", evaluatePaperTests);
    loadPaperTests();
  </script>
</body>
</html>
"""
