# Stock Advisor

Stock Advisor is a personal-use Indian stock research dashboard for Nifty 50 stocks. It combines market data, technical features, simple news context, machine learning scores, deterministic explanations, and risk-based position sizing.

This is not an automated trading bot. It does not place orders. It is not financial advice.

## What It Does

- Downloads daily OHLCV data from Yahoo Finance through yfinance.
- Starts with Nifty 50 NSE tickers such as RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, and ICICIBANK.NS.
- Builds technical features such as returns, EMA gaps, RSI, MACD, ATR, and volume ratio.
- Adds simple candlestick features.
- Combines daily history with intraday candles for intraday decisions.
- Adds support/resistance, VWAP-style timing, intraday momentum, and mode suitability scoring.
- Pulls Google News RSS items and scores them with a basic keyword sentiment model.
- Uses Gemini Flash to shortlist 10 to 20 stocks from collected research before structured data modelling.
- Checks broad Nifty market regime before final scoring.
- Ranks market opportunities before ML.
- Uses a trained model when available, or a neutral score when no model exists yet.
- Calculates risk-based quantity, stop loss, target, capital used, and max loss.
- Recommends a mode-specific research horizon and planned review date.
- Provides entry and exit guidance for intraday, short-term, and mid-term modes.
- Saves selected recommendations as paper tests and evaluates their forward performance later.
- Serves a FastAPI browser dashboard with recommendations, charts, and paper testing.

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Then open:

```text
http://127.0.0.1:8000
```

## Gemini Flash Setup

Copy `.env.example` to `.env` and add your Gemini API key:

```text
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
LLM_ENABLED=true
```

Without `GEMINI_API_KEY`, the app still runs but uses a neutral Gemini score.

## Train The Model

Build a historical dataset:

```powershell
python -m ml.dataset_builder
```

Train and save a model:

```powershell
python -m ml.train_model
```

The trained model is saved to:

```text
ml/model_store/stock_model.joblib
ml/model_store/feature_columns.joblib
```

The app can run before training. In that case, it uses a neutral ML probability of 0.5.

## Data Notes

yfinance is used for the MVP and research workflow.

Reference:

```text
https://github.com/ranaroussi/yfinance
```

The yfinance project describes itself as a Pythonic way to fetch financial and market data from Yahoo Finance. It is not affiliated with, endorsed by, or vetted by Yahoo. The project is intended for research and educational use, and Yahoo Finance data usage remains subject to Yahoo's terms.

In this app, yfinance is used in:

```text
data/market_data.py
data/fundamentals_data.py
data/market_regime.py
ml/dataset_builder.py
backtesting/recommendation_tester.py
```

It is convenient for exploration but should not be treated as institutional-grade live market infrastructure. A broker API or paid market data provider can be added later for more reliable production workflows.

## Modes

- intraday: uses both 1 year of daily candles and a short intraday data window with 15-minute candles where yfinance provides them. Suggested horizon is the same trading day.
- short_term: uses daily candles and a default 10 trading day review horizon.
- mid_term: uses daily candles and a default 45 trading day review horizon.

The app also adjusts the suggested holding period based on score strength. This is a research plan, not an instruction to trade.

## Advisor Process

The decision engine uses a layered process:

1. Read Nifty 50 market data.
2. Collect market research context for the Nifty 50 universe using Google News RSS, sectors, and Nifty regime.
3. Ask Gemini Flash to return a validated JSON shortlist with reasons, catalysts, risks, confidence, and pre-ML priority score.
4. Pull structured yfinance data only for the shortlisted stocks.
5. For intraday mode, combine daily trend context with intraday timing data.
6. Build technical and candlestick features.
7. Add support/resistance, VWAP-style intraday timing, and mode suitability.
8. Add ML probability if a trained model exists.
9. Add paper-test reliability history when available.
10. Calculate stop loss, target, position size, and paper capital usage.
11. Generate explanations, entry guidance, exit guidance, and review dates.

The current four-part runtime flow is:

1. Opportunity scanner.
2. Gemini Flash research shortlister.
3. Structured data pull and ML probability model.
4. Risk and allocation engine.

## Paper Testing

The app includes a Paper Testing tab. After running the advisor, select the recommendations you would have considered investing in, choose a holding period, and start a paper test.

The test stores:

- ticker
- recommendation date
- entry price
- decision label
- final score
- ML probability
- opportunity score
- paper capital allocation

Later, click Evaluate Open Tests. If enough future trading candles are available, the tool closes the paper test and reports:

- win rate
- average return
- paper profit or loss
- reliability grouped by recommendation type

This helps track whether the advisor is becoming reliable before risking real money.

## Disclaimer

This project is for personal research and education only. It is not financial advice, investment advice, or a recommendation to buy or sell securities. Markets involve risk, and past performance does not guarantee future results.
