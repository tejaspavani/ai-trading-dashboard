# ──────────────────────────────────────────────────────────────────────────────
# APP.PY — AI Quantitative & Intraday Trading Dashboard (Full Integration)
# ──────────────────────────────────────────────────────────────────────────────

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import logging
import asyncio
from datetime import datetime, timedelta
from tenacity import retry, stop_after_attempt, wait_exponential
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import httpx
import joblib
import torch
import time
from kiteconnect import KiteConnect
from apscheduler.schedulers.background import BackgroundScheduler
from transformers import pipeline
import xgboost as xgb
import lightgbm as lgb
import pandas_ta as ta
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import warnings
import hashlib
import requests
from flask import Flask, request
import threading
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from ta import add_all_ta_features
from forex_python.converter import CurrencyRates
warnings.filterwarnings("ignore", category=FutureWarning)
from urllib.parse import quote_plus

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Flask OAuth setup
oauth_app = Flask(__name__)

# Load and save access token functions
def load_access_token():
    if os.path.exists("access_token.json"):
        with open("access_token.json", "r") as f:
            data = json.load(f)
            if datetime.fromisoformat(data["expiry"]) > datetime.now():
                logger.info("Loaded existing access token from file.")
                return data["token"]
    logger.warning("No valid access token found in file.")
    return None

def save_access_token(token, expiry):
    with open("access_token.json", "w") as f:
        json.dump({"token": token, "expiry": expiry.isoformat()}, f)
    logger.info("Saved new access token to file.")

def start_oauth_server(port=8506):
    logger.info(f"Starting Flask server on fixed port {port}")
    try:
        oauth_app.run(host="localhost", port=port, debug=True, use_reloader=False, threaded=True)
    except Exception as e:
        logger.error(f"Flask server failed on port {port}: {e}")
        raise

# Initialize global variables with synchronization
request_token = None
token_received = threading.Event()  # Event to signal when request_token is received
ai_model = None  # Initialize ai_model globally
kite = None

# Start Flask server in a separate thread with fixed port
port = 8506  # Fixed port for testing
oauth_thread = threading.Thread(target=start_oauth_server, args=(port,), daemon=False)
oauth_thread.start()
time.sleep(5)  # Increased delay to ensure server is up

# Flask OAuth setup
@oauth_app.route('/auth')
def auth():
    global request_token
    request_token = request.args.get("request_token")
    logger.info(f"Received request_token: {request_token} on port {port}")
    token_received.set()  # Signal that request_token has been received
    return "Authentication successful. You can close this tab."

def get_access_token(api_key, api_secret, request_token):
    kite = KiteConnect(api_key=api_key)
    data = kite.generate_session(request_token, api_secret=api_secret)
    return data["access_token"]

# Check for server health
def check_server_health(port):
    try:
        response = requests.get(f"http://localhost:{port}/health", timeout=5)
        logger.info(f"Health check on port {port} returned {response.status_code}")
        return response.status_code == 200
    except requests.RequestException as e:
        logger.warning(f"Health check failed for port {port}: {e}")
        return False

# Add a simple health endpoint for debugging
@oauth_app.route('/health')
def health():
    return "OK", 200

# Forex data function
def get_forex_data(from_currency, to_currency, days=30):
    c = CurrencyRates()
    dates = pd.date_range(end=datetime.now(), periods=days)
    rates = [c.get_rate(from_currency, to_currency, date) for date in dates]
    df = pd.DataFrame({'Date': dates, 'Close': rates})
    df['Open'] = df['Close'].shift(1).fillna(df['Close'])
    df['High'] = df['Close'].rolling(window=3).max()
    df['Low'] = df['Close'].rolling(window=3).min()
    df['Volume'] = 1000  # Placeholder volume
    return df.dropna()

# Forex analysis function
def analyze_forex(from_currency, to_currency):
    df = get_forex_data(from_currency, to_currency)
    df['RSI'] = ta.rsi(df['Close'], length=14)
    df['MACD'] = ta.macd(df['Close'])['MACD_12_26_9']
    return df

# Check for existing access_token and handle OAuth
st.session_state.access_token = load_access_token()
st.write(f"Initial access token status: {'Loaded' if st.session_state.access_token else 'Not loaded'}")

if not st.session_state.access_token:
    if "api_key" not in st.secrets.kite or "api_secret" not in st.secrets.kite:
        st.error("api_key or api_secret missing in secrets.toml. Add [kite] api_key and api_secret.")
        st.stop()

    # Wait for request_token with an extended timeout
    timeout = 300
    token_received.clear()  # Clear the event before waiting
    st.markdown(f"[Click here to log in with Zerodha](https://kite.trade/connect/login?api_key={st.secrets.kite.api_key}&redirect_uri=http://localhost:8506/auth)", unsafe_allow_html=True)
    st.warning(f"Please log in with Zerodha in the new tab and return here. Using fixed port 8506.")

    # Verify server is running
    if not check_server_health(port):
        st.error(f"Flask server on port {port} is not responding. Please check logs or kill conflicting processes (lsof -i :{port}).")
        st.stop()

    token_received.wait(timeout=timeout)  # Wait for the event or timeout
    if request_token is None:
        st.error(f"OAuth login timed out after {timeout} seconds. Please check Flask server logs at http://localhost:{port}.")
        st.stop()
    else:
        try:
            access_token = get_access_token(st.secrets.kite.api_key, st.secrets.kite.api_secret, request_token)
            st.session_state.access_token = access_token
            save_access_token(access_token, datetime.now() + timedelta(days=1))
            st.success(f"Access token generated: {access_token[:10]}... (partial for security)")
            st.write(f"New access token status: Loaded ({len(access_token)} characters)")
            request_token = None
            token_received.clear()  # Reset event for future use
        except Exception as e:
            st.error(f"Error generating access_token: {e}")
            st.stop()

# Set access token for Kite after authentication
kite = KiteConnect(api_key=st.secrets.kite.api_key)
kite.set_access_token(st.session_state.access_token)
try:
    prof = kite.profile()
    logger.info(f"Kite authenticated as {prof['user_id']}")
    st.success(f"Authenticated as {prof['user_id']}")

    # Forex Trading Tab
    with st.sidebar:
        forex_pair = st.selectbox("Select Forex Pair", ["EURUSD", "USDJPY", "GBPUSD", "USDINR"])
        from_curr, to_curr = forex_pair[:3], forex_pair[3:]
    df = analyze_forex(from_curr, to_curr)
    st.line_chart(df[['Close', 'RSI']])
    st.write(f"Latest Close: {df['Close'].iloc[-1]:.4f}")
    if df['RSI'].iloc[-1] > 70:
        st.warning("Overbought: Consider selling.")
    elif df['RSI'].iloc[-1] < 30:
        st.success("Oversold: Consider buying.")
    else:
        st.info("Neutral RSI range.")

    # Sentiment Analysis with LLM
    sentiment_analyzer = pipeline("sentiment-analysis")
    news_text = "EURUSD rises as ECB hints at rate hike. USDINR steady post-RBI policy."
    sentiment = sentiment_analyzer(news_text)[0]
    st.write(f"News Sentiment: {sentiment['label']} (Confidence: {sentiment['score']:.2f})")
    if sentiment['label'] == "POSITIVE" and sentiment['score'] > 0.7:
        st.success("Bullish signal from news.")
    elif sentiment['label'] == "NEGATIVE" and sentiment['score'] > 0.7:
        st.warning("Bearish signal from news.")
except Exception as e:
    st.error(f"Kite auth failed: {e}. Check network or token validity.")
    st.stop()

# Load stock list and train model after authentication
@st.cache_data(ttl=86400, show_spinner=False)
def load_stock_list():
    logger.info("Loading stock list from Kite API or fallback")
    try:
        instruments = kite.instruments("NSE")
        df = pd.DataFrame(instruments)
        nse_symbols = df[df['segment'] == 'NSE']['tradingsymbol'].astype(str).unique().tolist()
        if not nse_symbols:
            raise ValueError("No NSE symbols retrieved from Kite API")
        forex_pairs = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "EURJPY=X", "GBPJPY=X"]
        international_stocks = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN", "META", "NVDA", "JPM", "BHP.AX", "BP.L", "NKE", "DIS", "INTC", "CSCO", "IBM"]
        symbols = nse_symbols + forex_pairs + international_stocks
        logger.info(f"Loaded {len(symbols)} unique symbols from Kite API")
        return symbols
    except Exception as e:
        logger.error(f"Failed to load stock list from Kite API: {e}")
        st.error(f"Failed to load stock list. Error: {e}. Using extended fallback.")
        return ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS"]

def prepare_training_data(stock_list, period="60d", interval="5m"):
    all_data = []
    for stock in stock_list[:15]:  # Limit to 15 for initial training
        try:
            df = yf.download(
                f"{stock}.NS",
                period=period,
                interval=interval,
                progress=False,
                prepost=False
            )
            if df.empty or len(df) < 200:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df = df.xs(f"{stock}.NS", axis=1, level=1, drop_level=True)
            else:
                df = df[[f"{stock}.NS"]]
            if 'Close' not in df.columns:
                continue
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            df = add_all_ta_features(df, open="Open", high="High", low="Low", close="Close", volume="Volume", fillna=True)
            df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)  # 1 for price increase, 0 for decrease
            df['Stock'] = stock
            all_data.append(df)
        except Exception as e:
            logger.error(f"Error preparing data for {stock}: {e}")
    return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

# Train the model
def train_model():
    stock_list = load_stock_list()
    df = prepare_training_data(stock_list)
    if df.empty:
        st.warning("No data available for training.")
        return None
    features = [col for col in df.columns if col not in ['Target', 'Stock', 'Date']]
    X = df[features].dropna()
    y = df.loc[X.index, 'Target']
    if len(X) == 0 or len(y) == 0:
        st.warning("Insufficient data for training after cleaning.")
        return None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    st.write(f"Model trained with accuracy: {accuracy:.2f}")
    return model

# Update get_stock_analysis to use the trained model
def get_stock_analysis(stock, model):
    df = yf.download(
        f"{stock}.NS",
        period="60d",
        interval="5m",
        progress=False,
        prepost=False
    )
    if df.empty or len(df) < 200 or 'Close' not in df.columns:
        return {"error": "Insufficient data"}
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df = add_all_ta_features(df, open="Open", high="High", low="Low", close="Close", volume="Volume", fillna=True)
    features = [col for col in df.columns if col not in ['Date']]
    X = df[features].iloc[-1].values.reshape(1, -1)
    if model:
        prediction = model.predict(X)[0]
        signal = "BUY" if prediction == 1 else "SELL" if prediction == 0 else "HOLD"
        score = model.predict_proba(X)[0][1] * 100 if prediction == 1 else model.predict_proba(X)[0][0] * 100
    else:
        signal = "HOLD"
        score = 50.0  # Default score if no model
    return {
        "current_price": df['Close'].iloc[-1],
        "price_change": df['Close'].iloc[-1] - df['Close'].iloc[-2],
        "ai_signal": signal,
        "technicals": {"ai_score": score}
    }

# Train the model after authentication
if ai_model is None and kite:
    ai_model = train_model()
    if ai_model:
        st.session_state["ai_model"] = ai_model
        logger.info("Model trained successfully post-authentication.")  # Keep in logs
    else:
        st.warning("Model training failed or no data available.")
elif ai_model is None:
    st.warning("Authentication required for model training.")

# In app initialization
st.set_page_config(page_title="⚡ AI Quantitative & Intraday Dashboard", layout="wide")

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL UNIVERSE for both TSMOM & Combo tabs
# ──────────────────────────────────────────────────────────────────────────────
ts_universe = {
    "NIFTY 50": "^NSEI",
    "Bank NIFTY": "^NSEBANK",
    "NIFTY IT": "^NSEIT",
    "Gold ETF": "GOLDBEES.NS",
    "Gilt ETF (10Y+)": "ICICIGILT.NS",
}

@st.cache_resource(show_spinner="Loading instrument map...")
def create_symbol_map():
    try:
        instruments = kite.instruments("NSE")
        df = pd.DataFrame(instruments)
        symbol_to_token = df.set_index('tradingsymbol')['instrument_token'].to_dict()
        return symbol_to_token
    except Exception as e:
        st.error(f"Could not fetch Kite instrument list. Please check API credentials. Error: {e}")
        return {}
    
    
# ──────────────────────────────────────────────────────────────────────────────
# 1) LOGGING SETUP
# ──────────────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(ch)



# ──────────────────────────────────────────────────────────────────────────────
# 3) CACHED DATA FETCHERS
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_ai_model():
    logger.info("Loading AI model from disk")
    try:
        model = joblib.load('buy_signal_model.joblib')
        logger.info("AI model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Failed to load AI model: {e}")
        return None



@st.cache_data(ttl=86400, show_spinner=False)
def get_nse_instruments() -> dict[str, int]:
    """Returns a map: tradingsymbol → instrument_token for all NSE instruments in Kite."""
    try:
        df_ins = pd.DataFrame(kite.instruments("NSE"))
        token_map = (
            df_ins.drop_duplicates(subset="tradingsymbol")
            .set_index("tradingsymbol")["instrument_token"]
            .to_dict()
        )
        return token_map
    except Exception as e:
        logger.error(f"Error fetching NSE instruments: {e}")
        return {}

@st.cache_data(ttl=600, show_spinner=False)
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def fetch_price_data(ticker, period="5y", interval="1d"):
    logger.info(f"Fetching price data for {ticker} ({period}, {interval})")
    try:
        return yf.download(ticker, period=period, interval=interval, progress=False, threads=False)
    except Exception as e:
        logger.error(f"Failed to fetch price data for {ticker}: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=600, show_spinner=False)
def fetch_price_data_async(tickers):
    return asyncio.run(_fetch_all(tickers))

async def _fetch_all(tickers):
    async with httpx.AsyncClient(timeout=10) as client:
        tasks = [_fetch_one(client, t) for t in tickers[:10]]  # Limit to 10 tickers
        results = await asyncio.gather(*tasks, return_exceptions=True)
    return {t: data for t, data in results if not isinstance(data, Exception)}

async def _fetch_one(client, ticker):
    try:
        r = await client.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}")
        return ticker, r.json()
    except Exception as e:
        return ticker, e

def filter_valid_tickers(tickers, period="2d", interval="1d"):
    valid = []
    for t in tickers:
        try:
            yf.Ticker(t).history(period=period, interval=interval)
            valid.append(t)
        except Exception:
            logger.debug(f"Dropping invalid ticker: {t}")
    return valid


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def fetch_5min_bars(symbols: list[str]) -> dict[str, pd.DataFrame]:
    token_map = get_nse_instruments()
    out = {}
    batch_size = 3
    for batch_start in range(0, len(symbols), batch_size):
        batch = symbols[batch_start:batch_start + batch_size]
        for sym in batch:
            token = token_map.get(sym)
            if not token:
                logger.debug(f"Symbol {sym} not in Kite NSE instruments; skipping.")
                continue
            try:
                raw = kite.historical_data(
                    instrument_token=token,
                    from_date=(datetime.now() - timedelta(days=1)).replace(hour=9, minute=15, second=0),
                    to_date=datetime.now(),
                    interval="5minute",
                    continuous=False
                )
                df = pd.DataFrame(raw).set_index("date")[["open", "high", "low", "close", "volume"]]
                df.columns = ["Open", "High", "Low", "Close", "Volume"]
                out[sym] = df
            except Exception as e:
                logger.error(f"Error fetching 5m bars for {sym}: {e}")
        time.sleep(10)
    return out

def get_price_data(symbol, symbol_map, period="5y", interval="1d"):
    """Fetches data from either Kite (for intraday) or Yahoo Finance (for daily), aggregating trading sessions."""
    if interval.lower() in ["1m", "3m", "5m", "15m", "30m", "60m"]:
        data = fetch_5min_bars([symbol]).get(symbol, pd.DataFrame())
        if not data.empty and isinstance(data.index, pd.MultiIndex):
            data = data.droplevel(1)
    else:
        data = fetch_price_data(f"{symbol}.NS", period=period, interval=interval)
        if not data.empty and isinstance(data.columns, pd.MultiIndex):
            data = data.xs(data.columns.get_level_values(1)[0], axis=1, level=1, drop_level=True)
    if 'Close' not in data.columns:
        logger.error(f"No 'Close' column in data for {symbol}")
        return pd.DataFrame()
    # Handle timezone and filter to trading hours
    from pytz import timezone
    ist = timezone('Asia/Kolkata')
    if data.index.tz is None:
        data.index = data.index.tz_localize('UTC').tz_convert(ist)
    else:
        data.index = data.index.tz_convert(ist)
    # Filter to trading days and hours
    data = data[(data.index.weekday < 5) & 
                (data.index.time >= pd.Timestamp('09:15', tz=ist).time()) & 
                (data.index.time <= pd.Timestamp('15:30', tz=ist).time())].dropna()
    # Aggregate daily sessions without duplication
    if not data.empty:
        daily_sessions = [group[~group.index.duplicated(keep='last')] for _, group in data.groupby(data.index.date)]
        return pd.concat(daily_sessions, axis=0).sort_index()
    return data[['Open', 'High', 'Low', 'Close', 'Volume']]
# ──────────────────────────────────────────────────────────────────────────────
# 4) MARKET MARQUEE & MOVERS
# ──────────────────────────────────────────────────────────────────────────────
def display_live_market_ticker():
    st.subheader("Live Market Indices")
    indices = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "BANK NIFTY": "^NSEBANK"}
    cols = st.columns(len(indices))
    for i, (name, sym) in enumerate(indices.items()):
        try:
            hist = yf.Ticker(sym).history(period="2d")
            price = hist['Close'].iloc[-1]
            delta = price - hist['Close'].iloc[-2]
            cols[i].metric(name, f"{price:.2f}", f"{delta:+.2f}")
        except Exception:
            cols[i].metric(name, "Error")

@st.cache_data(ttl=600, show_spinner=False)
def get_market_movers(stock_list, max_tickers=100):
    try:
        tickers = filter_valid_tickers([f"{s}.NS" for s in stock_list[:max_tickers]])
        data = yf.download(
            tickers,
            period="2d",
            auto_adjust=True,
            progress=False,
            threads=False
        )
        if data.empty:
            return pd.DataFrame(), pd.DataFrame()
        close, high, low, vol = data['Close'], data['High'], data['Low'], data['Volume']
        df = pd.DataFrame({
            'Symbol': close.columns,
            'Price': close.iloc[-1].values,
            'Change': (close.iloc[-1] - close.iloc[-2]).values,
            '% Change': ((close.iloc[-1] / close.iloc[-2] - 1) * 100).values,
            'High': high.iloc[-1].values,
            'Low': low.iloc[-1].values,
            'Volume': vol.iloc[-1].values
        })
        return df.nlargest(5, '% Change'), df.nsmallest(5, '% Change')
    except Exception as e:
        st.error(f"Could not fetch market movers: {e}")
        return pd.DataFrame(), pd.DataFrame()

@st.cache_data(ttl=86400, show_spinner=False)
@st.cache_data(ttl=86400, show_spinner=False)
def load_nse_universe():
    logger.info("Loading NSE universe from Kite API")
    try:
        instruments = kite.instruments("NSE")
        df = pd.DataFrame(instruments)
        symbols = df[df['segment'] == 'NSE']['tradingsymbol'].astype(str).tolist()
        major_indices = ["NIFTY 50", "SENSEX", "BANK NIFTY"]
        symbol_map = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "BANK NIFTY": "^NSEBANK"}
        return [symbol_map.get(s, s) for s in major_indices]
    except Exception as e:
        logger.error(f"Failed to load NSE universe from Kite API: {e}")
        return ["^NSEI", "^BSESN", "^NSEBANK"]

@st.cache_data(ttl=600, show_spinner=False)
def get_marquee_data():
    syms = [f"{s}" for s in load_nse_universe()]
    data = yf.download(syms, period="2d", progress=False, threads=False)
    if data.empty or 'Close' not in data.columns:
        return "Marquee data unavailable."
    out = []
    for sym in syms:
        s = data['Close'][sym].dropna()
        if len(s) >= 2:
            last, prev = s.iloc[-1], s.iloc[-2]
            icon = "▲" if last >= prev else "▼"
            color = "green" if icon == "▲" else "red"
            out.append(f'<span style="color:{color}">{sym}</span> {icon} {last:.2f}')
    return " | ".join(out)

@st.cache_data(ttl=86400, show_spinner=False)
def get_nifty_50_stocks():
    logger.info("Loading NIFTY 50 stocks")
    # Approximate NIFTY 50 constituents (update as needed)
    nifty_50 = [
        "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "HINDUNILVR",
        "SBIN", "BHARTIARTL", "ASIANPAINT", "ITC", "KOTAKBANK", "LT",
        "AXISBANK", "BAJFINANCE", "MARUTI", "HCLTECH", "TITAN", "SUNPHARMA",
        "NTPC", "POWERGRID", "ADANIENT", "ULTRACEMCO", "WIPRO", "TATASTEEL",
        "TECHM", "BAJAJFINSV", "NESTLEIND", "DRREDDY", "ONGC", "HDFCLIFE",
        "BRITANNIA", "INDUSINDBK", "CIPLA", "COALINDIA", "GRASIM", "JSWSTEEL",
        "ADANIPORTS", "BAJAJ-AUTO", "HEROMOTOCO", "EICHERMOT", "M&M", "DIVISLAB",
        "SHREECEM", "BPCL", "TATAMOTORS", "UPL", "APOLLOHOSP", "HINDALCO", "SBILIFE"
    ]
    return nifty_50

@st.cache_data(ttl=600, show_spinner=False)
def get_marquee_data():
    syms = [f"{s}" for s in load_nse_universe()]
    data = yf.download(syms, period="2d", progress=False, threads=False)
    if data.empty or 'Close' not in data.columns:
        return "Marquee data unavailable."
    out = []
    for sym in syms:
        s = data['Close'][sym].dropna()
        if len(s) >= 2:
            last, prev = s.iloc[-1], s.iloc[-2]
            icon = "▲" if last >= prev else "▼"
            color = "green" if icon == "▲" else "red"
            out.append(f'<span style="color:{color}">{sym}</span> {icon} {last:.2f}')
    return " | ".join(out)
# ──────────────────────────────────────────────────────────────────────────────
# 5) CHART & SIGNAL HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def generate_custom_stock_chart(
    price_df, technicals, ai_signal, components, interval,
    hist_signals=None, template="plotly_white",  # Changed to white for brighter look
    bgcolor="rgba(255, 255, 255, 0.9)", chart_height=600
):
    df = price_df.copy()
    if "50/200 MA" in components:
        df['MA50'] = df['Close'].rolling(50).mean()
        df['MA200'] = df['Close'].rolling(200).mean()
    if "RSI" in components:
        #df['RSI_14'] = RSIIndicator(df['Close'], 14).rsi()
        df['RSI_14'] = ta.rsi(df['Close'], length=14)
    if "MACD" in components:
            macd_df = ta.macd(df['Close'], fast=12, slow=26, signal=9)
            df['MACD']      = macd_df['MACD_12_26_9']
            df['MACD_sig']  = macd_df['MACDs_12_26_9']
            df['MACD_hist'] = macd_df['MACDh_12_26_9']

    specs, heights = [], []
    if any(x in components for x in ["Candlestick", "50/200 MA", "AI Signal"]):
        specs.append([{"type": "xy"}]); heights.append(0.45)
    if "Volume" in components:
        specs.append([{"type": "xy"}]); heights.append(0.15)
    if "RSI" in components:
        specs.append([{"type": "xy"}]); heights.append(0.15)
    if "MACD" in components:
        specs.append([{"type": "xy"}]); heights.append(0.25)

    if not specs:
        return go.Figure()

    fig = make_subplots(
        rows=len(specs), cols=1, shared_xaxes=True,
        vertical_spacing=0.05, row_heights=heights, specs=specs
    )
    row = 1
    if "Candlestick" in components:
        fig.add_trace(go.Candlestick(
            x=df.index, open=df['Open'], high=df['High'],
            low=df['Low'], close=df['Close'], name='Price',
            increasing_line_color='#00CC96', decreasing_line_color='#EF553B',  # Vibrant colors
            increasing_fillcolor='#00CC96', decreasing_fillcolor='#EF553B',
            increasing_line_width=1.5, decreasing_line_width=1.5,
            whiskerwidth=0.5
        ), row=row, col=1)
    if "50/200 MA" in components:
        fig.add_trace(go.Scatter(x=df.index, y=df['MA50'], name='MA50', line=dict(color='#1F77B4', width=2)), row=row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['MA200'], name='MA200', line=dict(color='#FF7F0E', width=2)), row=row, col=1)
    if "AI Signal" in components:
        fig.add_annotation(
            x=df.index[-1], y=df['Close'].iloc[-1],
            text=f"<b>{ai_signal}</b><br>({technicals['ai_score']}%)",
            showarrow=True, arrowhead=2, ax=0, ay=-60,
            font=dict(color='#FFFFFF', size=14),
            bgcolor="rgba(50, 50, 50, 0.8)"  # Darker annotation background
        )
    if hist_signals is not None:
        buys = hist_signals[hist_signals == "BUY"].index
        sells = hist_signals[hist_signals == "SELL"].index
        fig.add_trace(go.Scatter(
            x=buys, y=df.loc[buys, 'Low'] * 0.97,
            mode='markers', marker=dict(symbol='triangle-up', color='#00CC96', size=12),
            name='Buy'
        ), row=row, col=1)
        fig.add_trace(go.Scatter(
            x=sells, y=df.loc[sells, 'High'] * 1.03,
            mode='markers', marker=dict(symbol='triangle-down', color='#EF553B', size=12),
            name='Sell'
        ), row=row, col=1)
    row += 1

    if "Volume" in components:
        fig.add_trace(go.Bar(
            x=df.index, y=df['Volume'], name='Volume',
            marker_color='#AB63FA',  # Purple for volume
            opacity=0.7
        ), row=row, col=1)
        row += 1
    if "RSI" in components:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['RSI_14'], name='RSI', line=dict(color='#FFA15A', width=2),
            fill='tozeroy' if len(df) > 1 else None  # Fill area for better visual
        ), row=row, col=1)
        fig.add_hline(y=70, line_dash='dash', line_color='#FF4040', row=row, col=1)
        fig.add_hline(y=30, line_dash='dash', line_color='#00CC96', row=row, col=1)
        row += 1
    if "MACD" in components:
        fig.add_trace(go.Bar(
            x=df.index, y=df['MACD_hist'], name='MACD Hist', marker_color='#636EFA',
            opacity=0.6
        ), row=row, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df['MACD'], name='MACD', line=dict(color='#00CC96', width=2)
        ), row=row, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df['MACD_sig'], name='Signal', line=dict(color='#EF553B', width=2)
        ), row=row, col=1)

    if interval in ["1m", "2m", "3m", "5m", "15m", "30m", "60m"]:
        rb = [
            dict(bounds=['sat', 'mon']),
            dict(bounds=[0, 9.25], pattern='hour'),
            dict(bounds=[15.5, 24], pattern='hour')
        ]
        fig.update_xaxes(
            matches='x', rangeslider_visible=True, rangeselector=dict(
                buttons=[
                    dict(count=1, label="1D", step="day", stepmode="backward"),
                    dict(count=7, label="1W", step="day", stepmode="backward"),
                    dict(count=1, label="1M", step="month", stepmode="backward"),
                    dict(step="all")
                ]
            ), rangebreaks=rb,
            tickformat='%d %b\n%H:%M', showgrid=True, gridcolor='rgba(200, 200, 200, 0.3)',
            zeroline=True, zerolinecolor='rgba(200, 200, 200, 0.3)'
        )
    else:
        fig.update_xaxes(
            rangeslider_visible=True, rangeselector=dict(
                buttons=[
                    dict(count=1, label="1M", step="month", stepmode="backward"),
                    dict(count=6, label="6M", step="month", stepmode="backward"),
                    dict(count=1, label="1Y", step="year", stepmode="backward"),
                    dict(step="all")
                ]
            ), tickformat='%d %b %Y',
            showgrid=True, gridcolor='rgba(200, 200, 200, 0.3)',
            zeroline=True, zerolinecolor='rgba(200, 200, 200, 0.3)'
        )
    fig.update_yaxes(
        tickformat=".2f", showgrid=True, gridcolor='rgba(200, 200, 200, 0.3)',
        zeroline=True, zerolinecolor='rgba(200, 200, 200, 0.3)'
    )
    fig.update_layout(
        template=template, height=chart_height,
        margin=dict(l=50, r=50, t=80, b=50),
        hovermode='x unified', hoverlabel=dict(bgcolor='rgba(50, 50, 50, 0.8)', font_size=12),
        legend=dict(orientation='h', yanchor='top', y=1.1, xanchor='center', x=0.5, font=dict(size=12)),
        plot_bgcolor=bgcolor, paper_bgcolor=bgcolor,
        font=dict(family="Arial, sans-serif", size=14),
        title_text=f"{selected} Chart", title_x=0.5, title_font_size=18
    )
    return fig

def compute_ai_signal_series(price_df, ai_model, buy_thresh=70, sell_thresh=30):
    df = price_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs(df.columns.get_level_values(1)[0], axis=1, level=1, drop_level=True)
    if 'Close' not in df.columns:
        st.error("Critical 'Close' column is missing in price data.")
        return pd.Series(), pd.Series("HOLD", index=df.index)
    df = df[['Close']].rename(columns={'Close': 'price'})
    
    df.ta.rsi(close='price', length=14, append=True)
    df.ta.macd(close='price', fast=12, slow=26, signal=9, append=True)
    df.ta.bbands(close='price', length=20, std=2, append=True)
    df['bb_low'] = bb.bollinger_lband()
    df['bb_up'] = bb.bollinger_hband()
    df['bb_percent'] = (df['price'] - df['BBL_20_2.0']) / (df['BBU_20_2.0'] - df['BBL_20_2.0'])
    df['return_15m'] = df['price'].pct_change(1)
    df['volatility_60m'] = df['price'].rolling(window=4).std()

    features = ['RSI_14', 'MACDh_12_26_9', 'bb_percent', 'return_15m', 'volatility_60m']
    feat_df = df[features].dropna()

    if feat_df.empty or ai_model is None:
        return pd.Series(), pd.Series("HOLD", index=df.index)

    probs = ai_model.predict_proba(feat_df)[:, 1] * 100
    scores = pd.Series(probs, index=feat_df.index)

    signals = pd.Series("HOLD", index=scores.index)
    signals[scores >= buy_thresh] = "BUY"
    signals[scores <= sell_thresh] = "SELL"

    return scores, signals

# ──────────────────────────────────────────────────────────────────────────────
# 6) STRATEGY BACKTEST HELPERS
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_monthly_close(tickers):
    df = yf.download(tickers, start="2015-01-01", interval="1mo", progress=False)["Close"]
    return df.dropna(axis=1, how="all")

def generate_tsmom_signals(price_df):
    """12-month time-series momentum signals."""
    ret12 = price_df.pct_change(12, fill_method=None)
    sig = ret12.gt(0).astype(int).mul(2).sub(1)
    return sig.shift(1)

@st.cache_data(ttl=86400, show_spinner=False)
def backtest_tsmom_monthly(price_df, signals, target_vol=0.05, cost=0.001, max_leverage=2.0):
    ret_m = price_df.pct_change().dropna()
    vol_m = ret_m.rolling(12).std() * np.sqrt(12)
    pos_raw = signals.reindex(ret_m.index).fillna(0) * (target_vol / vol_m)
    pos = pos_raw.clip(-max_leverage, max_leverage)
    mask = (~pos.isna().any(axis=1)) & (~vol_m.isna().any(axis=1))
    ret_m = ret_m.loc[mask]; pos = pos.loc[mask]
    if ret_m.empty:
        return pd.Series(dtype=float), {"CAGR": 0, "Sharpe": 0, "MaxDD": 0}
    turnover = pos.diff().abs().fillna(0)
    tc = (turnover * cost).sum(axis=1)
    strat_ret = (pos.shift(1) * ret_m).sum(axis=1) - tc
    eq = (1 + strat_ret).cumprod()
    n = len(eq)
    metrics = {
        "CAGR": (eq.iloc[-1] ** (12 / n) - 1) * 100,
        "Sharpe": strat_ret.mean() / strat_ret.std() * np.sqrt(12),
        "MaxDD": (eq / eq.cummax() - 1).min() * 100
    }
    return eq, metrics

@st.cache_data(ttl=86400, show_spinner=False)
def backtest_risk_parity(price_df):
    ret_m = price_df.pct_change().dropna()
    vol_m = ret_m.rolling(12).std() * np.sqrt(12)
    inv_vol = 1 / vol_m
    w = inv_vol.div(inv_vol.sum(axis=1), axis=0).shift(1).dropna()
    strat_ret = (w * ret_m).sum(axis=1)
    eq = (1 + strat_ret).cumprod()
    years = len(eq) / 12
    metrics = {
        "CAGR": (eq.iloc[-1] ** (1 / years) - 1) * 100,
        "Sharpe": strat_ret.mean() / strat_ret.std() * np.sqrt(12),
        "MaxDD": (eq / eq.cummax() - 1).min() * 100
    }
    return eq, metrics

@st.cache_data(ttl=86400, show_spinner=False)
def backtest_pairs(tx, ty, lookback=120, entry_z=2.0, exit_z=0.5):
    df = yf.download([tx, ty], period="5y", progress=False)["Close"].dropna()
    if tx not in df or ty not in df or len(df) < lookback:
        return pd.Series([1], dtype=float), {"CAGR": 0, "Sharpe": 0, "MaxDD": 0}
    spread = df[tx] - df[ty]
    mu, sd = spread.rolling(lookback).mean(), spread.rolling(lookback).std()
    z = (spread - mu) / sd
    pos_x = pd.Series(0, index=z.index); pos_y = pos_x.copy()
    long_x = z < -entry_z; short_x = z > entry_z; exit_sig = z.abs() < exit_z
    for t in z.index:
        if long_x.loc[t]:
            pos_x.loc[t], pos_y.loc[t] = 1, -1
        elif short_x.loc[t]:
            pos_x.loc[t], pos_y.loc[t] = -1, 1
        elif exit_sig.loc[t]:
            pos_x.loc[t], pos_y.loc[t] = 0, 0
        else:
            pos_x.loc[t] = pos_x.shift(1).loc[t]
            pos_y.loc[t] = pos_y.shift(1).loc[t]
    strat = pos_x.shift(1) * df[tx].pct_change() + pos_y.shift(1) * df[ty].pct_change()
    eq = (1 + strat.dropna()).cumprod()
    years = (eq.index[-1] - eq.index[0]).days / 365
    metrics = {
        "CAGR": (eq.iloc[-1] ** (1 / years) - 1) * 100,
        "Sharpe": strat.mean() / strat.std() * np.sqrt(252),
        "MaxDD": (eq / eq.cummax() - 1).min() * 100
    }
    return eq, metrics

# ──────────────────────────────────────────────────────────────────────────────
# 7) CORE SINGLE-STOCK ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────
def get_stock_analysis(ticker_symbol, ai_model):
    """Performs a deep-dive analysis using the correct yfinance ticker."""
    yfinance_ticker = f"{ticker_symbol}.NS"
    ticker = yf.Ticker(yfinance_ticker)
    price_data = ticker.history(period="1y", interval="1d")
    intraday_data = ticker.history(period="60d", interval="15m")

    if price_data.empty or intraday_data.empty or len(price_data) < 2 or len(intraday_data) < 20:
        return {'error': "Not enough historical data."}

    info = ticker.info
    current_price = price_data['Close'].iloc[-1]
    price_change = current_price - price_data['Close'].iloc[-2] if len(price_data) > 1 else 0.0
    fundamentals = {'company_name': info.get('longName', 'N/A')}

    df = intraday_data['Close'].to_frame(name='price')
    df.ta.rsi(close='price', length=14, append=True)
    df.ta.macd(close='price', fast=12, slow=26, append=True)
    df.ta.bbands(close='price', length=20, append=True)
    df['bb_percent'] = (df['price'] - df['BBL_20_2.0']) / (df['BBU_20_2.0'] - df['BBL_20_2.0'])
    df['return_15m'] = df['price'].pct_change(1)
    df['volatility_60m'] = df['price'].rolling(window=4).std()

    features_for_prediction = ['RSI_14', 'MACDh_12_26_9', 'bb_percent', 'return_15m', 'volatility_60m']
    latest_features = df[features_for_prediction].dropna().iloc[[-1]]

    ai_score = 0
    if not latest_features.empty and ai_model:
        probabilities = ai_model.predict_proba(latest_features)
        ai_score = round(probabilities[0][1] * 100, 2)

    technicals = {'ai_score': ai_score}

    final_signal = "HOLD"
    if technicals['ai_score'] > 65:
        final_signal = "BUY"
    elif technicals['ai_score'] < 35:
        final_signal = "SELL"

    ma50 = price_data['Close'].rolling(50).mean().iloc[-1]
    ma200 = price_data['Close'].rolling(200).mean().iloc[-1]
    ma_signal = "Golden Cross (BUY)" if ma50 > ma200 else "No Signal"

    return {
        'error': None, 'price_data': price_data, 'current_price': current_price,
        'price_change': price_change, 'fundamentals': fundamentals, 'technicals': technicals,
        'ai_signal': final_signal, 'ma_signal': ma_signal
    }

# ──────────────────────────────────────────────────────────────────────────────
# 8) INTRADAY AI FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────────────────────
sentiment_pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    framework="pt",
    device="cpu"
)

def compute_features(df, headlines, ob):
    df = df.copy()
    df["RSI"] = RSIIndicator(df["Close"], 14).rsi()
    macd = MACD(df["Close"], 12, 26, 9)
    df["MACDh"] = macd.macd_diff()
    df["VWAP"] = ((df["Close"] * df["Volume"]).cumsum() / df["Volume"].cumsum()).ffill()

    bb = BollingerBands(df["Close"], 20, 2)
    df["BB_up"] = bb.bollinger_hband()
    df["BB_dn"] = bb.bollinger_lband()

    ret1 = df["Close"].pct_change(1, fill_method=None)
    ret2 = df["Close"].pct_change(2, fill_method=None)
    ret3 = df["Close"].pct_change(3, fill_method=None)

    spread = ob.get("ask_price", 0) - ob.get("bid_price", 0)
    depth = ob.get("bid_qty", 0) / max(1, ob.get("ask_qty", 1))

    feats = pd.DataFrame({
        "RSI": df["RSI"],
        "MACDh": df["MACDh"],
        "VWAP": df["VWAP"],
        "BB_up": df["BB_up"],
        "BB_dn": df["BB_dn"],
        "Spread": spread,
        "DepthRatio": depth,
        "NewsSent": 0.0,
        "Ret1": ret1,
        "Ret2": ret2,
        "Ret3": ret3,
    }, index=df.index).dropna()

    return feats

# ──────────────────────────────────────────────────────────────────────────────
# 9) MODEL TRAIN & LOAD
# ──────────────────────────────────────────────────────────────────────────────
XGB_PATH, LGB_PATH = "model_xgb.joblib", "model_lgb.joblib"

def train_models():
    syms = load_nse_universe()
    bars = fetch_5min_bars(syms)
    valid_syms = list(bars.keys())
    logger.info(f"Training on {len(valid_syms)}/{len(syms)} symbols")

    all_X, all_y = [], []
    for sym in valid_syms:
        dfh = bars[sym]
        feats = compute_features(
            dfh,
            headlines=[],
            ob={"bid_price": 0, "ask_price": 0, "bid_qty": 1, "ask_qty": 1}
        )
        labs = (dfh["Close"].shift(-3) > dfh["Close"]) \
               .astype(int).reindex(feats.index).fillna(0).astype(int)
        all_X.append(feats)
        all_y.append(labs)

    if not all_X:
        st.warning("No valid symbols to train on—skipping.")
        return

    X = pd.concat(all_X)
    y = pd.concat(all_y)

    model_xgb = xgb.XGBClassifier(n_estimators=100, max_depth=4)
    model_xgb.fit(X, y)
    joblib.dump(model_xgb, XGB_PATH)

    model_lgb = lgb.LGBMClassifier(
        n_estimators=100,
        num_leaves=31,
        device_type="cpu"
    )
    model_lgb.fit(X, y)
    joblib.dump(model_lgb, LGB_PATH)

    st.success("Models trained.")

def load_models():
    global model_xgb, model_lgb
    if not os.path.exists(XGB_PATH) or not os.path.exists(LGB_PATH):
        st.info("No model files found—training now…")
        train_models()
    model_xgb = joblib.load(XGB_PATH)
    model_lgb = joblib.load(LGB_PATH)
    st.success("Models loaded.")

# ──────────────────────────────────────────────────────────────────────────────
# 10) INFERENCE & TRADE EXECUTION
# ──────────────────────────────────────────────────────────────────────────────
def generate_signals_and_trade():
    global model_xgb, model_lgb
    syms = load_stock_list()
    bars = fetch_5min_bars(syms)

    sigs, probs, sl, tp = {}, {}, {}, {}
    for s, df in bars.items():
        feats = compute_features(
            df,
            headlines=[],
            ob={"bid_price": 0, "ask_price": 0, "bid_qty": 1, "ask_qty": 1}
        )

        p1 = model_xgb.predict_proba(feats)[:, 1]
        p2 = model_lgb.predict_proba(feats)[:, 1]
        pr = 0.5 * p1 + 0.5 * p2
        lp = pr[-1]

        sig = 1 if lp > 0.6 else -1 if lp < 0.4 else 0
        price = df["Close"].iloc[-1]
        sigs[s], probs[s] = sig, lp
        sl[s], tp[s] = price * 0.98, price * 1.03

        if st.session_state.get("auto_trade", False) and sig != 0:
            qty = int(st.session_state.capital_per_trade / price)
            try:
                kite.place_order(
                    variety="regular",
                    exchange="NSE",
                    tradingsymbol=s,
                    transaction_type="BUY" if sig > 0 else "SELL",
                    quantity=qty,
                    product="MIS",
                    order_type="MARKET",
                    stoploss=sl[s],
                    take_profit=tp[s]
                )
            except Exception as e:
                logger.error(f"Trade execution failed for {s}: {e}")

    st.session_state.signals = sigs
    st.session_state.probs = probs
    st.session_state.sl = sl
    st.session_state.tp = tp

# ──────────────────────────────────────────────────────────────────────────────
# Scheduler setup
# ──────────────────────────────────────────────────────────────────────────────
def run_scheduler():
    scheduler = BackgroundScheduler()
    try:
        scheduler.add_job(train_models, 'cron', hour=16, minute=0)
        scheduler.add_job(generate_signals_and_trade, 'cron', day_of_week='mon-fri', hour='9-15', minute='*/10', max_instances=2)  # Changed to every 10 minutes, max_instances=2
        scheduler.start()
        logger.info("Scheduler started successfully.")
    except Exception as e:
        logger.error(f"Scheduler failed to start: {e}")
# ──────────────────────────────────────────────────────────────────────────────
# 11) STREAMLIT UI: TABS & CONTENT
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_ai_model():
    logger.info("Loading AI model from disk")
    try:
        model = joblib.load('buy_signal_model.joblib')
        logger.info("AI model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Failed to load AI model: {e}")
        return 
    
stock_list = load_stock_list()
if not stock_list:
    logger.error("Stock list is empty or EQUITY_L (1).csv not found.")
    stock_list = ["RELIANCE.NS"]  # Fallback to a default stock
ai_model = load_ai_model()
if ai_model is None:
    st.error("AI model missing. Check buy_signal_model.joblib.")
    st.stop()

# Marquee
nifty_50_stocks = get_nifty_50_stocks()
gainers, losers = get_market_movers(nifty_50_stocks, max_tickers=50)
marquee_html = ""
if not gainers.empty and not losers.empty:
    gainers_html = " | ".join([f'<span style="color:green">{s} ▲ {p:.2f}%</span>' for s, p in zip(gainers['Symbol'], gainers['% Change'])])
    losers_html = " | ".join([f'<span style="color:red">{s} ▼ {p:.2f}%</span>' for s, p in zip(losers['Symbol'], losers['% Change'])])
    marquee_html = f"NIFTY 50 Gainers: {gainers_html} | Losers: {losers_html}"
else:
    marquee_html = "NIFTY 50 data unavailable."
st.markdown(f"""
<div style="width:100%;background:#111;color:#fff;overflow:hidden;white-space:nowrap;">
  <span style="display:inline-block;animation:moveLeft 60s linear infinite;">
    {marquee_html}
  </span>
</div>
<style>
  @keyframes moveLeft {{
    0%   {{transform:translateX(100%)}}
    100% {{transform:translateX(-100%)}}
  }}
</style>
""", unsafe_allow_html=True)



# Title & universal sidebar
st.title("⚡ AI Quantitative Dashboard")

with st.sidebar:
    st.header("Universal Controls")
    st.markdown('<style> .sidebar .sidebar-content { background: linear-gradient(#1A1A2E, #16213E); color: #E5E5E5; } </style>', unsafe_allow_html=True)
    # Initialize session state for universal controls
    if "selected_stock" not in st.session_state:
        st.session_state.selected_stock = "RELIANCE"
    if "selected_interval" not in st.session_state:
        st.session_state.selected_interval = "5m"
    if "selected_period" not in st.session_state:
        st.session_state.selected_period = "60d"

    # Stock selection
    st.session_state.selected_stock = st.selectbox("Stock", stock_list, index=stock_list.index(st.session_state.selected_stock) if st.session_state.selected_stock in stock_list else 0, key="universal_stock")
    logger.info(f"Universal selected stock: {st.session_state.selected_stock}")

    # Timeframe selection
    st.session_state.selected_interval = st.selectbox("Timeframe", ["1m", "3m", "5m", "15m", "30m", "1h", "1d"], index=["1m", "3m", "5m", "15m", "30m", "1h", "1d"].index(st.session_state.selected_interval) if st.session_state.selected_interval in ["1m", "3m", "5m", "15m", "30m", "1h", "1d"] else 2, key="universal_interval")
    st.session_state.selected_period = "60d" if st.session_state.selected_interval in ["1m", "3m", "5m", "15m", "30m", "1h"] else "5y"
    logger.info(f"Universal selected interval: {st.session_state.selected_interval}, period: {st.session_state.selected_period}")

    # Model controls
    if st.button("🔄 Train / Reload Models", key="universal_train"):
        with st.spinner("Training models—this can take a few minutes…"):
            load_models()

logger.info("Before initializing tabs")
tab1, tab3, tab5, tab6, tab8, tab9, tab10, tab11, tab12 = st.tabs([
    "📊 Live Analysis", "💼 Portfolio",
    "🎯 Single Stock Combo", "🚀 Intraday Picks",
    "🧠 AI Stock Insights", "🌍 Global Markets", "Indian Scalp Trading with News Sentiments", "Cup and Handle Strategy", "🤖 LLM Insights",
])
logger.info("Tabs initialized successfully")
# ──────────────────────────────────────────────────────────────────────────────
# TAB 1: Live Analysis
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    st.header("📊 Live Analysis")
    logger.info("Entering Live Analysis Tab")

    # Use universal controls
    selected = st.session_state.selected_stock
    interval = st.session_state.selected_interval
    period = st.session_state.selected_period
    components = st.multiselect("Indicators", ["Candlestick", "50/200 MA", "Volume", "RSI", "MACD"], default=["Candlestick"], key="live_analysis_components")
    qty = st.number_input("Order Qty", min_value=1, value=10, step=1, key="trade_qty")
    st.markdown("---")
    col_buy, col_sell = st.columns(2)
    with col_buy:
        if st.button("Buy", key="buy_button", help="Place a market buy order"):
            try:
                order = kite.place_order(
                    variety="regular", exchange="NSE", tradingsymbol=selected,
                    transaction_type="BUY", quantity=qty, product="MIS", order_type="MARKET"
                )
                st.session_state.orders = st.session_state.get("orders", []) + [order]
                st.success(f"Bought {qty} shares of {selected}, Order ID: {order['order_id']}")
            except Exception as e:
                st.error(f"Buy failed: {e}")
                logger.error(f"Buy failed for {selected}: {e}")
    with col_sell:
        if st.button("Sell", key="sell_button", help="Place a market sell order"):
            try:
                order = kite.place_order(
                    variety="regular", exchange="NSE", tradingsymbol=selected,
                    transaction_type="SELL", quantity=qty, product="MIS", order_type="MARKET"
                )
                st.session_state.orders = st.session_state.get("orders", []) + [order]
                st.success(f"Sold {qty} shares of {selected}, Order ID: {order['order_id']}")
            except Exception as e:
                st.error(f"Sell failed: {e}")
                logger.error(f"Sell failed for {selected}: {e}")

    # Validate ticker
    symbol_map = create_symbol_map()
    if selected not in symbol_map:
        st.error(f"Invalid ticker: {selected}")
        st.stop()

    # Fetch data
    logger.info(f"Fetching {interval} data for {selected}")
    with st.spinner(f"Loading {selected} data…"):
        price_df = get_price_data(selected, symbol_map, period=period, interval=interval)
    
    if price_df.empty:
        st.warning(f"No data for {selected} at {interval} interval.")
        st.stop()

    # Compute analysis
    analysis = get_stock_analysis(selected, ai_model)
    if analysis.get('error'):
        st.error(analysis['error'])
        st.stop()

    # Display metrics and performance
    st.markdown('<style> .stMetric { text-align: center; } </style>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Price", f"₹{analysis['current_price']:.2f}", delta_color="off")
    with col2:
        st.metric("Change", f"₹{analysis['price_change']:.2f}", delta_color="off")
    with col3:
        st.metric("AI Signal", f"{analysis['ai_signal']} ({analysis['technicals']['ai_score']}%)", delta_color="off")
    st.markdown("### Performance Summary")
    try:
        holdings = kite.holdings()
        orders = st.session_state.get("orders", [])
        if holdings or orders:
            st.subheader("Order Book")
            order_data = []
            for order in orders:
                order_details = kite.order_history(order['order_id'])[-1]
                order_data.append([order_details['order_id'], order_details['tradingsymbol'], order_details['transaction_type'], order_details['quantity'], order_details['average_price'], order_details['status']])
            for holding in holdings:
                if holding['tradingsymbol'] == selected:
                    current_price = analysis['current_price']
                    pnl = (current_price - holding['average_price']) * holding['quantity']
                    order_data.append([f"H-{holding['tradingsymbol']}", holding['tradingsymbol'], "HOLD", holding['quantity'], holding['average_price'], f"P&L: ₹{pnl:.2f}"])
            st.dataframe(pd.DataFrame(order_data, columns=["Order ID", "Symbol", "Type", "Qty", "Price", "Status"]), use_container_width=True)
        else:
            st.info("No orders or holdings data available.")
    except Exception as e:
        st.warning(f"Could not fetch orders/holdings: {e}")
        logger.error(f"Orders/holdings fetch failed: {e}")

    # Chart with seamless day transitions
    fig = go.Figure()
    if "Candlestick" in components:
        fig.add_trace(go.Candlestick(
            x=price_df.index, open=price_df['Open'], high=price_df['High'],
            low=price_df['Low'], close=price_df['Close'], name='',
            increasing_line_color='#00D4FF', decreasing_line_color='#FF2E63',
            increasing_fillcolor='#00D4FF', decreasing_fillcolor='#FF2E63',
            line_width=1.5
        ))
    if "50/200 MA" in components:
        fig.add_trace(go.Scatter(x=price_df.index, y=price_df['Close'].rolling(50).mean(), name='MA50', line=dict(color='#FFD700', width=1.5)))
        fig.add_trace(go.Scatter(x=price_df.index, y=price_df['Close'].rolling(200).mean(), name='MA200', line=dict(color='#FFA500', width=1.5)))
    if "RSI" in components:
        fig.add_trace(go.Scatter(x=price_df.index, y=ta.rsi(price_df['Close'], length=14), name='RSI', line=dict(color='#FF9999', width=1.5), yaxis='y2'))
    if "MACD" in components:
        macd = MACD(price_df['Close'], window_slow=26, window_fast=12, window_sign=9)
        fig.add_trace(go.Scatter(x=price_df.index, y=macd.macd(), name='MACD', line=dict(color='#00D4FF', width=1.5), yaxis='y3'))
        fig.add_trace(go.Scatter(x=price_df.index, y=macd.macd_signal(), name='Signal', line=dict(color='#FF2E63', width=1.5), yaxis='y3'))
    if "Volume" in components:
        fig.add_trace(go.Bar(x=price_df.index, y=price_df['Volume'], name='Volume', marker_color='#6A0DAD', opacity=0.6, yaxis='y4'))

    fig.update_layout(
        template='plotly_dark',
        height=600,
        margin=dict(l=10, r=10, t=10, b=10),
        hovermode='x',
        hoverlabel=dict(bgcolor='rgba(30, 30, 30, 0.9)', font_size=10, font_color='#E5E5E5'),
        legend=dict(orientation='h', yanchor='top', y=1.1, xanchor='center', x=0.5, font=dict(size=12, color='#E5E5E5')),
        plot_bgcolor='rgba(26, 26, 46, 0.9)', paper_bgcolor='rgba(22, 33, 62, 0.9)',
        xaxis=dict(title="", rangeslider_visible=False, showgrid=False, autorange=True, rangebreaks=[dict(bounds=[15.5, 9.25], pattern="hour")] if interval in ["1m", "3m", "5m", "15m", "30m"] else []),
        yaxis=dict(title="", showgrid=False, autorange=True),
        yaxis2=dict(title="", overlaying='y', side='right', position=0.85, showgrid=False, autorange=True),
        yaxis3=dict(title="", overlaying='y', side='right', position=0.9, showgrid=False, autorange=True),
        yaxis4=dict(title="", overlaying='y', side='right', position=0.95, showgrid=False, autorange=True)
    )
    if fig.data and not price_df.empty:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No historical data available.")



with tab3:
    st.header("My Portfolio Tracker")
    st.info("Upload `my_portfolio.csv` with columns: Symbol,Quantity,Avg_Price")
    try:
        df_port = pd.read_csv("my_portfolio.csv")
        syms = [f"{s}.NS" for s in df_port['Symbol']]
        prices = pd.concat(
            [fetch_price_data(t, period="1d")['Close'].rename(t) for t in syms], axis=1
        )
        live, pnl = [], []
        for _, r in df_port.iterrows():
            p = prices[f"{r.Symbol}.NS"].iloc[-1]
            live.append(p); pnl.append((p - r.Avg_Price) * r.Quantity)
        df_port['Live Price'], df_port['P&L'] = live, pnl
        st.dataframe(df_port, use_container_width=True)
        inv, total = (df_port.Quantity * df_port.Avg_Price).sum(), sum(pnl)
        c1, c2 = st.columns(2)
        c1.metric("Total Invested", f"₹{inv:,.2f}")
        c2.metric("Day's P&L", f"₹{total:,.2f}")
    except FileNotFoundError:
        st.warning("`my_portfolio.csv` not found.")
    except Exception as e:
        st.error(f"Could not load portfolio: {e}")



with tab5:
    st.header("🎯 Single Stock Multi-Strategy Combo")
    logger.info("Entering Single Stock Combo Tab")

    # Use universal controls
    selected = st.session_state.selected_stock
    interval = st.session_state.selected_interval
    period = st.session_state.selected_period
    show_individual_curves = st.checkbox("Show Individual Strategy Curves", value=False, key="show_curves_tab5")

    with st.sidebar:  # Optional tab-specific sidebar for strategy weights
        strat_options = {
            "MA Crossover (50/200)": "macross",
            "RSI Mean Reversion": "rsi",
            "Bollinger Bands Reversion": "bbands",
            "MACD Crossover": "macd"
        }
        chosen_strats = st.multiselect("Strategies", list(strat_options.keys()), default=list(strat_options.keys()), key="combo_strats_tab5")
        weights = {strat_options[name]: st.slider(f"{name} Weight", 0.0, 1.0, 1.0 / len(chosen_strats), 0.05, key=f"weight_{strat_options[name]}_tab5") for name in chosen_strats}
        total_w = sum(weights.values())

    # Reset session state for tab5 to clear cached data
    if "tab5_data" in st.session_state:
        del st.session_state["tab5_data"]

    # Validate ticker
    symbol_map = create_symbol_map()
    if selected not in symbol_map:
        st.error(f"Invalid ticker: {selected}")
        st.stop()

    # Validate with yfinance
    try:
        logger.info(f"Validating ticker {selected} with yfinance")
        test_df = yf.download(f"{selected}.NS", period="1d", interval="1d", progress=False)
        if test_df.empty:
            st.warning(f"No recent data for {selected}.NS, trying without .NS suffix.")
            test_df = yf.download(selected, period="1d", interval="1d", progress=False)
            if test_df.empty or 'Close' not in test_df.columns:
                st.error(f"Invalid or delisted ticker: {selected}")
                st.stop()
        elif 'Close' not in test_df.columns:
            st.error(f"Invalid data format for ticker: {selected}")
            st.stop()
    except Exception as e:
        st.error(f"Failed to fetch data for {selected}: {e}")
        st.stop()

    # Fetch data
    logger.info(f"Fetching {interval} data for {selected}")
    df = yf.download(f"{selected}.NS", period=period, interval=interval, progress=False, prepost=False)
    logger.info(f"Fetched DataFrame columns: {df.columns if not df.empty else 'Empty'}")
    if df.empty:
        st.warning(f"No recent data for {selected}.NS, trying without .NS suffix.")
        df = yf.download(selected, period=period, interval=interval, progress=False, prepost=False)
        logger.info(f"Fallback DataFrame columns: {df.columns if not df.empty else 'Empty'}")
    if df.empty or len(df) < 200:
        st.warning(f"Not enough data for {selected} at {interval} interval.")
        st.stop()
    if isinstance(df.columns, pd.MultiIndex):
        if f"{selected}.NS" in df.columns.get_level_values(1):
            df = df.xs(f"{selected}.NS", axis=1, level=1, drop_level=True)
        elif selected in df.columns.get_level_values(1):
            df = df.xs(selected, axis=1, level=1, drop_level=True)
        else:
            st.error(f"Ticker {selected} not found in data columns")
            st.stop()
    elif selected in df.columns or f"{selected}.NS" in df.columns:
        df = df[[selected if selected in df.columns else f"{selected}.NS"]]
    else:
        st.error(f"Ticker {selected} not found in data")
        st.stop()
    if 'Close' not in df.columns:
        st.error("No 'Close' data")
        st.stop()
    for col in ['Open', 'High', 'Low', 'Volume']:
        if col not in df.columns:
            df[col] = df['Close'] if col != 'Volume' else 0
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

    # Calculate strategy curves
    curves, signals = {}, {}
    if "macross" in weights:
        ma50, ma200 = df['Close'].rolling(50).mean(), df['Close'].rolling(200).mean()
        sig = pd.Series(0.0, index=df.index)
        valid = ma50.notna() & ma200.notna()
        sig[valid & (ma50 > ma200)] = 1.0
        sig[valid & (ma50 < ma200)] = -1.0
        pos = sig.shift(1).fillna(0)
        eq = (1 + df['Close'].pct_change() * pos).cumprod().fillna(1)
        curves["MA Crossover"] = eq

    if "rsi" in weights:
        rsi = ta.rsi(df['Close'], length=14)
        sig = pd.Series(0.0, index=df.index)
        valid = rsi.notna()
        sig[valid & (rsi < 30)] = 1.0
        sig[valid & (rsi > 70)] = -1.0
        pos = sig.shift(1).fillna(0)
        eq = (1 + df['Close'].pct_change() * pos).cumprod().fillna(1)
        curves["RSI MeanRev"] = eq

    if "bbands" in weights:
        bb = ta.bbands(df['Close'], length=20, std=2)
        sig = pd.Series(0.0, index=df.index)
        valid = bb['BBB_20_2.0'].notna() & bb['BBL_20_2.0'].notna()
        sig[valid & (df['Close'] < bb['BBL_20_2.0'])] = 1.0
        sig[valid & (df['Close'] > bb['BBB_20_2.0'])] = -1.0
        pos = sig.shift(1).fillna(0)
        eq = (1 + df['Close'].pct_change() * pos).cumprod().fillna(1)
        curves["Bollinger Bands"] = eq

    if "macd" in weights:
        macd = ta.macd(df['Close'], fast=12, slow=26, signal=9)
        sig = pd.Series(0.0, index=df.index)
        valid = macd['MACD_12_26_9'].notna() & macd['MACDs_12_26_9'].notna()
        sig[valid & (macd['MACD_12_26_9'] > macd['MACDs_12_26_9'])] = 1.0
        sig[valid & (macd['MACD_12_26_9'] < macd['MACDs_12_26_9'])] = -1.0
        pos = sig.shift(1).fillna(0)
        eq = (1 + df['Close'].pct_change() * pos).cumprod().fillna(1)
        curves["MACD Crossover"] = eq

    if not curves:
        st.warning("No strategies selected or data unavailable.")
        st.stop()

    df_curves = pd.DataFrame(curves, index=df.index).dropna(how='all').ffill().dropna()
    if df_curves.empty:
        st.warning("No valid curve data.")
        st.stop()

    cols = list(curves.keys())
    curve_to_strat = {
        "MA Crossover": "macross",
        "RSI MeanRev": "rsi",
        "Bollinger Bands": "bbands",
        "MACD Crossover": "macd"
    }
    logger.info(f"Weights: {weights}")
    logger.info(f"Curves columns: {df_curves.columns}")
    combo = sum(df_curves[name] * (weights.get(curve_to_strat.get(name, ""), 0) / total_w) for name in cols) / df_curves[cols[0]].iloc[0]

    c1, c2, c3 = st.columns(3)
    n = len(combo)
    cagr = (combo.iloc[-1] ** (252 / n) - 1) * 100 if n else 0
    sharpe = combo.pct_change().mean() / combo.pct_change().std() * np.sqrt(252) if combo.pct_change().std() > 0 else 0
    maxdd = (combo / combo.cummax() - 1).min() * 100 if n else 0
    c1.metric("CAGR", f"{cagr:.2f}%")
    c2.metric("Sharpe", f"{sharpe:.2f}")
    c3.metric("MaxDD", f"{maxdd:.2f}%")

    # Create a clearer chart with annotations
    fig = go.Figure()
    # Plot combo as the primary focus with annotations for key points
    fig.add_trace(go.Scatter(x=df.index, y=combo, name="Combo Performance", line=dict(color='#FFD700', width=3), mode='lines+markers'))
    # Highlight recent peak and trough
    if len(combo) > 1:
        peak = combo.idxmax()
        trough = combo.idxmin()
        fig.add_annotation(x=peak, y=combo[peak], text=f"Peak: {combo[peak]:.2f}", showarrow=True, arrowhead=2, ax=20, ay=-30)
        fig.add_annotation(x=trough, y=combo[trough], text=f"Trough: {combo[trough]:.2f}", showarrow=True, arrowhead=2, ax=-20, ay=-30)
    # Add Candlestick as a toggleable background
    fig.add_trace(go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        name='Price', visible='legendonly', increasing_line_color='#00D4FF', decreasing_line_color='#FF2E63'
    ))
    # Add individual curves if toggled
    if show_individual_curves:
        for name in cols:
            fig.add_trace(go.Scatter(x=df.index, y=df_curves[name], name=name, line=dict(width=1.5, dash='dot')))

    fig.update_layout(
        template='plotly_dark',
        height=600,
        margin=dict(l=40, r=40, t=80, b=40),
        hovermode='x',
        hoverlabel=dict(bgcolor='rgba(30, 30, 30, 0.9)', font_size=12, font_color='#E5E5E5'),
        legend=dict(orientation='h', yanchor='top', y=1.15, xanchor='center', x=0.5, font=dict(size=12, color='#E5E5E5')),
        plot_bgcolor='rgba(26, 26, 46, 0.9)', paper_bgcolor='rgba(22, 33, 62, 0.9)',
        xaxis=dict(title="Time", rangeslider_visible=True, rangeselector=dict(
            buttons=[
                dict(count=1, label="1D", step="day", stepmode="backward"),
                dict(count=7, label="1W", step="day", stepmode="backward"),
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(step="all")
            ]
        ), rangebreaks=[dict(bounds=[15.5, 9.25], pattern="hour")] if interval in ["1m", "3m", "5m", "15m", "30m"] else []),
        yaxis=dict(title="Equity Value", showgrid=True, gridcolor='rgba(100, 100, 100, 0.2)', zeroline=False)
    )
    fig.update_traces(marker=dict(size=8) if show_individual_curves else {}, selector=dict(mode='lines+markers'))

    if fig.data and not df.empty:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(f"No historical data available for {selected}.")

    # AI Explanation and Recommendation
    st.subheader("AI Analysis and Recommendation")
    st.markdown("""
    **How to Use This Chart:**
    - The **Combo Performance** line shows the combined equity growth from all selected strategies.
    - Toggle **Show Individual Strategy Curves** to see each strategy's performance (dotted lines).
    - Use the **Price** Candlestick (toggle via legend) for price context.
    - Peaks and troughs are annotated to highlight significant performance points.
    - Adjust the timeframe and weights in the sidebar to refine the analysis.
    """)

    # Simulate AI analysis based on combo performance and indicators
    analysis = get_stock_analysis(selected, ai_model)
    if analysis.get('error'):
        st.error(analysis['error'])
    else:
        current_price = analysis['current_price']
        price_change = analysis['price_change']
        ai_signal = analysis['ai_signal']
        ai_score = analysis['technicals']['ai_score']
        ma_signal = analysis['ma_signal']

        # Check Bollinger Bands
        bb_upper = bb['BBB_20_2.0'].iloc[-1] if 'BBB_20_2.0' in bb else float('nan')
        bb_lower = bb['BBL_20_2.0'].iloc[-1] if 'BBL_20_2.0' in bb else float('nan')
        price_within_bands = bb_lower <= df['Close'].iloc[-1] <= bb_upper if not pd.isna(bb_lower) and not pd.isna(bb_upper) else False

        # Check MACD
        macd_line = macd['MACD_12_26_9'].iloc[-1] if 'MACD_12_26_9' in macd else float('nan')
        macd_signal = macd['MACDs_12_26_9'].iloc[-1] if 'MACDs_12_26_9' in macd else float('nan')
        macd_above = macd_line > macd_signal if not pd.isna(macd_line) and not pd.isna(macd_signal) else False

        explanation = f"""
        **Analysis for {selected}:**
        - **Current Price**: ₹{current_price:.2f} (Change: ₹{price_change:+.2f})
        - **Combo Performance**: The equity curve shows a {cagr:.2f}% CAGR over the period. Recent trends indicate a {'rising' if combo.iloc[-1] > combo.iloc[-2] else 'declining'} performance.
        - **AI Signal**: {ai_signal} with a confidence score of {ai_score}%. This suggests {'a strong buy opportunity' if ai_signal == 'BUY' else 'a potential sell signal' if ai_signal == 'SELL' else 'a neutral stance'}.
        - **MA Signal**: {ma_signal} based on 50-day and 200-day moving averages.
        - **Bollinger Bands**: The price is {'within' if price_within_bands else 'outside'} the bands, indicating {'normal volatility' if price_within_bands else 'a potential reversal'}.
        - **MACD**: The MACD line is {'above' if macd_above else 'below'} the signal line, suggesting {'bullish' if macd_above else 'bearish'} momentum.
        - **Recommendation**: Based on the combo performance ({'BUY' if cagr > 0 and ai_signal == 'BUY' else 'SELL' if cagr < 0 and ai_signal == 'SELL' else 'HOLD'}), consider {'entering a long position' if cagr > 0 and ai_signal == 'BUY' else 'exiting or shorting' if cagr < 0 and ai_signal == 'SELL' else 'holding your position'}. Monitor the next few bars for confirmation.
        - **Risk Note**: Max Drawdown is {maxdd:.2f}%, indicating potential downside risk. Adjust position size accordingly.
        """
        st.markdown(explanation, unsafe_allow_html=False)


with tab6:
    st.header("🚀 Intraday Momentum Scan — NIFTY 100")
    logger.info("Entering Intraday Momentum Scan Tab")

    # Use universal controls
    selected_interval = st.session_state.selected_interval
    selected_stock = st.session_state.selected_stock  # For individual stock analysis if needed

    # Custom controls for scan
    scan_universe = st.selectbox("Scan Universe", ["NIFTY 50", "Top 50 Stocks"], index=0, key="scan_universe")
    lookback = st.slider("Lookback bars for momentum", 5, 30, 12, key="intraday_lookback")
    top_k = st.slider("Top picks to show", 1, 20, 5, key="intraday_top_k")
    min_volume = st.number_input("Minimum Volume (in lakhs)", min_value=0, value=10, step=5, key="min_volume")
    if st.button("Run Scan", key="intraday_scan_button"):
        with st.spinner("Scanning intraday momentum…"):
            # Determine stock universe
            if scan_universe == "NIFTY 50":
                stocks_to_scan = get_nifty_50_stocks()
            else:
                movers = get_market_movers(stock_list, max_tickers=50)[0]  # Top gainers
                stocks_to_scan = movers['Symbol'].tolist()

            try:
                raw = yf.download(
                    [f"{ticker}.NS" for ticker in stocks_to_scan],
                    period="1d",
                    interval=selected_interval,
                    progress=False,
                    threads=False
                )['Close']
                if raw.empty:
                    st.warning("No valid momentum data available.")
                    st.stop()

                # Calculate momentum and filters
                momentum = raw.pct_change(periods=lookback).iloc[-1].dropna()
                volume_data = yf.download(
                    [f"{ticker}.NS" for ticker in stocks_to_scan],
                    period="1d",
                    interval=selected_interval,
                    progress=False,
                    threads=False
                )['Volume']
                if volume_data.empty:
                    volume_data = pd.Series(0, index=momentum.index)

                # Filter by minimum volume (in lakhs)
                valid_stocks = momentum.index[momentum.notna() & (volume_data.iloc[-1] / 100000 >= min_volume)].map(lambda x: x[:-3])
                momentum = momentum[valid_stocks + ".NS"]

                if momentum.empty:
                    st.warning("No momentum data calculated after filters.")
                    st.stop()

                top_gainers = momentum.nlargest(top_k)
                top_losers = momentum.nsmallest(top_k)

                st.subheader("Top Gainers")
                gainers_df = pd.DataFrame({
                    'Symbol': top_gainers.index.map(lambda x: x[:-3]),
                    'Momentum (%)': top_gainers * 100,
                    'Volume (Lakhs)': volume_data[top_gainers.index].iloc[-1] / 100000
                })
                st.dataframe(gainers_df, use_container_width=True)

                st.subheader("Top Losers")
                losers_df = pd.DataFrame({
                    'Symbol': top_losers.index.map(lambda x: x[:-3]),
                    'Momentum (%)': top_losers * 100,
                    'Volume (Lakhs)': volume_data[top_losers.index].iloc[-1] / 100000
                })
                st.dataframe(losers_df, use_container_width=True)

                # Intraday Alerts
                threshold = 0.01  # 1% momentum shift
                for ticker in stocks_to_scan:
                    ticker_data = raw[ticker + ".NS"].dropna()
                    if len(ticker_data) > lookback + 1:
                        recent_momentum = ticker_data.pct_change(periods=lookback).iloc[-1]
                        prev_momentum = ticker_data.pct_change(periods=lookback).iloc[-2]
                        if abs(recent_momentum - prev_momentum) > threshold:
                            st.warning(f"Alert: {ticker} momentum shift detected! ({recent_momentum:.2%} from {prev_momentum:.2%})")

            except Exception as e:
                st.error(f"Error during momentum scan: {e}")
                logger.error(f"Intraday scan failed: {e}")


with tab8:
    st.header("🧠 AI Stock Insights")
    st.markdown("<style>.stApp {background-color: #FFFFFF; color: #000000;}.css-1d8v4r8 {background-color: #F0F0F5; color: #000000;}.stMarkdown {color: #000000 !important;}</style>", unsafe_allow_html=True)
    st.markdown("Discover top stocks with AI-driven analysis, technical indicators, and trading signals.")
    
    # Sidebar for controls
    with st.sidebar:
        st.markdown('<style> .sidebar .sidebar-content { background: linear-gradient(#1A1A2E, #16213E); color: #E5E5E5; border-radius: 10px; padding: 10px; } </style>', unsafe_allow_html=True)
        num_stocks_to_analyze = st.slider("Number of stocks to analyze", min_value=5, max_value=100, value=15, key="num_stocks_analyze_tab8", help="Select the range of stocks to analyze (5-100)")
        refresh_data = st.button("🔄 Refresh Data", key="refresh_data_tab8", help="Refresh stock data and current pricing")

    # Fetch and analyze stocks
    @st.cache_data(ttl=300, show_spinner="Analyzing stocks...")  # Cache for 5 minutes
    def analyze_stocks(stock_list, num_to_analyze, period="60d", interval="5m"):
        results = {}
        sampled_stocks = stock_list[:num_to_analyze]
        for stock in sampled_stocks:
            try:
                logger.info(f"Analyzing {stock}")
                df = yf.download(
                    f"{stock}.NS",
                    period=period,
                    interval=interval,
                    progress=False,
                    prepost=False
                )
                if df.empty or len(df) < 200:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df = df.xs(f"{stock}.NS", axis=1, level=1, drop_level=True)
                else:
                    df = df[[f"{stock}.NS"]]
                if 'Close' not in df.columns:
                    continue
                for col in ['Open', 'High', 'Low', 'Volume']:
                    if col not in df.columns:
                        df[col] = df['Close'] if col != 'Volume' else 0
                df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
                analysis = get_stock_analysis(stock, ai_model)
                if analysis.get('error'):
                    continue
                pct_change = df['Close'].pct_change().iloc[-1]
                if pd.api.types.is_scalar(pct_change):
                    score = analysis['technicals']['ai_score'] + (pct_change * 100 if pd.notna(pct_change) else 0)
                else:
                    score = analysis['technicals']['ai_score']
                # Calculate R factor using Bollinger Bands
                bb = ta.bbands(df['Close'], length=20, std=2)
                current_price = analysis['current_price']
                risk = current_price - bb['BBL_20_2.0'].iloc[-1] if pd.notna(bb['BBL_20_2.0'].iloc[-1]) else current_price * 0.02
                reward = bb['BBU_20_2.0'].iloc[-1] - current_price if pd.notna(bb['BBU_20_2.0'].iloc[-1]) else current_price * 0.02
                r_factor = reward / risk if risk > 0 else 0
                results[stock] = {
                    'score': score,
                    'price': analysis['current_price'],
                    'change': analysis['price_change'],
                    'signal': analysis['ai_signal'],
                    'ma_signal': analysis['ma_signal'],
                    'r_factor': r_factor
                }
            except Exception as e:
                logger.error(f"Error analyzing {stock}: {e}")
        return results

    stock_list = load_stock_list()
    if refresh_data or "stock_results" not in st.session_state:
        stock_results = analyze_stocks(stock_list, num_stocks_to_analyze, period="60d", interval="5m")
        st.session_state["stock_results"] = stock_results
    else:
        stock_results = st.session_state["stock_results"]

    top_stocks = sorted(stock_results.items(), key=lambda x: x[1]['score'], reverse=True)
    # Display stocks in a styled table
    st.subheader("Top Stock Analysis")
    if top_stocks:
        stock_data = []
        for stock, data in top_stocks[:num_stocks_to_analyze]:
            stock_data.append({
                "Stock": stock,
                "Score": data['score'],
                "Price": f"₹{data['price']:.2f}",
                "Change": f"₹{data['change']:.2f}",
                "Signal": data['signal'],
                "MA Signal": data['ma_signal'],
                "R Factor": f"{data['r_factor']:.2f}" if data['r_factor'] > 0 else "N/A"
            })
        if stock_data:
            df_stocks = pd.DataFrame(stock_data)
            v = df_stocks  # Debug variable
            st.write(f"Debug: DataFrame created with {len(v)} rows")  # Verify creation
            st.table(df_stocks.set_index("Stock").style.format({
                "Score": "{:.2f}",
                "Price": "{}",
                "Change": "{}",
                "Signal": "{}",
                "MA Signal": "{}",
                "R Factor": "{}"
            }).set_properties(**{
                'text-align': 'center',
                'background-color': '#2E2E4E',
                'color': '#E5E5E5',
                'border': '1px solid #4A4A6E',
                'border-radius': '5px'
            }).set_table_styles([
                {
                    'selector': 'th',
                    'props': [
                        ('background-color', '#1A1A2E'),
                        ('color', '#E5E5E5'),
                        ('font-weight', 'bold'),
                        ('border', '1px solid #4A4A6E')
                    ]
                }
            ]))
    else:
        st.warning("No stocks analyzed. Check data or API connectivity.")

    # Basis of Stock Selection
    st.subheader("Basis of Stock Selection")
    st.markdown("""
    - **AI Score**: Combines technical analysis score with recent price change (up to 100% weight).
    - **Data Filters**: Stocks with ≥200 data points (60-day, 5m interval) and valid 'Close' prices.
    - **Selection**: Top stocks by AI score, limited to user-selected range (5-100).
    - **R Factor**: Risk-Reward ratio based on Bollinger Band levels (Reward/Risk).
    """, unsafe_allow_html=True)

    # Charts and Detailed Analysis for Selected Stock
    selected_stock = st.selectbox("Select Stock for Detailed Analysis", [stock for stock, _ in top_stocks[:num_stocks_to_analyze]], key="chart_stock")
    if selected_stock in stock_results:
        stock_data = stock_results[selected_stock]
        df = yf.download(
            f"{selected_stock}.NS",
            period="60d",
            interval="5m",
            progress=False,
            prepost=False
        )
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df = df.xs(f"{selected_stock}.NS", axis=1, level=1, drop_level=True)
            elif f"{selected_stock}.NS" in df.columns:
                df = df[[f"{selected_stock}.NS"]]
            if 'Close' in df.columns:
                bb = ta.bbands(df['Close'], length=20, std=2)
                macd = ta.macd(df['Close'], fast=12, slow=26, signal=9)
                buy_entry = bb['BBL_20_2.0'].iloc[-1] if not pd.isna(bb['BBL_20_2.0'].iloc[-1]) else df['Close'].iloc[-1] * 0.98
                sell_entry = bb['BBU_20_2.0'].iloc[-1] if not pd.isna(bb['BBU_20_2.0'].iloc[-1]) else df['Close'].iloc[-1] * 1.02
                peak_price = df['High'].max()
                # Enhanced Price Movement Chart
                st.subheader(f"{selected_stock} Price Movement")
                fig = go.Figure()
                fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name="Price"))
                fig.add_hline(y=buy_entry, line_dash="dash", line_color="green", annotation_text="Buy Entry", annotation_position="bottom right")
                fig.add_hline(y=sell_entry, line_dash="dash", line_color="red", annotation_text="Sell Entry", annotation_position="bottom right")
                fig.add_hline(y=peak_price, line_dash="dash", line_color="orange", annotation_text="Peak Price", annotation_position="bottom right")
                fig.update_layout(
                    template="plotly_dark",
                    height=400,
                    title=f"{selected_stock} Price Analysis",
                    yaxis_title="Price (₹)",
                    xaxis_title="Date",
                    plot_bgcolor="#1A1A2E",
                    paper_bgcolor="#1A1A2E",
                    font=dict(color="#E5E5E5"),
                    showlegend=True
                )
                st.plotly_chart(fig, use_container_width=True)
                # Detailed Analysis in Styled Cards
                st.subheader("Detailed Analysis")
                cols = st.columns(2)
                with cols[0]:
                    st.markdown(f"### Should I Buy?")
                    buy_rec = "Yes" if stock_data['signal'] == "BUY" and stock_data['score'] > 60 else "No"
                    st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Recommendation: <b>{buy_rec}</b></p><p style='color: #E5E5E5;'>- AI Signal: <b>{stock_data['signal']}</b> ({stock_data['score']:.2f}%)</p></div>", unsafe_allow_html=True)
                with cols[1]:
                    st.markdown(f"### Price Prediction")
                    pred_change = stock_data['price'] * (stock_data['score'] / 100) * 0.01
                    st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Predicted Price: <b>₹{stock_data['price'] + pred_change:.2f}</b></p><p style='color: #E5E5E5;'>- Growth: <b>{stock_data['score']:.2f}%</b></p></div>", unsafe_allow_html=True)
                st.markdown("---")
                cols = st.columns(2)
                with cols[0]:
                    st.markdown(f"### Technical Analysis")
                    price_within = bb['BBL_20_2.0'].iloc[-1] <= df['Close'].iloc[-1] <= bb['BBU_20_2.0'].iloc[-1] if not pd.isna(bb['BBL_20_2.0'].iloc[-1]) and not pd.isna(bb['BBU_20_2.0'].iloc[-1]) else False
                    macd_above = macd['MACD_12_26_9'].iloc[-1] > macd['MACDs_12_26_9'].iloc[-1] if not pd.isna(macd['MACD_12_26_9'].iloc[-1]) and not pd.isna(macd['MACDs_12_26_9'].iloc[-1]) else False
                    st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Bollinger Bands: <b>{'Within' if price_within else 'Outside'}</b> (Potential <b>{'Normal' if price_within else 'Reversal'}</b>)</p><p style='color: #E5E5E5;'>- MACD: <b>{'Bullish' if macd_above else 'Bearish'}</b></p><p style='color: #E5E5E5;'>- MA Signal: <b>{stock_data['ma_signal']}</b></p></div>", unsafe_allow_html=True)
                with cols[1]:
                    st.markdown(f"### Option Strategy")
                    strategy = "Call option at ₹{:.2f} (1-month)".format(stock_data['price'] + 5) if stock_data['signal'] == "BUY" else "Put option at ₹{:.2f} (1-month)".format(stock_data['price']) if stock_data['signal'] == "SELL" else "Neutral, monitor signal"
                    st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Strategy: <b>{strategy}</b></p><p style='color: #E5E5E5;'>- R Factor: <b>{stock_data['r_factor']:.2f}</b></p></div>", unsafe_allow_html=True)
                st.markdown("---")
                st.markdown(f"### Trading Strategies")
                st.markdown("<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Swing Trading: Enter on pullbacks to support (e.g., recent low).</p><p style='color: #E5E5E5;'>- Day Trading: Breakout patterns on 5m charts.</p></div>", unsafe_allow_html=True)
                st.markdown(f"### Pivot Point Signal")
                pivot = (df['High'].iloc[-1] + df['Low'].iloc[-1] + df['Close'].iloc[-1]) / 3
                st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Pivot: <b>₹{pivot:.2f}</b> (Bullish above, Bearish below)</p></div>", unsafe_allow_html=True)
                st.markdown(f"### AI Signals")
                st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- SwingMax: <b>{'Buy' if stock_data['score'] > 60 else 'Sell' if stock_data['score'] < 40 else 'Hold'}</b></p><p style='color: #E5E5E5;'>- Day Trading: <b>{'Buy' if df['Close'].pct_change().iloc[-1] > 0.01 else 'Sell' if df['Close'].pct_change().iloc[-1] < -0.01 else 'Hold'}</b></p><p style='color: #E5E5E5;'>- Pattern: <b>{'Bullish' if macd_above and price_within else 'Bearish' if not macd_above and not price_within else 'Neutral'}</b></p><p style='color: #E5E5E5;'>- Nifty 50: <b>{'Buy' if stock_data['signal'] == 'BUY' else 'Sell' if stock_data['signal'] == 'SELL' else 'Neutral'}</b></p></div>", unsafe_allow_html=True)
                st.markdown(f"### Earnings Prediction")
                st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Growth: <b>{stock_data['score'] * 0.01:.2%}</b> (simulated)</p></div>", unsafe_allow_html=True)
                st.markdown(f"### Screener & Monitor")
                st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Result: <b>{selected_stock} passes ({stock_data['score']:.2f})</b></p><p style='color: #E5E5E5;'>- Alert: <b>Watch ₹{stock_data['price'] + 5:.2f} breakout</b></p></div>", unsafe_allow_html=True)
                st.markdown("### Congress Trade & Crypto")
                st.markdown("<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Congress: Not implemented</p><p style='color: #E5E5E5;'>- Crypto: Not implemented</p></div>", unsafe_allow_html=True)
                st.markdown(f"### Quotes & Charts")
                st.markdown(f"<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Quote: <b>₹{stock_data['price']:.2f}</b></p></div>", unsafe_allow_html=True)
                fig = go.Figure(data=go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close']))
                fig.update_layout(template='plotly_dark', height=300, title=f"{selected_stock} Chart")
                st.plotly_chart(fig)
                st.markdown("### Alerts")
                if stock_data['change'] > 1.0:
                    st.warning(f"Alert: {selected_stock} mover (+₹{stock_data['change']:.2f})!")
                if stock_data['signal'] in ['BUY', 'SELL']:
                    st.warning(f"Alert: {selected_stock} signal: {stock_data['signal']}!")
                st.markdown("### Support")
                st.markdown("<div style='background-color: #2E2E4E; padding: 10px; border-radius: 5px;'><p style='color: #E5E5E5;'>- Support: Contact for advice (simulated)</p></div>", unsafe_allow_html=True)


with tab9:
    st.header("🌍 Global Markets")
    st.markdown("Trade and analyze forex and international stocks using Capital.com.")

    # Sidebar for Capital.com controls
    with st.sidebar:
        st.markdown('<style> .sidebar .sidebar-content { background: linear-gradient(#1A1A2E, #16213E); color: #E5E5E5; } </style>', unsafe_allow_html=True)
        api_key = st.text_input("Capital.com API Key", value=st.secrets.get("capital_com", {}).get("api_key", ""), key="capital_com_api_key")
        api_secret = st.text_input("Capital.com API Secret", value=st.secrets.get("capital_com", {}).get("api_secret", ""), type="password", key="capital_com_api_secret")
        if st.button("Connect to Capital.com", key="connect_global"):
            if api_key and api_secret:
                try:
                    # Simulate session token retrieval (replace with actual API call)
                    import requests
                    url = "https://api-capital.backend-capital.com/api/v1/session"
                    headers = {"Content-Type": "application/json"}
                    payload = {
                        "identifier": api_key,
                        "password": api_secret
                    }
                    response = requests.post(url, json=payload, headers=headers)
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state.cst = data.get("cst")  # Client Session Token
                        st.session_state.security_token = data.get("x_security_token")  # X-SECURITY-TOKEN
                        st.session_state.capital_com_connected = True
                        st.success("Connected to Capital.com. Session tokens retrieved.")
                    else:
                        st.error(f"Connection failed: {response.text}")
                except Exception as e:
                    st.error(f"Error connecting to Capital.com: {e}")
            else:
                st.error("Please enter API Key and Secret.")
        elif "capital_com_connected" not in st.session_state:
            st.warning("Connect to Capital.com to proceed.")

    # Fetch market data if connected
    if st.session_state.get("capital_com_connected", False):
        @st.cache_data(ttl=60, show_spinner="Fetching global market data...")
        def fetch_capital_com_data(cst, security_token, instruments=["EUR/USD", "GBP/USD", "AAPL", "MSFT"]):
            try:
                base_url = "https://demo-api.capital.com/api/v1/prices"
                headers = {
                    "CST": cst,
                    "X-SECURITY-TOKEN": security_token,
                    "Content-Type": "application/json"
                }
                data = {}
                for instrument in instruments:
                    response = requests.get(f"{base_url}?epic={instrument}", headers=headers)
                    if response.status_code == 200:
                        price_data = response.json()
                        data[instrument] = {
                            "bid": price_data.get("bid", 0.0),
                            "ask": price_data.get("ask", 0.0),
                            "last": price_data.get("last", 0.0),
                            "change": price_data.get("change", 0.0)
                        }
                    else:
                        logger.error(f"Failed to fetch {instrument}: {response.text}")
                return data
            except Exception as e:
                logger.error(f"Capital.com API error: {e}")
                return {}

        market_data = fetch_capital_com_data(st.session_state.cst, st.session_state.security_token)

        # Display market data
        st.subheader("Market Overview")
        for instrument, data in market_data.items():
            st.markdown(f"**{instrument}**: Bid {data['bid']:.2f}, Ask {data['ask']:.2f}, Last {data['last']:.2f}, Change {data['change']:.2f}")

        # Select instrument for detailed analysis
        selected_instrument = st.selectbox("Select Instrument", list(market_data.keys()), key="global_instrument")
        if selected_instrument in market_data:
            st.subheader(f"Analysis for {selected_instrument}")

            # Fetch historical data (using yfinance as a fallback until Capital.com API is fully integrated)
            df = yf.download(selected_instrument, period="60d", interval="15m", progress=False)
            if df.empty or len(df) < 200:
                st.warning(f"Not enough data for {selected_instrument} at 15m interval.")
            else:
                if isinstance(df.columns, pd.MultiIndex):
                    df = df.xs(df.columns.get_level_values(1)[0], axis=1, level=1, drop_level=True)
                df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

                # Technical Analysis
                bb = ta.bollinger_bands(df['Close'], length=20, std=2)
                macd = ta.macd(df['Close'], fast=12, slow=26, signal=9)
                price_within_bands = bb['BBL_20_2.0'].iloc[-1] <= df['Close'].iloc[-1] <= bb['BBU_20_2.0'].iloc[-1] if not pd.isna(bb['BBL_20_2.0'].iloc[-1]) and not pd.isna(bb['BBU_20_2.0'].iloc[-1]) else False
                macd_above = macd['MACD_12_26_9'].iloc[-1] > macd['MACDs_12_26_9'].iloc[-1] if not pd.isna(macd['MACD_12_26_9'].iloc[-1]) and not pd.isna(macd['MACDs_12_26_9'].iloc[-1]) else False

                st.markdown(f"- **Bollinger Bands**: Price is {'within' if price_within_bands else 'outside'} the bands, indicating {'normal volatility' if price_within_bands else 'a potential reversal'}.")
                st.markdown(f"- **MACD**: MACD line is {'above' if macd_above else 'below'} the signal line, suggesting {'bullish' if macd_above else 'bearish'} momentum.")

                # Simulated AI Signal
                ai_signal = "BUY" if market_data[selected_instrument]['change'] > 0 else "SELL" if market_data[selected_instrument]['change'] < 0 else "HOLD"
                ai_score = abs(market_data[selected_instrument]['change']) * 100  # Simplified score
                st.markdown(f"- **AI Signal**: {ai_signal} (Confidence: {ai_score:.2f}%)")

                # Trading Simulation
                st.subheader("Trading Simulation")
                qty = st.number_input("Order Quantity", min_value=1, value=1, step=1, key="global_qty")
                if st.button("Simulate Buy", key="global_buy"):
                    price = market_data[selected_instrument]['ask']
                    st.success(f"Simulated Buy: {qty} units of {selected_instrument} at {price:.2f}")
                    # Placeholder for live trade
                if st.button("Simulate Sell", key="global_sell"):
                    price = market_data[selected_instrument]['bid']
                    st.success(f"Simulated Sell: {qty} units of {selected_instrument} at {price:.2f}")
                    # Placeholder for live trade

                # Chart
                fig = go.Figure(data=go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close']))
                fig.update_layout(template='plotly_dark', height=400, title=f"{selected_instrument} Chart")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data available for the selected instrument.")

with tab10:
    st.header("📈 Indian Scalp Trading with News Sentiments")
    st.markdown("Scalp high-frequency trades on NSE stocks. Integrates news sentiments and live flashing headlines for effective decisions.")

    # Custom Controls for Scalp Trading
    stock_options = load_stock_list()[:50]  # Get the first 50 stocks
    default_stocks = [stock for stock in ["RELIANCE", "HDFCBANK", "ICICIBANK"] if stock in stock_options]
    if not default_stocks:
        default_stocks = [stock_options[0]] if stock_options else ["RELIANCE"]  # Fallback to first or RELIANCE
    scalp_stocks = st.multiselect("Select Stocks for Scalping", stock_options, default=default_stocks, key="scalp_stocks")
    interval = st.selectbox("Interval", ["1m", "5m"], key="scalp_interval")
    auto_refresh = st.checkbox("Auto Refresh (every 30s)", value=False, key="scalp_refresh")

    # Live News Flashing (using MoneyControl RSS for Indian news)
    st.subheader("Live News Flashing")
    @st.cache_data(ttl=30)
    def fetch_live_news():
        try:
            from feedparser import parse
            rss_url = "https://www.moneycontrol.com/rss/MCtopnews.xml"  # MoneyControl RSS feed
            feed = parse(rss_url)
            headlines = [entry.title for entry in feed.entries[:10]]
            return headlines
        except Exception as e:
            logger.error(f"Error fetching news: {e}")
            return ["No news available"]

    news_headlines = fetch_live_news()
    marquee_html = " | ".join([f'<span style="color:white">{headline}</span>' for headline in news_headlines])
    st.markdown(f"""
    <div style="width:100%;background:#111;color:#fff;overflow:hidden;white-space:nowrap;">
      <span style="display:inline-block;animation:moveLeft 60s linear infinite;">
        {marquee_html}
      </span>
    </div>
    <style>
      @keyframes moveLeft {{
        0% {{transform:translateX(100%)}}
        100% {{transform:translateX(-100%)}}
      }}
    </style>
    """, unsafe_allow_html=True)

    # News Sentiments Analysis
    st.subheader("News Sentiments")
    sentiment_pipe = pipeline("sentiment-analysis")
    sentiments = [sentiment_pipe(headline)[0]['label'] for headline in news_headlines]
    sentiment_df = pd.DataFrame({"Headline": news_headlines, "Sentiment": sentiments})
    st.dataframe(sentiment_df)

    # Scalp Trading Signals
    st.subheader("Scalp Signals")
    for stock in scalp_stocks:
        st.markdown(f"**{stock}**")
        df = yf.download(f"{stock}.NS", period="1d", interval=interval, progress=False)
        if df.empty or 'Close' not in df.columns or 'Volume' not in df.columns or len(df) < 14:
            st.warning(f"No sufficient data for {stock} (min 14 rows required)")
            continue
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        rsi = ta.rsi(df['Close'], length=14)
        volume_spike = df['Volume'] > df['Volume'].rolling(5).mean() * 1.5
        if rsi is not None and volume_spike is not None and len(rsi) > 0 and len(volume_spike) > 0:
            signal = "BUY" if rsi.iloc[-1] < 30 and volume_spike.iloc[-1] else "SELL" if rsi.iloc[-1] > 70 and volume_spike.iloc[-1] else "HOLD"
            st.markdown(f"- **Signal**: {signal} (RSI: {rsi.iloc[-1]:.2f}, Volume Spike: {volume_spike.iloc[-1]})")
            # Quick Chart
            fig = go.Figure(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close']))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(f"Unable to calculate signals for {stock} due to insufficient data")

    if auto_refresh:
        time.sleep(30)
        st.experimental_rerun()

with tab11:
    st.header("📊 Cup and Handle Strategy")
    st.markdown("Detect bullish Cup and Handle patterns on NSE stocks for breakout trading opportunities.")

    # Custom Controls
    stock_options = load_stock_list()  # Use all stocks
    default_stocks = [stock for stock in ["RELIANCE", "HDFCBANK"] if stock in stock_options]
    if not default_stocks:
        default_stocks = [stock_options[0]] if stock_options else ["RELIANCE"]  # Fallback to first or RELIANCE
    cup_stocks = st.multiselect("Select Stocks for Cup and Handle", stock_options, default=default_stocks, key="cup_stocks")
    interval = st.selectbox("Interval", ["1d", "1h"], key="cup_interval")
    auto_refresh = st.checkbox("Auto Refresh (every 60s)", value=False, key="cup_refresh")

    # Function to Detect Cup and Handle
    def detect_cup_and_handle(df):
        if len(df) < 60:  # Minimum 60 data points for pattern
            return None
        df['MA20'] = ta.sma(df['Close'], length=20)
        df['MA50'] = ta.sma(df['Close'], length=50)
        # Identify cup: look for U-shape (low point with rise) using position
        low_pos = np.argmin(df['Close'].values)  # Position of minimum
        if low_pos < len(df) * 0.3 or low_pos > len(df) * 0.7:  # Cup low within 30-70% of data
            return None
        cup_left_high_pos = np.argmax(df['Close'].values[:low_pos])
        cup_right_high_pos = np.argmax(df['Close'].values[low_pos:]) + low_pos
        if cup_left_high_pos < low_pos and cup_right_high_pos > low_pos and df['Close'].iloc[cup_right_high_pos] > df['Close'].iloc[cup_left_high_pos] * 0.95:
            # Handle: small pullback after cup right high
            handle_start_pos = cup_right_high_pos
            handle_end_pos = np.argmin(df['Close'].values[cup_right_high_pos:]) + cup_right_high_pos
            if handle_end_pos > handle_start_pos and (handle_end_pos - handle_start_pos) < len(df) * 0.2:  # Handle within 20% of data
                handle_low = df['Close'].iloc[handle_end_pos]
                breakout_price = df['Close'].iloc[cup_right_high_pos] * 1.01  # 1% above resistance
                if df['Close'].iloc[-1] > breakout_price and df['Volume'].iloc[-1] > df['Volume'].mean():
                    target = df['Close'].iloc[cup_right_high_pos] + (df['Close'].iloc[cup_right_high_pos] - df['Close'].iloc[low_pos])
                    stop_loss = handle_low * 0.99  # 1% below handle low
                    return {
                        "pattern": "Cup and Handle",
                        "breakout_price": breakout_price,
                        "target": target,
                        "stop_loss": stop_loss,
                        "signal": "BUY",
                        "confidence": 75  # Based on volume and MA crossover
                    }
        return None

    # Analyze All Selected Stocks
    for stock in cup_stocks:
        st.markdown(f"**{stock}**")
        df = yf.download(f"{stock}.NS", period="90d", interval=interval, progress=False)
        if df.empty or 'Close' not in df.columns or 'Volume' not in df.columns:
            st.warning(f"No sufficient data for {stock}")
            continue
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        result = detect_cup_and_handle(df)
        if result:
            st.success(f"Pattern Detected: {result['pattern']}")
            st.markdown(f"- **Breakout Price**: ₹{result['breakout_price']:.2f}")
            st.markdown(f"- **Target Price**: ₹{result['target']:.2f}")
            st.markdown(f"- **Stop Loss**: ₹{result['stop_loss']:.2f}")
            st.markdown(f"- **Signal**: {result['signal']} (Confidence: {result['confidence']}%)")
            # Quick Chart
            fig = go.Figure(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close']))
            fig.add_hline(y=result['breakout_price'], line_dash="dash", line_color="green", annotation_text="Breakout")
            fig.add_hline(y=result['target'], line_dash="dash", line_color="blue", annotation_text="Target")
            fig.add_hline(y=result['stop_loss'], line_dash="dash", line_color="red", annotation_text="Stop Loss")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"No Cup and Handle pattern detected for {stock}")

    if auto_refresh:
        time.sleep(60)
        st.experimental_rerun()

with tab12:
    st.header("🤖 LLM Insights")
    st.markdown("Get AI-powered market insights, sentiment analysis, and trading advice using a Large Language Model.")

    # Custom Controls
    user_input = st.text_input("Ask about a stock or strategy (e.g., 'Analyze RELIANCE' or 'Explain Cup and Handle')", key="llm_input")
    auto_refresh = st.checkbox("Auto Refresh Insights (every 60s)", value=False, key="llm_refresh")

    # Load LLM Pipelines
    @st.cache_resource
    def load_llm_models():
        from transformers import pipeline
        sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        generator = pipeline("text-generation", model="gpt2")
        return sentiment_analyzer, generator

    sentiment_analyzer, generator = load_llm_models()

    # Fetch Live News for Sentiment
    @st.cache_data(ttl=30)
    def fetch_live_news():
        try:
            from feedparser import parse
            rss_url = "https://www.moneycontrol.com/rss/MCtopnews.xml"
            feed = parse(rss_url)
            return [entry.title for entry in feed.entries[:5]]
        except Exception as e:
            logger.error(f"Error fetching news: {e}")
            return ["No news available"]

    news_headlines = fetch_live_news()
    st.subheader("Live News Sentiment")
    sentiments = [sentiment_analyzer(headline)[0] for headline in news_headlines]
    sentiment_df = pd.DataFrame({"Headline": news_headlines, "Sentiment": [s['label'] for s in sentiments], "Score": [s['score'] for s in sentiments]})
    st.dataframe(sentiment_df.style.format({"Score": "{:.2f}"}))

    # Process User Input
    if user_input:
        st.subheader("AI Response")
        stock_match = re.search(r'analyze\s+(\w+)', user_input.lower())
        if stock_match:
            stock = stock_match.group(1).upper()
            df = yf.download(f"{stock}.NS", period="90d", interval="1d", progress=False)
            if not df.empty and 'Close' in df.columns:
                latest_price = df['Close'].iloc[-1]
                change = df['Close'].pct_change().iloc[-1] * 100
                response = generator(f"Provide a trading insight for {stock} with price ₹{latest_price:.2f} and {change:.2f}% change: ", max_length=50, num_return_sequences=1)[0]['generated_text']
            else:
                response = f"No data available for {stock}. Please check the stock symbol."
        elif "explain cup and handle" in user_input.lower():
            response = "The Cup and Handle is a bullish pattern where a 'U'-shaped cup forms after an uptrend, followed by a short handle (pullback). A breakout above the cup's high with volume confirms a buy signal, with a target based on the cup depth and stop-loss below the handle."
        else:
            response = generator(f"Answer: {user_input}", max_length=50, num_return_sequences=1)[0]['generated_text']
        st.write(response)

    if auto_refresh:
        time.sleep(60)
        st.experimental_rerun()