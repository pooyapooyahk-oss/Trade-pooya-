"""
Crypto ML Lab v22 - Long/short signals, expected price movement and PAPER futures trading.
v22: PAPER tab = AUTO timeframe (model ranks every coin x timeframe by expected profit and picks the best),
     live price ticker, trade chart with entry/SL/TP/liquidation lines, CALCULATIONS and BRAIN (thought log)
     sections, breakeven + trailing stop with time-exit extension while a trade is in profit,
     per-timeframe results table and a circuit-breaker for losing timeframes.
v21: PAPER tab = simulated USDT-M futures account (leverage, taker/maker fees, slippage, funding, liquidation,
     daily-loss / drawdown halts), auto-trading the app's own signals on real 1-minute candles. No real orders.
v20: triple-barrier labels (same exit rules as the backtest), pooled 5-coin training, logistic + GBM ensemble,
     Platt calibration, one shared train/threshold pipeline for backtest and live prediction, embargo,
     taker-buy / BTC-lead / funding / multi-scale features, regime + cost + expected-value filters,
     block-bootstrap AUC interval, stricter PROMISING grade with a final 15% test, Brier score in HISTORY.
v19: SENTIMENT tab = live crypto news/social feed with per-coin bullish/bearish signals.
Statistical backtesting and forecasting only; it does not place real trades or provide financial advice.

Install from the Pip menu: kivy, requests, pandas, numpy.
Optional dependencies for right-to-left text: arabic-reshaper, python-bidi.
"""
import os
import time
import threading
import json
import re
import urllib.request
import urllib.parse
import urllib.error
import webbrowser
import calendar
import math
import hashlib
import html as _html
import email.utils
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests

from kivy.app import App
from kivy.clock import Clock
from kivy.core.text import LabelBase, Label as CoreLabel
from kivy.core.window import Window
from kivy.graphics import Color, Ellipse, Line, Rectangle, RoundedRectangle
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.uix.togglebutton import ToggleButton
from kivy.uix.carousel import Carousel
from kivy.uix.gridlayout import GridLayout
from kivy.animation import Animation
from kivy.uix.textinput import TextInput
from kivy.core.clipboard import Clipboard
from kivy.uix.widget import Widget
from kivy.uix.behaviors import ButtonBehavior

BASE_URLS = ["https://data-api.binance.vision", "https://api.binance.com"]
SYMBOLS   = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT"]
CACHE_DIR = "cache"
DATA_DIR  = "lab_data"          # replaced by the app-private folder at startup
TF_DAYS   = {"1m": 7, "5m": 45, "15m": 90, "30m": 180, "1h": 365, "4h": 730, "12h": 730, "1d": 1825, "1w": 3650, "1M": 3650, "3M": 3650}
N_CANDLES = 90
TF_MS = {"1m": 60000, "5m": 300000, "15m": 900000, "30m": 1800000, "1h": 3600000, "4h": 14400000, "12h": 43200000, "1d": 86400000, "1w": 604800000, "1M": 2592000000, "3M": 7776000000}
CANDLE_TIMEFRAMES = ("1m", "5m", "15m", "30m", "1h", "4h", "12h", "1d", "1w", "1M", "3M")
HISTORY_CAP = 20                # keep only this many predictions on-device; older ones go to Telegram
HISTORY_SHOWN = 20              # cards drawn in the HISTORY tab
BOT_SCORE_HIT = 10              # points when direction was right
BOT_SCORE_MISS = -8             # points when direction was wrong
BOT_SCORE_TRADE_WIN = 5         # extra when SL/TP trade would have won
BOT_SCORE_TRADE_LOSS = -3       # extra when SL/TP trade would have lost
OUTBOX_TTL = 1800               # seconds before a queued Telegram signal is stale

_PREDICT_TFS = ["1m", "5m", "15m", "30m", "1h", "4h", "12h", "1d"]   # 1w/1M/3M have too little history for ML (CANDLES tab only)
TF_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "12h": 720,
          "1d": 1440, "1w": 10080, "1M": 43200, "3M": 129600}
HORIZON_BARS = {"1m": 5, "5m": 3, "15m": 2, "30m": 2, "1h": 2, "4h": 2, "12h": 2, "1d": 2}
MOVE_K = 0.7        # a "meaningful move" = MOVE_K x ATR% x sqrt(horizon bars)


def span_name(tf, hz):
    """Real prediction horizon as text, e.g. 5m candles x 3 bars -> '15 min'."""
    m = TF_MIN[tf] * hz
    for unit, size in (("day", 1440), ("hour", 60), ("min", 1)):
        if m >= size and m % size == 0:
            n = m // size
            return f"{n} {unit}" + ("s" if n != 1 and unit != "min" else "")
    return f"{m} min"


def span_short(tf, hz):
    m = TF_MIN[tf] * hz
    for unit, size in (("d", 1440), ("h", 60), ("m", 1)):
        if m >= size and m % size == 0:
            return f"{m // size}{unit}"
    return f"{m}m"


MODES = {tf: dict(tf=tf, hz=HORIZON_BARS[tf], days=TF_DAYS[tf], move=MOVE_K,
                  retrain=max(30, min(500, 10080 // TF_MIN[tf])), name=span_name(tf, HORIZON_BARS[tf]))
         for tf in _PREDICT_TFS}

def regression_test_timeframe_keys():
    """Sanity checks for timeframe keys (Binance intervals are case-sensitive: 1m != 1M)."""
    assert all(tf in MODES and MODES[tf]["tf"] == tf for tf in _PREDICT_TFS)
    assert all(tf in TF_MS and tf in TF_MIN for tf in CANDLE_TIMEFRAMES)
    assert MODES["1m"]["name"] == "5 min" and MODES["5m"]["name"] == "15 min" and MODES["1h"]["name"] == "2 hours"
    assert "1m" != "1M"
    return True

TRAIN_FRAC = 0.5
START_CAP, FEE, SLIP = 1000.0, 0.001, 0.0005
COST = 2 * (FEE + SLIP) * 100

# top = only this fraction of the most confident bars (per side) can trigger a signal
PROFILES = {
    "low":  dict(risk=0.005, top=0.03, sl=1.0, tp=1.5),
    "mid":  dict(risk=0.010, top=0.08, sl=1.5, tp=2.0),
    "high": dict(risk=0.020, top=0.15, sl=2.0, tp=3.0),
}
# ================================================

BG    = (0.06, 0.07, 0.10, 1)
PANEL = (0.11, 0.13, 0.18, 1)
TEXT  = (0.90, 0.93, 0.98, 1)
MUTED = (0.58, 0.64, 0.74, 1)
GREEN = (0.15, 0.75, 0.50, 1)
RED   = (0.93, 0.30, 0.35, 1)
BLUE  = (0.25, 0.55, 1.00, 1)
AMBER = (0.95, 0.70, 0.20, 1)

class TLabel(Label):
    """English-only label for the default Kivy font."""
    def __init__(self, en="", fa=None, rtl=True, **kw):
        kw.setdefault("color", TEXT)
        super().__init__(**kw)
        self.valign = "middle"
        self.halign = "left"
        self.bind(size=lambda *a: setattr(self, "text_size", (self.width, self.height)))
        self.set(en)

    def set(self, en, fa=None):
        """English-only UI: the optional `fa` argument is ignored (kept for old call sites)."""
        self.font_name = "Roboto"
        self.halign = "left"
        self.text = str(en)


def _klines(symbol, tf, start_ms=None, limit=1000):
    params = {"symbol": symbol.replace("/", ""), "interval": tf, "limit": limit}
    if start_ms is not None:
        params["startTime"] = start_ms
    last_err = None
    for base in BASE_URLS:
        try:
            r = requests.get(base + "/api/v3/klines", params=params, timeout=20)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
    raise last_err


def _to_rows(batch):
    # b[9] = taker-buy base volume (v20: used for order-flow features)
    return [[b[0], float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]),
             float(b[9]) if len(b) > 9 else float(b[5]) * 0.5] for b in batch]


def _frame(rows):
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "vol", "tb"])
    return df.drop_duplicates("t").reset_index(drop=True)


def cache_path(symbol, tf):
    return os.path.join(CACHE_DIR, f"{symbol.replace('/', '_')}_{tf}.csv")


def has_cache(symbol, tf):
    try:
        return os.path.exists(cache_path(symbol, tf))
    except Exception:
        return False


def fetch_recent(symbol, tf):
    return _frame(_to_rows(_klines(symbol, tf, None, 200)))


def candle_end_ms(open_ms, timeframe):
    if timeframe in ("1M", "3M"):
        d = pd.to_datetime(int(open_ms), unit="ms", utc=True)
        month0 = (d.year * 12 + d.month - 1)
        months = 1 if timeframe == "1M" else 3
        next_index = (month0 // months + 1) * months
        year, m0 = divmod(next_index, 12)
        return int(pd.Timestamp(year=year, month=m0 + 1, day=1, tz="UTC").timestamp() * 1000)
    return int(open_ms) + TF_MS[timeframe]


def fetch_klines_custom(symbol, timeframe, limit=200):
    """Fetch Binance intervals; build 3M candles from three calendar 1M candles."""
    supported = tuple(TF_MS) + ("1M", "3M")
    if timeframe not in supported:
        raise ValueError("Unsupported candle timeframe: " + str(timeframe))
    limit = max(1, min(int(limit), 1000))
    if timeframe != "3M":
        return _frame(_to_rows(_klines(symbol, timeframe, None, limit)))
    monthly = _frame(_to_rows(_klines(symbol, "1M", None, min(1000, limit * 3))))
    if monthly.empty:
        return monthly
    monthly["_period"] = pd.to_datetime(monthly["t"], unit="ms", utc=True).map(lambda d: (d.year * 12 + d.month - 1) // 3)
    out = []
    for _, g in monthly.groupby("_period", sort=True):
        if len(g) != 3:
            continue
        out.append([int(g.iloc[0]["t"]), float(g.iloc[0]["open"]), float(g["high"].max()),
                    float(g["low"].min()), float(g.iloc[-1]["close"]), float(g["vol"].sum()), float(g["tb"].sum())])
    return _frame(out).tail(limit).reset_index(drop=True)


# How many future candles the pure pattern forecast draws (keep short — realism drops fast).
CANDLE_FORECAST_N = 2


def _ohlc_parts(row):
    o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
    span = max(h - l, abs(c) * 1e-12)
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    return o, h, l, c, span, body, upper, lower, c >= o


def detect_candle_patterns(candles):
    """Rich multi-pattern detector on the latest closed candles (pure OHLC shapes).
    Returns a ranked list of matches: strongest / most recent first.
    Each item: pattern, bias (bullish|bearish|neutral), strength 0..1, bars (1-5), detail."""
    if candles is None or len(candles) == 0:
        return [{"pattern": "Insufficient data", "bias": "neutral", "strength": 0.0, "bars": 0,
                 "detail": "No candles available."}]
    d = candles.reset_index(drop=True)
    n = len(d)
    hits = []

    def add(name, bias, strength, bars, detail=""):
        hits.append({"pattern": name, "bias": bias, "strength": float(strength),
                     "bars": int(bars), "detail": detail})

    # --- single-candle (last bar) ---
    o, h, l, c, span, body, upper, lower, bull = _ohlc_parts(d.iloc[-1])
    br = body / span
    detail1 = f"O {fmt_price(o)} H {fmt_price(h)} L {fmt_price(l)} C {fmt_price(c)}"
    if br <= 0.08:
        add("Doji", "neutral", 0.55, 1, detail1)
    elif br <= 0.18 and upper > body * 0.6 and lower > body * 0.6:
        add("Spinning top", "neutral", 0.40, 1, detail1)
    elif br >= 0.85 and upper <= body * 0.12 and lower <= body * 0.12:
        add("Bullish marubozu" if bull else "Bearish marubozu",
            "bullish" if bull else "bearish", 0.70, 1, detail1)
    elif lower >= body * 2.0 and upper <= body * 0.6 and br < 0.40:
        if n >= 2 and c < float(d.iloc[-2]["close"]):
            add("Hanging man", "bearish", 0.62, 1, detail1)
        else:
            add("Hammer", "bullish", 0.68, 1, detail1)
    elif upper >= body * 2.0 and lower <= body * 0.6 and br < 0.40:
        if n >= 2 and c > float(d.iloc[-2]["close"]):
            add("Shooting star", "bearish", 0.68, 1, detail1)
        else:
            add("Inverted hammer", "bullish", 0.55, 1, detail1)
    elif lower >= body * 1.5 and upper <= body * 0.35 and bull and br < 0.50:
        add("Dragonfly doji-like", "bullish", 0.50, 1, detail1)
    elif upper >= body * 1.5 and lower <= body * 0.35 and not bull and br < 0.50:
        add("Gravestone doji-like", "bearish", 0.50, 1, detail1)
    else:
        add("Bullish candle" if bull else "Bearish candle",
            "bullish" if bull else "bearish", 0.25 + 0.35 * br, 1, detail1)

    # --- two-candle ---
    if n >= 2:
        p = d.iloc[-2]
        po, ph, pl, pc, pspan, pbody, _, _, pbull = _ohlc_parts(p)
        # Engulfing
        if bull and not pbull and o <= pc and c >= po and body > pbody * 1.05:
            add("Bullish engulfing", "bullish", min(0.95, 0.72 + 0.15 * (body / (pspan + 1e-12))), 2, detail1)
        elif not bull and pbull and o >= pc and c <= po and body > pbody * 1.05:
            add("Bearish engulfing", "bearish", min(0.95, 0.72 + 0.15 * (body / (pspan + 1e-12))), 2, detail1)
        # Harami
        if not pbull and bull and o > pc and c < po and body < pbody * 0.7:
            add("Bullish harami", "bullish", 0.58, 2, detail1)
        elif pbull and not bull and o < pc and c > po and body < pbody * 0.7:
            add("Bearish harami", "bearish", 0.58, 2, detail1)
        # Piercing / Dark cloud
        mid_p = (po + pc) / 2
        if not pbull and bull and o < pl and c > mid_p and c < po:
            add("Piercing line", "bullish", 0.72, 2, detail1)
        elif pbull and not bull and o > ph and c < mid_p and c > po:
            add("Dark cloud cover", "bearish", 0.72, 2, detail1)
        # Tweezer
        if abs(l - pl) / (span + 1e-12) < 0.08 and not pbull and bull:
            add("Tweezer bottom", "bullish", 0.60, 2, detail1)
        elif abs(h - ph) / (span + 1e-12) < 0.08 and pbull and not bull:
            add("Tweezer top", "bearish", 0.60, 2, detail1)
        # Inside / Outside bar
        if h < ph and l > pl:
            add("Inside bar", "neutral", 0.35, 2, detail1)
        elif h > ph and l < pl:
            add("Outside bar", "bullish" if bull else "bearish", 0.45, 2, detail1)

    # --- three-candle ---
    if n >= 3:
        a, b = d.iloc[-3], d.iloc[-2]
        ao, _, _, ac, aspan, abody, _, _, abull = _ohlc_parts(a)
        bo, _, _, bc, _, bbody, _, _, bbull = _ohlc_parts(b)
        mid_a = (ao + ac) / 2
        small_mid = bbody <= abody * 0.45
        # Morning / Evening star
        if not abull and small_mid and bull and c >= mid_a and body > bbody:
            add("Morning star", "bullish", 0.88, 3, detail1)
        elif abull and small_mid and not bull and c <= mid_a and body > bbody:
            add("Evening star", "bearish", 0.88, 3, detail1)
        # Three white soldiers / black crows
        rows3 = [d.iloc[-3], d.iloc[-2], d.iloc[-1]]
        bodies = []
        ok_soldiers = True
        ok_crows = True
        for i, r in enumerate(rows3):
            ro, rh, rl, rc, rsp, rbd, _, _, rbull = _ohlc_parts(r)
            bodies.append(rbd)
            if not rbull or rbd / rsp < 0.45:
                ok_soldiers = False
            if rbull or rbd / rsp < 0.45:
                ok_crows = False
            if i > 0:
                prev_c = float(rows3[i - 1]["close"])
                prev_o = float(rows3[i - 1]["open"])
                if rc <= prev_c or ro < prev_o:
                    ok_soldiers = False
                if rc >= prev_c or ro > prev_o:
                    ok_crows = False
        if ok_soldiers:
            add("Three white soldiers", "bullish", 0.90, 3, detail1)
        if ok_crows:
            add("Three black crows", "bearish", 0.90, 3, detail1)
        # Three inside up / down (harami + confirmation)
        if n >= 3:
            if not abull and bbull and bo > ac and bc < ao and bbody < abody * 0.7 and bull and c > bo:
                add("Three inside up", "bullish", 0.78, 3, detail1)
            if abull and not bbull and bo < ac and bc > ao and bbody < abody * 0.7 and not bull and c < bo:
                add("Three inside down", "bearish", 0.78, 3, detail1)

    # --- four / five candle (rising/falling three methods, approx) ---
    if n >= 5:
        r0, r1, r2, r3, r4 = (d.iloc[i] for i in range(-5, 0))
        o0, _, _, c0, _, b0, _, _, bull0 = _ohlc_parts(r0)
        o4, _, _, c4, _, b4, _, _, bull4 = _ohlc_parts(r4)
        mids = [_ohlc_parts(d.iloc[i]) for i in range(-4, -1)]
        small_counter = all(m[5] < b0 * 0.6 for m in mids)
        inside_range = all(m[2] >= float(r0["low"]) and m[1] <= float(r0["high"]) for m in mids)
        if bull0 and small_counter and inside_range and bull4 and c4 > c0:
            add("Rising three methods", "bullish", 0.82, 5, detail1)
        if not bull0 and small_counter and inside_range and not bull4 and c4 < c0:
            add("Falling three methods", "bearish", 0.82, 5, detail1)

    # Rank: higher strength first; multi-bar slightly preferred on ties
    hits.sort(key=lambda x: (x["strength"], x["bars"]), reverse=True)
    # Deduplicate by name keeping best
    seen, uniq = set(), []
    for h in hits:
        if h["pattern"] not in seen:
            seen.add(h["pattern"])
            uniq.append(h)
    return uniq or [{"pattern": "No clear pattern", "bias": "neutral", "strength": 0.0, "bars": 1,
                     "detail": detail1 if n else ""}]


def detect_candle_pattern(candles):
    """Backward-compatible single best pattern (strongest match)."""
    hits = detect_candle_patterns(candles)
    best = hits[0]
    return {"pattern": best["pattern"], "bias": best["bias"], "detail": best.get("detail", ""),
            "strength": best.get("strength", 0.0), "bars": best.get("bars", 1), "all": hits}


# Pattern → expected direction for the next 1–2 bars only (pure classical bias).
#  +1 bullish continuation, -1 bearish, 0 indecision / both ways possible.
_PATTERN_DIR = {
    "Bullish engulfing": 1, "Bearish engulfing": -1,
    "Morning star": 1, "Evening star": -1,
    "Three white soldiers": 1, "Three black crows": -1,
    "Hammer": 1, "Hanging man": -1, "Shooting star": -1, "Inverted hammer": 1,
    "Piercing line": 1, "Dark cloud cover": -1,
    "Bullish harami": 1, "Bearish harami": -1,
    "Tweezer bottom": 1, "Tweezer top": -1,
    "Three inside up": 1, "Three inside down": -1,
    "Rising three methods": 1, "Falling three methods": -1,
    "Bullish marubozu": 1, "Bearish marubozu": -1,
    "Dragonfly doji-like": 1, "Gravestone doji-like": -1,
    "Doji": 0, "Spinning top": 0, "Inside bar": 0, "Outside bar": 0,
    "Bullish candle": 1, "Bearish candle": -1,
}


def _recent_candle_stats(d, lookback=24):
    """Median geometry of recent real candles — used so forecast bars look like this market."""
    tail = d.tail(min(lookback, len(d)))
    spans, bodies, uppers, lowers, gaps = [], [], [], [], []
    prev_c = None
    for _, r in tail.iterrows():
        o, h, l, c, span, body, upper, lower, _ = _ohlc_parts(r)
        spans.append(span)
        bodies.append(body / span)
        uppers.append(upper / span)
        lowers.append(lower / span)
        if prev_c is not None:
            gaps.append((o - prev_c) / span)
        prev_c = c
    def med(xs, default=0.0):
        return float(np.median(xs)) if xs else default
    atr = med(spans, float(d["close"].iloc[-1]) * 1e-4)
    atr = max(atr, float(d["close"].iloc[-1]) * 1e-6)
    return {
        "atr": atr,
        "body_frac": float(np.clip(med(bodies, 0.45), 0.12, 0.85)),
        "upper_frac": float(np.clip(med(uppers, 0.25), 0.05, 0.55)),
        "lower_frac": float(np.clip(med(lowers, 0.25), 0.05, 0.55)),
        "gap_frac": float(np.clip(med(gaps, 0.0), -0.15, 0.15)),
        # typical bullish / bearish body from same window
        "bull_body": float(np.clip(np.median([b for b, r in zip(bodies, tail.itertuples())
                                              if r.close >= r.open] or [0.5]), 0.15, 0.85)),
        "bear_body": float(np.clip(np.median([b for b, r in zip(bodies, tail.itertuples())
                                              if r.close < r.open] or [0.5]), 0.15, 0.85)),
    }


def _build_one_candle(open_px, direction, stats, strength, step_i=0):
    """One realistic OHLC bar: open near prev close, size from recent ATR, wicks from recent ratios."""
    atr = stats["atr"]
    # second bar is a bit smaller / less committed
    scale = (0.85 if step_i == 0 else 0.65) * (0.55 + 0.45 * float(strength))
    span = atr * scale
    # tiny gap like real crypto (usually opens near previous close)
    gap = atr * stats["gap_frac"] * 0.4
    o = open_px + gap
    if direction > 0:
        body_f = stats["bull_body"]
        # continuation often has slightly longer lower wick absorption
        lo_f = max(stats["lower_frac"], 0.12)
        up_f = max(0.08, stats["upper_frac"] * 0.85)
        body = span * body_f
        c = o + body
    elif direction < 0:
        body_f = stats["bear_body"]
        up_f = max(stats["upper_frac"], 0.12)
        lo_f = max(0.08, stats["lower_frac"] * 0.85)
        body = span * body_f
        c = o - body
    else:
        # indecision: small body, balanced wicks (doji / spinning style)
        body_f = min(0.22, stats["body_frac"] * 0.45)
        body = span * body_f
        lo_f = up_f = max(0.25, (1.0 - body_f) * 0.5)
        c = o + body * (0.3 if step_i % 2 == 0 else -0.3)

    # renormalize wick fractions to remaining span outside body
    wick_budget = max(span - abs(c - o), span * 0.15)
    total_w = lo_f + up_f + 1e-9
    lower = wick_budget * (lo_f / total_w)
    upper = wick_budget * (up_f / total_w)
    hi = max(o, c) + upper
    lo = min(o, c) - lower
    lo = max(lo, open_px * 1e-6)
    hi = max(hi, lo * 1.00001)
    o = min(max(o, lo), hi)
    c = min(max(c, lo), hi)
    return float(o), float(hi), float(lo), float(c)


def forecast_pattern_candles(candles, n_ahead=None, timeframe="5m"):
    """Pure pattern forecast of the next 1–2 candles only.
    Geometry is taken from recent real bars (ATR, body/wick ratios, typical gap)
    so the sketch looks like this market — not a cartoon template."""
    n_ahead = int(n_ahead or CANDLE_FORECAST_N)
    n_ahead = max(1, min(2, n_ahead))  # hard cap: only next two bars
    if candles is None or len(candles) < 3:
        raise ValueError("At least three closed candles are required")
    d = candles.reset_index(drop=True)
    hits = detect_candle_patterns(d)
    best = hits[0]
    name, bias, strength = best["pattern"], best["bias"], float(best.get("strength", 0.3))
    side = _PATTERN_DIR.get(name)
    if side is None:
        side = 1 if bias == "bullish" else (-1 if bias == "bearish" else 0)

    stats = _recent_candle_stats(d)
    last_c = float(d["close"].iloc[-1])
    last_t = int(d["t"].iloc[-1])
    tf_ms = TF_MS.get(timeframe, 300000)

    # Direction plan for the two bars:
    # strong pattern → both bars in bias direction
    # medium → first with bias, second smaller / mixed
    # weak / neutral → indecision then slight bias
    if side == 0 or strength < 0.35:
        dirs = [0, 0] if n_ahead == 2 else [0]
    elif strength >= 0.70:
        dirs = [side, side] if n_ahead == 2 else [side]
    else:
        dirs = [side, 0] if n_ahead == 2 else [side]

    rows = []
    price = last_c
    for i in range(n_ahead):
        o, h, l, c = _build_one_candle(price, dirs[i], stats, strength, step_i=i)
        t = last_t + (i + 1) * tf_ms
        rows.append({"t": t, "open": o, "high": h, "low": l, "close": c,
                     "vol": 0.0, "tb": 0.0, "forecast": 1})
        price = c

    forecast_df = pd.DataFrame(rows)
    projected = float(forecast_df["close"].iloc[-1])
    return {
        "pattern": best,
        "all_patterns": hits[:6],
        "side": int(side),
        "strength": strength,
        "price": last_c,
        "projected": projected,
        "forecast": forecast_df,
        "n_ahead": n_ahead,
        "note": "Next-2 pattern sketch from this market's own candle geometry; not a guarantee.",
    }


def analyze_candle_heuristic(candles, timeframe="5m"):
    """Pattern-only analysis + 1–2 candle shape forecast (no trend/momentum mix)."""
    r = forecast_pattern_candles(candles, CANDLE_FORECAST_N, timeframe)
    best = r["pattern"]
    return {
        "pattern": {"pattern": best["pattern"], "bias": best["bias"],
                    "detail": best.get("detail", ""), "strength": best.get("strength", 0.0),
                    "bars": best.get("bars", 1)},
        "all_patterns": r["all_patterns"],
        "score": (1 if r["side"] > 0 else -1 if r["side"] < 0 else 0) * r["strength"],
        "side": r["side"],
        "price": r["price"],
        "projected": r["projected"],
        "forecast": r["forecast"],
        "n_ahead": r["n_ahead"],
        "strength": r["strength"],
        "note": r["note"],
        "trend_return": 0.0,
        "momentum_return": 0.0,
        "trend_label": "n/a (pattern-only)",
        "momentum_label": "n/a (pattern-only)",
    }


def _download(symbol, tf, since):
    rows = []
    while True:
        batch = _klines(symbol, tf, since)
        if not batch:
            break
        rows += _to_rows(batch)
        since = batch[-1][0] + 1
        if len(batch) < 1000:
            break
        time.sleep(0.3)
    return rows


def find_gaps(df, tf):
    """Number of missing candles inside the stored series."""
    if len(df) < 2 or tf not in TF_MS:
        return 0
    d = np.diff(df["t"].values.astype("int64"))
    return int(((d[d != TF_MS[tf]]) // TF_MS[tf] - 1).clip(min=0).sum())


def clean_frame(df, tf, min_keep=800):
    """Sort, drop duplicates and cut at data gaps: keep the latest contiguous block
    (or the longest one when the latest is too short)."""
    df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    if "tb" not in df.columns:
        df["tb"] = df["vol"] * 0.5
    if len(df) < 2 or tf not in TF_MS:
        return df
    brk = np.where(np.diff(df["t"].values.astype("int64")) != TF_MS[tf])[0] + 1
    if len(brk) == 0:
        return df
    bounds = [0] + list(brk) + [len(df)]
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    a, b = segs[-1]
    if b - a < min_keep:
        a, b = max(segs, key=lambda x: x[1] - x[0])
    return df.iloc[a:b].reset_index(drop=True)


def fetch_data(symbol, tf, days, force=False):
    if tf == "3M":
        return fetch_klines_custom(symbol, tf, 1000)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        if has_cache(symbol, tf) and not force:
            cached = pd.read_csv(cache_path(symbol, tf))
            if "tb" in cached.columns and len(cached):      # old v19 caches have no taker-buy column
                return cached
    except Exception:
        pass
    df = _frame(_download(symbol, tf, int(time.time() * 1000) - days * 24 * 3600 * 1000))
    try:
        df.to_csv(cache_path(symbol, tf), index=False)
    except Exception:
        pass
    return df


def update_data(symbol, tf, raw):
    """Append candles newer than the last stored one (3M is rebuilt from monthly candles)."""
    if tf == "3M":
        return fetch_klines_custom(symbol, tf, 1000)
    rows = _download(symbol, tf, int(raw["t"].iloc[-1]))
    if rows:
        raw = pd.concat([raw, _frame(rows)]).drop_duplicates("t", keep="last")
        raw = raw.sort_values("t").reset_index(drop=True)
        try:
            raw.to_csv(cache_path(symbol, tf), index=False)
        except Exception:
            pass
    return raw


# ---------------- futures funding rate (optional; neutral zeros when unreachable) ----------------
FAPI_URL = "https://fapi.binance.com"


def fetch_funding(symbol, days=800):
    """Funding-rate history (8h). Cached for 4 hours. Returns None if the futures API is unreachable."""
    path = os.path.join(CACHE_DIR, "fund_" + symbol.replace("/", "_") + ".csv")
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 4 * 3600:
            return pd.read_csv(path)
    except Exception:
        pass
    try:
        rows, start = [], int(time.time() * 1000) - days * 86400000
        while True:
            r = requests.get(FAPI_URL + "/fapi/v1/fundingRate", timeout=12,
                             params={"symbol": symbol.replace("/", ""), "startTime": start, "limit": 1000})
            r.raise_for_status()
            b = r.json()
            if not b:
                break
            rows += [[int(x["fundingTime"]), float(x["fundingRate"])] for x in b]
            start = int(b[-1]["fundingTime"]) + 1
            if len(b) < 1000:
                break
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=["t", "rate"]).drop_duplicates("t").sort_values("t").reset_index(drop=True)
        try:
            df.to_csv(path, index=False)
        except Exception:
            pass
        return df
    except Exception:
        try:
            if os.path.exists(path):
                return pd.read_csv(path)
        except Exception:
            pass
        return None


EMBARGO = 5            # extra bars between the last usable training label and the first predicted bar
EV_MARGIN = 0.02       # calibrated win probability must beat the break-even level by this much
MIN_TRADES = 30        # fewer trades than this cannot earn a PROMISING grade
FINAL_FRAC = 0.15      # last part of the out-of-sample period is reported separately as a "final test"
POOL_MAX_ROWS = 24000  # newest rows used for training (all coins pooled)
REGIME_LO, REGIME_HI = 0.08, 0.97   # ATR percentile band in which signals are allowed

try:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    GBM_BACKEND = "sklearn"
except Exception:       # phone without scikit-learn: numpy-only boosted stumps are used instead
    GBM_BACKEND = "lite"

FEATS = ["ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
         "rsi", "rsi_slow", "atr_pct", "atr_rank", "rv_12", "rv_48", "rv_ratio",
         "macd_h", "bb_pb", "stoch", "d_ema20", "d_ema50", "d_ema200",
         "hi20", "lo20", "hi50", "lo50", "vol_z", "tb_ratio", "tb_z",
         "btc_r1", "btc_r1_l1", "btc_r3_l1", "btc_r6", "rel_btc6",
         "fund", "fund_z", "h_sin", "h_cos", "dow_sin", "dow_cos"]


def rsi(c, n=14):
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-12))


def make_features(df, hz, tf="1h", btc=None, fund=None):
    """Features known at the CLOSE of each candle (no look-ahead).
    btc  = BTC candles (same timeframe) for lead/lag features; fund = funding-rate frame or None."""
    df = df.copy().reset_index(drop=True)
    df["t"] = df["t"].astype("int64")
    c, h, l, v = df["close"], df["high"], df["low"], df["vol"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    for n in (1, 3, 6, 12, 24, 48):
        df[f"ret_{n}"] = c.pct_change(n)
    df["rsi"] = rsi(c)
    df["rsi_slow"] = rsi(c, 56)                       # slower RSI = a longer-timeframe view of the same data
    df["atr_pct"] = df["atr"] / c
    df["atr_rank"] = df["atr_pct"].rolling(500, min_periods=100).rank(pct=True)
    lr = np.log(c).diff()
    df["rv_12"] = lr.rolling(12).std()
    df["rv_48"] = lr.rolling(48).std()
    df["rv_ratio"] = df["rv_12"] / (df["rv_48"] + 1e-12)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["macd_h"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    df["bb_pb"] = (c - m20) / (2 * s20 + 1e-12)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    df["stoch"] = (c - ll) / (hh - ll + 1e-12)
    df["d_ema20"] = c / c.ewm(span=20, adjust=False).mean() - 1
    df["d_ema50"] = c / c.ewm(span=50, adjust=False).mean() - 1
    df["d_ema200"] = c / c.ewm(span=200, adjust=False).mean() - 1
    for n in (20, 50):
        df[f"hi{n}"] = c / h.rolling(n).max() - 1
        df[f"lo{n}"] = c / l.rolling(n).min() - 1
    win = max(20, min(48, 2880 // TF_MIN[tf]))        # volume window shrinks for slow timeframes
    df["vol_z"] = (v - v.rolling(win).mean()) / (v.rolling(win).std() + 1e-12)
    tbr = df["tb"] / (v + 1e-12) if "tb" in df.columns else pd.Series(0.5, index=df.index)
    df["tb_ratio"] = tbr - 0.5                        # >0 = more aggressive buying than selling
    df["tb_z"] = (tbr - tbr.rolling(win).mean()) / (tbr.rolling(win).std() + 1e-12)
    dt = pd.to_datetime(df["t"], unit="ms")
    if TF_MIN[tf] < 1440:
        hour = dt.dt.hour + dt.dt.minute / 60.0
        df["h_sin"], df["h_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    else:                                             # hour of day is meaningless for daily candles
        df["h_sin"], df["h_cos"] = 0.0, 0.0
    dow = dt.dt.dayofweek
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    # BTC lead/lag (BTC itself falls back to its own series)
    bc = c
    if btc is not None and len(btc):
        m = btc.drop_duplicates("t").set_index("t")["close"]
        bc2 = pd.Series(m.reindex(df["t"].values).values, index=df.index).ffill().bfill()
        if bc2.notna().all():
            bc = bc2
    df["btc_r1"] = bc.pct_change(1)
    df["btc_r1_l1"] = df["btc_r1"].shift(1)
    df["btc_r3_l1"] = bc.pct_change(3).shift(1)
    df["btc_r6"] = bc.pct_change(6)
    df["rel_btc6"] = df["ret_6"] - df["btc_r6"]
    # funding rate (neutral zeros when the futures API is not reachable)
    df["fund"], df["fund_z"] = 0.0, 0.0
    if fund is not None and len(fund) > 3:
        fd = fund.sort_values("t").copy()
        fd["t"] = fd["t"].astype("int64")
        r = fd["rate"]
        fd["fr"] = r * 1e4
        fd["fz"] = ((r - r.rolling(21, min_periods=5).mean()) / (r.rolling(21, min_periods=5).std() + 1e-9)).clip(-5, 5)
        mg = pd.merge_asof(df[["t"]], fd[["t", "fr", "fz"]], on="t", direction="backward")
        df["fund"], df["fund_z"] = mg["fr"].fillna(0.0).values, mg["fz"].fillna(0.0).values
    # regression target: real return hz bars ahead, clipped to +-6 ATR
    fwd = c.shift(-hz) / c - 1
    lim = 6 * df["atr_pct"] * hz ** 0.5
    df["fwd"] = fwd.clip(-lim, lim)
    df["regime_ok"] = ((df["atr_rank"] >= REGIME_LO) & (df["atr_rank"] <= REGIME_HI)).astype(float)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def add_labels(df, hz, p):
    """TRIPLE-BARRIER labels, simulated exactly like backtest(): enter at the next open, stop = sl x ATR,
    target = tp x ATR, stop checked first inside a candle, time exit at the close of bar t+hz.
    y_up = 1 when a LONG would have been a winner, y_dn = 1 when a SHORT would have been (NaN when unresolved)."""
    n = len(df)
    o, h, l, c, atr = (df[k].values.astype(float) for k in ("open", "high", "low", "close", "atr"))

    def sh(a, k):
        out = np.full(n, np.nan)
        if k < n:
            out[:n - k] = a[k:]
        return out

    entry, exit_c = sh(o, 1), sh(c, hz)
    valid = np.isfinite(entry) & np.isfinite(atr) & np.isfinite(exit_c)
    df = df.copy()
    for d, col in ((1, "y_up"), (-1, "y_dn")):
        sl, tp = entry - d * p["sl"] * atr, entry + d * p["tp"] * atr
        res = np.full(n, np.nan)
        res[valid] = 0.0
        alive = valid.copy()
        with np.errstate(invalid="ignore"):
            for k in range(1, hz + 1):
                hi, lo = sh(h, k), sh(l, k)
                if d == 1:
                    hit_sl = alive & (lo <= sl)
                    hit_tp = alive & ~hit_sl & (hi >= tp)
                else:
                    hit_sl = alive & (hi >= sl)
                    hit_tp = alive & ~hit_sl & (lo <= tp)
                res[hit_tp] = 1.0
                alive &= ~(hit_sl | hit_tp)
            net = d * (exit_c - entry) / entry * 100          # time exit: a win only if it beats costs
            res[alive & (net > COST)] = 1.0
        df[col] = res
    return df


# ---------------------------- models ----------------------------------
def _z(X, mu, sd):
    return np.clip((X - mu) / sd, -5, 5)


def fit_logreg(X, y, l2=20.0, iters=300, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = _z(X, mu, sd)
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w + b, -30, 30)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return mu, sd, w, b


def predict_logreg(m, X):
    mu, sd, w, b = m
    return 1 / (1 + np.exp(-np.clip(_z(X, mu, sd) @ w + b, -30, 30)))


def fit_ridge(X, y, lam=50.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = _z(X, mu, sd)
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return mu, sd, w, ym


def predict_ridge(m, X):
    mu, sd, w, ym = m
    return _z(X, mu, sd) @ w + ym


def _bin_edges(X, nb=16):
    qs = np.linspace(0, 1, nb + 1)[1:-1]
    return [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]


def _bin(X, edges):
    return np.stack([np.searchsorted(edges[j], X[:, j], side="left") for j in range(X.shape[1])], 1).astype(np.int32)


def fit_stumps(X, y, kind, rounds=40, lr=0.1, l2=20.0, min_leaf=60, nb=16):
    """Numpy-only gradient boosting with one-split trees (an additive non-linear model)."""
    edges = _bin_edges(X, nb)
    Xb = _bin(X, edges)
    n, f = Xb.shape
    if kind == "clf":
        p0 = min(max(float(y.mean()), 1e-4), 1 - 1e-4)
        F0 = float(np.log(p0 / (1 - p0)))
    else:
        F0 = float(y.mean())
    F = np.full(n, F0)
    cl_all = [np.cumsum(np.bincount(Xb[:, j], minlength=nb))[:-1] for j in range(f)]
    stumps = []
    for _ in range(rounds):
        if kind == "clf":
            q = 1 / (1 + np.exp(-F))
            g, hs = y - q, q * (1 - q) + 1e-6
        else:
            g, hs = y - F, np.ones(n)
        G, H = g.sum(), hs.sum()
        base = G * G / (H + l2)
        best = None
        for j in range(f):
            gb = np.cumsum(np.bincount(Xb[:, j], weights=g, minlength=nb))[:-1]
            hb = np.cumsum(np.bincount(Xb[:, j], weights=hs, minlength=nb))[:-1]
            cl = cl_all[j]
            okm = (cl >= min_leaf) & ((n - cl) >= min_leaf)
            if not okm.any():
                continue
            gain = np.where(okm, gb ** 2 / (hb + l2) + (G - gb) ** 2 / (H - hb + l2) - base, -np.inf)
            k = int(np.argmax(gain))
            if best is None or gain[k] > best[0]:
                best = (gain[k], j, k, gb[k] / (hb[k] + l2), (G - gb[k]) / (H - hb[k] + l2))
        if best is None or best[0] <= 1e-9:
            break
        _, j, k, vl, vr = best
        F += lr * np.where(Xb[:, j] <= k, vl, vr)
        stumps.append((j, k, vl, vr))
    return {"edges": edges, "stumps": stumps, "F0": F0, "lr": lr, "kind": kind}


def predict_stumps(m, X):
    Xb = _bin(X, m["edges"])
    F = np.full(len(X), m["F0"])
    for j, k, vl, vr in m["stumps"]:
        F += m["lr"] * np.where(Xb[:, j] <= k, vl, vr)
    return 1 / (1 + np.exp(-np.clip(F, -30, 30))) if m["kind"] == "clf" else F


def fit_gbm(X, y, kind):
    scale = 1.0
    if kind == "reg":
        scale = float(y.std()) + 1e-12
        y = y / scale
    if GBM_BACKEND == "sklearn":
        if kind == "clf":
            mdl = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05,
                                                 min_samples_leaf=100, l2_regularization=1.0, random_state=0)
            mdl.fit(X, y.astype(int))
        else:
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05,
                                                min_samples_leaf=100, l2_regularization=1.0, random_state=0)
            mdl.fit(X, y)
        return ("sk", mdl, kind, scale)
    return ("lite", fit_stumps(X, y, kind), kind, scale)


def predict_gbm(g, X):
    if g[0] == "sk":
        return g[1].predict_proba(X)[:, 1] if g[2] == "clf" else g[1].predict(X) * g[3]
    out = predict_stumps(g[1], X)
    return out if g[2] == "clf" else out * g[3]


def fit_models(tr):
    X = tr[FEATS].values.astype(float)
    yu, yd, r = (tr[k].values.astype(float) for k in ("y_up", "y_dn", "fwd"))
    return {"lu": fit_logreg(X, yu), "ld": fit_logreg(X, yd), "lr": fit_ridge(X, r),
            "gu": fit_gbm(X, yu, "clf"), "gd": fit_gbm(X, yd, "clf"), "gr": fit_gbm(X, r, "reg")}


def predict_models(m, X):
    """Ensemble = average of logistic/ridge and boosted-tree models."""
    pu = 0.5 * (predict_logreg(m["lu"], X) + predict_gbm(m["gu"], X))
    pdn = 0.5 * (predict_logreg(m["ld"], X) + predict_gbm(m["gd"], X))
    er = 0.5 * (predict_ridge(m["lr"], X) + predict_gbm(m["gr"], X))
    return pu, pdn, er


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_platt(p, y, iters=30):
    """Platt scaling: calibrated = sigmoid(a * logit(p) + b), a >= 0."""
    y = np.asarray(y, dtype=float)
    base = float(np.clip(y.mean() if len(y) else 0.5, 1e-3, 1 - 1e-3))
    if len(y) < 50 or y.min() == y.max():
        return (0.0, float(_logit(base)))
    z = _logit(p)
    a, b = 1.0, 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a * z + b)))
        g = q - y
        w = q * (1 - q) + 1e-9
        ga, gb = (g * z).mean() + 1e-3 * (a - 1), g.mean()
        haa, hab, hbb = (w * z * z).mean() + 1e-3, (w * z).mean(), w.mean() + 1e-9
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        a, b = a - (hbb * ga - hab * gb) / det, b - (haa * gb - hab * ga) / det
        a = min(max(a, 0.0), 3.0)
    return (a, b)


def apply_platt(pl, p):
    return 1 / (1 + np.exp(-(pl[0] * _logit(p) + pl[1])))


def auc_score(y, p):
    r = pd.Series(p).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_ci(y, p, n_boot=150, seed=0, block=20):
    """95% MOVING-BLOCK bootstrap interval for AUC: keeps the autocorrelation of overlapping horizons,
    so it is much wider (more honest) than a plain bootstrap."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    block = max(5, min(int(block), n // 4 or 5))
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block + 1), nb)
        b = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        if y[b].min() == y[b].max():
            continue
        vals.append(auc_score(y[b], p[b]))
    if len(vals) < 20:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


def wilson(k, n, z=1.96):
    """95% Wilson interval for a hit rate k/n."""
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    m = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - m) / d, (c + m) / d)


# ---------------- ONE shared pipeline for backtest and live prediction ----------------
def build_frames(raw, mode, p, sym=None, peers=None, fund=None):
    """Feature+label frames for the chosen coin (own) and for the other coins (peers, used for pooled training)."""
    hz, tf = mode["hz"], mode["tf"]
    tfm, now_ms = TF_MS[tf], int(time.time() * 1000)
    peers = {k: v for k, v in (peers or {}).items() if v is not None and len(v)}
    fund = fund or {}

    def closed(r):
        r = clean_frame(r, tf)
        return r[r["t"] + tfm <= now_ms].reset_index(drop=True)

    own_raw = closed(raw)
    btc_raw = own_raw if (sym or "").startswith("BTC") else (closed(peers["BTC/USDT"]) if "BTC/USDT" in peers else None)

    def prep(r, key):
        f = add_labels(make_features(r, hz, tf, btc_raw, fund.get(key)), hz, p)
        return f.dropna(subset=FEATS + ["atr"]).reset_index(drop=True)

    own = prep(own_raw, sym)
    pf = []
    for k, r in peers.items():
        if k == sym:
            continue
        try:
            q = prep(closed(r), k)
            if len(q) > 300:
                pf.append(q)
        except Exception:
            pass
    info = {"n_pool": 1 + len(pf), "fund": bool(fund.get(sym) is not None)}
    return own, pf, info


def pooled_train(own, peers, last_idx, max_rows=POOL_MAX_ROWS):
    """Training rows whose labels were fully resolved by own bar `last_idx` (own coin + other coins)."""
    cut_t = own["t"].iloc[last_idx]
    parts = [own.iloc[:last_idx + 1].assign(own=1)]
    for q in peers:
        parts.append(q[q["t"] <= cut_t].assign(own=0))
    tr = pd.concat(parts, ignore_index=True).dropna(subset=FEATS + ["y_up", "y_dn", "fwd"])
    return tr.sort_values("t", kind="stable").tail(max_rows)


def fit_predictor(tr, hz, tfm, p):
    """Fit on the first 80% (by time), calibrate probabilities (Platt) and set signal thresholds on the
    last 20%, separated by an embargo gap. Used by BOTH the backtest and the live prediction."""
    if len(tr) < 400 or tr["y_up"].nunique() < 2 or tr["y_dn"].nunique() < 2:
        return None
    ts = tr["t"].values
    t_split = ts[int(len(ts) * 0.8)]
    gap = (hz + EMBARGO) * tfm
    fit, cal = tr[tr["t"] <= t_split - gap], tr[tr["t"] > t_split]
    if len(fit) < 300 or len(cal) < 100 or fit["y_up"].nunique() < 2 or fit["y_dn"].nunique() < 2:
        return None
    m = fit_models(fit)
    ru, rd, _ = predict_models(m, cal[FEATS].values.astype(float))
    pl_u, pl_d = fit_platt(ru, cal["y_up"].values), fit_platt(rd, cal["y_dn"].values)
    own_c = cal[cal["own"] == 1]
    if len(own_c) >= 150:
        ou, od, _ = predict_models(m, own_c[FEATS].values.astype(float))
    else:
        ou, od = ru, rd
    own_all = tr[tr["own"] == 1]
    if len(own_all) < 100:
        own_all = tr
    return {"m": m, "pl_u": pl_u, "pl_d": pl_d,
            "thr_u": float(np.quantile(ou, 1 - p["top"])), "thr_d": float(np.quantile(od, 1 - p["top"])),
            "base_u": float(own_all["y_up"].mean()), "base_d": float(own_all["y_dn"].mean()),
            "n_train": int(len(tr))}


def predict_with(mp, X):
    ru, rd, er = predict_models(mp["m"], X)
    return ru, rd, er, apply_platt(mp["pl_u"], ru), apply_platt(mp["pl_d"], rd)


def walk_forward(df, peers, mode, p):
    """Retrain on the past only (all coins pooled, embargo, same fit/calibrate/threshold routine as live)."""
    n, hz, tfm = len(df), mode["hz"], TF_MS[mode["tf"]]
    pu, pdn, er, tu, td, cu, cd = (np.full(n, np.nan) for _ in range(7))
    for s in range(int(n * TRAIN_FRAC), n, mode["retrain"]):
        last_idx = s - 1 - hz - EMBARGO
        if last_idx < 300:
            continue
        mp = fit_predictor(pooled_train(df, peers, last_idx), hz, tfm, p)
        if mp is None:
            continue
        e = min(s + mode["retrain"], n)
        pu[s:e], pdn[s:e], er[s:e], cu[s:e], cd[s:e] = predict_with(mp, df.iloc[s:e][FEATS].values.astype(float))
        tu[s:e], td[s:e] = mp["thr_u"], mp["thr_d"]
    return pu, pdn, er, tu, td, cu, cd


def make_side(pu, pdn, er, tu, td, cu, cd, atr_pct, regime_ok, p):
    """+1 long, -1 short, 0 no trade. A trade needs: top-confidence rank, agreeing expected move,
    a normal volatility regime, a target bigger than 1.5x costs and a positive expected value
    (calibrated win chance above the break-even chance incl. costs)."""
    atr_pct = np.asarray(atr_pct, dtype=float)
    tp_pct = p["tp"] * atr_pct * 100
    cost_atr = COST / (atr_pct * 100 + 1e-12)
    pbe = (p["sl"] + cost_atr) / (p["tp"] + p["sl"]) + p.get("ev_margin", EV_MARGIN)
    base_ok = (np.asarray(regime_ok) > 0.5) & (tp_pct >= COST * p.get("tp_cost_x", 1.5))
    side = np.zeros(len(pu), dtype=int)
    with np.errstate(invalid="ignore"):
        side[(pu >= tu) & (pu > pdn) & (er > 0) & (cu >= pbe) & base_ok] = 1
        side[(pdn >= td) & (pdn > pu) & (er < 0) & (cd >= pbe) & base_ok] = -1
    return side


def backtest(df, side, p, hz):
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    atr = df["atr"].values
    cap, eq, trades = START_CAP, [START_CAP], []
    pos, held, ent_i = 0, 0, 0
    entry = sl = tp = qty = 0.0
    for i in range(1, len(df)):
        if pos == 0 and side[i - 1] != 0:
            d = int(side[i - 1])
            entry = o[i] * (1 + SLIP * d)
            dist = p["sl"] * atr[i - 1]
            sl, tp = entry - d * dist, entry + d * p["tp"] * atr[i - 1]
            qty = min(cap * p["risk"] / dist, cap / entry)
            pos, held, ent_i = d, 0, i
        if pos != 0:
            held += 1
            px = None
            if pos == 1:
                if l[i] <= sl:
                    px = sl
                elif h[i] >= tp:
                    px = tp
            else:
                if h[i] >= sl:
                    px = sl
                elif l[i] <= tp:
                    px = tp
            if px is None and (held >= hz or i == len(df) - 1):
                px = c[i]
            if px is not None:
                px *= (1 - SLIP * pos)
                pnl = pos * qty * (px - entry) - qty * entry * FEE - qty * px * FEE
                cap += pnl
                trades.append((pos, pnl, ent_i))
                eq.append(cap)
                pos = 0
    return cap, trades, np.array(eq)


def trade_stats(trs):
    pn = np.array([x[1] for x in trs], dtype=float)
    if len(pn) == 0:
        return {"n": 0, "win": 0.0, "pf": None, "ret": 0.0}
    wins, losses = pn[pn > 0], pn[pn <= 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    return {"n": len(pn), "win": float((pn > 0).mean() * 100), "pf": float(pf), "ret": float(pn.sum() / START_CAP * 100)}


def _safe_auc(y, p):
    return auc_score(y, p) if len(y) > 30 and y.min() != y.max() else float("nan")


def run_backtest(raw, p, mode, sym=None, peers=None, fund=None):
    hz = mode["hz"]
    df, pf, info = build_frames(raw, mode, p, sym, peers, fund)
    if len(df) < 600:
        return {"err": "not enough data"}
    n = len(df)
    pu, pdn, er, tu, td, cu, cd = walk_forward(df, pf, mode, p)
    ok = (~np.isnan(pu)) & df["y_up"].notna().values & df["y_dn"].notna().values & df["fwd"].notna().values
    if ok.sum() < 200:
        return {"err": "not enough data"}
    idx = np.arange(n)
    split = int(np.where(ok)[0][int(ok.sum() * (1 - FINAL_FRAC))])
    dev, fin = ok & (idx < split), ok & (idx >= split)
    yu, yd = df["y_up"].values, df["y_dn"].values
    if yu[dev].min() == yu[dev].max() or yd[dev].min() == yd[dev].max():
        return {"err": "not enough data"}
    side = make_side(pu, pdn, er, tu, td, cu, cd, df["atr_pct"].values, df["regime_ok"].values, p)
    cap, tr, eq = backtest(df, side, p, hz)
    first = int(n * TRAIN_FRAC)
    try:
        ic = float(np.corrcoef(er[ok], df["fwd"].values[ok])[0, 1])
    except Exception:
        ic = 0.0
    blk = max(20, hz * 5)
    tr_dev, tr_fin = [t for t in tr if t[2] < split], [t for t in tr if t[2] >= split]
    sd_, sf_ = trade_stats(tr_dev), trade_stats(tr_fin)

    def brier(c, y, m):
        b = float(np.mean((c[m] - y[m]) ** 2))
        base = float(y[m].mean())
        return 1 - b / (base * (1 - base) + 1e-12)

    res = {"auc_up": auc_score(yu[dev], pu[dev]), "auc_dn": auc_score(yd[dev], pdn[dev]), "ic": ic,
           "auc_up_ci": auc_ci(yu[dev], pu[dev], block=blk), "auc_dn_ci": auc_ci(yd[dev], pdn[dev], block=blk),
           "auc_fin_up": _safe_auc(yu[fin], pu[fin]), "auc_fin_dn": _safe_auc(yd[fin], pdn[fin]),
           "brier_up": brier(cu, yu, dev), "brier_dn": brier(cd, yd, dev),
           "bh": (df["close"].iloc[-1] / df["close"].iloc[first] - 1) * 100,
           "n": len(tr), "ret": (cap / START_CAP - 1) * 100, "eq": eq,
           "n_dev": sd_["n"], "pf_dev": sd_["pf"], "ret_dev": sd_["ret"],
           "n_fin": sf_["n"], "ret_fin": sf_["ret"],
           "pool": info["n_pool"], "fund": info["fund"], "gbm": GBM_BACKEND}
    for name, sg_ in (("long", 1), ("short", -1)):
        pn = np.array([x[1] for x in tr if x[0] == sg_])
        res[name] = {"n": len(pn), "win": (pn > 0).mean() * 100 if len(pn) else 0.0,
                     "pnl": float(pn.sum()) if len(pn) else 0.0}
    if tr:
        pn = np.array([x[1] for x in tr])
        wins, losses = pn[pn > 0], pn[pn <= 0]
        res["pf"] = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
        pk = np.maximum.accumulate(eq)
        res["dd"] = ((eq - pk) / pk).min() * 100
    return res


def _fst(ok, gap, tol):
    """green = passes, yellow = missed by less than tol, red = clearly failed."""
    return "ok" if ok else ("near" if gap <= tol else "fail")


def _filter_report(side, ru, rd, er_, cu, cd, mp, p, atr_pct, tp_pct, rank, lo, hi):
    """Status of every signal filter for the stronger side. st: ok (green) / near (yellow) / fail (red)."""
    d = side if side else (1 if ru >= rd else -1)
    rk, thr = (ru, mp["thr_u"]) if d == 1 else (rd, mp["thr_d"])
    cc = cu if d == 1 else cd
    pbe = (p["sl"] + COST / (atr_pct * 100 + 1e-12)) / (p["tp"] + p["sl"]) + p.get("ev_margin", EV_MARGIN)
    need_t = COST * p.get("tp_cost_x", 1.5)
    out = []
    if np.isfinite(rank):
        inside = lo <= rank <= hi
        gap = max(lo - rank, rank - hi, 0.0)
        tag = " low" if rank < lo else (" high" if rank > hi else "")
        out.append({"k": "VOLATILITY", "v": f"{rank * 100:.0f}%{tag}", "need": f"{lo * 100:.0f}-{hi * 100:.0f}%",
                    "st": _fst(inside, gap, 0.06)})
    else:
        out.append({"k": "VOLATILITY", "v": "n/a", "need": f"{lo * 100:.0f}-{hi * 100:.0f}%", "st": "fail"})
    out.append({"k": "TARGET SIZE", "v": f"{tp_pct:.2f}%", "need": f">={need_t:.2f}%",
                "st": _fst(tp_pct >= need_t, (need_t - tp_pct) / need_t, 0.15)})
    out.append({"k": "CONFIDENCE", "v": f"{rk:.3f}", "need": f">={thr:.3f}",
                "st": _fst(rk >= thr, thr - rk, 0.03)})
    agree = (d == 1 and er_ > 0) or (d == -1 and er_ < 0)
    out.append({"k": "DIRECTION", "v": f"{er_ * 100:+.2f}%", "need": "match",
                "st": _fst(agree, abs(er_) * 100, 0.05)})
    out.append({"k": "WIN CHANCE", "v": f"{cc * 100:.0f}%", "need": f">={min(pbe, 1) * 100:.0f}%",
                "st": _fst(cc >= pbe, pbe - cc, 0.03), "n": cc * 100, "nn": min(pbe, 1) * 100})
    return {"side": d, "items": out, "atr": atr_pct * 100, "cost_atr": COST / (atr_pct * 100 + 1e-12)}


def predict_now(raw, p, mode, sym=None, peers=None, fund=None):
    """Train on all closed history (same routine as the backtest) and predict from the latest closed candle."""
    hz, tfm = mode["hz"], TF_MS[mode["tf"]]
    own, pf, info = build_frames(raw, mode, p, sym, peers, fund)
    last_idx = len(own) - 2 - hz - EMBARGO
    if last_idx < 400:
        return {"err": "not enough data"}
    mp = fit_predictor(pooled_train(own, pf, last_idx), hz, tfm, p)
    if mp is None:
        return {"err": "not enough data"}
    last = own.iloc[-1]
    ru, rd, er_, cu, cd = predict_with(mp, last[FEATS].values.astype(float).reshape(1, -1))
    ru, rd, er_, cu, cd = float(ru[0]), float(rd[0]), float(er_[0]), float(cu[0]), float(cd[0])
    price, atr = float(last["close"]), float(last["atr"])
    atr_pct = float(last["atr_pct"])
    rank_now = float(last["atr_rank"]) if np.isfinite(last["atr_rank"]) else float("nan")
    reg_lo, reg_hi = p.get("reg_lo", REGIME_LO), p.get("reg_hi", REGIME_HI)
    reg = float(np.isfinite(rank_now) and reg_lo <= rank_now <= reg_hi)
    side = int(make_side(np.array([ru]), np.array([rd]), np.array([er_]), np.array([mp["thr_u"]]),
                         np.array([mp["thr_d"]]), np.array([cu]), np.array([cd]),
                         np.array([atr_pct]), np.array([reg]), p)[0])
    tp_pct = p["tp"] * atr_pct * 100
    fl = _filter_report(side, ru, rd, er_, cu, cd, mp, p, atr_pct, tp_pct, rank_now, reg_lo, reg_hi)
    reasons = []
    if side == 0:
        d = 1 if ru >= rd else -1
        rk, thr = (ru, mp["thr_u"]) if d == 1 else (rd, mp["thr_d"])
        cc = cu if d == 1 else cd
        pbe = (p["sl"] + COST / (atr_pct * 100 + 1e-12)) / (p["tp"] + p["sl"]) + p.get("ev_margin", EV_MARGIN)
        if reg < 0.5:
            reasons.append("volatility is outside the normal range (too quiet or too wild)")
        if tp_pct < COST * p.get("tp_cost_x", 1.5):
            reasons.append(f"target distance {tp_pct:.2f}% is too small versus trading costs ({COST:.2f}%)")
        if rk < thr:
            reasons.append(f"model confidence is below the top {p['top'] * 100:.0f}% filter")
        if (d == 1 and er_ <= 0) or (d == -1 and er_ >= 0):
            reasons.append("expected move disagrees with the stronger side")
        if cc < pbe:
            reasons.append(f"calibrated win chance {cc * 100:.0f}% is below break-even {min(pbe, 1) * 100:.0f}%")
        if not reasons:
            reasons.append("signal conditions not met")
    return {"p_up": cu, "p_dn": cd, "raw_up": ru, "raw_dn": rd, "er": er_ * 100, "side": side, "price": price,
            "target": price * (1 + er_),
            "sl": price - side * p["sl"] * atr if side else None,
            "tp": price + side * p["tp"] * atr if side else None,
            "base_u": mp["base_u"], "base_d": mp["base_d"],
            "move": tp_pct, "risk": p["risk"], "t": int(last["t"]) + tfm,
            "reasons": reasons, "filters": fl, "pool": info["n_pool"], "fund": info["fund"], "gbm": GBM_BACKEND,
            "n_train": mp["n_train"]}


def fmt_price(v):
    return f"{v:,.2f}" if v >= 10 else f"{v:.4f}"


def load_json(name, default):
    try:
        with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(name, obj):
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        path = os.path.join(DATA_DIR, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        try:
            os.chmod(path, 0o600)           # owner-only (tokens are stored here)
        except Exception:
            pass
        return True
    except Exception:
        return False


def safe_err(e, token=""):
    """Error text with the secret token masked."""
    msg = f"{type(e).__name__}: {e}"
    return msg.replace(token, "<token>") if token else msg


class TelegramError(RuntimeError):
    """Telegram API error with HTTP status and optional retry_after (seconds)."""
    def __init__(self, msg, status=None, retry_after=None):
        super().__init__(msg)
        self.status = status
        self.retry_after = retry_after


def msg_ttl(mode):
    """A signal is useless after its horizon: expire queued messages accordingly."""
    return max(120, min(OUTBOX_TTL, mode["hz"] * TF_MS[mode["tf"]] / 1000))


def setup_data_dir(app):
    """Keep settings/history/tokens in the app-private folder; migrate old files once, then delete them."""
    global DATA_DIR, CACHE_DIR
    try:
        CACHE_DIR = os.path.join(app.user_data_dir, "cache")     # candle cache also lives in the private folder
        os.makedirs(CACHE_DIR, exist_ok=True)
    except Exception:
        pass
    try:
        new = os.path.join(app.user_data_dir, "lab_data")
        os.makedirs(new, exist_ok=True)
        probe = os.path.join(new, ".w")
        open(probe, "w").close()
        os.remove(probe)
    except Exception:
        return
    old, DATA_DIR = DATA_DIR, new
    try:
        if os.path.isdir(old) and os.path.abspath(old) != os.path.abspath(new):
            for name in os.listdir(old):
                src, dst = os.path.join(old, name), os.path.join(new, name)
                if os.path.isfile(src) and not os.path.exists(dst):
                    with open(src, "rb") as f:
                        data = f.read()
                    with open(dst, "wb") as f:
                        f.write(data)
                    if os.path.exists(dst) and os.path.getsize(dst) == len(data):
                        os.remove(src)
    except Exception:
        pass


def _tg_url(token, method):
    token = str(token or "").strip()
    if token.lower().startswith("bot"):
        token = token[3:]
    if not token:
        raise ValueError("Telegram bot token is empty")
    return f"https://api.telegram.org/bot{token}/{method}"


def tg_send(token, chat_id, text):
    token, chat_id = str(token or "").strip(), str(chat_id or "").strip()
    if not chat_id:
        raise ValueError("Telegram chat ID is empty")
    try:
        r = requests.post(_tg_url(token, "sendMessage"), json={"chat_id": chat_id, "text": str(text)}, timeout=(10, 30))
        try:
            j = r.json()
        except ValueError:
            r.raise_for_status()
            raise RuntimeError("Telegram returned non-JSON response")
        if r.status_code >= 400 or not j.get("ok"):
            desc = j.get("description", r.text[:300])
            retry = (j.get("parameters") or {}).get("retry_after")
            raise TelegramError(f"Telegram HTTP {r.status_code}: {desc}", r.status_code, retry)
        return True
    except requests.exceptions.Timeout as e:
        raise RuntimeError("Telegram timeout: check connectivity or proxy/VPN") from e
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError("Telegram connection error: check network or proxy/VPN") from e


def tg_find_chat_id(token):
    """Find the most recent chat that messaged the bot."""
    r = requests.get(_tg_url(token, "getUpdates"), timeout=(10, 30)).json()
    if not r.get("ok"):
        raise RuntimeError(r.get("description", "Telegram error"))
    cid = None
    for u in r.get("result", []):
        m = u.get("message") or u.get("edited_message") or u.get("channel_post") or {}
        if "chat" in m:
            cid = m["chat"].get("id", cid)
    return cid


def format_msg(s, mode, key, r):
    icon = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ NO TRADE"}[r["side"]]
    when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["t"] / 1000))
    mv = r["move"]
    lines = ["📊 Pooya Crypto Lab",
             f"{s} | next {mode['name']} | risk: {key}",
             f"Signal: {icon}",
             f"P(long hits {mv:.2f}% target before stop): {r['p_up']*100:.1f}% (normal {r['base_u']*100:.0f}%)",
             f"P(short hits target before stop): {r['p_dn']*100:.1f}% (normal {r['base_d']*100:.0f}%)",
             f"Expected move: {r['er']:+.3f}% -> about {fmt_price(r['target'])} (now {fmt_price(r['price'])})"]
    if r["side"]:
        lines.append(f"Stop {fmt_price(r['sl'])} | Target {fmt_price(r['tp'])} | Risk {r['risk']*100:.1f}% of capital")
    elif r.get("reasons"):
        lines.append("Why no trade: " + "; ".join(r["reasons"][:2]))
    end = time.strftime("%Y-%m-%d %H:%M", time.gmtime((r["t"] + mode["hz"] * TF_MS[mode["tf"]]) / 1000))
    lines += [f"Data until {when} UTC", f"Prediction window ends {end} UTC",
              "Statistical estimate only, not financial advice."]
    return "\n".join(lines)


def make_entry(s, mode_key, mode, key, r):
    """Full prediction snapshot for HISTORY (time, coin, price, signal, reasons, levels)."""
    reasons = list(r.get("reasons") or [])
    if r.get("side") == 1:
        reasons = reasons or [
            f"calibrated long win {float(r.get('p_up') or 0)*100:.0f}% (base {float(r.get('base_u') or 0)*100:.0f}%)",
            f"expected move {float(r.get('er') or 0):+.3f}%",
            f"passed top-confidence + EV + regime filters",
        ]
    elif r.get("side") == -1:
        reasons = reasons or [
            f"calibrated short win {float(r.get('p_dn') or 0)*100:.0f}% (base {float(r.get('base_d') or 0)*100:.0f}%)",
            f"expected move {float(r.get('er') or 0):+.3f}%",
            f"passed top-confidence + EV + regime filters",
        ]
    return {
        "sym": s, "mode": mode_key, "name": mode["name"], "tf": mode["tf"], "hz": mode["hz"],
        "risk_key": key, "t": r["t"], "side": r["side"],
        "p_up": r.get("p_up"), "p_dn": r.get("p_dn"),
        "base_u": r.get("base_u"), "base_d": r.get("base_d"),
        "er": r.get("er"), "price": r.get("price"), "target": r.get("target"),
        "sl": r.get("sl"), "tp": r.get("tp"), "move": r.get("move"),
        "reasons": reasons,
        "pool": r.get("pool"), "fund": r.get("fund"), "gbm": r.get("gbm"),
        "n_train": r.get("n_train"),
        "ret": None, "win": None, "scored": False, "v": 20,
        "created": time.time(),
    }


def bot_score_label(score):
    """Short encouragement / punishment line for the bot's running score."""
    if score >= 40:
        return "🔥 On fire — keep paper-trading this setup"
    if score >= 15:
        return "👍 Solid streak — bot is earning trust"
    if score >= 5:
        return "🙂 Slightly ahead — still early"
    if score > -5:
        return "😐 Coin-flip zone — need more judged signals"
    if score > -20:
        return "😕 Cold patch — tighten filters or skip this TF"
    return "🥶 Underperforming — treat signals as noise for now"


def score_entry(e):
    """Points for one judged directional signal. 0 if not scorable."""
    if e.get("type") == "candle":
        side = e.get("side", 0)
        ret = e.get("ret")
        if side and ret is not None:
            return BOT_SCORE_HIT if side * ret > 0 else BOT_SCORE_MISS
        return 0
    side = e.get("side", 0)
    ret = e.get("ret")
    if not side or ret is None:
        return 0
    pts = BOT_SCORE_HIT if side * ret > 0 else BOT_SCORE_MISS
    if e.get("win") == 1:
        pts += BOT_SCORE_TRADE_WIN
    elif e.get("win") == 0:
        pts += BOT_SCORE_TRADE_LOSS
    return pts


def judge_entry(raw, e):
    """Actual price move (%) after the horizon ended; None while it is still running."""
    tfm = TF_MS[e["tf"]]
    open_t = e["t"] + (e["hz"] - 1) * tfm
    if open_t + tfm > int(time.time() * 1000):
        return None
    row = raw[raw["t"] == open_t]
    if row.empty:
        return None
    return float(row["close"].iloc[0] / e["price"] - 1) * 100


def judge_win(raw, e):
    """Did the signalled trade win under the same rules as the backtest (stop first, target, time exit)?
    1/0 when the horizon is over, None while running or when there was no trade."""
    side = e.get("side", 0)
    if not side or e.get("sl") is None or e.get("tp") is None or e.get("v") != 20:
        return None
    tfm, hz = TF_MS[e["tf"]], e["hz"]
    if e["t"] + hz * tfm > int(time.time() * 1000):
        return None
    rows = raw[(raw["t"] >= e["t"]) & (raw["t"] < e["t"] + hz * tfm)]
    if len(rows) < hz:
        return None
    entry = float(rows["open"].iloc[0])
    sd, td = abs(e["price"] - e["sl"]), abs(e["tp"] - e["price"])
    sl, tp = entry - side * sd, entry + side * td
    for _, b in rows.iterrows():
        if side == 1:
            if b["low"] <= sl:
                return 0
            if b["high"] >= tp:
                return 1
        else:
            if b["high"] >= sl:
                return 0
            if b["low"] <= tp:
                return 1
    return 1 if side * (float(rows["close"].iloc[-1]) - entry) / entry * 100 > COST else 0


CONSENSUS_TFS = ("1h", "4h", "1d")


def consensus_verdict(sides):
    """(side, kind). CONSENSUS = every timeframe agrees; LEAN = at least two agree and none is opposed."""
    n, longs, shorts = len(sides), sides.count(1), sides.count(-1)
    if n and longs == n:
        return 1, "CONSENSUS"
    if n and shorts == n:
        return -1, "CONSENSUS"
    if longs >= 2 and shorts == 0:
        return 1, "LEAN"
    if shorts >= 2 and longs == 0:
        return -1, "LEAN"
    return 0, "NONE"


def _rr(w, fill, outline=None, r=14):
    """Draw a rounded background behind a Button (the Button's own flat background is made transparent)."""
    w.canvas.before.clear()
    with w.canvas.before:
        Color(*fill)
        RoundedRectangle(pos=w.pos, size=w.size, radius=[dp(r)])
        if outline is not None:
            Color(*outline)
            Line(rounded_rectangle=(w.x, w.y, w.width, w.height, dp(r)), width=1.1)


class Pill(ToggleButton):
    """Rounded toggle: filled with its accent when selected, dark with a thin accent outline otherwise."""
    def __init__(self, accent=BLUE, **kw):
        super().__init__(background_normal="", background_down="", background_color=(0, 0, 0, 0),
                         color=TEXT, bold=True, **kw)
        self.accent = accent
        self.bind(state=self._paint, pos=self._paint, size=self._paint)
        self._paint()

    def _paint(self, *a):
        if self.state == "down":
            _rr(self, self.accent)
        else:
            _rr(self, PANEL, (self.accent[0], self.accent[1], self.accent[2], 0.55))


class Action(Button):
    """Rounded action button; darkens while pressed."""
    def __init__(self, accent=PANEL, **kw):
        super().__init__(background_normal="", background_down="", background_color=(0, 0, 0, 0),
                         color=TEXT, bold=True, **kw)
        self.accent = accent
        self.bind(state=self._paint, pos=self._paint, size=self._paint)
        self._paint()

    def _paint(self, *a):
        fill = self.accent if self.state != "down" else tuple(v * 0.7 for v in self.accent[:3]) + (1,)
        _rr(self, fill, (0.35, 0.45, 0.65, 0.6) if self.accent == PANEL else None)


TAB_COLORS = {"PREDICT": (0.15, 0.75, 0.50, 1), "CANDLES": (0.95, 0.65, 0.15, 1),
              "HISTORY": (0.62, 0.40, 0.95, 1), "SETTINGS": (0.25, 0.55, 1.00, 1),
              "SENTIMENT": (0.95, 0.35, 0.60, 1), "PAPER": (0.20, 0.80, 0.85, 1)}


class TabBtn(ButtonBehavior, Label):
    """Rounded, coloured tab button: solid colour when active, outlined when not."""
    def __init__(self, accent, **kw):
        kw.setdefault("bold", True)
        super().__init__(**kw)
        self.accent, self.active = accent, False
        self.bind(pos=self._draw, size=self._draw, state=self._draw)
        self._draw()

    def set_active(self, v):
        self.active = bool(v)
        self._draw()

    def _draw(self, *a):
        ac = self.accent
        self.color = (1, 1, 1, 1) if self.active else (min(1, ac[0] + 0.2), min(1, ac[1] + 0.2), min(1, ac[2] + 0.2), 1)
        r = dp(17)
        self.canvas.before.clear()
        with self.canvas.before:
            if self.active:
                Color(ac[0] * 0.55, ac[1] * 0.55, ac[2] * 0.55, 0.55)          # soft shadow
                RoundedRectangle(pos=(self.x, self.y - dp(2)), size=self.size, radius=[r])
                Color(*ac)
                RoundedRectangle(pos=self.pos, size=self.size, radius=[r])
            else:
                Color(*PANEL)
                RoundedRectangle(pos=self.pos, size=self.size, radius=[r])
                Color(ac[0], ac[1], ac[2], 0.5)
                Line(rounded_rectangle=(self.x, self.y, self.width, self.height, r), width=1.1)
            if self.state == "down":
                Color(1, 1, 1, 0.15)
                RoundedRectangle(pos=self.pos, size=self.size, radius=[r])


class SwipeCarousel(Carousel):
    """Swipe between pages, but leave horizontal scroll strips and text boxes to their own gestures."""
    def _blocked(self, w, pos):
        for c in w.children:
            if c.collide_point(*pos):
                if isinstance(c, TextInput) or (isinstance(c, ScrollView) and c.do_scroll_x and not c.do_scroll_y):
                    return True
                if self._blocked(c, pos):
                    return True
        return False

    def on_touch_down(self, touch):
        try:
            if self.current_slide is not None and self.collide_point(*touch.pos) \
                    and self._blocked(self.current_slide, touch.pos):
                return Widget.on_touch_down(self, touch)
        except Exception:
            pass
        return super().on_touch_down(touch)


TILE = (0.075, 0.09, 0.13, 1)


def _alabel(text="", fs=12, color=TEXT, bold=False, halign="left", markup=False):
    """Label whose height follows its text (wraps at the widget width)."""
    lb = Label(text=text, font_size=sp(fs), color=color, bold=bold, halign=halign, valign="middle",
               markup=markup, size_hint_y=None)
    lb.bind(width=lambda w, v: setattr(w, "text_size", (v, None)))
    lb.bind(texture_size=lambda w, s: setattr(w, "height", s[1]))
    return lb


def _flabel(text="", fs=12, color=TEXT, bold=False, halign="left", **kw):
    """Label that fills its slot (text_size = size)."""
    lb = Label(text=text, font_size=sp(fs), color=color, bold=bold, halign=halign, valign="middle", **kw)
    lb.bind(size=lambda w, s: setattr(w, "text_size", s))
    return lb


class Panel(BoxLayout):
    """Rounded card that grows with its content; optional thin accent outline."""
    def __init__(self, accent=None, fill=PANEL, radius=16, **kw):
        kw.setdefault("orientation", "vertical")
        kw.setdefault("padding", dp(14))
        kw.setdefault("spacing", dp(8))
        kw.pop("size_hint_y", None)
        super().__init__(size_hint_y=None, **kw)
        self.accent, self.fill, self.radius = accent, fill, radius
        self.bind(pos=self._draw, size=self._draw, minimum_height=self.setter("height"))

    def _draw(self, *a):
        r = dp(self.radius)
        self.canvas.before.clear()
        with self.canvas.before:
            Color(*self.fill)
            RoundedRectangle(pos=self.pos, size=self.size, radius=[r])
            if self.accent is not None:
                Color(self.accent[0], self.accent[1], self.accent[2], 0.65)
                Line(rounded_rectangle=(self.x, self.y, self.width, self.height, r), width=1.3)


class StatusCard(BoxLayout):
    """Message strip under the chart. Colour shows the kind of message (busy / done / error / info)."""
    def __init__(self, **kw):
        super().__init__(size_hint_y=None, height=dp(52), padding=[dp(30), dp(4), dp(12), dp(4)], **kw)
        self.accent = BLUE
        self.lb = _flabel("", 12.5)
        self.add_widget(self.lb)
        self.bind(pos=self._draw, size=self._draw)

    def set(self, en, fa=None):
        t = str(en)
        low = t.lower()
        if any(k in low for k in ("error", "failed", "could not", "rejected")):
            self.accent = RED
        elif any(k in low for k in ("ready", "finished", "sent to", "saved")):
            self.accent = GREEN
        elif low.startswith(("loading", "predicting", "backtesting", "wait", "fetching", "run ", "set ",
                             "looking", "telegram queued", "dropped")):
            self.accent = AMBER
        else:
            self.accent = BLUE
        self.lb.text = t
        self._draw()
        Animation.cancel_all(self.lb, "opacity")
        self.lb.opacity = 0.35
        Animation(opacity=1, duration=0.3).start(self.lb)

    def _draw(self, *a):
        ac = self.accent
        r = dp(14)
        self.canvas.before.clear()
        with self.canvas.before:
            Color(*PANEL)
            RoundedRectangle(pos=self.pos, size=self.size, radius=[r])
            Color(ac[0], ac[1], ac[2], 0.55)
            Line(rounded_rectangle=(self.x, self.y, self.width, self.height, r), width=1.1)
            Color(*ac)
            d = dp(10)
            Ellipse(pos=(self.x + dp(13), self.center_y - d / 2), size=(d, d))


class ProbBar(Widget):
    """Probability bar; the white tick marks the 'normal' (base-rate) level."""
    def __init__(self, value, base, color, **kw):
        super().__init__(size_hint_y=None, height=dp(10), **kw)
        self.value = max(0.0, min(1.0, float(value)))
        self.base = max(0.0, min(1.0, float(base)))
        self.color = color
        self.bind(pos=self._draw, size=self._draw)

    def _draw(self, *a):
        self.canvas.clear()
        with self.canvas:
            Color(*TILE)
            RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(5)])
            if self.value > 0:
                Color(*self.color)
                RoundedRectangle(pos=self.pos, size=(max(self.height, self.width * self.value), self.height),
                                 radius=[dp(5)])
            bx = self.x + self.width * self.base
            Color(1, 1, 1, 0.85)
            Line(points=[bx, self.y - dp(2), bx, self.y + self.height + dp(2)], width=1.2)


class Chip(Label):
    """Small rounded status chip."""
    def __init__(self, text, color, **kw):
        super().__init__(text=text, font_size=sp(10.5), bold=True, color=color, size_hint=(None, None),
                         height=dp(26), **kw)
        self.chip = color
        self.bind(texture_size=lambda w, s: setattr(w, "width", s[0] + dp(22)), pos=self._draw, size=self._draw)

    def _draw(self, *a):
        c = self.chip
        self.canvas.before.clear()
        with self.canvas.before:
            Color(c[0], c[1], c[2], 0.16)
            RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(13)])
            Color(c[0], c[1], c[2], 0.6)
            Line(rounded_rectangle=(self.x, self.y, self.width, self.height, dp(13)), width=1.0)


def make_tile(label, value, color=TEXT):
    t = Panel(fill=TILE, radius=12, padding=[dp(6), dp(8)], spacing=dp(2))
    t.add_widget(_alabel(label, 9.5, MUTED, halign="center"))
    t.add_widget(_alabel(value, 16, color, bold=True, halign="center"))
    return t


def tile_grid(items, cols=3):
    g = GridLayout(cols=cols, spacing=dp(6), size_hint_y=None)
    g.bind(minimum_height=g.setter("height"))
    for lab, val, col in items:
        g.add_widget(make_tile(lab, val, col))
    return g


def chip_row(chips):
    row = BoxLayout(size_hint_y=None, height=dp(26), spacing=dp(6))
    for c in chips:
        row.add_widget(c)
    row.add_widget(Widget())
    return row


def _chart_core_label_size(label):
    """Return a reliable texture size for a refreshed Kivy CoreLabel."""
    try:
        label.refresh()
    except Exception:
        pass
    size = getattr(label, "texture_size", None)
    if size and len(size) >= 2 and size[0] and size[1]:
        return (float(size[0]), float(size[1]))
    texture = getattr(label, "texture", None)
    if texture is not None:
        try:
            size = texture.size
            if size and size[0] and size[1]:
                return (float(size[0]), float(size[1]))
        except Exception:
            pass
    return (40.0, 15.0)


class Chart(Widget):
    """Candlestick chart + EMA20 + last-price line.
    Optional forecast candles are drawn after a vertical separator with hollow /
    dashed style so real vs predicted are visually obvious."""
    df = None
    forecast = None

    def __init__(self, **kw):
        super().__init__(**kw)
        self.bind(pos=self.redraw, size=self.redraw)

    def set_data(self, df, forecast=None):
        full = df.copy()
        full["ema"] = full["close"].ewm(span=20, adjust=False).mean()
        self.df = full.tail(N_CANDLES).reset_index(drop=True)
        if forecast is not None and len(forecast):
            fc = forecast.copy()
            if "forecast" not in fc.columns:
                fc["forecast"] = 1
            self.forecast = fc.reset_index(drop=True)
        else:
            self.forecast = None
        self.redraw()

    def clear_forecast(self):
        self.forecast = None
        self.redraw()

    def redraw(self, *a):
        self.canvas.clear()
        with self.canvas:
            Color(*PANEL); Rectangle(pos=self.pos, size=self.size)
            d = self.df
            if d is None or len(d) < 2:
                return
            fc = self.forecast
            n_real = len(d)
            n_fc = len(fc) if fc is not None and len(fc) else 0
            n_total = n_real + n_fc
            left, right, bottom, top = dp(62), dp(8), dp(30), dp(12)
            x0, y0 = self.x + left, self.y + bottom
            w, h = max(1, self.width - left - right), max(1, self.height - bottom - top)
            hi = float(d["high"].max())
            lo = float(d["low"].min())
            if n_fc:
                hi = max(hi, float(fc["high"].max()))
                lo = min(lo, float(fc["low"].min()))
            rng = (hi - lo) or 1.0
            # small pad so forecast wicks are not clipped
            pad_r = rng * 0.04
            hi += pad_r
            lo -= pad_r
            rng = hi - lo

            def Y(v):
                return y0 + (v - lo) / rng * h

            def price_text(v):
                decimals = 0 if abs(v) >= 10000 else (2 if abs(v) >= 100 else (3 if abs(v) >= 1 else 5))
                return f"{v:,.{decimals}f}"

            for k in range(5):
                val = lo + rng * k / 4
                yy = y0 + h * k / 4
                Color(1, 1, 1, 0.10)
                Line(points=[x0, yy, x0 + w, yy], width=1)
                lab = CoreLabel(text=price_text(val), font_size=sp(10), color=TEXT)
                lab_size = _chart_core_label_size(lab)
                Color(*PANEL)
                Rectangle(pos=(self.x + dp(2), yy - lab_size[1] / 2 - dp(1)),
                          size=(left - dp(5), lab_size[1] + dp(2)))
                Color(*TEXT)
                Rectangle(texture=lab.texture, pos=(self.x + dp(4), yy - lab_size[1] / 2), size=lab_size)

            step = w / n_total
            bw = max(step * 0.62, 1)

            # --- real candles (solid) ---
            for i, r in enumerate(d.itertuples()):
                cx = x0 + step * (i + 0.5)
                Color(*(GREEN if r.close >= r.open else RED))
                Line(points=[cx, Y(r.low), cx, Y(r.high)], width=1)
                t, b = Y(max(r.open, r.close)), Y(min(r.open, r.close))
                Rectangle(pos=(cx - bw / 2, b), size=(bw, max(t - b, 1)))

            # EMA only on real data
            if "ema" in d.columns:
                Color(*AMBER)
                pts = []
                for i, v in enumerate(d["ema"].values):
                    pts += [x0 + step * (i + 0.5), Y(v)]
                if len(pts) >= 4:
                    Line(points=pts, width=1.3)

            # last real close
            Color(1, 1, 1, 0.45)
            ly = Y(float(d["close"].iloc[-1]))
            Line(points=[x0, ly, x0 + w, ly], width=1, dash_length=4, dash_offset=4)

            # --- forecast zone ---
            if n_fc:
                sep_x = x0 + step * n_real
                # soft band behind predicted candles
                Color(0.25, 0.55, 1.00, 0.08)
                Rectangle(pos=(sep_x, y0), size=(max(1, x0 + w - sep_x), h))
                # vertical separator
                Color(0.25, 0.55, 1.00, 0.75)
                Line(points=[sep_x, y0, sep_x, y0 + h], width=1.2, dash_length=5, dash_offset=3)
                # label
                lab = CoreLabel(text="FORECAST", font_size=sp(9), color=(0.55, 0.75, 1.0, 1))
                lab_size = _chart_core_label_size(lab)
                Color(0.06, 0.07, 0.10, 0.75)
                Rectangle(pos=(sep_x + dp(4), y0 + h - lab_size[1] - dp(4)),
                          size=(lab_size[0] + dp(6), lab_size[1] + dp(2)))
                Color(0.55, 0.75, 1.0, 1)
                Rectangle(texture=lab.texture,
                          pos=(sep_x + dp(7), y0 + h - lab_size[1] - dp(3)), size=lab_size)

                for j, r in enumerate(fc.itertuples()):
                    i = n_real + j
                    cx = x0 + step * (i + 0.5)
                    bull = r.close >= r.open
                    # hollow body + coloured outline (predicted, not real)
                    col = (0.25, 0.85, 0.55, 0.95) if bull else (0.95, 0.40, 0.45, 0.95)
                    Color(*col)
                    Line(points=[cx, Y(r.low), cx, Y(r.high)], width=1.1)
                    t, b = Y(max(r.open, r.close)), Y(min(r.open, r.close))
                    bh = max(t - b, 1.5)
                    # hollow rectangle
                    Line(rectangle=(cx - bw / 2, b, bw, bh), width=1.2)
                    # light fill so direction is still obvious
                    Color(col[0], col[1], col[2], 0.22)
                    Rectangle(pos=(cx - bw / 2, b), size=(bw, bh))

            # time axis: first, mid-real, last-real, last-forecast
            indices = [0, n_real // 2, n_real - 1]
            if n_fc:
                indices.append(n_total - 1)
            for i in sorted(set(indices)):
                if i < n_real:
                    ts = int(d.iloc[i]["t"])
                else:
                    ts = int(fc.iloc[i - n_real]["t"])
                dt = pd.to_datetime(ts, unit="ms", utc=True).tz_convert("Asia/Tehran")
                span_ms = (int(d.iloc[-1]["t"]) - int(d.iloc[0]["t"])) if n_real > 1 else 0
                label = dt.strftime("%Y-%m-%d" if span_ms > 7 * 86400000 else "%m-%d %H:%M")
                if i >= n_real:
                    label = "pred " + label
                lab = CoreLabel(text=label, font_size=sp(9), color=TEXT)
                lab_size = _chart_core_label_size(lab)
                xx = x0 + w * i / max(1, n_total - 1)
                Color(*PANEL)
                Rectangle(pos=(xx - lab_size[0] / 2 - dp(2), self.y + dp(1)),
                          size=(lab_size[0] + dp(4), lab_size[1] + dp(2)))
                Color(*TEXT)
                Rectangle(texture=lab.texture, pos=(xx - lab_size[0] / 2, self.y + dp(2)), size=lab_size)


CandleChart = Chart


class ProjectionChart(Widget):
    """Legacy thin sketch kept for compatibility; CANDLES tab now draws forecast on the main chart."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.price = self.projected = None
        self.side = 0
        self.bind(pos=self.redraw, size=self.redraw)

    def set_projection(self, price=None, projected=None, side=0):
        self.price, self.projected, self.side = price, projected, side
        self.redraw()

    def redraw(self, *a):
        self.canvas.clear()
        with self.canvas:
            Color(*PANEL)
            Rectangle(pos=self.pos, size=self.size)
            if self.price is None or self.projected is None:
                return
            pad = dp(12)
            x0, y0 = self.x + pad, self.y + pad
            w, h = max(1, self.width - 2 * pad), max(1, self.height - 2 * pad)
            col = GREEN if self.side > 0 else (RED if self.side < 0 else AMBER)
            Color(*col)
            mid = y0 + h * 0.5
            Line(points=[x0, mid, x0 + w * 0.56, mid], width=1.4)
            end_y = y0 + (h * 0.82 if self.projected > self.price else h * 0.18 if self.projected < self.price else h * 0.5)
            Line(points=[x0 + w * 0.56, mid, x0 + w, end_y], width=2)
            Color(1, 1, 1, 0.45)
            Line(points=[x0, mid, x0 + w, mid], width=1, dash_length=3, dash_offset=3)


class EquityChart(Widget):
    """Equity curve after each trade (dashed line = starting capital)."""
    eq = None

    def __init__(self, **kw):
        super().__init__(**kw)
        self.bind(pos=self.redraw, size=self.redraw)

    base = START_CAP

    def set_data(self, eq, base=None):
        self.base = float(base) if base else START_CAP
        if eq is not None:
            eq = list(eq)
            if len(eq) > 600:
                step = len(eq) // 600 + 1
                eq = eq[::step] + [eq[-1]]
        self.eq = eq
        self.height = dp(110) if (eq is not None and len(eq) > 1) else 0
        self.redraw()

    def redraw(self, *a):
        self.canvas.clear()
        with self.canvas:
            Color(*PANEL)
            Rectangle(pos=self.pos, size=self.size)
            e = self.eq
            if e is None or len(e) < 2:
                return
            pad = dp(8)
            x0, y0 = self.x + pad, self.y + pad
            w, h = self.width - 2 * pad, self.height - 2 * pad
            hi, lo = max(max(e), self.base), min(min(e), self.base)
            rng = (hi - lo) or 1.0
            Color(1, 1, 1, 0.3)
            by = y0 + (self.base - lo) / rng * h
            Line(points=[x0, by, x0 + w, by], width=1, dash_length=4, dash_offset=4)
            Color(*(GREEN if e[-1] >= self.base else RED))
            pts = []
            for i, v in enumerate(e):
                pts += [x0 + w * i / (len(e) - 1), y0 + (v - lo) / rng * h]
            Line(points=pts, width=1.5)


class FCell(Label):
    """Table cell with a green / yellow / red background."""
    def __init__(self, text="", col=None, fs=9.5, bold=False, **kw):
        super().__init__(text=text, font_size=sp(fs), color=TEXT, bold=bold, halign="center", valign="middle", **kw)
        self._col = col
        self.bind(size=self._on_size, pos=self._paint)
        self._paint()

    def _on_size(self, w, v):
        self.text_size = (max(1, v[0] - dp(2)), v[1])
        self._paint()

    def _paint(self, *a):
        self.canvas.before.clear()
        if self._col is None:
            return
        with self.canvas.before:
            Color(self._col[0], self._col[1], self._col[2], 0.42)
            RoundedRectangle(pos=(self.x + dp(1), self.y + dp(1)), size=(self.width - dp(2), self.height - dp(2)), radius=[dp(4)])


class TradeChart(Widget):
    """Live candles with the trade's ENTRY / STOP / TARGET / LIQUIDATION lines and the current mark price."""
    df = None
    levels = ()
    mark = None
    t_open = None

    def __init__(self, **kw):
        super().__init__(**kw)
        self.bind(pos=self.redraw, size=self.redraw)

    def set_data(self, df, levels=(), mark=None, t_open=None):
        self.df = None if df is None else df.tail(60).reset_index(drop=True)
        self.levels, self.mark, self.t_open = list(levels or ()), mark, t_open
        self.redraw()

    def _txt(self, text, x, y, color, fs=9, right=False):
        lab = CoreLabel(text=text, font_size=sp(fs), color=color)
        sz = _chart_core_label_size(lab)
        xx = x - sz[0] if right else x
        Color(*PANEL)
        Rectangle(pos=(xx - dp(1), y - dp(1)), size=(sz[0] + dp(2), sz[1] + dp(2)))
        Color(*color)
        Rectangle(texture=lab.texture, pos=(xx, y), size=sz)

    def redraw(self, *a):
        self.canvas.clear()
        with self.canvas:
            Color(*PANEL)
            Rectangle(pos=self.pos, size=self.size)
            d = self.df
            if d is None or len(d) < 2:
                self._txt("loading candles...", self.x + dp(10), self.y + self.height / 2, MUTED, 11)
                return
            left, right, bottom, top = dp(62), dp(8), dp(8), dp(10)
            x0, y0 = self.x + left, self.y + bottom
            w, h = max(1, self.width - left - right), max(1, self.height - bottom - top)
            hi, lo = float(d["high"].max()), float(d["low"].min())
            span = (hi - lo) or 1.0
            vals = [v for v in [self.mark] if v]
            for price, name, col, dash in self.levels:
                if name == "LIQ" and not (lo - 2 * span <= price <= hi + 2 * span):
                    continue                                   # liquidation far away: do not squash the candles
                vals.append(price)
            hi, lo = max([hi] + vals), min([lo] + vals)
            rng = (hi - lo) or 1.0
            hi, lo = hi + rng * 0.05, lo - rng * 0.05
            rng = hi - lo

            def Y(v):
                return y0 + (v - lo) / rng * h

            def ptxt(v):
                return f"{v:,.0f}" if abs(v) >= 10000 else (f"{v:,.2f}" if abs(v) >= 100 else (f"{v:.3f}" if abs(v) >= 1 else f"{v:.5f}"))

            for k in range(5):
                val = lo + rng * k / 4
                yy = y0 + h * k / 4
                Color(1, 1, 1, 0.08)
                Line(points=[x0, yy, x0 + w, yy], width=1)
                self._txt(ptxt(val), self.x + dp(4), yy - dp(5), TEXT, 9)
            n = len(d)
            step = w / n
            bw = max(step * 0.62, 1)
            for i, r in enumerate(d.itertuples()):
                cx = x0 + step * (i + 0.5)
                Color(*(GREEN if r.close >= r.open else RED))
                Line(points=[cx, Y(r.low), cx, Y(r.high)], width=1)
                t_, b_ = Y(max(r.open, r.close)), Y(min(r.open, r.close))
                Rectangle(pos=(cx - bw / 2, b_), size=(bw, max(t_ - b_, 1)))
            if self.t_open:
                ts = d["t"].values.astype("int64")
                idx = int(max(0, min(n - 1, (ts <= int(self.t_open)).sum() - 1)))
                if int(self.t_open) >= int(ts[0]):
                    cx = x0 + step * (idx + 0.5)
                    Color(1, 1, 1, 0.35)
                    Line(points=[cx, y0, cx, y0 + h], width=1, dash_length=3, dash_offset=3)
            for price, name, col, dash in self.levels:
                if not (lo <= price <= hi):
                    continue
                Color(*col)
                if dash:
                    Line(points=[x0, Y(price), x0 + w, Y(price)], width=1.1, dash_length=5, dash_offset=3)
                else:
                    Line(points=[x0, Y(price), x0 + w, Y(price)], width=1.4)
                self._txt(f"{name} {ptxt(price)}", x0 + w - dp(2), Y(price) + dp(1), col, 9, right=True)
            if self.mark and lo <= self.mark <= hi:
                Color(*BLUE)
                Line(points=[x0, Y(self.mark), x0 + w, Y(self.mark)], width=1.2)
                self._txt(f"NOW {ptxt(self.mark)}", x0 + dp(3), Y(self.mark) + dp(1), BLUE, 9)


class Card(Label):
    """History card with a coloured side bar (green long, red short)."""
    def __init__(self, accent=MUTED, **kw):
        super().__init__(**kw)
        self.accent = accent
        self.halign, self.valign = "left", "middle"
        self.bind(pos=self._draw, size=self._draw)

    def _draw(self, *a):
        self.text_size = (self.width - dp(24), self.height)
        self.canvas.before.clear()
        with self.canvas.before:
            Color(*PANEL)
            Rectangle(pos=self.pos, size=self.size)
            Color(*self.accent)
            Rectangle(pos=self.pos, size=(dp(4), self.height))


class LinkCard(ButtonBehavior, Card):
    """Card that can be tapped (used for X posts)."""


def mk_input(hint, **kw):
    return TextInput(hint_text=hint, multiline=False, write_tab=False, font_size=sp(13),
                     background_normal="", background_active="", background_color=PANEL,
                     foreground_color=TEXT, hint_text_color=MUTED, cursor_color=TEXT,
                     padding=[dp(10), dp(13)], **kw)


DEFAULT_X_USERS = "\n".join(["VitalikButerin", "cz_binance", "brian_armstrong", "aantonop", "DocumentingBTC", "BitcoinMagazine", "CoinDesk", "WuBlockchain", "DeItaone", "CryptoHayes", "SatoshiFlipper", "TheCryptoDog", "CryptoKaleo", "CryptoMichNL", "Pentosh1", "CryptoCapo_", "CryptoTony__", "AltcoinDailyio", "WatcherGuru", "glassnode"])

# ======================================================================
#  NEWS + SOCIAL SENTIMENT ENGINE (v19)
#  Free sources (no API key): RSS, CryptoCompare news, Reddit, public
#  Telegram channels, Fear&Greed.  Optional: X API.
#  Analysis is a weighted lexicon model (negation, hedging, intensity,
#  per-coin clause attribution). It is a heuristic, NOT a proven edge.
# ======================================================================
NEWS_MAX_AGE = 48 * 3600
NEWS_CAP = 250
NEWS_HALF_LIFE = 6 * 3600
NEWS_SHOWN = 60
SRC_W = {"news": 1.0, "cc": 1.0, "telegram": 0.8, "x": 0.8, "reddit": 0.6}
MAIN_COINS = [s.split("/")[0] for s in SYMBOLS]
SIG_TH = 0.25                       # |score| above this = BULLISH / BEARISH
_UA = {"User-Agent": "Mozilla/5.0 (CryptoMLLab/19)"}

DEFAULT_RSS = "\n".join([
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/feed",
    "https://cryptoslate.com/feed/",
    "https://u.today/rss",
    "https://www.newsbtc.com/feed/",
    "https://bitcoinist.com/feed/",
    "https://www.theblock.co/rss.xml",
])
DEFAULT_TG = "\n".join(["binance_announcements", "whale_alert_io"])


def news_defaults():
    return {"rss": DEFAULT_RSS, "tg": DEFAULT_TG, "cc": True, "reddit": True}


# ---------------------------- coin detection --------------------------
# (case-insensitive names, case-sensitive ambiguous tickers)
_COINS = {
    "BTC": (r"bitcoin|btc|xbt", ""),
    "ETH": (r"ethereum|ether|eth", ""),
    "BNB": (r"bnb|binance coin|bnb chain", ""),
    "SOL": (r"solana", "SOL"),
    "XRP": (r"xrp|ripple", ""),
    "DOGE": (r"dogecoin", ""),
    "ADA": (r"cardano", "ADA"),
    "TON": (r"toncoin", "TON"),
    "AVAX": (r"avalanche|avax", ""),
    "LINK": (r"chainlink", "LINK"),
    "TRX": (r"tron|trx", ""),
    "DOT": (r"polkadot", "DOT"),
    "LTC": (r"litecoin|ltc", ""),
    "SHIB": (r"shiba inu|shib", ""),
}
_COIN_RE = {}
for _c, (_names, _strict) in _COINS.items():
    _cash = _c.lower()
    _p = r"(?<![A-Za-z0-9$])(?:%s)(?![A-Za-z0-9])" % _names
    _cp = re.compile(_p, re.I)
    _sp = re.compile(r"(?<![A-Za-z0-9$])(?:%s)(?![A-Za-z0-9])" % _strict) if _strict else None
    _kp = re.compile(r"\$" + _cash + r"(?![A-Za-z0-9])", re.I)
    _COIN_RE[_c] = (_cp, _sp, _kp)
_MKT_RE = re.compile(r"crypto(?:currenc\w*)?|altcoins?|digital assets?|stablecoins?|\bdefi\b", re.I)
_PRICE_RE = re.compile(r"\bprice|market cap|trading|\betf\b|liquidat|resistance|rally|volume|\bath\b", re.I)


def find_coins(text):
    """Coin codes in order of first appearance."""
    found = []
    for c, (cp, sp_, kp) in _COIN_RE.items():
        pos = []
        for rx in (cp, sp_, kp):
            if rx is not None:
                m = rx.search(text)
                if m:
                    pos.append(m.start())
        if pos:
            found.append((min(pos), c))
    return [c for _, c in sorted(found)]


# ---------------------------- lexicon ---------------------------------
def _mk(d):
    out = {}
    for words, v in d:
        for w in words.split():
            out[w] = v
    return out


LEX1 = _mk([
    # bullish
    ("soar", 3), ("surge rally jump pump boom moon", 2), ("breakout", 2.5), ("ath", 3), ("bullish", 2),
    ("bull climb upgrade approval approve adoption inflow accumulate accumulation rebound recover recovery "
     "outperform uptrend boost bounce reclaim surpass optimism optimistic dovish", 1.5),
    ("rise rose gain higher buy bought milestone partnership strong stronger strength positive win easing "
     "stimulus exceed", 1), ("record", 0.8), ("launch integrate", 0.4),
    # bearish
    ("crash plunge plummet collapse bankrupt bankruptcy insolvent insolvency hack stolen theft breach", -3),
    ("tumble selloff exploit fraud ban crackdown panic capitulation depeg", -2.5),
    ("slump dump liquidation liquidate scam lawsuit sue bearish sink shutdown", -2),
    ("drop correction downtrend outflow fear slide hawkish tariff sanction probe investigation downgrade "
     "pessimism fud halt suspend freeze layoffs reject", -1.5),
    ("fall fell decline loss weakness negative panic bear", -1.2),
    ("delay warn warning slip lose weak lower sell selling uncertainty concern", -1),
    ("sold", -0.8), ("risk", -0.4),
])
PHRASES = {
    "all time high": 3, "record high": 3, "all time low": -3, "record low": -3,
    "rate cut": 1.5, "rate cuts": 1.5, "rate hike": -1.5, "rate hikes": -1.5,
    "etf approval": 3, "etf approved": 3, "etf inflow": 2.5, "etf inflows": 2.5,
    "etf outflow": -2.5, "etf outflows": -2.5, "short squeeze": 2, "long squeeze": -2,
    "rug pull": -3, "sell off": -2.5, "break out": 2, "break down": -2, "bull run": 2.5,
    "bear market": -2, "bull market": 2, "strategic reserve": 2.5, "go to zero": -3,
    "mass adoption": 2, "sec sues": -2.5, "sec charges": -2.5, "sec lawsuit": -2.5,
    "sec approves": 2.5, "buy the dip": 1, "double top": -1.5, "death cross": -2,
    "golden cross": 2, "margin call": -2, "wiped out": -2.5, "wipes out": -2.5,
}
NEGATORS = {"not", "no", "never", "without", "fails", "failed", "fail", "unlikely", "wont", "won't",
            "isn't", "isnt", "doesn't", "didn't", "cannot", "can't", "cant", "hardly",
            "avoid", "avoids", "avoided", "averts", "averted", "avert"}
HEDGES = {"may", "might", "could", "maybe", "rumor", "rumour", "rumored", "reportedly",
          "speculation", "potential", "possible", "expected", "predicts", "prediction", "if"}
INTENS = {"sharply": 1.3, "massive": 1.3, "huge": 1.3, "steep": 1.3, "strongly": 1.3,
          "heavily": 1.3, "significant": 1.2, "significantly": 1.2, "extreme": 1.3}
_TOK = re.compile(r"[a-z0-9']+")
_CLAUSE = re.compile(r"(;|\bbut\b|\bwhile\b|\bwhereas\b|\bas\b|\bhowever\b|\bdespite\b|\balthough\b)", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+| \| ")


def _lex(tok):
    v = LEX1.get(tok)
    if v is not None:
        return v
    if len(tok) < 5:
        return None
    for suf, rep in (("ies", "y"), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""), ("s", ""), ("d", "")):
        if tok.endswith(suf) and len(tok) > len(suf) + 2:
            st = tok[:-len(suf)] + rep
            v = LEX1.get(st)
            if v is None and len(st) > 2 and st[-1] == st[-2]:
                v = LEX1.get(st[:-1])
            if v is not None:
                return v
    return None


def _score_clause(text):
    """-> (score, [(abs, word, signed), ...])"""
    toks = _TOK.findall(text.lower().replace("-", " "))
    n, i = len(toks), 0
    score, hits = 0.0, []
    neg = 0
    boost, boost_left = 1.0, 0
    hedge = False
    while i < n:
        t = toks[i]
        if t in HEDGES:
            hedge = True
        if t in NEGATORS:
            neg, i = 3, i + 1
            continue
        if t in INTENS:
            boost, boost_left = INTENS[t], 2
            i += 1
            continue
        v, used, word = None, 1, t
        for k in (3, 2):
            if i + k <= n:
                ph = " ".join(toks[i:i + k])
                if ph in PHRASES:
                    v, used, word = PHRASES[ph], k, ph
                    break
        if v is None:
            v = _lex(t)
        if v is not None:
            if neg > 0:
                v = -0.7 * v
            if boost_left > 0:
                v *= boost
            score += v
            hits.append((abs(v), word, v))
        neg = max(0, neg - used)
        boost_left = max(0, boost_left - used)
        i += used
    if not score:
        return 0.0, hits
    score = max(-6.0, min(6.0, score))
    if hedge:
        score *= 0.6
    s = text.strip()
    if s.endswith("?") or toks[:1] == ["will"]:
        score *= 0.5
    pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s?%", text) if float(x) <= 100]
    if pcts:
        score *= 1 + min(1.0, max(pcts) / 15.0)
    return score, hits


def analyze_item(it):
    """Per-coin signal for one news item / post.
    -> {"coins": {COIN: {"s": -1..1, "why": [words]}}, "raw": float, "relevant": bool}"""
    title = it.get("title") or ""
    body = (it.get("body") or "")[:700]
    full = title + " " + body
    title_coins = find_coins(title)
    default = title_coins or find_coins(full)
    if not default and _MKT_RE.search(full):
        default = ["MARKET"]
    segs = [(title, 1.5)]
    tl = title.lower().strip()
    for s in _SENT.split(body)[:6]:
        sl = s.lower().strip()
        if len(sl) < 8 or (tl and (sl in tl or tl[:40] in sl)):
            continue
        segs.append((s, 1.0))
    raw_by, why, total = {}, {}, 0.0
    for text, w in segs:
        parts = _CLAUSE.split(text)
        mod, k = 1.0, 0
        while k < len(parts):
            clause = parts[k]
            sc, hits = _score_clause(clause)
            if sc:
                coins = find_coins(clause) or default
                total += w * mod * sc
                for c in coins:
                    raw_by[c] = raw_by.get(c, 0.0) + w * mod * sc
                    why.setdefault(c, []).extend(hits)
            if k + 1 < len(parts):
                mk = parts[k + 1].lower()
                mod = 0.3 if mk in ("despite", "although") else 1.0
            k += 2
    coins = {}
    for c in default + [c for c in raw_by if c not in default]:
        raw = raw_by.get(c, 0.0)
        if raw == 0.0 and c not in title_coins:
            continue
        seen, words = set(), []
        for _, wd, _v in sorted(why.get(c, []), key=lambda x: -x[0]):
            if wd not in seen:
                seen.add(wd)
                words.append(wd)
        coins[c] = {"s": math.tanh(raw / 3.0), "why": words[:3]}
    relevant = bool(coins) and (any(abs(d["s"]) >= 0.05 for d in coins.values()) or bool(_PRICE_RE.search(full)))
    return {"coins": coins, "raw": total, "relevant": relevant}


def sentiment_label(text):
    """Backward-compatible Positive / Negative / Neutral label."""
    v = analyze_item({"title": text or "", "body": ""})["raw"]
    return "Positive" if v > 0.5 else "Negative" if v < -0.5 else "Neutral"


def sig_label(s, th=SIG_TH):
    return "BULLISH" if s >= th else "BEARISH" if s <= -th else "NEUTRAL"


def aggregate_signals(pairs, now=None):
    """pairs = [(item, analysis)] -> {coin: dict(score, n, bull, bear)}; recent + trusted sources count more,
    and the score is shrunk toward 0 when there is little evidence."""
    now = now or time.time()
    acc = {}
    for it, an in pairs:
        if not an["relevant"]:
            continue
        age = max(0.0, now - it.get("ts", now))
        w = SRC_W.get(it.get("kind"), 0.7) * (0.5 ** (age / NEWS_HALF_LIFE))
        for c, d in an["coins"].items():
            a = acc.setdefault(c, [0.0, 0.0, 0, 0, 0])
            a[0] += w * d["s"]
            a[1] += w
            a[2] += 1
            a[3] += d["s"] >= SIG_TH
            a[4] += d["s"] <= -SIG_TH
    return {c: dict(score=a[0] / (a[1] + 1.0), n=a[2], bull=a[3], bear=a[4]) for c, a in acc.items()}


# ---------------------------- fetching --------------------------------
def _clean(t):
    t = re.sub(r"<(script|style).*?</\1>", " ", t or "", flags=re.S | re.I)
    t = re.sub(r"<br\s*/?>", " ", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", _html.unescape(t)).strip()


def _parse_ts(s):
    if not s:
        return None
    s = str(s).strip()
    try:
        d = email.utils.parsedate_to_datetime(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except Exception:
        pass
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except Exception:
        return None


def _mk_item(kind, src, title, body, url, ts):
    title = _clean(title)
    key = (url or title).encode("utf-8", "ignore")
    return {"id": hashlib.md5(key).hexdigest()[:12], "kind": kind, "src": src, "title": title[:300],
            "body": _clean(body)[:500], "url": url or "", "ts": float(ts or time.time())}


def parse_feed(xml_bytes, src):
    root = ET.fromstring(xml_bytes)
    out = []
    for node in root.iter():
        if node.tag.split("}")[-1] not in ("item", "entry"):
            continue
        d = {}
        for c in node:
            d[c.tag.split("}")[-1]] = c
        title = d["title"].text if "title" in d else ""
        body = ""
        for k in ("encoded", "description", "summary", "content"):
            if k in d and d[k].text:
                body = d[k].text
                break
        link = ""
        if "link" in d:
            link = (d["link"].text or d["link"].get("href") or "").strip()
        ts = None
        for k in ("pubDate", "published", "updated", "date"):
            if k in d:
                ts = _parse_ts(d[k].text)
                if ts:
                    break
        if title:
            out.append(_mk_item("news", src, title, body, link, ts))
    return out[:40]


def fetch_rss(url):
    r = requests.get(url, headers=_UA, timeout=12)
    r.raise_for_status()
    return parse_feed(r.content, urllib.parse.urlparse(url).netloc.replace("www.", ""))


def fetch_cryptocompare():
    r = requests.get("https://min-api.cryptocompare.com/data/v2/news/?lang=EN", headers=_UA, timeout=12)
    r.raise_for_status()
    data = r.json().get("Data") or []
    if not isinstance(data, list):
        return []
    return [_mk_item("cc", (d.get("source_info") or {}).get("name") or d.get("source") or "cryptocompare",
                     d.get("title", ""), d.get("body", ""), d.get("url", ""), d.get("published_on"))
            for d in data[:50] if d.get("title")]


def fetch_reddit():
    subs = "CryptoCurrency+Bitcoin+ethereum+CryptoMarkets"
    r = requests.get(f"https://www.reddit.com/r/{subs}/hot.json?limit=40&raw_json=1", headers=_UA, timeout=12)
    r.raise_for_status()
    out = []
    for ch in r.json()["data"]["children"]:
        d = ch["data"]
        if d.get("stickied") or d.get("score", 0) < 10:
            continue
        out.append(_mk_item("reddit", "r/" + d.get("subreddit", "reddit"), d.get("title", ""),
                            d.get("selftext", "")[:400], "https://www.reddit.com" + d.get("permalink", ""),
                            d.get("created_utc")))
    return out


def fetch_telegram(channel):
    r = requests.get("https://t.me/s/" + urllib.parse.quote(channel), headers=_UA, timeout=12)
    r.raise_for_status()
    out = []
    for blk in r.text.split("tgme_widget_message_wrap")[1:]:
        post = re.search(r'data-post="([^"]+)"', blk)
        txt = re.search(r'tgme_widget_message_text[^>]*>(.*?)</div>', blk, re.S)
        tm = re.search(r'<time[^>]*datetime="([^"]+)"', blk)
        if not txt:
            continue
        text = _clean(txt.group(1))
        if len(text) < 20:
            continue
        out.append(_mk_item("telegram", "tg/" + channel, text[:300], text[300:700],
                            "https://t.me/" + post.group(1) if post else "", _parse_ts(tm.group(1)) if tm else None))
    return out[-15:]


def fetch_x_items(token, users):
    out = []
    for p in fetch_x_posts(token, users):
        if p.get("error") or not p.get("text"):
            continue
        out.append(_mk_item("x", "@" + p["username"], p["text"], "", p.get("url", ""), _parse_ts(p.get("created_at"))))
    return out


def fetch_fng():
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", headers=_UA, timeout=10)
        d = r.json()["data"][0]
        return f"Fear&Greed {d['value']} ({d['value_classification']})"
    except Exception:
        return ""


def fetch_news_all(cfg, x_token="", x_users=()):
    jobs = []
    for u in [x.strip() for x in str(cfg.get("rss", "")).splitlines() if x.strip().startswith("http")][:20]:
        jobs.append((urllib.parse.urlparse(u).netloc.replace("www.", ""), lambda u=u: fetch_rss(u)))
    if cfg.get("cc"):
        jobs.append(("cryptocompare", fetch_cryptocompare))
    if cfg.get("reddit"):
        jobs.append(("reddit", fetch_reddit))
    for ch in [x.strip().lstrip("@") for x in str(cfg.get("tg", "")).splitlines() if x.strip()][:10]:
        jobs.append(("tg/" + ch, lambda ch=ch: fetch_telegram(ch)))
    if x_token and x_users:
        jobs.append(("X", lambda: fetch_x_items(x_token, list(x_users))))
    items, errs, ok = [], [], 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [(lab, ex.submit(fn)) for lab, fn in jobs]
        for lab, f in futs:
            try:
                items += f.result(timeout=60)
                ok += 1
            except Exception as e:
                errs.append(f"{lab}: {type(e).__name__}")
    return items, ok, len(jobs), errs


def _title_set(it):
    return set(w for w in re.findall(r"[a-z0-9]+", (it.get("title") or "").lower()) if len(w) > 3)


def merge_news(old, new, now=None):
    now = now or time.time()
    pool = sorted([i for i in list(old) + list(new) if isinstance(i, dict) and i.get("title")],
                  key=lambda i: i.get("ts", 0))
    ids, kept, sets = set(), [], []
    for it in pool:
        if it["id"] in ids or now - it.get("ts", 0) > NEWS_MAX_AGE:
            continue
        ts = _title_set(it)
        if len(ts) >= 4 and any(len(ts & o) / len(ts | o) >= 0.7 for o in sets if len(o) >= 4):
            continue
        ids.add(it["id"])
        kept.append(it)
        sets.append(ts)
    kept.sort(key=lambda i: -i.get("ts", 0))
    return kept[:NEWS_CAP]


def ago(ts):
    d = max(0, time.time() - ts)
    if d < 3600:
        return f"{int(d // 60)}m ago"
    if d < 86400:
        return f"{int(d // 3600)}h ago"
    return f"{int(d // 86400)}d ago"


def _hex(c):
    return "%02x%02x%02x" % tuple(int(v * 255) for v in c[:3])


def sig_color(s):
    return GREEN if s >= SIG_TH else RED if s <= -SIG_TH else MUTED


class NewsCard(ButtonBehavior, BoxLayout):
    """Tappable news card: meta line, title, then one signal line per coin (auto height)."""
    def __init__(self, accent=MUTED, meta="", title="", sig="", **kw):
        super().__init__(orientation="vertical", size_hint_y=None, padding=[dp(14), dp(7), dp(8), dp(7)],
                         spacing=dp(3), **kw)
        self.accent = accent
        self.bind(pos=self._draw, size=self._draw, minimum_height=self.setter("height"))
        for text, fs, col, mk, bd in ((meta, 10.5, MUTED, False, False), (title, 12.5, TEXT, False, True),
                                      (sig, 11.5, TEXT, True, False)):
            if not text:
                continue
            lb = Label(text=text, font_size=sp(fs), color=col, markup=mk, bold=bd, halign="left",
                       valign="top", size_hint_y=None)
            lb.bind(width=lambda w, v: setattr(w, "text_size", (v, None)))
            lb.bind(texture_size=lambda w, s: setattr(w, "height", s[1]))
            self.add_widget(lb)

    def _draw(self, *a):
        self.canvas.before.clear()
        with self.canvas.before:
            Color(*PANEL)
            Rectangle(pos=self.pos, size=self.size)
            Color(*self.accent)
            Rectangle(pos=self.pos, size=(dp(4), self.height))


class Badge(ButtonBehavior, Label):
    """Coin summary tile; tap to filter the feed by that coin."""
    def __init__(self, accent=MUTED, selected=False, **kw):
        kw.setdefault("color", TEXT)
        super().__init__(**kw)
        self.accent, self.selected = accent, selected
        self.halign, self.valign = "center", "middle"
        self.bind(pos=self._draw, size=self._draw)

    def paint(self, accent, selected):
        self.accent, self.selected = accent, selected
        self._draw()

    def _draw(self, *a):
        self.text_size = self.size
        self.canvas.before.clear()
        with self.canvas.before:
            Color(*PANEL)
            Rectangle(pos=self.pos, size=self.size)
            Color(*self.accent)
            Rectangle(pos=self.pos, size=(self.width, dp(4)))
            if self.selected:
                Color(*BLUE)
                Line(rectangle=(self.x, self.y, self.width, self.height), width=1.5)


def x_api_get(url, token):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token, "User-Agent": "CryptoMLLab/19"})
    with urllib.request.urlopen(req, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))

def fetch_x_posts(token, usernames):
    """Use only official X API v2 endpoints; one latest-post lookup per account."""
    results = []
    for username in usernames[:20]:
        username = username.strip().lstrip("@").strip()
        if not username:
            continue
        try:
            q = urllib.parse.urlencode({"user.fields": "name,username", "max_results": "1"})
            user_data = x_api_get("https://api.x.com/2/users/by/username/" + urllib.parse.quote(username) + "?" + q, token)
            user = user_data.get("data") or {}
            if not user.get("id"):
                results.append({"username": username, "error": "Account not found or API access was denied."})
                continue
            q = urllib.parse.urlencode({"max_results": "5", "tweet.fields": "created_at,entities"})
            posts = x_api_get("https://api.x.com/2/users/" + urllib.parse.quote(str(user["id"])) + "/tweets?" + q, token)
            post = next((p for p in posts.get("data", []) if not p.get("referenced_tweets")), None)
            if not post:
                results.append({"username": username, "error": "No recent public post was found."})
                continue
            text = post.get("text", "")
            entities = post.get("entities", {})
            symbols = sorted(set(x.get("tag", "").upper() for x in entities.get("cashtags", []) if x.get("tag")))
            results.append({"username": username, "name": user.get("name", username), "text": text,
                            "created_at": post.get("created_at"), "symbols": symbols,
                            "sentiment": sentiment_label(text), "url": "https://x.com/" + username + "/status/" + str(post["id"])})
        except Exception as e:
            results.append({"username": username, "error": f"{type(e).__name__}: {str(e)[:180]}"})
        time.sleep(0.15)
    return results


# ======================================================================
#  PAPER FUTURES TRADING ENGINE (v21)
#  Simulated USDT-M perpetual futures account, isolated margin.
#  Positions are managed with real 1-minute candles (stop checked before target,
#  gap fills, stop slippage, taker/maker fees, 8-hour funding, liquidation).
#  No real orders are ever sent.
# ======================================================================
FUND_MS = 8 * 3600 * 1000
PAPER_CAP_CLOSED = 400
PAPER_CAP_THOUGHTS = 200
SENS_ORDER = ["very_strict", "strict", "normal", "relaxed", "loose"]
SENS_LEVELS = {            # top_x multiplies the "top X% most confident bars" share; the rest loosen/tighten the other filters
    "very_strict": dict(label="VERY STRICT", top_x=0.5, ev_margin=0.04, tp_cost_x=2.0, reg_lo=0.15, reg_hi=0.93),
    "strict":      dict(label="STRICT",      top_x=0.75, ev_margin=0.03, tp_cost_x=1.75, reg_lo=0.10, reg_hi=0.95),
    "normal":      dict(label="NORMAL",      top_x=1.0, ev_margin=0.02, tp_cost_x=1.5, reg_lo=0.08, reg_hi=0.97),
    "relaxed":     dict(label="RELAXED",     top_x=1.6, ev_margin=0.01, tp_cost_x=1.25, reg_lo=0.04, reg_hi=0.985),
    "loose":       dict(label="LOOSE",       top_x=2.5, ev_margin=0.0, tp_cost_x=1.0, reg_lo=0.0, reg_hi=1.0)}


def paper_profile(key, sens):
    """Risk profile with the chosen filter sensitivity applied (NORMAL = the original v21 behaviour)."""
    lv = SENS_LEVELS.get(sens) or SENS_LEVELS["normal"]
    p = dict(PROFILES[key])
    p["top"] = min(0.5, p["top"] * lv["top_x"])
    for k in ("ev_margin", "tp_cost_x", "reg_lo", "reg_hi"):
        p[k] = lv[k]
    return p


def sens_text(sens):
    lv = SENS_LEVELS.get(sens) or SENS_LEVELS["normal"]
    return (f"top-confidence share x{lv['top_x']:g} | win-chance margin +{lv['ev_margin'] * 100:.0f}pt | "
            f"target >= {lv['tp_cost_x']:g}x costs | volatility {lv['reg_lo'] * 100:.0f}-{lv['reg_hi'] * 100:.1f}%")
TF_MIN_TRADES = 12         # AUTO mode pauses a timeframe after this many closed trades if it is clearly losing
TP_BUF = 0.0002            # a take-profit limit order only fills when price trades 0.02% THROUGH it

PAPER_DEFAULTS = dict(
    leverage=5.0, start_balance=1000.0,
    taker_fee=0.05, maker_fee=0.02,           # percent (Binance USDT-M regular tier)
    slip_bps=3.0, stop_slip_mult=2.0,         # market-order slippage in bps; stops slip this many times more
    mmr=0.5,                                  # maintenance margin, percent of notional
    funding_default=0.01,                     # percent per 8h, used only when real funding data is missing
    max_open=3, max_trades_day=20, daily_loss=5.0, max_dd=20.0,
    size_mode="risk", margin_pct=10.0, min_notional=5.0,
    tf="auto", risk="mid", notify=False, sens="normal",
    auto_tfs=["15m", "30m", "1h", "4h"],      # timeframes the AUTO mode may choose from
    be_at=1.0, trail_r=1.0, max_hold_x=3.0)   # breakeven trigger (R), trailing distance (R), max hold x horizon

PAPER_LIMITS = {
    "leverage": (1, 125), "start_balance": (10, 1e7), "taker_fee": (0, 0.5), "maker_fee": (-0.05, 0.5),
    "slip_bps": (0, 100), "stop_slip_mult": (1, 10), "mmr": (0.1, 5), "funding_default": (-0.3, 0.3),
    "max_open": (1, 20), "max_trades_day": (1, 500), "daily_loss": (0.5, 100), "max_dd": (1, 100),
    "margin_pct": (1, 100), "be_at": (0, 5), "trail_r": (0, 5), "max_hold_x": (1, 10)}

PAPER_FIELDS = [
    ("leverage", "Leverage (x, isolated margin)"),
    ("start_balance", "Start balance USDT (applies on RESET)"),
    ("taker_fee", "Taker fee % (market entry, stop, time exit)"),
    ("maker_fee", "Maker fee % (take-profit limit)"),
    ("slip_bps", "Slippage bps per market fill"),
    ("stop_slip_mult", "Stop slippage multiplier"),
    ("mmr", "Maintenance margin % (liquidation)"),
    ("funding_default", "Default funding % per 8h (no data)"),
    ("max_open", "Max open positions"),
    ("max_trades_day", "Max new trades per UTC day"),
    ("daily_loss", "Daily loss limit % (pauses entries)"),
    ("max_dd", "Max drawdown % (pauses until RESUME)"),
    ("margin_pct", "Margin % of equity (margin sizing only)"),
    ("be_at", "Move stop to breakeven after +R (0 = off)"),
    ("trail_r", "Trailing stop distance in R (0 = breakeven only)"),
    ("max_hold_x", "Max hold x horizon while in profit (1 = no extension)"),
]


def utc_hm(ms):
    return time.strftime("%m-%d %H:%M", time.gmtime(float(ms) / 1000))


def paper_liq_price(entry, side, lev, mmr):
    """Isolated-margin liquidation price (fees ignored)."""
    return entry * (1 - side * (1.0 / lev - mmr))


def _funding_at(df, ft, cfg):
    """Funding rate that applies at funding timestamp ft (ms): real data when available, else the default."""
    try:
        if df is not None and len(df):
            ts = df["t"].values.astype("int64")
            i = int(np.searchsorted(ts, ft + 60000, side="right")) - 1
            if i >= 0 and abs(int(ts[i]) - ft) < 300000:
                return float(df["rate"].values[i])
    except Exception:
        pass
    return cfg["funding_default"] / 100.0


def paper_close_calc(pos, px, reason, fee_rate, t_close):
    d, q = pos["side"], pos["qty"]
    gross = d * q * (px - pos["entry"])
    if reason == "LIQUIDATION":
        exit_fee = 0.0
        realized = -pos["margin"]                 # isolated margin: the whole margin is lost, nothing more
    else:
        exit_fee = q * px * fee_rate
        realized = max(-pos["margin"], gross - exit_fee - pos["funding"])
    return {"reason": reason, "px": px, "gross": gross, "exit_fee": exit_fee, "realized": realized,
            "t_close": int(t_close)}


def paper_step(pos, bars, cfg, fund_df=None):
    """Advance one position through CLOSED 1-minute bars [t, o, h, l, c, ...]. Returns a close result or None.
    Order inside a bar: funding -> liquidation / stop (worst case first) -> take-profit -> time exit."""
    d = pos["side"]
    slip = cfg["slip_bps"] / 1e4
    sslip = slip * cfg["stop_slip_mult"]
    taker, maker = cfg["taker_fee"] / 100.0, cfg["maker_fee"] / 100.0
    liq, sl, tp = pos["liq"], pos["sl"], pos["tp"]
    for b in bars:
        t, o, h, l, c = int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])
        if t < pos["next_t"]:
            continue
        sl = pos["sl"]                      # the stop can move (breakeven / trailing)
        tc = t + 60000
        for k in range(int(pos["fund_t"]) // FUND_MS + 1, tc // FUND_MS + 1):
            pos["funding"] += d * pos["qty"] * c * _funding_at(fund_df, k * FUND_MS, cfg)
        pos["fund_t"], pos["next_t"], pos["mark"] = tc, tc, c
        if d == 1:
            hit_liq, hit_sl, hit_tp = l <= liq, l <= sl, h >= tp * (1 + TP_BUF)
        else:
            hit_liq, hit_sl, hit_tp = h >= liq, h >= sl, l <= tp * (1 - TP_BUF)
        reason = px = None
        fee_rate = taker
        if hit_liq or hit_sl:
            liq_first = hit_liq and (not hit_sl or (liq >= sl if d == 1 else liq <= sl))
            if liq_first:
                reason, px = "LIQUIDATION", liq
            else:
                base = min(sl, o) if d == 1 else max(sl, o)          # gap through the stop fills at the open
                px = base * (1 - d * sslip)
                reason = "STOP"
                if (d == 1 and px <= liq) or (d == -1 and px >= liq):
                    reason, px = "LIQUIDATION", liq
        elif hit_tp:
            reason, px, fee_rate = "TARGET", tp, maker
        elif tc >= pos["exit_ms"]:
            exit0 = pos.get("exit0", pos["exit_ms"])
            hard = pos["t_open"] + max(1.0, float(cfg.get("max_hold_x", 1) or 1)) * (exit0 - pos["t_open"])
            if pos.get("trail_on") and d * (c - pos["entry"]) > 0 and tc < hard:
                if not pos.get("ext_noted"):
                    pos["ext_noted"] = True
                    pos.setdefault("ev", []).append(
                        "time exit postponed: trade is in profit and the trailing stop protects it")
            else:
                reason, px = "TIME", c * (1 - d * slip)
        if reason:
            return paper_close_calc(pos, px, reason, fee_rate, tc)
        _manage_profit(pos, h, l, cfg)
    return None


def _manage_profit(pos, h, l, cfg):
    """After a bar: once the trade has run be_at x R in our favour, lock breakeven (+costs) and trail behind the best price."""
    be_at = float(cfg.get("be_at", 0) or 0)
    trail_r = float(cfg.get("trail_r", 0) or 0)
    if be_at <= 0:
        return
    d = pos["side"]
    rd = pos.get("r_dist") or abs(pos["entry"] - pos["sl"])
    pos["r_dist"] = rd
    if rd <= 0:
        return
    best = pos.get("best", pos["entry"])
    best = max(best, h) if d == 1 else min(best, l)
    pos["best"] = best
    gain_r = d * (best - pos["entry"]) / rd
    if gain_r < be_at:
        return
    off = 2 * cfg["taker_fee"] / 100.0 + 2 * cfg["slip_bps"] / 1e4
    new_sl = pos["entry"] * (1 + d * off)
    if trail_r > 0:
        tr = best - d * trail_r * rd
        new_sl = max(new_sl, tr) if d == 1 else min(new_sl, tr)
    if (d == 1 and new_sl >= pos["tp"]) or (d == -1 and new_sl <= pos["tp"]):
        return
    if (new_sl > pos["sl"]) if d == 1 else (new_sl < pos["sl"]):
        first = not pos.get("trail_on")
        moved = abs(new_sl - pos.get("sl_noted", pos["sl"])) / rd
        pos["sl"], pos["trail_on"] = new_sl, True
        if first or moved >= 0.5:
            pos["sl_noted"] = new_sl
            pos.setdefault("ev", []).append(
                f"best move so far +{gain_r:.2f}R: stop moved to {fmt_price(new_sl)} (profit is protected)")


def paper_edge(r, p, mode, cfg):
    """Expected value of a signal in percent of price, using the calibrated win chance.
    EV = P*TP - (1-P)*SL - cost.  score = EV / sqrt(hold hours): profit per trade, mildly favouring faster trades."""
    try:
        d = int(r.get("side") or 0) or (1 if float(r["p_up"]) >= float(r["p_dn"]) else -1)
        pw = float(r["p_up"] if d == 1 else r["p_dn"])
        tp_pct = float(r["move"])
        sl_pct = tp_pct * p["sl"] / p["tp"]
        cost = 2 * cfg["taker_fee"] + 2 * cfg["slip_bps"] / 100.0
        ev = pw * tp_pct - (1 - pw) * sl_pct - cost
        hold_h = TF_MIN[mode["tf"]] * mode["hz"] / 60.0
        return {"side": d, "pw": pw, "tp": tp_pct, "sl": sl_pct, "cost": cost, "ev": ev,
                "ev_r": ev / sl_pct if sl_pct > 0 else 0.0, "hold_h": hold_h,
                "be_p": (sl_pct + cost) / (tp_pct + sl_pct), "score": ev / math.sqrt(max(hold_h, 1e-6))}
    except Exception:
        return None


def paper_edge_lines(e):
    q = 1 - e["pw"]
    return [f"P(win) calibrated {e['pw'] * 100:.1f}%   break-even {e['be_p'] * 100:.1f}%",
            f"  break-even = (SL + cost) / (TP + SL) = ({e['sl']:.2f} + {e['cost']:.2f}) / ({e['tp']:.2f} + {e['sl']:.2f})",
            f"EV = P*TP - (1-P)*SL - cost = {e['pw']:.3f}*{e['tp']:.2f} - {q:.3f}*{e['sl']:.2f} - {e['cost']:.2f}"
            f" = {e['ev']:+.3f}%  ({e['ev_r']:+.2f}R)",
            f"hold {e['hold_h']:.2f}h  ->  score = EV / sqrt(hold) = {e['score']:+.3f}"]


def paper_tf_stats(closed):
    out = {}
    for c in closed:
        o = out.setdefault(c["tf"], {"n": 0, "w": 0, "net": 0.0, "gw": 0.0, "gl": 0.0})
        o["n"] += 1
        o["net"] += c["net"]
        if c["net"] > 0:
            o["w"] += 1
            o["gw"] += c["net"]
        else:
            o["gl"] += abs(c["net"])
    return out


def paper_tf_blocked(closed, tf):
    o = paper_tf_stats(closed).get(tf)
    if not o or o["n"] < TF_MIN_TRADES:
        return False
    pf = o["gw"] / o["gl"] if o["gl"] > 0 else 9.9
    return o["net"] < 0 and pf < 0.9


def paper_fetch_bars(sym, start_ms):
    """Closed 1-minute candles from start_ms on (max ~6000 per call; the rest is fetched next cycle)."""
    rows, start = [], int(start_ms)
    for _ in range(6):
        b = _klines(sym, "1m", start, 1000)
        if not b:
            break
        rows += _to_rows(b)
        start = b[-1][0] + 1
        if len(b) < 1000:
            break
    now = int(time.time() * 1000)
    return [r for r in rows if r[0] + 60000 <= now]


def paper_fetch_price(sym):
    last = None
    for base in BASE_URLS:
        try:
            r = requests.get(base + "/api/v3/ticker/price", params={"symbol": sym.replace("/", "")}, timeout=8)
            r.raise_for_status()
            return float(r.json()["price"])
        except Exception as e:
            last = e
    raise last


def _new_totals():
    return {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0, "fees": 0.0, "funding": 0.0, "max_dd": 0.0}


class PaperAccount:
    FILE = "paper_state.json"

    def __init__(self):
        self.lock = threading.RLock()
        st = load_json(self.FILE, {})
        if not isinstance(st, dict):
            st = {}
        self.cfg = dict(PAPER_DEFAULTS)
        self.cfg.update({k: v for k, v in (st.get("cfg") or {}).items() if k in PAPER_DEFAULTS})
        self.start = float(st.get("start", self.cfg["start_balance"]))
        self.wallet = float(st.get("wallet", self.start))
        self.positions = list(st.get("positions") or [])
        self.closed = list(st.get("closed") or [])[-PAPER_CAP_CLOSED:]
        self.eq_curve = list(st.get("eq_curve") or [self.wallet])
        self.peak = float(st.get("peak", self.wallet))
        self.halt = st.get("halt")
        self.day = st.get("day") or {"date": "", "start_eq": self.wallet, "trades": 0}
        self.auto = bool(st.get("auto", False))
        self.scanned = dict(st.get("scanned") or {})
        self.log = list(st.get("log") or [])[-60:]
        self.next_id = int(st.get("next_id", 1))
        self.tot = _new_totals()
        self.tot.update(st.get("tot") or {})
        self.thoughts = list(st.get("thoughts") or [])[-PAPER_CAP_THOUGHTS:]
        self.cands = list(st.get("cands") or [])[:10]
        self.fstate = dict(st.get("fstate") or {})

    # ---------------- persistence / helpers ----------------
    def save(self):
        with self.lock:
            save_json(self.FILE, {
                "cfg": self.cfg, "start": self.start, "wallet": self.wallet, "positions": self.positions,
                "closed": self.closed[-PAPER_CAP_CLOSED:], "eq_curve": self.eq_curve[-800:], "peak": self.peak,
                "halt": self.halt, "day": self.day, "auto": self.auto, "scanned": self.scanned,
                "log": self.log[-60:], "next_id": self.next_id, "tot": self.tot,
                "thoughts": self.thoughts[-PAPER_CAP_THOUGHTS:], "cands": self.cands[:10],
                "fstate": dict(sorted(self.fstate.items(), key=lambda kv: -kv[1].get("t", 0))[:24])})

    def note(self, msg):
        with self.lock:
            self.log.append(f"{utc_hm(time.time() * 1000)} {msg}")
            self.log = self.log[-60:]

    def think(self, kind, text):
        """One line of the bot's reasoning (shown in the BRAIN section)."""
        with self.lock:
            if self.thoughts and self.thoughts[-1].get("k") == kind and self.thoughts[-1].get("x") == text:
                return
            self.thoughts.append({"t": int(time.time() * 1000), "k": kind, "x": text})
            self.thoughts = self.thoughts[-PAPER_CAP_THOUGHTS:]

    def set_filters(self, sym, tf, side, items, atr=0.0, cost_atr=0.0):
        with self.lock:
            self.fstate[f"{sym}|{tf}"] = {"t": int(time.time() * 1000), "side": side, "items": items,
                                          "atr": atr, "cost_atr": cost_atr}
            if len(self.fstate) > 30:
                old = sorted(self.fstate.items(), key=lambda kv: kv[1].get("t", 0))[:len(self.fstate) - 30]
                for k, _ in old:
                    self.fstate.pop(k, None)

    def set_cands(self, items):
        with self.lock:
            keep = {(c["sym"], c["tf"]) for c in items}
            old = [c for c in self.cands if (c["sym"], c["tf"]) not in keep]
            self.cands = (items + old)[:10]

    def set_cfg(self, new):
        with self.lock:
            self.cfg.update({k: v for k, v in new.items() if k in PAPER_DEFAULTS})
            self.save()

    @staticmethod
    def _unreal(p):
        mark = p.get("mark") or p["entry"]
        return p["side"] * p["qty"] * (mark - p["entry"]) - p["funding"]

    def margin_used(self):
        return sum(p["margin"] for p in self.positions)

    def equity(self):
        return self.wallet + sum(self._unreal(p) for p in self.positions)

    def _roll_day(self):
        today = time.strftime("%Y-%m-%d", time.gmtime())
        if self.day.get("date") != today:
            self.day = {"date": today, "start_eq": self.equity(), "trades": 0}
            if self.halt and self.halt.get("kind") == "daily":
                self.halt = None

    def _check_halts(self):
        eq = self.equity()
        self.peak = max(self.peak, eq)
        if self.peak > 0:
            self.tot["max_dd"] = max(self.tot.get("max_dd", 0.0), (self.peak - eq) / self.peak * 100)
        if self.halt:
            return
        if self.peak > 0 and (self.peak - eq) / self.peak * 100 >= self.cfg["max_dd"]:
            self.halt = {"kind": "dd", "msg": f"max drawdown {self.cfg['max_dd']:g}% reached - press RESUME"}
            self.note("HALT: " + self.halt["msg"])
            return
        se = float(self.day.get("start_eq") or 0)
        if se > 0 and (se - eq) / se * 100 >= self.cfg["daily_loss"]:
            self.halt = {"kind": "daily", "msg": f"daily loss limit {self.cfg['daily_loss']:g}% reached - resumes next UTC day"}
            self.note("HALT: " + self.halt["msg"])

    def can_open(self, sym):
        with self.lock:
            self._roll_day()
            self._check_halts()
            if self.halt:
                return False, "halted: " + self.halt["msg"]
            if any(p["sym"] == sym for p in self.positions):
                return False, f"position already open on {sym}"
            if len(self.positions) >= int(self.cfg["max_open"]):
                return False, "max open positions reached"
            if int(self.day.get("trades", 0)) >= int(self.cfg["max_trades_day"]):
                return False, "max trades per day reached"
            return True, ""

    # ---------------- opening ----------------
    def open_from_signal(self, sym, mode_key, mode, risk_key, r, ref_price=None, late_ok=False):
        """Open a simulated position from a predict_now() result. Returns (position, '') or (None, reason)."""
        with self.lock:
            side = int(r.get("side") or 0)
            if not side:
                return None, "no signal"
            ok, why = self.can_open(sym)
            if not ok:
                return None, why
            cfg, tfm = self.cfg, TF_MS[mode["tf"]]
            now = int(time.time() * 1000)
            exit_ms = int(r["t"]) + mode["hz"] * tfm
            if now >= exit_ms - 120000:
                return None, "signal horizon is already over"
            max_late = mode["hz"] * tfm * 0.5 if late_ok else max(120000, 0.25 * tfm)
            if now - int(r["t"]) > max_late:
                return None, "signal is stale (entry would come too late)"
            sig_px = float(r["price"])
            ref = float(ref_price) if ref_price and abs(float(ref_price) / sig_px - 1) < 0.03 else sig_px
            slip = cfg["slip_bps"] / 1e4
            sslip = slip * cfg["stop_slip_mult"]
            taker = cfg["taker_fee"] / 100.0
            entry = ref * (1 + side * slip)
            sl_dist, tp_dist = abs(sig_px - float(r["sl"])), abs(float(r["tp"]) - sig_px)
            if sl_dist <= 0 or tp_dist <= 0:
                return None, "invalid stop/target distance"
            sl, tp = entry - side * sl_dist, entry + side * tp_dist
            lev, mmr = float(cfg["leverage"]), cfg["mmr"] / 100.0
            if 1.0 / lev - mmr <= 0:
                return None, "maintenance margin is too high for this leverage"
            liq = paper_liq_price(entry, side, lev, mmr)
            if abs(entry - liq) < 1.25 * sl_dist:
                return None, (f"leverage {lev:g}x too high: liquidation {fmt_price(liq)} is too close to "
                              f"stop {fmt_price(sl)}")
            eq = self.equity()
            avail = self.wallet - self.margin_used()
            risk_amt = per_unit = None
            if cfg["size_mode"] == "margin":
                qty = eq * cfg["margin_pct"] / 100.0 * lev / entry
            else:
                risk_amt = eq * PROFILES[risk_key]["risk"]
                per_unit = sl_dist + entry * sslip + entry * taker + sl * taker      # loss per unit if the stop hits
                qty = risk_amt / per_unit
            qty = min(qty, avail * 0.98 / (entry * (1.0 / lev + taker)))              # margin + entry fee must fit
            qty = math.floor(qty * 1e6) / 1e6
            notional = qty * entry
            if qty <= 0 or notional < cfg["min_notional"]:
                return None, f"position too small ({notional:.2f} USDT is below the minimum notional)"
            margin, entry_fee = notional / lev, notional * taker
            self.wallet -= entry_fee
            self.tot["fees"] = self.tot.get("fees", 0.0) + entry_fee
            self.day["trades"] = int(self.day.get("trades", 0)) + 1
            pos = {"id": self.next_id, "sym": sym, "side": side, "qty": qty, "entry": entry, "sl": sl, "tp": tp,
                   "liq": liq, "lev": lev, "margin": margin, "notional": notional, "entry_fee": entry_fee,
                   "t_open": now, "exit_ms": exit_ms, "next_t": (now // 60000 + 1) * 60000, "fund_t": now,
                   "funding": 0.0, "mark": entry, "tf": mode["tf"], "hz": mode["hz"], "name": mode["name"],
                   "mode": mode_key, "risk_key": risk_key,
                   "p_win": r.get("p_up") if side == 1 else r.get("p_dn"), "er": r.get("er")}
            edge = paper_edge(r, PROFILES[risk_key], mode, cfg)
            pos["r_dist"], pos["exit0"], pos["best"] = sl_dist, exit_ms, entry
            pos["calc"] = {"eq": eq, "risk_amt": risk_amt, "per_unit": per_unit, "sl_dist": sl_dist, "tp_dist": tp_dist,
                           "sslip": sslip, "taker": taker, "mmr": mmr, "risk_pct": PROFILES[risk_key]["risk"] * 100,
                           "size_mode": cfg["size_mode"], "edge": edge}
            self.next_id += 1
            self.positions.append(pos)
            self.note(f"OPEN {'LONG' if side == 1 else 'SHORT'} {sym.split('/')[0]} {lev:g}x at {fmt_price(entry)}")
            why_txt = ""
            if edge:
                why_txt = (f" | P(win) {edge['pw'] * 100:.0f}% > break-even {edge['be_p'] * 100:.0f}%"
                           f" | EV {edge['ev']:+.2f}% | hold {edge['hold_h']:.1f}h")
            self.think("OPEN", f"{sym.split('/')[0]} {'LONG' if side == 1 else 'SHORT'} {mode['tf']} at {fmt_price(entry)}"
                               f" | stop {fmt_price(sl)} target {fmt_price(tp)}{why_txt}")
            self.save()
            return pos, ""

    # ---------------- managing / closing ----------------
    def _finalize(self, pos, res):
        self.wallet += res["realized"]
        self.positions = [p for p in self.positions if p["id"] != pos["id"]]
        net = res["realized"] - pos["entry_fee"]
        rec = {"id": pos["id"], "sym": pos["sym"], "side": pos["side"], "lev": pos["lev"], "tf": pos["tf"],
               "name": pos["name"], "entry": pos["entry"], "exit": res["px"], "qty": pos["qty"],
               "notional": pos["notional"], "margin": pos["margin"], "reason": res["reason"],
               "gross": res["gross"], "fees": pos["entry_fee"] + res["exit_fee"], "funding": pos["funding"],
               "net": net, "roe": net / pos["margin"] * 100 if pos["margin"] else 0.0,
               "t_open": pos["t_open"], "t_close": res["t_close"], "risk_key": pos["risk_key"]}
        self.closed.append(rec)
        self.closed = self.closed[-PAPER_CAP_CLOSED:]
        t = self.tot
        t["n"] = t.get("n", 0) + 1
        if net > 0:
            t["wins"] = t.get("wins", 0) + 1
            t["gw"] = t.get("gw", 0.0) + net
        else:
            t["gl"] = t.get("gl", 0.0) + abs(net)
        t["fees"] = t.get("fees", 0.0) + res["exit_fee"]
        t["funding"] = t.get("funding", 0.0) + pos["funding"]
        self.eq_curve.append(self.wallet)
        self.note(f"CLOSE {pos['sym'].split('/')[0]} {res['reason']} net {net:+.2f}")
        cal = pos.get("calc") or {}
        ra, edge = cal.get("risk_amt"), cal.get("edge")
        self.think("CLOSE", f"{pos['sym'].split('/')[0]} {'LONG' if pos['side'] == 1 else 'SHORT'} {pos['tf']} closed by "
                            f"{res['reason']}: net {net:+.2f} USDT"
                            + (f" = {net / ra:+.2f}R" if ra else "")
                            + (f" | {net / pos['notional'] * 100:+.2f}% of position size" if pos.get("notional") else "")
                            + (f" | expected EV was {edge['ev']:+.2f}% of price" if edge else ""))
        return rec

    def update(self, fetch_bars, fetch_price, fund):
        """Pull new 1-minute candles for every open position and apply exits. Network calls run outside the lock."""
        with self.lock:
            todo = [(p["id"], p["sym"], p["next_t"]) for p in self.positions]
        fetched, errs = {}, []
        for pid, sym, nt in todo:
            try:
                fetched[pid] = fetch_bars(sym, nt)
            except Exception as e:
                errs.append(f"{sym}: {type(e).__name__}")
        prices = {}
        for sym in {s for _, s, _ in todo}:
            try:
                prices[sym] = fetch_price(sym)
            except Exception:
                pass
        done = []
        with self.lock:
            for pid, bars in fetched.items():
                pos = next((p for p in self.positions if p["id"] == pid), None)
                if pos is None:
                    continue
                res = paper_step(pos, bars, self.cfg, (fund or {}).get(pos["sym"]))
                for m in pos.pop("ev", []):
                    self.think("MANAGE", f"{pos['sym'].split('/')[0]} {'LONG' if pos['side'] == 1 else 'SHORT'}: {m}")
                if res:
                    done.append(self._finalize(pos, res))
            for p in self.positions:
                px = prices.get(p["sym"])
                if px and px > 0:
                    p["mark"] = px
            self._roll_day()
            self._check_halts()
            self.save()
        if errs:
            self.note("data error: " + ", ".join(errs[:3]))
        return done

    def close_all(self, prices):
        """Manual close at the latest mark with taker fee and slippage."""
        out = []
        with self.lock:
            slip, taker = self.cfg["slip_bps"] / 1e4, self.cfg["taker_fee"] / 100.0
            for pos in list(self.positions):
                px = (prices or {}).get(pos["sym"]) or pos.get("mark") or pos["entry"]
                res = paper_close_calc(pos, px * (1 - pos["side"] * slip), "MANUAL", taker, int(time.time() * 1000))
                out.append(self._finalize(pos, res))
            self._check_halts()
            self.save()
        return out

    def resume(self):
        with self.lock:
            self.halt = None
            self.peak = self.equity()
            self.note("RESUME")
            self.save()

    def reset(self):
        with self.lock:
            self.start = float(self.cfg["start_balance"])
            self.wallet, self.positions, self.closed = self.start, [], []
            self.eq_curve, self.peak, self.halt = [self.start], self.start, None
            self.day = {"date": "", "start_eq": self.start, "trades": 0}
            self.tot, self.log = _new_totals(), []
            self.thoughts, self.cands, self.fstate = [], [], {}
            self.note("RESET")
            self.save()

    def summary(self):
        with self.lock:
            eq = self.equity()
            t = self.tot
            n = int(t.get("n", 0))
            gw, gl = t.get("gw", 0.0), t.get("gl", 0.0)
            pf = (gw / gl) if gl > 0 else (float("inf") if gw > 0 else None)
            mu = self.margin_used()
            return dict(equity=eq, wallet=self.wallet, unreal=eq - self.wallet, margin=mu,
                        avail=self.wallet - mu, ret=(eq / self.start - 1) * 100 if self.start else 0.0,
                        n=n, win=(t.get("wins", 0) / n * 100) if n else None, pf=pf,
                        dd=t.get("max_dd", 0.0), fees=t.get("fees", 0.0), funding=t.get("funding", 0.0))


def paper_fmt_open(p):
    coin = p["sym"].split("/")[0]
    return (f"📄 PAPER OPEN {'LONG' if p['side'] == 1 else 'SHORT'} {coin} x{p['lev']:g}\n"
            f"Entry {fmt_price(p['entry'])} | Stop {fmt_price(p['sl'])} | Target {fmt_price(p['tp'])} | "
            f"Liq {fmt_price(p['liq'])}\n"
            f"Size {p['notional']:,.0f} USDT (margin {p['margin']:,.2f}) | horizon {p['name']}\n"
            "Simulation only. Not financial advice.")


def paper_fmt_close(c):
    coin = c["sym"].split("/")[0]
    return (f"📄 PAPER CLOSE {'LONG' if c['side'] == 1 else 'SHORT'} {coin} x{c['lev']:g} - {c['reason']}\n"
            f"{fmt_price(c['entry'])} -> {fmt_price(c['exit'])} | net {c['net']:+,.2f} USDT ({c['roe']:+.1f}% ROE)\n"
            f"fees {c['fees']:.2f} | funding {c['funding']:+.3f}\n"
            "Simulation only. Not financial advice.")


class LabApp(App):
    title = "Pooya Crypto Lab"

    def build(self):
        Window.clearcolor = BG
        setup_data_dir(self)

        self.data = {}                     # key: (symbol, timeframe)
        self.data_lock = threading.RLock()
        self.fund = {}                     # symbol -> funding-rate frame (optional)
        self.sym = SYMBOLS[0]
        self.risk_key = "mid"
        self.mode_key = "1h"
        self.prefetched = set()

        root = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(8))

        t = Label(text="POOYA CRYPTO LAB", font_size=sp(22), bold=True, color=TEXT, halign="left",
                  valign="middle", size_hint_y=None, height=dp(34))
        t.bind(size=lambda w, s: setattr(w, "text_size", s))
        root.add_widget(t)

        row = BoxLayout(spacing=dp(6), size_hint_y=None, height=dp(44))
        for s in SYMBOLS:
            b = Pill(text=s.split("/")[0], group="sym", allow_no_selection=False,
                     state="down" if s == self.sym else "normal", font_size=sp(14))
            b.bind(on_press=lambda inst, s=s: self.pick_symbol(s))
            row.add_widget(b)
        root.add_widget(row)

        self.chart = Chart(size_hint_y=0.40)
        root.add_widget(self.chart)

        # message strip under the chart (colour = busy / done / error / info)
        self.status = StatusCard()
        root.add_widget(self.status)
        self.status.set("Starting...")

        row = BoxLayout(spacing=dp(6), size_hint_y=None, height=dp(44))
        for key, name, col in (("low", "LOW RISK", GREEN), ("mid", "MEDIUM", AMBER), ("high", "HIGH RISK", RED)):
            b = Pill(text=name, accent=col, group="risk", allow_no_selection=False,
                     state="down" if key == self.risk_key else "normal", font_size=sp(13))
            b.bind(on_press=lambda inst, k=key: self.pick_risk(k))
            row.add_widget(b)
        root.add_widget(row)

        tf_scroll = ScrollView(size_hint_y=None, height=dp(52), do_scroll_x=True, do_scroll_y=False, bar_width=dp(2))
        row = BoxLayout(spacing=dp(5), size_hint_x=None, size_hint_y=None, height=dp(44))
        row.bind(minimum_width=row.setter("width"))
        self.mode_buttons = []
        for k in MODES:
            b = Pill(text=f"{k}>{span_short(k, MODES[k]['hz'])}", group="mode", allow_no_selection=False,
                     state="down" if k == self.mode_key else "normal", font_size=sp(11), size_hint_x=None, width=dp(72))
            b.bind(on_press=lambda inst, k=k: self.pick_mode(k))
            row.add_widget(b); self.mode_buttons.append(b)
        tf_scroll.add_widget(row)
        root.add_widget(tf_scroll)

        self.desc = TLabel(font_size=sp(12.5))      # kept for pick_risk(); not shown
        self.pick_risk(self.risk_key)

        row = BoxLayout(spacing=dp(8), size_hint_y=None, height=dp(52))
        row.add_widget(Action(text="PREDICT", accent=GREEN, font_size=sp(15), size_hint_x=1.5,
                              on_press=lambda *a: self.predict()))
        row.add_widget(Action(text="BACKTEST", accent=BLUE, font_size=sp(13),
                              on_press=lambda *a: self.run_bt()))
        row.add_widget(Action(text="REFRESH", font_size=sp(12),
                              on_press=lambda *a: self.load(self.sym, force=True)))
        row.add_widget(Action(text="CONSENSUS", accent=AMBER, font_size=sp(11),
                              on_press=lambda *a: self.run_consensus()))
        root.add_widget(row)

        # results area: prediction card / backtest card
        self.res_scroll = ScrollView(size_hint_y=0.60, bar_width=dp(2))
        self.res_box = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(8),
                                 padding=[0, 0, 0, dp(8)])
        self.res_box.bind(minimum_height=self.res_box.setter("height"))
        self.res_scroll.add_widget(self.res_box)
        root.add_widget(self.res_scroll)
        self.bt_cache = {}                 # (symbol, tf, risk) -> (grade word, colour)
        self.show_empty()

        self.history = load_json("history.json", [])
        if not isinstance(self.history, list):
            self.history = []
        self.history = self.history[-HISTORY_CAP:]
        self.bot_score = load_json("bot_score.json", {"score": 0, "hits": 0, "misses": 0, "n": 0})
        if not isinstance(self.bot_score, dict):
            self.bot_score = {"score": 0, "hits": 0, "misses": 0, "n": 0}
        self.outbox = load_json("telegram_outbox.json", [])
        if not isinstance(self.outbox, list):
            self.outbox = []
        self.outbox_lock = threading.Lock()
        self.outbox_busy = False
        self.settings = load_json("settings.json", {})
        self.paper = PaperAccount()
        self._paper_busy = False
        self.paper_state = "idle"
        self._paper_sel = None
        self._paper_show_calc = True
        self._paper_show_brain = True
        self._paper_live_busy = False
        self._chart_busy = False
        self._chart_fail = {}
        self._chart_ts = 0.0
        self._paper_pos_cards = {}
        self.paper_chart = None
        self.paper_live_lbl = None
        self._paper_root = None
        self.last_pred = None
        self.last_sent = {}
        self.evaluating = False
        Window.softinput_mode = "below_target"

        pages = [("PREDICT", root), ("CANDLES", self._build_candles()), ("HISTORY", self._build_history()),
                 ("SETTINGS", self._build_settings()), ("SENTIMENT", self._build_sentiment()),
                 ("PAPER", self._build_paper())]
        self.car = SwipeCarousel(direction="right", loop=False, anim_move_duration=0.3, anim_type="out_cubic",
                                 scroll_timeout=150, scroll_distance=dp(14), ignore_perpendicular_swipes=True)
        self.tab_btns = []
        # Bottom navigation bar (thumb-friendly on phones)
        bar = BoxLayout(size_hint_y=None, height=dp(56), spacing=dp(4),
                        padding=[dp(6), dp(6), dp(6), dp(10)])
        for i, (name, content) in enumerate(pages):
            self.car.add_widget(content)
            tb = TabBtn(TAB_COLORS[name], text=name, font_size=sp(10), size_hint_x=len(name) + 3)
            tb.bind(on_release=lambda inst, i=i: self.car.load_slide(self.car.slides[i]))
            self.tab_btns.append(tb)
            bar.add_widget(tb)
        self._tab_idx = -1
        self.car.bind(index=lambda inst, v: self._tab_sync(v))
        shell = BoxLayout(orientation="vertical")
        shell.add_widget(self.car)   # content on top
        shell.add_widget(bar)        # tabs pinned to bottom
        self._tab_sync(0)
        self.refresh_history()
        return shell

    def _tab_sync(self, idx):
        """Highlight the active tab; refresh/evaluate history when it is opened."""
        for i, tb in enumerate(self.tab_btns):
            tb.set_active(i == idx)
        if idx == 2 and self._tab_idx != 2:
            self.refresh_history(True)
        if idx == 5 and self._tab_idx != 5:
            self.paper_refresh()
        self._tab_idx = idx

    def _build_candles(self):
        box = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(5))
        box.add_widget(TLabel("Candlestick patterns  ·  pure pattern forecast", size_hint_y=0.05,
                              font_size=sp(15), bold=True))
        row = BoxLayout(spacing=dp(5), size_hint_y=0.055)
        self.candle_coin = SYMBOLS[0]
        self.candle_coin_buttons = []
        for sym in SYMBOLS:
            b = Pill(text=sym.split("/")[0], group="candle_coin", allow_no_selection=False,
                     state="down" if sym == self.candle_coin else "normal", font_size=sp(12))
            b.bind(on_press=lambda inst, value=sym: self.select_candle_coin(value))
            row.add_widget(b)
            self.candle_coin_buttons.append(b)
        box.add_widget(row)
        tf_scroll = ScrollView(size_hint_y=None, height=dp(50), do_scroll_x=True, do_scroll_y=False, bar_width=dp(2))
        row = BoxLayout(spacing=dp(5), size_hint_x=None, size_hint_y=None, height=dp(40))
        row.bind(minimum_width=row.setter("width"))
        self.candle_tf = "5m"
        self.candle_tf_buttons = []
        for tf in CANDLE_TIMEFRAMES:
            b = Pill(text=tf.upper(), group="candle_tf", allow_no_selection=False,
                     state="down" if tf == self.candle_tf else "normal", font_size=sp(11),
                     size_hint_x=None, width=dp(55))
            b.bind(on_press=lambda inst, value=tf: self.select_candle_tf(value))
            row.add_widget(b)
            self.candle_tf_buttons.append(b)
        tf_scroll.add_widget(row)
        box.add_widget(tf_scroll)
        # Main chart shows real candles + hollow forecast candles after a blue separator
        self.candle_chart = Chart(size_hint_y=0.48)
        box.add_widget(self.candle_chart)
        self.candle_status = TLabel("Choose a coin and timeframe.",
                                    size_hint_y=0.045, font_size=sp(12), color=MUTED)
        box.add_widget(self.candle_status)
        self.candle_badges = TLabel("ANALYSIS: press ANALYZE & PREDICT", None,
                                    size_hint_y=0.055, font_size=sp(12), bold=True)
        box.add_widget(self.candle_badges)
        # Keep a zero-height projection widget so older call sites that clear it do not crash
        self.projection_chart = ProjectionChart(size_hint_y=None, height=0)
        box.add_widget(self.projection_chart)
        self.projection_note = TLabel(
            f"Hollow candles after the blue line = pattern-only sketch of next {CANDLE_FORECAST_N} bars (not guaranteed).",
            None, size_hint_y=0.04, font_size=sp(10), color=MUTED)
        box.add_widget(self.projection_note)
        self.candle_result = TLabel("", None, size_hint_y=0.12, font_size=sp(11.5))
        box.add_widget(self.candle_result)
        row = BoxLayout(spacing=dp(6), size_hint_y=0.06)
        row.add_widget(Action(text="ANALYZE & PREDICT", accent=GREEN, font_size=sp(12),
                              on_press=lambda *a: self.analyze_candles()))
        row.add_widget(Action(text="REFRESH", accent=BLUE, font_size=sp(11),
                              on_press=lambda *a: self.load_candles()))
        box.add_widget(row)
        return box

    def select_candle_coin(self, symbol):
        self.candle_coin = symbol
        self.candle_badges.set("ANALYSIS: press ANALYZE & PREDICT", None)
        try:
            self.candle_chart.clear_forecast()
        except Exception:
            pass
        self.projection_chart.set_projection()
        self.load_candles()

    def select_candle_tf(self, timeframe):
        self.candle_tf = timeframe
        self.candle_badges.set("ANALYSIS: press ANALYZE & PREDICT", None)
        try:
            self.candle_chart.clear_forecast()
        except Exception:
            pass
        self.projection_chart.set_projection()
        self.load_candles()

    def load_candles(self):
        sym, tf = self.candle_coin, self.candle_tf
        self.candle_status.set(f"Loading {sym} {tf} candles...", f"Loading {sym} {tf} candles...")
        threading.Thread(target=self._candle_thread, args=(sym, tf), daemon=True).start()

    def _candle_thread(self, sym, tf):
        try:
            df = fetch_klines_custom(sym, tf, 120)
            now_ms = int(time.time() * 1000)
            df = df[[candle_end_ms(t, tf) <= now_ms for t in df["t"]]].reset_index(drop=True)
            result = detect_candle_pattern(df)
            Clock.schedule_once(lambda dt: self._candle_done(sym, tf, df, result), 0)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            Clock.schedule_once(lambda dt: self.candle_status.set("Candle download error: " + msg), 0)

    def _candle_done(self, sym, tf, df, result):
        if sym != self.candle_coin or tf != self.candle_tf:
            return
        self.candle_data = df
        self.candle_chart.set_data(df)  # no forecast until ANALYZE
        self.candle_status.set(f"{sym} {tf} | latest CLOSED candle | {len(df)} loaded")
        strength = result.get("strength", 0)
        self.candle_result.set(
            f"Latest: {result['pattern']} ({result['bias']}"
            + (f", strength {strength:.0%}" if strength else "")
            + f")\n{result['detail']}", None)

    def analyze_candles(self):
        df = getattr(self, "candle_data", None)
        if df is None or len(df) < 4:
            self.candle_status.set("Load at least four closed candles first.")
            return
        sym, tf = self.candle_coin, self.candle_tf
        threading.Thread(target=self._candle_analysis_thread, args=(sym, tf, df.copy()), daemon=True).start()
        self.candle_status.set(f"Pattern scan {sym} {tf}: detecting shapes & sketching next {CANDLE_FORECAST_N} candles...")

    def _candle_analysis_thread(self, sym, tf, df):
        try:
            result = analyze_candle_heuristic(df, timeframe=tf)
            Clock.schedule_once(lambda dt: self._candle_analysis_done(sym, tf, df, result), 0)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            Clock.schedule_once(lambda dt: self.candle_status.set("Analysis error: " + msg), 0)

    def _candle_analysis_done(self, sym, tf, df, r):
        if sym != self.candle_coin or tf != self.candle_tf:
            return
        side = r["side"]
        word, col = ("BULLISH", GREEN) if side == 1 else (("BEARISH", RED) if side == -1 else ("NEUTRAL", AMBER))
        strength = r.get("strength", abs(r.get("score", 0)))
        self.candle_badges.set(
            f"{word}  |  {r['pattern']['pattern']}  |  strength {strength:.0%}  |  "
            f"sketching {r.get('n_ahead', CANDLE_FORECAST_N)} candles", None)
        self.candle_badges.color = col
        # Draw real + hollow forecast candles on the main chart
        fc = r.get("forecast")
        self.candle_chart.set_data(df, forecast=fc)
        self.projection_chart.set_projection(r["price"], r["projected"], side)
        pct = (r["projected"] / r["price"] - 1) * 100 if r["price"] else 0.0
        others = r.get("all_patterns") or []
        alt = "  ·  ".join(f"{p['pattern']} ({p['bias'][:4]})" for p in others[1:4])
        self.candle_result.set(
            f"{r['pattern']['pattern']} ({r['pattern']['bias']}) | close {fmt_price(r['price'])}\n"
            f"Pattern sketch end ~ {fmt_price(r['projected'])} ({pct:+.3f}%) over next {r.get('n_ahead', CANDLE_FORECAST_N)} bars\n"
            + (f"Also seen: {alt}\n" if alt else "")
            + "Pure candlestick-pattern shapes only — not trend/ML and not a guarantee.", None)
        tfm = (candle_end_ms(int(df.iloc[-1]["t"]), tf) - int(df.iloc[-1]["t"]))
        why = [f"pattern {r['pattern']['pattern']} ({r['pattern']['bias']})",
               f"strength {strength:.0%}",
               f"sketching next {r.get('n_ahead', CANDLE_FORECAST_N)} bars from classical shapes"]
        if others:
            why.append("also: " + ", ".join(p["pattern"] for p in others[1:3]))
        entry = {"type": "candle", "sym": sym, "mode": "CANDLE", "name": f"Candle pattern ({tf})",
                 "tf": tf, "hz": int(r.get("n_ahead", CANDLE_FORECAST_N)), "risk_key": "pattern",
                 "t": int(df.iloc[-1]["t"]) + tfm, "side": side, "p_up": None, "p_dn": None,
                 "er": pct, "price": r["price"], "target": r["projected"], "sl": None, "tp": None,
                 "ret": None, "win": None, "scored": False,
                 "pattern": r["pattern"]["pattern"], "pattern_bias": r["pattern"]["bias"],
                 "trend_return": 0.0, "momentum_return": 0.0,
                 "heuristic_score": r.get("score", 0.0), "strength": strength,
                 "detail": r["pattern"].get("detail", ""), "n_ahead": r.get("n_ahead", CANDLE_FORECAST_N),
                 "reasons": why, "created": time.time()}
        duplicate = any(e.get("type") == "candle" and e.get("sym") == sym and e.get("tf") == tf
                        and e.get("t") == entry["t"] for e in self.history)
        if not duplicate:
            self._append_history(entry)
        self.refresh_history()
        msg = (f"🕯 Candle pattern forecast\n{sym} | {tf} | closed candles\n"
               f"Pattern: {entry['pattern']} ({entry['pattern_bias']}) strength {strength:.0%}\n"
               f"Bias: {word} | sketching next {entry['n_ahead']} candles from classical shapes\n"
               f"Close: {fmt_price(r['price'])} | sketch end ~ {fmt_price(r['projected'])} ({pct:+.3f}%)\n"
               "Pattern-only sketch; not a calibrated probability, guarantee, or financial advice.")
        self.tg_send_async(msg)
        self.candle_status.set(
            f"{sym} {tf} pattern forecast drawn ({entry['n_ahead']} hollow candles) · saved to history.")

    def _canonical_mode_key(self, key):
        """Return a configured canonical key; accept only known legacy aliases."""
        if key in MODES:
            return key
        aliases = {"1H": "1h", "5M": "5m"}
        return aliases.get(key, key)

    def cur(self):
        key = self._canonical_mode_key(self.mode_key)
        if key not in MODES:
            key = next(iter(MODES))
        self.mode_key = key
        return MODES[key]

    def key(self, s=None):
        return (s or self.sym, self.cur()["tf"])

    def on_start(self):
        self.load(self.sym)
        Clock.schedule_interval(lambda dt: self._paper_kick(), 30)
        Clock.schedule_interval(self._paper_live_tick, 5)
        if self.outbox:
            Clock.schedule_once(lambda dt: self._drain_outbox(), 1)

    def clear_results(self):
        self.show_empty()

    def _show_result(self, w):
        self.res_box.clear_widgets()
        w.opacity = 0
        self.res_box.add_widget(w)
        self.res_scroll.scroll_y = 1
        Animation(opacity=1, duration=0.3).start(w)

    def show_empty(self):
        card = Panel(padding=[dp(14), dp(22)])
        card.add_widget(_alabel("No result yet", 16, TEXT, bold=True, halign="center"))
        card.add_widget(_alabel("Press PREDICT for a signal, or BACKTEST to test it on history.", 12, MUTED,
                                halign="center"))
        self._show_result(card)

    @staticmethod
    def _grade(r):
        """Strict grade. PROMISING needs a clearly-above-0.5 AUC (block-bootstrap interval too), enough trades,
        profit factor > 1.1, positive development return and a non-negative final 15% test."""
        best = "up" if r["auc_up"] >= r["auc_dn"] else "dn"
        auc, lo = r["auc_" + best], r["auc_" + best + "_ci"][0]
        if auc != auc or auc < 0.52 or (lo == lo and lo <= 0.5):
            return "NO EDGE", RED
        pf = r.get("pf_dev") or 0.0
        strict = (auc >= 0.55 and lo == lo and lo > 0.51 and r.get("n_dev", 0) >= MIN_TRADES
                  and pf >= 1.1 and r.get("ret_dev", 0) > 0 and (r.get("n_fin", 0) < 5 or r.get("ret_fin", 0) >= 0))
        return ("PROMISING", GREEN) if strict else ("WEAK EDGE", AMBER)

    def show_prediction(self, s, mode, key, r):
        coin = s.split("/")[0]
        side = r["side"]
        word = {1: "LONG", -1: "SHORT", 0: "NO TRADE"}[side]
        col = GREEN if side == 1 else RED if side == -1 else MUTED
        mv = r["move"]
        card = Panel(accent=col)
        top = BoxLayout(size_hint_y=None, height=dp(46))
        top.add_widget(_flabel(word, 30, col, bold=True, size_hint_x=0.6))
        top.add_widget(_flabel(f"{coin}  |  next {mode['name']}", 12, MUTED, halign="right", size_hint_x=0.4))
        card.add_widget(top)
        mc = _hex(GREEN if r["er"] > 0 else RED if r["er"] < 0 else MUTED)
        card.add_widget(_alabel(f"Expected  [b][color={mc}]{r['er']:+.2f}%[/color][/b]   to {fmt_price(r['target'])}"
                                f"   [color=8a94a8]now {fmt_price(r['price'])}[/color]", 14, markup=True))
        for name, p, base, c in (("LONG WIN", r["p_up"], r["base_u"], GREEN), ("SHORT WIN", r["p_dn"], r["base_d"], RED)):
            hdr = BoxLayout(size_hint_y=None, height=dp(18))
            hdr.add_widget(_flabel(f"{name}: target {mv:.2f}% before stop   (normal {base * 100:.0f}%)", 11, MUTED))
            hdr.add_widget(_flabel(f"{p * 100:.0f}%", 13, c, bold=True, halign="right", size_hint_x=0.25))
            card.add_widget(hdr)
            card.add_widget(ProbBar(p, base, c))
        if side:
            card.add_widget(tile_grid([("STOP", fmt_price(r["sl"]), RED), ("TARGET", fmt_price(r["tp"]), GREEN),
                                       ("RISK", f"{r['risk'] * 100:.1f}%", TEXT)]))
        if not side and r.get("reasons"):
            card.add_widget(_alabel("Why no trade: " + "; ".join(r["reasons"]), 11.5, AMBER))
        chips = []
        bt = self.bt_cache.get((s, mode["tf"], key))
        chips.append(Chip(f"BACKTEST: {bt[0]}", bt[1]) if bt else Chip("BACKTEST: NOT RUN", MUTED))
        card.add_widget(chip_row(chips))
        when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["t"] / 1000))
        card.add_widget(_alabel(f"data until {when} UTC  |  trained on {r.get('pool', 1)} coin(s), "
                                f"{r.get('n_train', 0)} rows  |  model: {r.get('gbm', '?')}  |  "
                                f"funding: {'on' if r.get('fund') else 'off'}", 10, MUTED))
        self._show_result(card)

    def show_backtest(self, s, key, mode, r):
        coin = s.split("/")[0]
        best = "up" if r["auc_up"] >= r["auc_dn"] else "dn"
        word, col = self._grade(r)
        self.bt_cache[(s, mode["tf"], key)] = (word, col)

        def auc_col(a):
            return GREEN if a >= 0.55 else AMBER if a >= 0.52 else MUTED

        card = Panel(accent=col)
        top = BoxLayout(size_hint_y=None, height=dp(42))
        top.add_widget(_flabel(word, 26, col, bold=True, size_hint_x=0.55))
        top.add_widget(_flabel(f"{coin}  |  {mode['name']}  |  {key} risk", 11.5, MUTED, halign="right",
                               size_hint_x=0.45))
        card.add_widget(top)
        n = r["n"]
        nl, ns = r["long"]["n"], r["short"]["n"]
        win = (nl * r["long"]["win"] + ns * r["short"]["win"]) / max(1, nl + ns)
        pf = r.get("pf")
        pf_txt = "—" if not n else ("inf" if pf == float("inf") else f"{pf:.2f}")
        pf_col = TEXT if not n else (GREEN if pf >= 1.2 else AMBER if pf >= 1 else RED)
        card.add_widget(tile_grid([
            ("AUC UP", f"{r['auc_up']:.3f}", auc_col(r["auc_up"])),
            ("AUC DOWN", f"{r['auc_dn']:.3f}", auc_col(r["auc_dn"])),
            ("CORRELATION", f"{r['ic']:+.3f}", TEXT),
            ("RETURN", f"{r['ret']:+.1f}%" if n else "—", (GREEN if r["ret"] > 0 else RED) if n else MUTED),
            ("BUY & HOLD", f"{r['bh']:+.1f}%", TEXT),
            ("MAX DRAWDOWN", f"{r['dd']:.1f}%" if n else "—", RED if n else MUTED),
            ("TRADES", str(n), TEXT),
            ("WIN RATE", f"{win:.0f}%" if n else "—", (GREEN if win >= 50 else AMBER) if n else MUTED),
            ("PROFIT FACTOR", pf_txt, pf_col),
            ("FINAL 15% RET", f"{r['ret_fin']:+.1f}%" if r["n_fin"] else "—",
             (GREEN if r["ret_fin"] > 0 else RED) if r["n_fin"] else MUTED),
            ("FINAL TRADES", str(r["n_fin"]), TEXT),
            ("BRIER SKILL", f"{r['brier_' + best]:+.3f}", GREEN if r["brier_" + best] > 0.005 else MUTED)]))
        chips = []
        if n and n < MIN_TRADES:
            chips.append(Chip(f"ONLY {n} TRADES: TOO FEW", AMBER))
        if n:
            chips.append(Chip("BEATS BUY & HOLD", GREEN) if r["ret"] > r["bh"] else Chip("BELOW BUY & HOLD", MUTED))
        else:
            chips.append(Chip("NO TRADES PASSED THE FILTER", MUTED))
        chips.append(Chip(f"LONG {nl}  |  SHORT {ns}", BLUE))
        card.add_widget(chip_row(chips))
        if r.get("eq") is not None and len(r["eq"]) > 1:
            card.add_widget(_alabel("EQUITY", 9.5, MUTED))
            ec = EquityChart(size_hint_y=None, height=0)
            ec.set_data(r["eq"])
            card.add_widget(ec)
        card.add_widget(_alabel(f"costs {COST:.2f}% per round trip included  |  AUC & trades measured before the final 15%  |  "
                                f"pooled {r.get('pool', 1)} coin(s)  |  model: {r.get('gbm', '?')}  |  "
                                f"funding: {'on' if r.get('fund') else 'off'}", 10, MUTED))
        card.add_widget(_alabel("You are testing many coin/timeframe/risk combinations: some will look good by luck. "
                                "Treat PROMISING as a hypothesis for paper trading, not as proof. Not financial advice.", 10, MUTED))
        self._show_result(card)

    def run_consensus(self):
        s, key = self.sym, self.risk_key
        self.status.set(f"Consensus {s}: loading 1h, 4h and 1d (first run downloads data)...")
        threading.Thread(target=self._cons_thread, args=(s, key), daemon=True).start()

    def _cons_thread(self, s, key):
        out, err = [], None
        try:
            for tf in CONSENSUS_TFS:
                mode = MODES[tf]
                Clock.schedule_once(lambda dt, tf=tf: self.status.set(f"Consensus {s}: working on {tf} ..."), 0)
                for t in SYMBOLS:
                    if self._dget((t, tf)) is None:
                        try:
                            self._dset((t, tf), fetch_data(t, tf, TF_DAYS[tf]))
                        except Exception:
                            pass
                raw = self._dget((s, tf))
                if raw is None:
                    raise RuntimeError(f"no {tf} data")
                raw = update_data(s, tf, raw)
                self._dset((s, tf), raw)
                r = predict_now(raw, PROFILES[key], mode, s, self._peers(tf), dict(self.fund))
                if "err" in r:
                    raise RuntimeError(f"{tf}: {r['err']}")
                out.append((tf, mode, r))
        except Exception as e:
            out, err = [], f"{type(e).__name__}: {e}"
        Clock.schedule_once(lambda dt: self._cons_done(s, key, out, err), 0)

    def _cons_done(self, s, key, out, err):
        if err:
            self.status.set("Consensus error: " + err)
            return
        self.show_consensus(s, key, out)
        side, kind = consensus_verdict([r["side"] for _, _, r in out])
        self.status.set(f"{s} consensus ready: {kind} {({1: 'LONG', -1: 'SHORT', 0: ''}[side])}".strip())
        if kind == "CONSENSUS" and self.auto_btn.state == "down":
            ref_tf, ref_mode, ref = out[0]
            self.tg_send_async(f"🧭 CONSENSUS {'LONG' if side == 1 else 'SHORT'}  {s}\n"
                               + "\n".join(f"{tf}: {'LONG' if r['side'] == 1 else 'SHORT'} (win {(r['p_up'] if side == 1 else r['p_dn']) * 100:.0f}%)"
                                          for tf, _, r in out)
                               + f"\nStop {fmt_price(ref['sl'])} | Target {fmt_price(ref['tp'])} (from {ref_tf})"
                               + "\nNot backtested as a combination. Not financial advice.", ttl=msg_ttl(ref_mode))

    def show_consensus(self, s, key, out):
        coin = s.split("/")[0]
        side, kind = consensus_verdict([r["side"] for _, _, r in out])
        word = {"CONSENSUS": "CONSENSUS", "LEAN": "LEAN", "NONE": "NO CONSENSUS"}[kind]
        if side:
            word += " LONG" if side == 1 else " SHORT"
        col = (GREEN if side == 1 else RED) if kind == "CONSENSUS" else (AMBER if kind == "LEAN" else MUTED)
        card = Panel(accent=col)
        top = BoxLayout(size_hint_y=None, height=dp(42))
        top.add_widget(_flabel(word, 22, col, bold=True, size_hint_x=0.65))
        top.add_widget(_flabel(f"{coin}  |  {key} risk", 11.5, MUTED, halign="right", size_hint_x=0.35))
        card.add_widget(top)
        for tf, mode, r in out:
            sd = r["side"]
            wd = {1: "LONG", -1: "SHORT", 0: "NO TRADE"}[sd]
            c = _hex(GREEN if sd == 1 else RED if sd == -1 else MUTED)
            bt = self.bt_cache.get((s, tf, key))
            card.add_widget(_alabel(
                f"[b]{tf}[/b] > {mode['name']}:  [b][color={c}]{wd}[/color][/b]   "
                f"long win {r['p_up'] * 100:.0f}%  |  short win {r['p_dn'] * 100:.0f}%   "
                f"[color=8a94a8]{('backtest: ' + bt[0]) if bt else 'backtest: not run'}[/color]", 12, markup=True))
        ref = next(((tf, r) for tf, _, r in out if side and r["side"] == side), None)
        if ref:
            tf, r = ref
            card.add_widget(tile_grid([("STOP", fmt_price(r["sl"]), RED), ("TARGET", fmt_price(r["tp"]), GREEN),
                                       ("FROM", tf, TEXT)]))
        card.add_widget(_alabel("CONSENSUS = every timeframe passed its own filters in the same direction. "
                                "LEAN = two agree, none opposed. The combination itself is NOT backtested, "
                                "so check each timeframe's BACKTEST grade. Not financial advice.", 10, MUTED))
        self._show_result(card)

    def pick_symbol(self, s):
        self.sym = s
        self.clear_results()
        self.load(s)

    def pick_mode(self, k):
        self.mode_key = self._canonical_mode_key(k)
        if self.mode_key not in MODES:
            self.mode_key = next(iter(MODES))
        self.clear_results()
        self.load(self.sym)

    def pick_risk(self, key):
        self.risk_key = key
        p = PROFILES[key]
        en = (f"Risk {p['risk']*100:.1f}% of capital per trade. Trades only the top {p['top']*100:.0f}% "
              f"most confident signals (long or short).\nStop {p['sl']} x ATR, target {p['tp']} x ATR. No leverage.")
        self.desc.set(en)

    def load(self, s, force=False):
        self.status.set(f"Loading {s} candles...", f"Loading {s.split('/')[0]} candles...")
        threading.Thread(target=self._load_thread, args=(s, force, self.cur()), daemon=True).start()

    def _load_thread(self, s, force, mode):
        tf, days = mode["tf"], mode["days"]
        try:
            have = self._dget((s, tf))
            if have is not None and not force:
                raw = have
            else:
                if force or not has_cache(s, tf):
                    try:
                        rec = fetch_recent(s, tf)
                        Clock.schedule_once(lambda dt: self._show(s, tf, rec, False), 0)
                    except Exception:
                        pass
                raw = fetch_data(s, tf, days, force)
                self._dset((s, tf), raw)
            Clock.schedule_once(lambda dt: self._show(s, tf, raw, True), 0)
            if tf not in self.prefetched:
                self.prefetched.add(tf)
                for t in SYMBOLS:
                    if self._dget((t, tf)) is None:
                        try:
                            self._dset((t, tf), fetch_data(t, tf, days))
                        except Exception:
                            pass
                for t in SYMBOLS:                      # optional funding-rate history (neutral if unreachable)
                    if t not in self.fund:
                        try:
                            fd = fetch_funding(t)
                            if fd is not None:
                                self.fund[t] = fd
                        except Exception:
                            pass
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            Clock.schedule_once(lambda dt: self.status.set("Download error: " + msg), 0)

    def _dget(self, key):
        with self.data_lock:
            return self.data.get(key)

    def _dset(self, key, val):
        with self.data_lock:
            self.data[key] = val

    def _peers(self, tf):
        """Snapshot of all coins loaded for this timeframe (used for pooled training and BTC-lead features)."""
        with self.data_lock:
            return {t: self.data[(t, tf)] for t in SYMBOLS if (t, tf) in self.data}

    def _show(self, s, tf, df, full):
        if s != self.sym or tf != self.cur()["tf"]:
            return
        self.chart.set_data(df)
        last = df["close"].iloc[-1]
        n24 = 86400000 // TF_MS[tf]
        ch = (last / df["close"].iloc[-n24 - 1] - 1) * 100 if len(df) > n24 + 1 else 0.0
        tail = "history ready" if full else "loading full history..."
        self.status.set(f"{s} {tf}   last {fmt_price(last)}   24h {ch:+.2f}%   ({len(df)} candles, {tail})")

    def predict(self):
        s, k = self.sym, self.key()
        if self._dget(k) is None:
            self.status.set("Wait until the history is loaded.")
            return
        self.status.set(f"Predicting {s} ...", f"Predicting {s.split('/')[0]}...")
        threading.Thread(target=self._pred_thread, args=(s, self.risk_key, self.cur()), daemon=True).start()

    def _pred_thread(self, s, key, mode):
        try:
            raw = update_data(s, mode["tf"], self._dget((s, mode["tf"])))
            self._dset((s, mode["tf"]), raw)
            r = predict_now(raw, PROFILES[key], mode, s, self._peers(mode["tf"]), dict(self.fund))
        except Exception as e:
            r = {"err": f"{type(e).__name__}: {e}"}
        Clock.schedule_once(lambda dt: self._pred_done(s, mode, r, key), 0)

    def _pred_done(self, s, mode, r, key=None):
        if "err" in r:
            self.status.set("Prediction error: " + r["err"])
            return
        if s == self.sym and mode["tf"] == self.cur()["tf"]:
            self.chart.set_data(self._dget((s, mode["tf"])))
        self.on_prediction(s, mode, key or self.risk_key, r)
        self.show_prediction(s, mode, key or self.risk_key, r)
        self.status.set(f"{s} prediction ready")

    def run_bt(self):
        s = self.sym
        if self._dget(self.key()) is None:
            self.status.set("Wait until the full history is loaded.")
            return
        self.status.set(f"Backtesting {s} ...", f"Running backtest...")
        threading.Thread(target=self._bt_thread, args=(s, self.risk_key, self.cur()), daemon=True).start()

    def _bt_thread(self, s, key, mode):
        try:
            r = run_backtest(self._dget((s, mode["tf"])), PROFILES[key], mode, s, self._peers(mode["tf"]), dict(self.fund))
        except Exception as e:
            r = {"err": f"{type(e).__name__}: {e}"}
        Clock.schedule_once(lambda dt: self._done(s, key, mode, r), 0)

    def _verdict(self, auc, lo=None):
        if auc < 0.52 or (lo is not None and lo == lo and lo <= 0.5):
            return "No proven edge (AUC near 0.5, or its confidence interval includes 0.5)."
        if auc < 0.55:
            return "Weak edge. Not enough for real money yet."
        return "Promising, but test on a demo account first."

    def _done(self, s, key, mode, r):
        if "err" in r:
            self.status.set("Backtest error: " + r["err"])
            return
        self.status.set(f"{s} backtest finished")
        self.show_backtest(s, key, mode, r)

    def _append_history(self, entry):
        """Keep at most HISTORY_CAP items; older ones are archived to Telegram then dropped."""
        self.history.append(entry)
        overflow = self.history[:-HISTORY_CAP]
        self.history = self.history[-HISTORY_CAP:]
        save_json("history.json", self.history)
        for old in overflow:
            try:
                self.tg_send_async(
                    "🗄 Archived (device keeps only last "
                    f"{HISTORY_CAP})\n" + self._format_history_entry(old),
                    ttl=max(OUTBOX_TTL, 7200))
            except Exception:
                pass
        return len(overflow)

    def _apply_bot_score(self, e):
        """Score a newly judged entry once; update bot_score.json."""
        if e.get("scored"):
            return 0
        pts = score_entry(e)
        if pts == 0 and e.get("ret") is None:
            return 0
        e["scored"] = True
        e["pts"] = pts
        bs = self.bot_score
        bs["score"] = int(bs.get("score", 0)) + pts
        bs["n"] = int(bs.get("n", 0)) + (1 if pts != 0 or e.get("side") else 0)
        if pts > 0:
            bs["hits"] = int(bs.get("hits", 0)) + 1
        elif pts < 0:
            bs["misses"] = int(bs.get("misses", 0)) + 1
        save_json("bot_score.json", bs)
        return pts

    def on_prediction(self, s, mode, key, r):
        mk = next(k for k, v in MODES.items() if v is mode)
        self.last_pred = (s, mode, key, r)
        dup = any(e.get("sym") == s and e.get("mode") == mk and e.get("risk_key") == key
                  and e.get("t") == r["t"] for e in self.history)
        if not dup:
            self._append_history(make_entry(s, mk, mode, key, r))
        self.refresh_history()
        changed = self.last_sent.get((s, mk)) != r["side"]
        auto_on = getattr(self, "auto_btn", None) is not None and self.auto_btn.state == "down"
        only_ls = getattr(self, "only_btn", None) is not None and self.only_btn.state == "down"
        if auto_on and (not only_ls or r["side"] != 0) and changed:
            self.last_sent[(s, mk)] = r["side"]
            self.tg_send_async(format_msg(s, mode, key, r), ttl=msg_ttl(mode))
        elif auto_on and only_ls and r["side"] == 0:
            self.status.set(f"{s} prediction ready (NO TRADE — not sent; ONLY LONG/SHORT is on)")
        elif auto_on and not changed:
            self.status.set(f"{s} prediction ready (same side as last Telegram — use HISTORY → SEND LAST)")

    def _build_history(self):
        box = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(8))
        self.h_summary = Label(text="", color=TEXT, font_size=sp(12), halign="left",
                               valign="middle", size_hint_y=None, height=dp(132))
        self.h_summary.bind(size=lambda w, s: setattr(w, "text_size", (w.width, w.height)))
        box.add_widget(self.h_summary)
        sv = ScrollView()
        self.h_box = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6))
        self.h_box.bind(minimum_height=self.h_box.setter("height"))
        sv.add_widget(self.h_box)
        box.add_widget(sv)
        row = BoxLayout(spacing=dp(6), size_hint_y=None, height=dp(46))
        row.add_widget(Action(text="EVALUATE", accent=BLUE, font_size=sp(12),
                              on_press=lambda *a: self.refresh_history(True)))
        row.add_widget(Action(text="SEND LAST", accent=GREEN, font_size=sp(12),
                              on_press=lambda *a: self.tg_send_history_last()))
        row.add_widget(Action(text="SEND SUMMARY", accent=AMBER, font_size=sp(11),
                              on_press=lambda *a: self.tg_send_history_summary()))
        self.clear_btn = Action(text="CLEAR", font_size=sp(12),
                                on_press=lambda *a: self.clear_history())
        row.add_widget(self.clear_btn)
        box.add_widget(row)
        return box

    def _format_history_entry(self, e):
        """Full Telegram text: time, coin, price, signal, reasons, result, score."""
        when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(e.get("t", 0) / 1000))
        reasons = e.get("reasons") or []
        if e.get("type") == "candle":
            side = e.get("side", 0)
            word = {1: "BULLISH", -1: "BEARISH", 0: "NEUTRAL"}.get(side, "NEUTRAL")
            lines = ["🕯 Candle pattern forecast",
                     f"Time: {when} UTC",
                     f"Coin: {e.get('sym', '?')}  |  TF: {e.get('tf', '?')}",
                     f"Signal: {word}",
                     f"Pattern: {e.get('pattern', 'n/a')} ({e.get('pattern_bias', 'neutral')})",
                     f"Strength: {float(e.get('strength') or abs(e.get('heuristic_score') or 0)):.0%}",
                     f"Price: {fmt_price(e.get('price', 0))}  →  sketch {fmt_price(e.get('target', e.get('price', 0)))}"]
            if reasons:
                lines.append("Why: " + "; ".join(str(x) for x in reasons[:3]))
        else:
            side = e.get("side", 0)
            word = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ NO TRADE"}.get(side, "⚪ NO TRADE")
            lines = ["📊 Pooya Crypto Lab prediction",
                     f"Time: {when} UTC",
                     f"Coin: {e.get('sym', '?')}  |  horizon: {e.get('name', '?')}  |  risk: {e.get('risk_key', '?')}",
                     f"Signal: {word}",
                     f"Price: {fmt_price(e.get('price', 0))}",
                     f"P(long) {(e.get('p_up') or 0)*100:.1f}% (base {(e.get('base_u') or 0)*100:.0f}%)",
                     f"P(short) {(e.get('p_dn') or 0)*100:.1f}% (base {(e.get('base_d') or 0)*100:.0f}%)",
                     f"Expected move: {e.get('er', 0):+.3f}% → ~{fmt_price(e.get('target') or e.get('price') or 0)}"]
            if side and e.get("sl") is not None and e.get("tp") is not None:
                lines.append(f"Stop {fmt_price(e['sl'])}  |  Target {fmt_price(e['tp'])}")
            if reasons:
                lines.append("Why: " + "; ".join(str(x) for x in reasons[:4]))
            if e.get("pool") or e.get("gbm"):
                lines.append(f"Model: {e.get('gbm', '?')}  |  pool {e.get('pool', 1)} coin(s)  |  "
                             f"funding {'on' if e.get('fund') else 'off'}")
        ret = e.get("ret")
        if ret is None:
            lines.append("Verdict: ⏳ PENDING — waiting for horizon to end")
        elif e.get("side"):
            ok = e["side"] * ret > 0
            lines.append(f"Verdict: {'✅ RIGHT' if ok else '❌ WRONG'}  |  price moved {ret:+.3f}%")
            if e.get("win") is not None:
                lines.append(f"Trade (SL/TP rules): {'WIN' if e['win'] else 'LOSS'}")
            if e.get("pts") is not None:
                lines.append(f"Bot points: {e['pts']:+d}")
        else:
            lines.append(f"Verdict: no trade  |  price moved {ret:+.3f}%")
        lines.append("Not financial advice.")
        return "\n".join(lines)

    def tg_send_history_last(self):
        if not self.history:
            self.status.set("History is empty — run PREDICT or candle analysis first.")
            return
        self.tg_send_async(self._format_history_entry(self.history[-1]), ttl=OUTBOX_TTL)

    def tg_send_history_summary(self):
        done = [e for e in self.history if e.get("ret") is not None and e.get("side", 0) != 0]
        bs = self.bot_score
        score = int(bs.get("score", 0))
        lines = ["📋 Bot scoreboard — Pooya Crypto Lab",
                 f"Score: {score:+d}   hits {bs.get('hits', 0)} / misses {bs.get('misses', 0)}",
                 bot_score_label(score),
                 f"On-device history: {len(self.history)}/{HISTORY_CAP} (older → Telegram)"]
        if done:
            ok = sum(1 for e in done if e["side"] * e["ret"] > 0)
            lo, hi = wilson(ok, len(done))
            lines.append(f"Judged here: {ok}/{len(done)} correct ({ok/len(done)*100:.0f}%, CI {lo*100:.0f}-{hi*100:.0f}%)")
            for e in done[-5:]:
                mark = "✓" if e["side"] * e["ret"] > 0 else "✗"
                w = {1: "L", -1: "S"}.get(e["side"], "?")
                lines.append(f"  {mark} {e.get('sym','?')} {w} {e.get('name', e.get('tf','?'))} {e['ret']:+.2f}%")
        else:
            lines.append("No judged signals yet — press EVALUATE after horizons end.")
        lines.append("Not financial advice.")
        self.tg_send_async("\n".join(lines), ttl=OUTBOX_TTL)

    def _card(self, e):
        """Rich history card: time, coin, price, signal, reasons, open verdict slot."""
        when = time.strftime("%m-%d %H:%M", time.gmtime(e.get("t", 0) / 1000))
        side = e.get("side", 0)
        ret = e.get("ret")
        reasons = e.get("reasons") or []
        why = ("; ".join(str(x) for x in reasons[:2])) if reasons else ""

        if ret is None:
            verdict = "⏳ PENDING — open for check after horizon"
            vcol = AMBER
        elif side:
            ok = side * ret > 0
            pts = e.get("pts")
            pts_txt = f"  |  pts {pts:+d}" if pts is not None else ""
            verdict = (("✅ RIGHT" if ok else "❌ WRONG")
                       + f"  |  moved {ret:+.3f}%" + pts_txt)
            vcol = GREEN if ok else RED
        else:
            verdict = f"· no trade  |  moved {ret:+.3f}%"
            vcol = MUTED

        if e.get("type") == "candle":
            word = {1: "BULLISH", -1: "BEARISH", 0: "NEUTRAL"}.get(side, "NEUTRAL")
            text = (f"{when} UTC  |  {e.get('sym', '?')}  |  {e.get('tf', '?')}  |  CANDLE: {word}\n"
                    f"Pattern: {e.get('pattern', 'n/a')} ({e.get('pattern_bias', 'neutral')})  "
                    f"str {float(e.get('strength') or abs(e.get('heuristic_score') or 0)):.0%}\n"
                    f"Price {fmt_price(e.get('price', 0))}  →  sketch {fmt_price(e.get('target', e.get('price', 0)))}\n"
                    + (f"Why: {why}\n" if why else "")
                    + f"{verdict}")
            return Card(text=text, accent=vcol if ret is not None else (GREEN if side > 0 else RED if side < 0 else MUTED),
                        size_hint_y=None, height=dp(118), font_size=sp(11.5), color=TEXT)

        word = {1: "LONG", -1: "SHORT", 0: "NO TRADE"}.get(side, "NO TRADE")
        col = vcol if ret is not None else {1: GREEN, -1: RED, 0: MUTED}.get(side, MUTED)
        levels = f"price {fmt_price(e.get('price', 0))}"
        if side and e.get("sl") is not None and e.get("tp") is not None:
            levels += f"  |  SL {fmt_price(e['sl'])}  TP {fmt_price(e['tp'])}"
        text = (f"{when} UTC  |  {e.get('sym', '?')}  |  next {e.get('name', '?')}  |  {word}  |  risk {e.get('risk_key', '?')}\n"
                f"P↑ {(e.get('p_up') or 0)*100:.0f}%  P↓ {(e.get('p_dn') or 0)*100:.0f}%  "
                f"exp {e.get('er', 0):+.3f}%  →  {fmt_price(e.get('target') or e.get('price') or 0)}\n"
                f"{levels}\n"
                + (f"Why: {why}\n" if why else "")
                + f"{verdict}")
        return Card(text=text, accent=col, size_hint_y=None, height=dp(128), font_size=sp(11.5), color=TEXT)

    def refresh_history(self, evaluate=False):
        pending = any(e.get("ret") is None for e in self.history)
        if evaluate and not self.evaluating and pending:
            self.evaluating = True
            threading.Thread(target=self._eval_thread, daemon=True).start()
        bs = self.bot_score
        score = int(bs.get("score", 0))
        done = [e for e in self.history if e.get("ret") is not None and e.get("side", 0) != 0]
        pending_n = sum(1 for e in self.history if e.get("ret") is None)
        lines = [f"🤖 Bot score: {score:+d}   (hits {bs.get('hits', 0)} / misses {bs.get('misses', 0)})",
                 bot_score_label(score),
                 f"Saved here: {len(self.history)}/{HISTORY_CAP}   pending checks: {pending_n}   "
                 f"(older auto-sent to Telegram)"]
        if done:
            ok = sum(1 for e in done if e["side"] * e["ret"] > 0)
            avg = sum(e["side"] * e["ret"] for e in done) / len(done)
            lo, hi = wilson(ok, len(done))
            lines.append(f"Judged: {ok}/{len(done)} correct ({ok/len(done)*100:.0f}%, CI {lo*100:.0f}-{hi*100:.0f}%)  "
                         f"avg {avg:+.3f}%")
        else:
            lines.append("No judged signals yet — press EVALUATE after each horizon ends.")
        if self.evaluating:
            lines.append("Evaluating open predictions…")
        self.h_summary.text = "\n".join(lines)
        self.h_box.clear_widgets()
        for e in reversed(self.history[-HISTORY_SHOWN:]):
            self.h_box.add_widget(self._card(e))

    def _eval_thread(self):
        newly = []
        try:
            groups = {(e.get("sym"), e.get("tf")) for e in self.history if e.get("ret") is None and e.get("sym") and e.get("tf")}
            for (s, tf) in groups:
                try:
                    raw = self._dget((s, tf))
                    if raw is None:
                        days = TF_DAYS.get(tf, 90)
                        raw = fetch_data(s, tf, days) if tf in TF_DAYS else fetch_klines_custom(s, tf, 200)
                    if tf in TF_MS and tf != "3M":
                        raw = update_data(s, tf, raw)
                    self._dset((s, tf), raw)
                except Exception:
                    continue
                for e in self.history:
                    if e.get("sym") != s or e.get("tf") != tf or e.get("ret") is not None:
                        continue
                    if e.get("type") == "candle":
                        # Price move over the sketched horizon (n_ahead bars)
                        hz = int(e.get("n_ahead") or e.get("hz") or 2)
                        tfm = TF_MS.get(tf)
                        if not tfm:
                            continue
                        end_t = int(e["t"]) + (hz - 1) * tfm
                        if end_t + tfm > int(time.time() * 1000):
                            continue
                        row = raw[raw["t"] == end_t] if "t" in raw.columns else raw.iloc[0:0]
                        if row.empty:
                            # nearest closed bar at/after end
                            later = raw[raw["t"] >= end_t]
                            if later.empty:
                                continue
                            row = later.iloc[:1]
                        e["ret"] = float(row["close"].iloc[0] / e["price"] - 1) * 100
                        newly.append(e)
                    else:
                        e["ret"] = judge_entry(raw, e)
                        if e["ret"] is not None:
                            e["win"] = judge_win(raw, e)
                            newly.append(e)
            for e in newly:
                self._apply_bot_score(e)
            save_json("history.json", self.history)
        finally:
            self.evaluating = False

            def after(dt):
                self.refresh_history()
                if newly:
                    gained = sum(int(e.get("pts") or 0) for e in newly)
                    self.status.set(
                        f"Evaluated {len(newly)} · bot {gained:+d} pts · score {int(self.bot_score.get('score', 0)):+d}")
                    auto_on = getattr(self, "auto_btn", None) is not None and self.auto_btn.state == "down"
                    if auto_on:
                        lines = [f"✅ Evaluated {len(newly)}  |  bot {gained:+d} pts  |  "
                                 f"score {int(self.bot_score.get('score', 0)):+d}",
                                 bot_score_label(int(self.bot_score.get("score", 0)))]
                        for e in newly[-8:]:
                            side = e.get("side", 0)
                            mark = "✓" if side and e["side"] * e["ret"] > 0 else ("✗" if side else "·")
                            w = {1: "L", -1: "S", 0: "—"}.get(side, "?")
                            lines.append(f"{mark} {e.get('sym','?')} {w} {e.get('name', e.get('tf','?'))} "
                                         f"{e['ret']:+.2f}%  pts {int(e.get('pts') or 0):+d}")
                        lines.append("Not financial advice.")
                        self.tg_send_async("\n".join(lines), ttl=OUTBOX_TTL)
            Clock.schedule_once(after, 0)

    def clear_history(self):
        if self.clear_btn.text != "TAP AGAIN":
            self.clear_btn.text = "TAP AGAIN"
            Clock.schedule_once(lambda dt: setattr(self.clear_btn, "text", "CLEAR"), 3)
            return
        self.history = []
        save_json("history.json", self.history)
        # Keep bot_score across clears so long-run reputation survives
        self.clear_btn.text = "CLEAR"
        self.refresh_history()

    # ------------------------------------------------------------------
    #  SENTIMENT TAB (v19): news + social feed with per-coin signals
    # ------------------------------------------------------------------
    def _build_sentiment(self):
        self.x_config = load_json("x_sentiment.json", {})
        if not isinstance(self.x_config, dict):
            self.x_config = {}
        cfg = load_json("news_sources.json", {})
        self.news_cfg = news_defaults()
        if isinstance(cfg, dict):
            self.news_cfg.update({k: v for k, v in cfg.items() if k in self.news_cfg})
        items = load_json("news_cache.json", [])
        self.news_items = items if isinstance(items, list) else []
        al = load_json("news_alerted.json", [])
        self.news_alerted = set(al) if isinstance(al, list) else set()
        self.news_filter = "ALL"
        self.news_busy = False
        self.news_fng = ""
        self.news_info = ""
        self._an_cache = {}
        self._auto_ev = None
        self.badges = {}

        root = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        root.add_widget(TLabel("News & social sentiment  (per-coin signals)", size_hint_y=None,
                               height=dp(26), font_size=sp(15), bold=True))
        self.news_status = TLabel("Loading...", size_hint_y=None, height=dp(34), font_size=sp(11.5), color=MUTED)
        root.add_widget(self.news_status)

        bs = ScrollView(size_hint_y=None, height=dp(58), do_scroll_x=True, do_scroll_y=False, bar_width=dp(2))
        brow = BoxLayout(spacing=dp(5), size_hint_x=None)
        brow.bind(minimum_width=brow.setter("width"))
        for key in ["ALL"] + MAIN_COINS + ["MKT", "OTHER"]:
            b = Badge(text=key, size_hint_x=None, width=dp(86), font_size=sp(12), markup=True)
            b.bind(on_release=lambda inst, k=key: self.news_set_filter(k))
            self.badges[key] = b
            brow.add_widget(b)
        bs.add_widget(brow)
        root.add_widget(bs)

        row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(5))
        row.add_widget(Action(text="REFRESH", accent=GREEN, font_size=sp(12),
                              on_press=lambda *a: self.news_refresh()))
        self.auto_news_btn = Pill(text="AUTO 5m", font_size=sp(11.5))
        self.auto_news_btn.bind(on_press=lambda *a: self.news_toggle_auto())
        self.price_only_btn = Pill(text="PRICE ONLY", font_size=sp(11.5), state="down")
        self.price_only_btn._paint()
        self.price_only_btn.bind(on_press=lambda *a: Clock.schedule_once(lambda dt: self.news_render(), 0))
        self.alert_news_btn = Pill(text="ALERTS", accent=AMBER, font_size=sp(11.5))
        for b in (self.auto_news_btn, self.price_only_btn, self.alert_news_btn):
            row.add_widget(b)
        row.add_widget(Action(text="SOURCES", accent=BLUE, font_size=sp(12),
                              on_press=lambda *a: self.news_toggle_sources()))
        root.add_widget(row)

        sv = ScrollView()
        box = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6))
        box.bind(minimum_height=box.setter("height"))
        self.src_holder = BoxLayout(orientation="vertical", size_hint_y=None)
        self.src_holder.bind(minimum_height=self.src_holder.setter("height"))
        self.src_panel = self._build_src_panel()
        self.news_cards = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6))
        self.news_cards.bind(minimum_height=self.news_cards.setter("height"))
        box.add_widget(self.src_holder)
        box.add_widget(self.news_cards)
        sv.add_widget(box)
        root.add_widget(sv)

        self.news_render()
        Clock.schedule_once(lambda dt: self.news_refresh(), 3)
        return root

    def _build_src_panel(self):
        cfg = self.news_cfg
        p = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6), padding=[0, 0, 0, dp(10)])
        p.bind(minimum_height=p.setter("height"))

        def lab(t, h=26):
            p.add_widget(TLabel(t, size_hint_y=None, height=dp(h), font_size=sp(11), color=MUTED))

        def area(text, h):
            w = TextInput(text=text, multiline=True, size_hint_y=None, height=dp(h), font_size=sp(11),
                          foreground_color=TEXT, background_color=PANEL, cursor_color=TEXT)
            p.add_widget(w)
            return w

        lab("RSS feeds (one URL per line)")
        self.rss_in = area(cfg["rss"], 150)
        lab("Public Telegram channels (name only, one per line)")
        self.tg_ch_in = area(cfg["tg"], 64)
        row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(6))
        self.cc_btn = Pill(text="CRYPTOCOMPARE", font_size=sp(11), state="down" if cfg["cc"] else "normal")
        self.reddit_btn = Pill(text="REDDIT", font_size=sp(11), state="down" if cfg["reddit"] else "normal")
        for b in (self.cc_btn, self.reddit_btn):
            b._paint()
            row.add_widget(b)
        p.add_widget(row)
        lab("Optional: X (Twitter) API Bearer token + usernames (latest post of each, max 20)", 36)
        self.x_token_in = mk_input("X API Bearer Token (optional)", password=True,
                                   text=self.x_config.get("bearer_token", ""), size_hint_y=None, height=dp(44))
        p.add_widget(self.x_token_in)
        self.x_users_in = area(self.x_config.get("usernames", DEFAULT_X_USERS), 120)
        p.add_widget(Action(text="SAVE & CLOSE", accent=BLUE, size_hint_y=None, height=dp(42), font_size=sp(13),
                            on_press=lambda *a: self.news_save_sources()))
        lab("Sources are free except X. The model is a word-list heuristic: use it as one input, not as advice.", 36)
        return p

    def news_toggle_sources(self):
        if self.src_panel.parent is None:
            self.src_holder.add_widget(self.src_panel)
        else:
            self.src_holder.remove_widget(self.src_panel)

    def save_x_config(self):
        users = [u.strip().lstrip("@") for u in self.x_users_in.text.splitlines() if u.strip()][:20]
        self.x_config = {"bearer_token": self.x_token_in.text.strip(), "usernames": "\n".join(users)}
        return save_json("x_sentiment.json", self.x_config)

    def news_save_sources(self):
        self.news_cfg = {"rss": self.rss_in.text.strip(), "tg": self.tg_ch_in.text.strip(),
                         "cc": self.cc_btn.state == "down", "reddit": self.reddit_btn.state == "down"}
        ok = save_json("news_sources.json", self.news_cfg) and self.save_x_config()
        self.news_status.set("Sources saved." if ok else "Could not save sources.")
        if self.src_panel.parent is not None:
            self.src_holder.remove_widget(self.src_panel)
        self.news_refresh()

    def news_toggle_auto(self):
        if self._auto_ev is not None:
            self._auto_ev.cancel()
            self._auto_ev = None
        if self.auto_news_btn.state == "down":
            self._auto_ev = Clock.schedule_interval(lambda dt: self.news_refresh(), 300)

    def news_set_filter(self, key):
        self.news_filter = key
        self.news_render()

    def news_refresh(self):
        if self.news_busy:
            return
        self.news_busy = True
        self.news_status.set("Fetching news, Reddit, Telegram...")
        token = self.x_token_in.text.strip()
        users = [u.strip().lstrip("@") for u in self.x_users_in.text.splitlines() if u.strip()][:20]
        threading.Thread(target=self._news_thread, args=(dict(self.news_cfg), token, users), daemon=True).start()

    def _news_thread(self, cfg, token, users):
        try:
            items, ok, total, errs = fetch_news_all(cfg, token, users)
            fng = fetch_fng()
        except Exception as e:
            items, ok, total, errs, fng = [], 0, 0, [f"fatal: {type(e).__name__}"], ""
        Clock.schedule_once(lambda dt: self._news_done(items, ok, total, errs, fng), 0)

    def _news_done(self, items, ok, total, errs, fng):
        self.news_busy = False
        old_ids = {i["id"] for i in self.news_items}
        self.news_items = merge_news(self.news_items, items)
        save_json("news_cache.json", self.news_items)
        if fng:
            self.news_fng = fng
        info = f"{ok}/{total} sources OK"
        if errs:
            info += "  (failed: " + ", ".join(errs[:2]) + (" ..." if len(errs) > 2 else "") + ")"
        self.news_info = info + "  |  updated " + time.strftime("%H:%M")
        self.news_render()
        if self.alert_news_btn.state == "down":
            self._news_alerts([i for i in self.news_items if i["id"] not in old_ids])

    def _analysis(self, it):
        a = self._an_cache.get(it["id"])
        if a is None:
            a = analyze_item(it)
            self._an_cache[it["id"]] = a
            if len(self._an_cache) > 1500:
                self._an_cache = {}
        return a

    def _news_alerts(self, fresh):
        """Telegram alert for strong, fresh, price-relevant signals on the 5 main coins (max 3 per refresh)."""
        sent = 0
        now = time.time()
        for it in fresh:
            if sent >= 3 or it["id"] in self.news_alerted or now - it["ts"] > 7200:
                continue
            an = self._analysis(it)
            if not an["relevant"]:
                continue
            best = max(((c, d) for c, d in an["coins"].items() if c in MAIN_COINS),
                       key=lambda x: abs(x[1]["s"]), default=None)
            if best is None or abs(best[1]["s"]) < 0.7:
                continue
            c, d = best
            self.news_alerted.add(it["id"])
            sent += 1
            self.tg_send_async(f"NEWS SIGNAL  {c}  {sig_label(d['s'])} {int(abs(d['s']) * 100)}%\n{it['title']}\n"
                               f"{it['src']}  {it['url']}\nWord-list heuristic, not financial advice.", ttl=3600)
        if sent:
            save_json("news_alerted.json", list(self.news_alerted)[-500:])

    def _passes_filter(self, an):
        f = self.news_filter
        coins = an["coins"]
        if f == "ALL":
            return True
        if f == "OTHER":
            return any(c not in MAIN_COINS and c != "MARKET" for c in coins)
        if f == "MKT":
            return "MARKET" in coins
        return f in coins

    def news_render(self):
        now = time.time()
        pairs = [(it, self._analysis(it)) for it in self.news_items if now - it["ts"] <= NEWS_MAX_AGE]
        price_only = self.price_only_btn.state == "down"
        base = [(it, an) for it, an in pairs if an["coins"] and (an["relevant"] or not price_only)]
        agg = aggregate_signals(base, now)

        def tile(key, codes):
            sel = [agg[c] for c in codes if c in agg]
            if not sel:
                return "—", MUTED, 0
            n = sum(a["n"] for a in sel)
            s = sum(a["score"] * a["n"] for a in sel) / max(1, n)
            return f"{s:+.2f}", sig_color(s), n

        for key, b in self.badges.items():
            if key == "ALL":
                codes = list(agg)
            elif key == "MKT":
                codes = ["MARKET"]
            elif key == "OTHER":
                codes = [c for c in agg if c not in MAIN_COINS and c != "MARKET"]
            else:
                codes = [key]
            val, col, n = tile(key, codes)
            label = "BULL" if col == GREEN else "BEAR" if col == RED else "FLAT"
            b.text = f"{key}\n{label} {val}" if n else f"{key}\n—"
            b.paint(col, key == self.news_filter)

        shown = [(it, an) for it, an in base if self._passes_filter(an)][:NEWS_SHOWN]
        self.news_cards.clear_widgets()
        flt = self.news_filter if self.news_filter in agg else None
        for it, an in shown:
            coins = sorted(an["coins"].items(), key=lambda x: (x[0] != flt, -abs(x[1]["s"])))[:4]
            lines = []
            for c, d in coins:
                col = _hex(sig_color(d["s"]))
                why = ", ".join(d["why"])
                lines.append(f"[color={col}][b]{c}: {sig_label(d['s'])} {int(abs(d['s']) * 100)}%[/b][/color]"
                             + (f"  [color=8a94a8]{why}[/color]" if why else ""))
            top = coins[0][1]["s"] if coins else 0
            card = NewsCard(accent=sig_color(top), meta=f"{it['src']}  |  {ago(it['ts'])}",
                            title=it["title"], sig="\n".join(lines))
            if it.get("url"):
                card.bind(on_release=lambda inst, u=it["url"]: webbrowser.open(u))
            self.news_cards.add_widget(card)
        if not shown:
            self.news_cards.add_widget(TLabel("No matching items yet. Press REFRESH (needs internet).",
                                              size_hint_y=None, height=dp(44), font_size=sp(12), color=MUTED))
        self.news_status.set(f"{len(shown)} items  |  {self.news_fng}\n{self.news_info}".strip())

    def _build_settings(self):
        sv = ScrollView()
        box = BoxLayout(orientation="vertical", size_hint_y=None, padding=dp(10), spacing=dp(8))
        box.bind(minimum_height=box.setter("height"))
        st = self.settings if isinstance(self.settings, dict) else {}

        def lab(en, fa=None, h=None, **kw):
            # Accept both lab(english, height) and lab(english, persian, height).
            if h is None and isinstance(fa, (int, float)):
                h, fa = fa, None
            if h is None:
                h = 40
            w = TLabel(en, fa, size_hint_y=None, height=dp(h), **kw)
            box.add_widget(w)
            return w

        lab("Send predictions to a Telegram bot", 30,
            font_size=sp(15), bold=True)
        lab("1) In Telegram, message @BotFather, send /newbot and copy the token.\n"
            "2) Send any message (like /start) to your new bot.\n"
            "3) Paste the token here, then press FIND ID to fill the chat ID.\n"
            "4) Press SAVE, then SEND TEST.",
            120, font_size=sp(12), color=MUTED)

        row = BoxLayout(size_hint_y=None, height=dp(46), spacing=dp(6))
        self.tok_in = mk_input("Bot token", password=True, text=st.get("token", ""))
        row.add_widget(self.tok_in)
        row.add_widget(Action(text="PASTE", size_hint_x=0.28, font_size=sp(12),
                              on_press=lambda *a: self.paste_into(self.tok_in)))
        box.add_widget(row)

        row = BoxLayout(size_hint_y=None, height=dp(46), spacing=dp(6))
        self.chat_in = mk_input("Chat ID", text=st.get("chat_id", ""))
        row.add_widget(self.chat_in)
        row.add_widget(Action(text="FIND ID", size_hint_x=0.28, font_size=sp(12),
                              on_press=lambda *a: self.tg_find_id()))
        box.add_widget(row)

        self.auto_btn = Pill(text="AUTO-SEND WHEN SIGNAL CHANGES", accent=GREEN, size_hint_y=None,
                             height=dp(46), font_size=sp(13), state="down" if st.get("auto") else "normal")
        self.only_btn = Pill(text="ONLY SEND LONG / SHORT SIGNALS", accent=GREEN, size_hint_y=None,
                             height=dp(46), font_size=sp(13), state="down" if st.get("only") else "normal")
        box.add_widget(self.auto_btn)
        box.add_widget(self.only_btn)

        row = BoxLayout(size_hint_y=None, height=dp(46), spacing=dp(8))
        row.add_widget(Action(text="SAVE", accent=BLUE, font_size=sp(13),
                              on_press=lambda *a: self.save_settings()))
        row.add_widget(Action(text="SEND TEST", font_size=sp(13),
                              on_press=lambda *a: self.tg_test()))
        box.add_widget(row)

        self.tg_status = lab("", None, 56, font_size=sp(12.5))
        lab("The token is saved as plain text on this phone. Keep it secret and never share it "
            "(not even with an AI). If it leaks, revoke it in @BotFather. "
            "Telegram may need a VPN in some countries.",
            100, font_size=sp(11.5), color=MUTED)
        # ---------------- PAPER FUTURES SETTINGS (v21) ----------------
        pc = self.paper.cfg
        lab("PAPER futures trading (simulation only)", 30, font_size=sp(15), bold=True)
        lab("Used by the PAPER tab. Press SAVE PAPER to apply. Start balance applies on RESET. "
            "Defaults match Binance USDT-M regular fees.", 56, font_size=sp(11.5), color=MUTED)
        self.pp_in = {}
        for key, text in PAPER_FIELDS:
            prow = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(6))
            prow.add_widget(_flabel(text, 11.5, MUTED, size_hint_x=0.64))
            ti = mk_input("", text="%g" % pc[key], size_hint_x=0.36)
            self.pp_in[key] = ti
            prow.add_widget(ti)
            box.add_widget(prow)
        self.pp_size_btn = Pill(text="SIZE = MARGIN % x LEVERAGE  (off: risk % per trade)", accent=BLUE,
                                size_hint_y=None, height=dp(44), font_size=sp(11.5),
                                state="down" if pc["size_mode"] == "margin" else "normal")
        self.pp_notify_btn = Pill(text="SEND PAPER OPEN / CLOSE TO TELEGRAM", accent=GREEN,
                                  size_hint_y=None, height=dp(44), font_size=sp(11.5),
                                  state="down" if pc.get("notify") else "normal")
        box.add_widget(self.pp_size_btn)
        box.add_widget(self.pp_notify_btn)
        self._pp_tf, self._pp_risk = pc["tf"], pc["risk"]
        lab("Paper timeframe (prediction horizon) and risk profile", 26, font_size=sp(11), color=MUTED)
        tfs = ScrollView(size_hint_y=None, height=dp(48), do_scroll_x=True, do_scroll_y=False, bar_width=dp(2))
        trow = BoxLayout(spacing=dp(5), size_hint_x=None, size_hint_y=None, height=dp(40))
        trow.bind(minimum_width=trow.setter("width"))
        b = Pill(text="AUTO", group="ptf", allow_no_selection=False, accent=GREEN,
                 state="down" if self._pp_tf == "auto" else "normal", font_size=sp(11),
                 size_hint_x=None, width=dp(72))
        b.bind(on_press=lambda inst: setattr(self, "_pp_tf", "auto"))
        trow.add_widget(b)
        for tf_ in MODES:
            b = Pill(text=f"{tf_}>{span_short(tf_, MODES[tf_]['hz'])}", group="ptf", allow_no_selection=False,
                     state="down" if tf_ == self._pp_tf else "normal", font_size=sp(11),
                     size_hint_x=None, width=dp(72))
            b.bind(on_press=lambda inst, v=tf_: setattr(self, "_pp_tf", v))
            trow.add_widget(b)
        tfs.add_widget(trow)
        box.add_widget(tfs)
        lab("AUTO mode: the model may choose among these timeframes (the best expected profit wins)", 26,
            font_size=sp(11), color=MUTED)
        atf = ScrollView(size_hint_y=None, height=dp(48), do_scroll_x=True, do_scroll_y=False, bar_width=dp(2))
        arow = BoxLayout(spacing=dp(5), size_hint_x=None, size_hint_y=None, height=dp(40))
        arow.bind(minimum_width=arow.setter("width"))
        self._pp_autotfs = {}
        chosen = set(pc.get("auto_tfs") or [])
        for tf_ in MODES:
            b = Pill(text=tf_, accent=GREEN, state="down" if tf_ in chosen else "normal", font_size=sp(11),
                     size_hint_x=None, width=dp(58))
            self._pp_autotfs[tf_] = b
            arow.add_widget(b)
        atf.add_widget(arow)
        box.add_widget(atf)
        rrow = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(6))
        for key_, name_, col_ in (("low", "LOW", GREEN), ("mid", "MEDIUM", AMBER), ("high", "HIGH", RED)):
            b = Pill(text=name_, accent=col_, group="prisk", allow_no_selection=False,
                     state="down" if key_ == self._pp_risk else "normal", font_size=sp(12))
            b.bind(on_press=lambda inst, v=key_: setattr(self, "_pp_risk", v))
            rrow.add_widget(b)
        box.add_widget(rrow)
        self._pp_sens = pc.get("sens", "normal")
        lab("Signal filter sensitivity (more sensitive = more trades, but weaker ones)", 26, font_size=sp(11), color=MUTED)
        srow2 = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(4))
        scol = {"very_strict": BLUE, "strict": BLUE, "normal": GREEN, "relaxed": AMBER, "loose": RED}
        for k_ in SENS_ORDER:
            b = Pill(text=SENS_LEVELS[k_]["label"].replace("VERY STRICT", "V.STRICT"), accent=scol[k_], group="psens",
                     allow_no_selection=False, state="down" if k_ == self._pp_sens else "normal", font_size=sp(9.5))
            b.bind(on_press=lambda inst, v=k_: self._pp_set_sens(v))
            srow2.add_widget(b)
        box.add_widget(srow2)
        self.pp_sens_lbl = lab(sens_text(self._pp_sens), None, 44, font_size=sp(10.5), color=MUTED)
        box.add_widget(Action(text="SAVE PAPER SETTINGS", accent=BLUE, size_hint_y=None, height=dp(46),
                              font_size=sp(13), on_press=lambda *a: self.save_paper_cfg()))
        self.pp_status = lab("", None, 44, font_size=sp(12))
        lab("With risk sizing, leverage does not raise the loss per trade: it only sets how much margin "
            "is locked and how far away liquidation is. Trades are refused when liquidation would come "
            "before the stop. Switch to margin sizing to see leverage scale the position size.",
            90, font_size=sp(11), color=MUTED)
        sv.add_widget(box)
        return sv

    # ------------------------------------------------------------------
    #  PAPER TAB (v21): simulated futures trading
    # ------------------------------------------------------------------
    def _build_paper(self):
        root = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(6))
        root.add_widget(TLabel("PAPER futures trading  (simulation, no real orders)", size_hint_y=None,
                               height=dp(26), font_size=sp(15), bold=True))
        self.paper_status = TLabel("", size_hint_y=None, height=dp(40), font_size=sp(11.5), color=MUTED)
        root.add_widget(self.paper_status)
        row = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
        self.paper_auto_btn = Pill(text="AUTO TRADE", accent=GREEN, font_size=sp(12),
                                   state="down" if self.paper.auto else "normal")
        self.paper_auto_btn.bind(on_press=lambda *a: self.paper_toggle_auto())
        row.add_widget(self.paper_auto_btn)
        row.add_widget(Action(text="SCAN NOW", accent=BLUE, font_size=sp(12),
                              on_press=lambda *a: self.paper_scan_now()))
        row.add_widget(Action(text="TRADE LAST", accent=GREEN, font_size=sp(12),
                              on_press=lambda *a: self.paper_trade_last()))
        root.add_widget(row)
        row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(5))
        self.paper_close_btn = Action(text="CLOSE ALL", accent=AMBER, font_size=sp(12),
                                      on_press=lambda *a: self.paper_close_all())
        row.add_widget(self.paper_close_btn)
        row.add_widget(Action(text="RESUME", accent=BLUE, font_size=sp(12),
                              on_press=lambda *a: self.paper_resume()))
        self.paper_reset_btn = Action(text="RESET", font_size=sp(12), on_press=lambda *a: self.paper_reset())
        row.add_widget(self.paper_reset_btn)
        root.add_widget(row)
        sv = ScrollView(bar_width=dp(2))
        self.paper_box = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(8),
                                   padding=[0, 0, 0, dp(10)])
        self.paper_box.bind(minimum_height=self.paper_box.setter("height"))
        sv.add_widget(self.paper_box)
        root.add_widget(sv)
        self._paper_root = root
        self.paper_refresh()
        return root

    def _paper_pos_text(self, p):
        d = p["side"]
        mark = p.get("mark") or p["entry"]
        unreal = d * p["qty"] * (mark - p["entry"]) - p["funding"]
        roe = unreal / p["margin"] * 100 if p["margin"] else 0.0
        coin = p["sym"].split("/")[0]
        rd = p.get("r_dist") or abs(p["entry"] - p["sl"]) or 1.0
        now_r = d * (mark - p["entry"]) / rd
        trail = (f"  |  TRAILING ON (best {d * (p.get('best', p['entry']) - p['entry']) / rd:+.2f}R)"
                 if p.get("trail_on") else "")
        return (f"{coin} {'LONG' if d == 1 else 'SHORT'} x{p['lev']:g}  |  {p['tf']}  |  opened {utc_hm(p['t_open'])} UTC\n"
                f"entry {fmt_price(p['entry'])}  >  mark {fmt_price(mark)}   PnL {unreal:+,.2f} USDT ({roe:+.1f}% ROE, {now_r:+.2f}R)\n"
                f"SL {fmt_price(p['sl'])}  |  TP {fmt_price(p['tp'])}  |  LIQ {fmt_price(p['liq'])}{trail}\n"
                f"size {p['notional']:,.0f} USDT  margin {p['margin']:,.2f}  funding {p['funding']:+.3f}\n"
                f"planned time exit {utc_hm(p['exit_ms'])} UTC (can extend while in profit)")

    def _paper_pos_card(self, p):
        d = p["side"]
        mark = p.get("mark") or p["entry"]
        unreal = d * p["qty"] * (mark - p["entry"]) - p["funding"]
        card = Card(text=self._paper_pos_text(p), accent=GREEN if unreal >= 0 else RED, size_hint_y=None,
                    height=dp(134), font_size=sp(11), color=TEXT)
        self._paper_pos_cards[p["id"]] = card
        return card

    def _paper_closed_card(self, c):
        coin = c["sym"].split("/")[0]
        text = (f"{coin} {'LONG' if c['side'] == 1 else 'SHORT'} x{c['lev']:g}  |  {c['tf']}  |  {c['reason']}  |  "
                f"NET {c['net']:+,.2f} USDT ({c['roe']:+.1f}% ROE)\n"
                f"{fmt_price(c['entry'])} > {fmt_price(c['exit'])}   gross {c['gross']:+,.2f}   fees {c['fees']:.2f}   "
                f"funding {c['funding']:+.3f}\n"
                f"{utc_hm(c['t_open'])} > {utc_hm(c['t_close'])} UTC")
        return Card(text=text, accent=GREEN if c["net"] > 0 else RED, size_hint_y=None, height=dp(88),
                    font_size=sp(11), color=TEXT)

    # ---- helpers for the live / chart / brain parts ----
    def _paper_tfs(self):
        cfg = self.paper.cfg
        if cfg["tf"] != "auto":
            return [cfg["tf"] if cfg["tf"] in MODES else "1h"]
        tfs = [t for t in (cfg.get("auto_tfs") or []) if t in MODES] or ["1h"]
        with self.paper.lock:
            closed = list(self.paper.closed)
        ok = [t for t in tfs if not paper_tf_blocked(closed, t)]
        logged = getattr(self, "_tf_block_logged", set())
        for t in tfs:
            if t not in ok and t not in logged:
                logged.add(t)
                self.paper.think("SKIP", f"timeframe {t} paused: {TF_MIN_TRADES}+ closed trades and it is losing money")
            elif t in ok:
                logged.discard(t)
        self._tf_block_logged = logged
        return ok or tfs

    def _paper_set_state(self, text):
        def apply(dt):
            self.paper_state = text
            self._paper_live_text()
        Clock.schedule_once(apply, 0)

    def _paper_next_scan(self):
        now = int(time.time() * 1000)
        best = None
        for tf in self._paper_tfs():
            tfm = TF_MS[tf]
            nxt = (now // tfm + 1) * tfm + 6000
            if best is None or nxt < best[0]:
                best = (nxt, tf)
        if not best:
            return ""
        sec = max(0, (best[0] - now) // 1000)
        return f"{best[1]} in {sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{best[1]} in {sec // 60:d}:{sec % 60:02d}"

    def _paper_live_text(self):
        lb = self.paper_live_lbl
        if lb is None:
            return
        acc = self.paper
        sm = acc.summary()
        lb.text = (f"LIVE {time.strftime('%H:%M:%S', time.gmtime())} UTC  |  brain: {self.paper_state}"
                   f"  |  equity {sm['equity']:,.2f} ({sm['unreal']:+,.2f})"
                   + (f"  |  next scan {self._paper_next_scan()}" if acc.auto else "  |  AUTO is off"))

    def _paper_chart_target(self):
        acc = self.paper
        with acc.lock:
            positions, cands = list(acc.positions), list(acc.cands)
        pos = next((p for p in positions if p["id"] == self._paper_sel), None) or (positions[0] if positions else None)
        if pos:
            return pos["sym"], pos["tf"], pos
        if cands:
            return cands[0]["sym"], cands[0]["tf"], cands[0]
        return "BTC/USDT", self._paper_tfs()[0], None

    def _paper_chart_update(self):
        ch = self.paper_chart
        if ch is None:
            return
        sym, tf, item = self._paper_chart_target()
        df = self._dget((sym, tf))
        if df is None:
            self._paper_chart_fetch(sym, tf)
            ch.set_data(None)
            return
        levels, mark, t_open = [], None, None
        if item is not None and "entry" in item:
            levels = [(item["entry"], "ENTRY", TEXT, True), (item["sl"], "SL", RED, False),
                      (item["tp"], "TP", GREEN, False), (item["liq"], "LIQ", AMBER, True)]
            mark, t_open = item.get("mark"), item.get("t_open")
        elif item is not None:
            levels = [(item["price"], "SIGNAL", TEXT, True), (item["sl_px"], "SL", RED, False),
                      (item["tp_px"], "TP", GREEN, False)]
        ch.set_data(df, levels, mark, t_open)

    def _paper_chart_fetch(self, sym, tf):
        if self._chart_busy or time.time() - self._chart_fail.get((sym, tf), 0) < 60:
            return
        self._chart_busy = True

        def work():
            try:
                cur = self._dget((sym, tf))
                if cur is None:
                    self._dset((sym, tf), fetch_data(sym, tf, TF_DAYS[tf]))
                else:
                    self._dset((sym, tf), update_data(sym, tf, cur))
            except Exception:
                self._chart_fail[(sym, tf)] = time.time()
            finally:
                self._chart_busy = False
                Clock.schedule_once(lambda dt: self._paper_chart_update(), 0)
        threading.Thread(target=work, daemon=True).start()

    def _paper_live_tick(self, dt):
        acc = self.paper
        visible = self.car.current_slide is self._paper_root if self._paper_root is not None else False
        with acc.lock:
            syms = {p["sym"] for p in acc.positions}
        if not syms and not visible:
            return
        if self._paper_live_busy:
            return
        sym, tf, item = self._paper_chart_target()
        if visible:
            syms = set(syms) | {sym}
        if visible and time.time() - self._chart_ts > 60:
            self._chart_ts = time.time()
            self._paper_chart_fetch(sym, tf)
        self._paper_live_busy = True

        def work():
            prices = {}
            for sy in syms:
                try:
                    prices[sy] = paper_fetch_price(sy)
                except Exception:
                    pass
            Clock.schedule_once(lambda dt: self._paper_live_apply(prices), 0)
        threading.Thread(target=work, daemon=True).start()

    def _paper_live_apply(self, prices):
        self._paper_live_busy = False
        acc = self.paper
        with acc.lock:
            for p in acc.positions:
                px = prices.get(p["sym"])
                if px and px > 0:
                    p["mark"] = px
            positions = list(acc.positions)
        for p in positions:
            card = self._paper_pos_cards.get(p["id"])
            if card is not None:
                card.text = self._paper_pos_text(p)
        self._paper_live_text()
        self._paper_chart_update()

    @staticmethod
    def _esc(t):
        return str(t).replace("&", "&amp;").replace("[", "&bl;").replace("]", "&br;")

    def _paper_brain_markup(self, n=40):
        colors = {"SCAN": "9aa6bd", "CANDIDATE": "4d8dff", "REJECT": "f2b233", "PICK": "b79cff", "OPEN": "27c280",
                  "CLOSE": "e6edf7", "MANAGE": "f2b233", "SKIP": "f2b233", "ERROR": "ee4d59"}
        with self.paper.lock:
            th = list(self.paper.thoughts[-n:])
        if not th:
            return "No thoughts yet. Turn AUTO TRADE on or press SCAN NOW."
        rows = []
        for e in reversed(th):
            col = colors.get(e.get("k"), "9aa6bd")
            rows.append(f"[color=#{col}][b]{time.strftime('%H:%M', time.gmtime(e['t'] / 1000))} {e.get('k', '')}[/b][/color]"
                        f"  {self._esc(e.get('x', ''))}")
        return "\n".join(rows)

    def _paper_calc_text(self):
        acc, cfg = self.paper, self.paper.cfg
        with acc.lock:
            positions, cands, closed = list(acc.positions), list(acc.cands[:4]), list(acc.closed)
        out = ["HOW A TRADE IS CHOSEN",
               "1) model gives calibrated P(win) for LONG and SHORT on every coin x timeframe",
               "2) EV = P*TP - (1-P)*SL - cost      (all in % of price)",
               "3) score = EV / sqrt(hold hours)    -> best score is traded, EV <= 0 is never traded",
               "4) qty = risk USDT / (SL dist + stop slip + fees)   liq = entry*(1 - side*(1/lev - mmr))",
               "5) after +%gR the stop goes to breakeven and trails %gR behind the best price" % (cfg["be_at"], cfg["trail_r"]),
               ""]
        for p in positions:
            c = p.get("calc") or {}
            coin = p["sym"].split("/")[0]
            out.append(f"OPEN {coin} {'LONG' if p['side'] == 1 else 'SHORT'} {p['tf']}")
            if c.get("edge"):
                out += ["  " + x for x in paper_edge_lines(c["edge"])]
            if c.get("risk_amt"):
                out += [f"  risk {c['risk_pct']:.2f}% x equity {c['eq']:,.2f} = {c['risk_amt']:.2f} USDT",
                        f"  loss/unit = SL dist {c['sl_dist']:.4f} + stop slip {p['entry'] * c['sslip']:.4f}"
                        f" + fees {p['entry'] * c['taker'] + p['sl'] * c['taker']:.4f} = {c['per_unit']:.4f}",
                        f"  qty = {c['risk_amt']:.2f} / {c['per_unit']:.4f} = {p['qty']:g}   notional {p['notional']:,.0f}"
                        f"   margin {p['margin']:,.2f}   liq {fmt_price(p['liq'])}"]
            out.append("")
        if cands:
            out.append("LATEST CANDIDATES (best score first)")
            for c in sorted(cands, key=lambda z: z["score"], reverse=True):
                out.append(f"  {c['sym'].split('/')[0]} {c['tf']} {'LONG' if c['side'] == 1 else 'SHORT'}: "
                           f"P {c['pw'] * 100:.0f}% (be {c['be_p'] * 100:.0f}%)  EV {c['ev']:+.2f}%  "
                           f"hold {c['hold_h']:.1f}h  score {c['score']:+.3f}")
            out.append("")
        st = paper_tf_stats(closed)
        if st:
            out.append("RESULT PER TIMEFRAME (closed trades)")
            for tf in sorted(st, key=lambda t: TF_MIN.get(t, 0)):
                o = st[tf]
                pf = o["gw"] / o["gl"] if o["gl"] > 0 else float("inf")
                out.append(f"  {tf:>4}  n={o['n']:<3} win {o['w'] / o['n'] * 100:3.0f}%  net {o['net']:+9.2f}  "
                           f"PF {'inf' if pf == float('inf') else f'{pf:.2f}'}")
        return "\n".join(out)

    def _paper_filter_panel(self):
        acc, cfg = self.paper, self.paper.cfg
        stc = {"ok": GREEN, "near": AMBER, "fail": RED}
        sens = cfg.get("sens", "normal")
        pnl = Panel(accent=AMBER)
        pnl.add_widget(_alabel(f"FILTERS  |  sensitivity {SENS_LEVELS.get(sens, SENS_LEVELS['normal'])['label']}", 11, TEXT, bold=True))
        pnl.add_widget(_alabel(sens_text(sens), 9.5, MUTED))
        pnl.add_widget(_alabel("GREEN = passes   YELLOW = missed by a small margin   RED = clearly blocked. "
                               "A trade opens only when every cell is green.", 9.5, MUTED))
        # --- account gates ---
        acc._roll_day()
        s = acc.summary()
        se = float(acc.day.get("start_eq") or 0)
        day_loss = max(0.0, (se - s["equity"]) / se * 100) if se > 0 else 0.0
        dd = max(0.0, (acc.peak - s["equity"]) / acc.peak * 100) if acc.peak > 0 else 0.0
        trades = int(acc.day.get("trades", 0))

        def gate(used, limit):
            if limit <= 0:
                return AMBER
            r_ = used / limit
            return RED if r_ >= 1 else AMBER if r_ >= 0.7 else GREEN
        gates = [("OPEN POS", f"{len(acc.positions)}/{int(cfg['max_open'])}", gate(len(acc.positions), cfg["max_open"])),
                 ("TRADES TODAY", f"{trades}/{int(cfg['max_trades_day'])}", gate(trades, cfg["max_trades_day"])),
                 ("DAY LOSS", f"{day_loss:.1f}%/{cfg['daily_loss']:g}%", gate(day_loss, cfg["daily_loss"])),
                 ("DRAWDOWN", f"{dd:.1f}%/{cfg['max_dd']:g}%", RED if acc.halt else gate(dd, cfg["max_dd"]))]
        pnl.add_widget(_alabel("ACCOUNT GATES", 10, MUTED, bold=True))
        row = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(3))
        for name, val, col in gates:
            cell = BoxLayout(orientation="vertical", spacing=0)
            cell.add_widget(FCell(name, None, 8.5))
            cell.add_widget(FCell(val, col, 10, True))
            row.add_widget(cell)
        pnl.add_widget(row)
        # --- per coin x timeframe matrix ---
        with acc.lock:
            rows = sorted(acc.fstate.items(), key=lambda kv: -kv[1].get("t", 0))[:12]
        pnl.add_widget(_alabel("MODEL FILTERS (latest scan per coin and timeframe)", 10, MUTED, bold=True))
        if not rows:
            pnl.add_widget(_alabel("No scan yet. Turn AUTO TRADE on or press SCAN NOW.", 10.5, MUTED))
            return pnl
        names = ["VOLATILITY", "TARGET SIZE", "CONFIDENCE", "DIRECTION", "WIN CHANCE", "EV (paper)"]
        short = {"VOLATILITY": "VOL", "TARGET SIZE": "TARGET", "CONFIDENCE": "CONF", "DIRECTION": "DIR",
                 "WIN CHANCE": "WIN%", "EV (paper)": "EV"}
        hdr = BoxLayout(size_hint_y=None, height=dp(22), spacing=dp(2))
        hdr.add_widget(FCell("", None, 9, size_hint_x=1.5))
        for n in names:
            hdr.add_widget(FCell(short[n], None, 9, True))
        pnl.add_widget(hdr)
        tally = {n: [0, 0, 0] for n in names}
        for key, e in rows:
            sym, tf = key.split("|")
            line = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(2))
            line.add_widget(FCell(f"{sym.split('/')[0]} {tf}\n{'LONG' if e.get('side') == 1 else 'SHORT'}", None, 9, True, size_hint_x=1.5))
            by = {it["k"]: it for it in e.get("items", [])}
            for n in names:
                it = by.get(n)
                if it is None:
                    line.add_widget(FCell("-", None, 9))
                    continue
                tally[n][("ok", "near", "fail").index(it["st"])] += 1
                line.add_widget(FCell(f"{it['v']}\n{str(it['need']).replace('>=', '>')}", stc[it["st"]], 8.5))
            pnl.add_widget(line)
        tot = BoxLayout(size_hint_y=None, height=dp(22), spacing=dp(2))
        tot.add_widget(FCell("red count", None, 8.5, size_hint_x=1.5))
        worst = max(names, key=lambda n: tally[n][2])
        for n in names:
            tot.add_widget(FCell(str(tally[n][2]), RED if (tally[n][2] and n == worst) else None, 9, True))
        pnl.add_widget(tot)
        need = " | ".join(f"{short[n]} {next((it['need'] for _, e in rows for it in e.get('items', []) if it['k'] == n), '')}"
                          for n in names)
        pnl.add_widget(_alabel("Needed: " + need, 9, MUTED))
        if tally[worst][2]:
            pnl.add_widget(_alabel(f"Biggest blocker right now: {worst}. If trades are too rare, raise the sensitivity in "
                                   f"SETTINGS > Paper.", 10, AMBER))
        # --- which timeframes can clear break-even at all ---
        with acc.lock:
            allrows = list(acc.fstate.items())
        agg = {}
        for key, e in allrows:
            tf_ = key.split("|")[1]
            w = next((it for it in e.get("items", []) if it["k"] == "WIN CHANCE" and "n" in it), None)
            if not w:
                continue
            a = agg.setdefault(tf_, {"atr": [], "ca": [], "need": [], "best": -1.0})
            a["atr"].append(float(e.get("atr", 0.0)))
            a["ca"].append(float(e.get("cost_atr", 0.0)))
            a["need"].append(w["nn"])
            a["best"] = max(a["best"], w["n"])
        if agg:
            pnl.add_widget(_alabel("TIMEFRAME VIABILITY - can the model clear break-even at all?", 10, MUTED, bold=True))
            hdr2 = BoxLayout(size_hint_y=None, height=dp(22), spacing=dp(2))
            for t_ in ("TF", "ATR", "COST/ATR", "NEED", "BEST", "VERDICT"):
                hdr2.add_widget(FCell(t_, None, 8.5, True))
            pnl.add_widget(hdr2)
            for tf_ in sorted(agg, key=lambda t: TF_MIN.get(t, 0)):
                a = agg[tf_]
                need = sum(a["need"]) / len(a["need"])
                gap = a["best"] - need
                col = GREEN if gap >= 0 else AMBER if gap >= -5 else RED
                verdict = "OK" if gap >= 0 else ("CLOSE" if gap >= -5 else "NO")
                r2 = BoxLayout(size_hint_y=None, height=dp(28), spacing=dp(2))
                for txt, c_ in ((tf_, None), (f"{sum(a['atr']) / len(a['atr']):.2f}%", None),
                                (f"{sum(a['ca']) / len(a['ca']):.1f}x", None), (f"{need:.0f}%", None),
                                (f"{a['best']:.0f}%", None), (verdict, col)):
                    r2.add_widget(FCell(txt, c_, 9.5, c_ is not None))
                pnl.add_widget(r2)
            pnl.add_widget(_alabel("NEED = win chance required to break even (grows when the round-trip cost eats a large part "
                                   "of one ATR). BEST = highest win chance the model reached on that timeframe. "
                                   "COST/ATR above ~1x means short timeframes are nearly hopeless.", 9, MUTED))
        return pnl

    def paper_refresh(self):
        acc = self.paper
        s = acc.summary()
        cfg = acc.cfg
        if cfg["tf"] == "auto":
            tfdesc = "AUTO-TF " + "/".join(self._paper_tfs())
        else:
            m_ = MODES.get(cfg["tf"]) or MODES[next(iter(MODES))]
            tfdesc = f"{cfg['tf']} > {m_['name']}"
        head = (f"{'AUTO ON' if acc.auto else 'AUTO OFF'}  |  {tfdesc}  |  risk {cfg['risk']}  |  "
                f"{cfg['leverage']:g}x isolated  |  positions {len(acc.positions)}/{int(cfg['max_open'])}")
        if acc.halt:
            head += "\nPAUSED: " + acc.halt["msg"]
        self.paper_status.color = RED if acc.halt else MUTED
        self.paper_status.set(head)
        box = self.paper_box
        box.clear_widgets()
        self._paper_pos_cards = {}

        def pc(v):
            return GREEN if v > 0 else RED if v < 0 else TEXT

        self.paper_live_lbl = _alabel("", 10.5, BLUE)
        box.add_widget(self.paper_live_lbl)
        self._paper_live_text()

        card = Panel(accent=GREEN if s["ret"] >= 0 else RED)
        pf = s["pf"]
        pf_txt = "—" if pf is None else ("inf" if pf == float("inf") else f"{pf:.2f}")
        card.add_widget(tile_grid([
            ("EQUITY", f"{s['equity']:,.2f}", TEXT),
            ("UNREALIZED", f"{s['unreal']:+,.2f}", pc(s["unreal"])),
            ("RETURN", f"{s['ret']:+.2f}%", pc(s["ret"])),
            ("BALANCE", f"{s['wallet']:,.2f}", TEXT),
            ("MARGIN USED", f"{s['margin']:,.2f}", TEXT),
            ("AVAILABLE", f"{s['avail']:,.2f}", TEXT),
            ("TRADES", str(s["n"]), TEXT),
            ("WIN RATE", "—" if s["win"] is None else f"{s['win']:.0f}%", TEXT),
            ("PROFIT FACTOR", pf_txt, TEXT if pf is None else (GREEN if pf >= 1.1 else AMBER if pf >= 1 else RED)),
            ("MAX DRAWDOWN", f"-{s['dd']:.1f}%", RED if s["dd"] > 0.05 else MUTED),
            ("FEES PAID", f"{s['fees']:,.2f}", AMBER),
            ("FUNDING PAID", f"{s['funding']:+,.2f}", AMBER)]))
        if len(acc.eq_curve) > 1:
            card.add_widget(_alabel("BALANCE after each closed trade", 9.5, MUTED))
            ec = EquityChart(size_hint_y=None, height=0)
            ec.set_data(acc.eq_curve, acc.start)
            card.add_widget(ec)
        if acc.halt:
            card.add_widget(chip_row([Chip("NEW ENTRIES PAUSED", RED)]))
        sizing = (f"margin {cfg['margin_pct']:g}% x {cfg['leverage']:g}x" if cfg["size_mode"] == "margin"
                  else f"risk {PROFILES[cfg['risk']]['risk'] * 100:.1f}% of equity per trade")
        card.add_widget(_alabel(
            f"taker {cfg['taker_fee']:g}%  maker {cfg['maker_fee']:g}%  slippage {cfg['slip_bps']:g} bps "
            f"(stops x{cfg['stop_slip_mult']:g})  maintenance margin {cfg['mmr']:g}%  |  sizing: {sizing}  |  "
            f"funding every 8h (real rate when available, else {cfg['funding_default']:g}%)  |  "
            f"exits are checked on real 1-minute candles, stop before target. Prices are Binance SPOT, "
            f"used as a proxy for futures.", 10, MUTED))
        box.add_widget(card)
        with acc.lock:
            positions, closed, logs = list(acc.positions), list(acc.closed[-25:]), list(acc.log[-6:])

        # ---- live chart ----
        box.add_widget(_alabel("TRADE CHART  (white = entry, red = stop, green = target, amber = liquidation, blue = live price)",
                               10.5, MUTED, bold=True))
        if positions:
            srow = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(5))
            for p in positions:
                srow.add_widget(Action(text=f"{p['sym'].split('/')[0]} {'L' if p['side'] == 1 else 'S'} {p['tf']}",
                                       accent=GREEN if p["side"] == 1 else RED, font_size=sp(11),
                                       on_press=lambda inst, pid=p["id"]: (setattr(self, "_paper_sel", pid),
                                                                             self._paper_chart_update())))
            box.add_widget(srow)
        else:
            box.add_widget(_alabel("No open position: showing the best current candidate (or BTC) with its planned levels.",
                                   10, MUTED))
        self.paper_chart = TradeChart(size_hint_y=None, height=dp(260))
        box.add_widget(self.paper_chart)
        self._paper_chart_update()

        box.add_widget(_alabel(f"OPEN POSITIONS ({len(positions)})", 11, MUTED, bold=True))
        if not positions:
            box.add_widget(_alabel("None. Turn AUTO TRADE on, or press TRADE LAST after a PREDICT.", 11.5, MUTED))
        for p in positions:
            box.add_widget(self._paper_pos_card(p))

        box.add_widget(self._paper_filter_panel())

        # ---- calculations + brain ----
        trow = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(5))
        b1 = Pill(text="CALCULATIONS", accent=BLUE, font_size=sp(11.5), state="down" if self._paper_show_calc else "normal")
        b1.bind(on_press=lambda inst: (setattr(self, "_paper_show_calc", inst.state == "down"), self.paper_refresh()))
        b2 = Pill(text="BRAIN (thoughts)", accent=BLUE, font_size=sp(11.5), state="down" if self._paper_show_brain else "normal")
        b2.bind(on_press=lambda inst: (setattr(self, "_paper_show_brain", inst.state == "down"), self.paper_refresh()))
        trow.add_widget(b1)
        trow.add_widget(b2)
        box.add_widget(trow)
        if self._paper_show_calc:
            cp = Panel(accent=BLUE)
            cp.add_widget(_alabel(self._paper_calc_text(), 10, TEXT))
            box.add_widget(cp)
        if self._paper_show_brain:
            bp = Panel(accent=GREEN)
            bp.add_widget(_alabel("BRAIN - why the bot did or did not trade (newest first). These are the model's own "
                                  "numbers and rules written out, not free-form reasoning.", 10, MUTED))
            bp.add_widget(_alabel(self._paper_brain_markup(), 10.5, TEXT, markup=True))
            box.add_widget(bp)

        box.add_widget(_alabel(f"CLOSED TRADES (last {len(closed)})", 11, MUTED, bold=True))
        for c in reversed(closed):
            box.add_widget(self._paper_closed_card(c))
        if logs:
            box.add_widget(_alabel("LOG", 11, MUTED, bold=True))
            box.add_widget(_alabel("\n".join(logs), 10, MUTED))

    def paper_toggle_auto(self):
        self.paper.auto = self.paper_auto_btn.state == "down"
        self.paper.save()
        if self.paper.auto:
            cfg = self.paper.cfg
            self.status.set(f"Paper auto-trade ON: scans {cfg['tf']} candles of {len(SYMBOLS)} coins after each close.")
            self._paper_kick()
        else:
            self.status.set("Paper auto-trade OFF (open positions are still managed).")
        self.paper_refresh()

    def paper_scan_now(self):
        if self._paper_busy:
            self.status.set("Paper: a scan is already running.")
            return
        self.status.set("Paper: scanning all coins now (predictions can take a while)...")
        self._paper_kick(force=True)

    def _paper_kick(self, force=False):
        acc = self.paper
        if self._paper_busy:
            return
        if not force and not (acc.positions or acc.auto):
            return
        self._paper_busy = True
        threading.Thread(target=self._paper_worker, args=(force,), daemon=True).start()

    def _paper_refresh_data(self, tf):
        for t in SYMBOLS:
            try:
                if self._dget((t, tf)) is None:
                    self._dset((t, tf), fetch_data(t, tf, TF_DAYS[tf]))
                self._dset((t, tf), update_data(t, tf, self._dget((t, tf))))
            except Exception:
                continue

    def _paper_predict(self, s, tf, key):
        try:
            raw = self._dget((s, tf))
            if raw is None:
                raise RuntimeError("no data")
            if s not in self.fund:
                try:
                    fd = fetch_funding(s)
                    if fd is not None:
                        self.fund[s] = fd
                except Exception:
                    pass
            return predict_now(raw, paper_profile(key, self.paper.cfg.get("sens", "normal")), MODES[tf], s,
                               self._peers(tf), dict(self.fund))
        except Exception as e:
            return {"err": f"{type(e).__name__}: {e}"}

    def _paper_scan(self, acc, force, events, errs):
        """Scan every coin on every allowed timeframe, rank the signals by expected profit, open the best ones."""
        key = acc.cfg["risk"]
        auto_tf = acc.cfg["tf"] == "auto"
        now = int(time.time() * 1000)
        cands, opened, skipped = [], 0, 0
        for tf in self._paper_tfs():
            mode, tfm = MODES[tf], TF_MS[tf]
            last_open = (now // tfm) * tfm - tfm            # open time of the latest CLOSED candle
            if not force and now < last_open + tfm + 6000:
                continue
            fresh = False
            for s in SYMBOLS:
                k = f"{s}|{tf}"
                coin = s.split("/")[0]
                if not force and acc.scanned.get(k, 0) >= last_open:
                    continue
                ok, why = acc.can_open(s)
                if not ok:
                    if "already open" in why:
                        acc.scanned[k] = last_open
                        continue
                    acc.think("SKIP", f"{tf} scan stopped: {why}")
                    break                                    # paused / max positions: nothing to scan for
                if not fresh:
                    self._paper_set_state(f"loading {tf} candles")
                    self._paper_refresh_data(tf)
                    fresh = True
                self._paper_set_state(f"thinking about {coin} {tf}")
                r = self._paper_predict(s, tf, key)
                acc.scanned[k] = last_open
                if "err" in r:
                    errs.append(f"{s}: {r['err']}")
                    acc.think("ERROR", f"{coin} {tf}: {r['err']}")
                    continue
                if (not auto_tf) or r["side"] != 0:
                    Clock.schedule_once(lambda dt, s=s, mode=mode, r=r: self.on_prediction(s, mode, key, r), 0)
                edge = paper_edge(r, PROFILES[key], mode, acc.cfg)
                fl = r.get("filters") or {}
                items = list(fl.get("items") or [])
                if edge:
                    items.append({"k": "EV (paper)", "v": f"{edge['ev']:+.2f}%", "need": ">0%",
                                  "st": "ok" if edge["ev"] > 0 else ("near" if edge["ev"] > -0.05 else "fail")})
                acc.set_filters(s, tf, fl.get("side", r["side"]), items, fl.get("atr", 0.0), fl.get("cost_atr", 0.0))
                if r["side"] == 0:
                    pu, pd_ = r["p_up"] * 100, r["p_dn"] * 100
                    acc.think("REJECT", f"{coin} {tf}: no trade (P up {pu:.0f}% / down {pd_:.0f}%) - "
                                        f"{(r.get('reasons') or ['no signal'])[0]}")
                    continue
                if not edge:
                    continue
                price = r["price"]
                cands.append({"sym": s, "tf": tf, "mode": mode, "r": r, "edge": edge})
                acc.think("CANDIDATE", f"{coin} {tf} {'LONG' if r['side'] == 1 else 'SHORT'}: P(win) {edge['pw'] * 100:.0f}% "
                                       f"vs break-even {edge['be_p'] * 100:.0f}% | TP {edge['tp']:.2f}% SL {edge['sl']:.2f}% "
                                       f"cost {edge['cost']:.2f}% | EV {edge['ev']:+.3f}% | hold {edge['hold_h']:.1f}h | "
                                       f"score {edge['score']:+.3f}")
        if not cands:
            return opened, skipped
        cands.sort(key=lambda c: c["edge"]["score"], reverse=True)
        acc.set_cands([{"sym": c["sym"], "tf": c["tf"], "side": c["r"]["side"], "pw": c["edge"]["pw"],
                        "be_p": c["edge"]["be_p"], "ev": c["edge"]["ev"], "ev_r": c["edge"]["ev_r"],
                        "score": c["edge"]["score"], "hold_h": c["edge"]["hold_h"], "price": c["r"]["price"],
                        "sl_px": c["r"]["sl"], "tp_px": c["r"]["tp"], "t": now} for c in cands])
        if len(cands) > 1:
            acc.think("PICK", "ranking by score: " + " > ".join(
                f"{c['sym'].split('/')[0]} {c['tf']} ({c['edge']['score']:+.3f})" for c in cands))
        for c in cands:
            coin, e = c["sym"].split("/")[0], c["edge"]
            if e["ev"] <= 0:
                acc.think("REJECT", f"{coin} {c['tf']}: EV {e['ev']:+.3f}% is not positive after paper costs")
                skipped += 1
                continue
            price = None
            try:
                price = paper_fetch_price(c["sym"])
            except Exception:
                pass
            pos, why = acc.open_from_signal(c["sym"], c["tf"], c["mode"], key, c["r"], price, late_ok=force)
            if pos:
                opened += 1
                events.append(paper_fmt_open(pos))
            else:
                skipped += 1
                acc.think("SKIP", f"{coin} {c['tf']}: not opened - {why}")
                acc.note(f"{coin} signal skipped: {why}")
        return opened, skipped

    def _paper_worker(self, force):
        acc, events, errs = self.paper, [], []
        opened = skipped = 0
        try:
            self._paper_set_state("checking open positions")
            for rec in acc.update(paper_fetch_bars, paper_fetch_price, dict(self.fund)):
                events.append(paper_fmt_close(rec))
            if acc.auto or force:
                o_, k_ = self._paper_scan(acc, force, events, errs)
                opened += o_
                skipped += k_
        except Exception as e:
            errs.append(f"{type(e).__name__}: {e}")
        finally:
            acc.save()
            Clock.schedule_once(lambda dt: self._paper_after(events, opened, skipped, errs), 0)

    def _paper_after(self, events, opened, skipped, errs):
        self._paper_busy = False
        self.paper_state = "idle"
        self.paper_refresh()
        if errs:
            self.status.set("Paper error: " + errs[0])
        elif opened or skipped:
            self.status.set(f"Paper: opened {opened}, skipped {skipped} (reasons are in the PAPER log)")
        for ev in events:
            self._paper_notify(ev)

    def _paper_notify(self, text):
        if not self.paper.cfg.get("notify"):
            return
        tok, chat = self.tg_creds()
        if tok and chat:
            self.tg_send_async(text, ttl=OUTBOX_TTL)

    def paper_trade_last(self):
        if not self.last_pred:
            self.status.set("Run PREDICT first, then press TRADE LAST.")
            return
        s, mode, key, r = self.last_pred
        if not r.get("side"):
            self.status.set("The last prediction is NO TRADE: nothing to open.")
            return
        threading.Thread(target=self._paper_manual_thread, args=(s, mode, key, r), daemon=True).start()

    def _paper_manual_thread(self, s, mode, key, r):
        price = None
        try:
            price = paper_fetch_price(s)
        except Exception:
            pass
        pos, why = self.paper.open_from_signal(s, mode["tf"], mode, key, r, price, late_ok=True)
        self.paper.save()
        Clock.schedule_once(lambda dt: self._paper_manual_done(s, pos, why), 0)

    def _paper_manual_done(self, s, pos, why):
        self.paper_refresh()
        if pos:
            self.status.set(f"Paper position opened on {s.split('/')[0]} (see PAPER tab)")
            self._paper_notify(paper_fmt_open(pos))
        else:
            self.status.set(f"Paper: not opened - {why}")

    def paper_close_all(self):
        if not self.paper.positions:
            self.status.set("Paper: no open positions.")
            return
        if self.paper_close_btn.text != "TAP AGAIN":
            self.paper_close_btn.text = "TAP AGAIN"
            Clock.schedule_once(lambda dt: setattr(self.paper_close_btn, "text", "CLOSE ALL"), 3)
            return
        self.paper_close_btn.text = "CLOSE ALL"

        def work():
            prices = {}
            for p in list(self.paper.positions):
                try:
                    prices[p["sym"]] = paper_fetch_price(p["sym"])
                except Exception:
                    pass
            recs = self.paper.close_all(prices)
            Clock.schedule_once(lambda dt: self._paper_closed_manual(recs), 0)
        threading.Thread(target=work, daemon=True).start()

    def _paper_closed_manual(self, recs):
        self.paper_refresh()
        self.status.set(f"Paper: closed {len(recs)} position(s) at market.")
        for c in recs:
            self._paper_notify(paper_fmt_close(c))

    def paper_resume(self):
        self.paper.resume()
        self.status.set("Paper: entries resumed.")
        self.paper_refresh()

    def paper_reset(self):
        if self.paper_reset_btn.text != "TAP AGAIN":
            self.paper_reset_btn.text = "TAP AGAIN"
            Clock.schedule_once(lambda dt: setattr(self.paper_reset_btn, "text", "RESET"), 3)
            return
        self.paper_reset_btn.text = "RESET"
        self.paper.reset()
        self.status.set(f"Paper account reset to {self.paper.start:,.0f} USDT.")
        self.paper_refresh()

    def _pp_set_sens(self, v):
        self._pp_sens = v
        try:
            self.pp_sens_lbl.set(sens_text(v))
        except Exception:
            pass

    def save_paper_cfg(self):
        new = {}
        labels = dict(PAPER_FIELDS)
        for k, ti in self.pp_in.items():
            try:
                v = float(str(ti.text).replace(",", ".").strip())
            except Exception:
                self.pp_status.set(f"Invalid number: {labels[k]}")
                return
            lo, hi = PAPER_LIMITS[k]
            v = min(max(v, lo), hi)
            if k in ("max_open", "max_trades_day"):
                v = int(v)
            new[k] = v
            ti.text = "%g" % v
        new["size_mode"] = "margin" if self.pp_size_btn.state == "down" else "risk"
        new["notify"] = self.pp_notify_btn.state == "down"
        new["tf"], new["risk"] = self._pp_tf, self._pp_risk
        new["sens"] = self._pp_sens
        if new["sens"] != self.paper.cfg.get("sens", "normal") or new["risk"] != self.paper.cfg.get("risk"):
            self.paper.scanned = {}           # rescan with the new filters on the next tick
            self.paper.think("SCAN", f"sensitivity set to {SENS_LEVELS[new['sens']]['label']}: {sens_text(new['sens'])}")
        new["auto_tfs"] = [t for t, b in self._pp_autotfs.items() if b.state == "down"] or ["1h"]
        self.paper.set_cfg(new)
        self.pp_status.set("Paper settings saved. Open positions keep the leverage they were opened with.")
        self.paper_refresh()

    def tg_creds(self):
        return str(self.tok_in.text or "").strip(), str(self.chat_in.text or "").strip()

    def paste_into(self, field):
        try:
            field.text = (Clipboard.paste() or "").strip()
        except Exception:
            pass

    def save_settings(self):
        self.settings = {"token": self.tok_in.text.strip(), "chat_id": self.chat_in.text.strip(),
                         "auto": self.auto_btn.state == "down", "only": self.only_btn.state == "down"}
        ok = save_json("settings.json", self.settings)
        self.tg_status.set("Saved locally." if ok else "Could not save the file.")

    def _tg_msg(self, en, fa=None):
        self.tg_status.set(en, fa)
        self.status.set(en, fa)

    def tg_test(self):
        self.tg_send_async("✅ Pooya Crypto Lab: Telegram connection works.")

    def tg_send_last(self):
        if not self.last_pred:
            self.status.set("Run PREDICT first.")
            return
        s, mode, key, r = self.last_pred
        self.tg_send_async(format_msg(s, mode, key, r), ttl=msg_ttl(mode))

    def tg_send_async(self, text, ttl=OUTBOX_TTL):
        """Persist the message first; transient failures are retried until it goes stale (then it is dropped)."""
        token, chat = self.tg_creds()
        if not token or not chat:
            self._tg_msg("Set BOTH bot token and chat ID in SETTINGS, then SAVE.")
            return
        with self.outbox_lock:
            self.outbox.append({"chat_id": chat, "text": str(text), "created": time.time(), "ttl": ttl,
                                "attempts": 0, "next_attempt": 0})
            self.outbox = self.outbox[-200:]
            save_json("telegram_outbox.json", self.outbox)
        self._drain_outbox()

    def _drain_outbox(self):
        start, item, delay = False, None, 0.0
        with self.outbox_lock:
            now = time.time()
            fresh = [it for it in self.outbox
                     if now - float(it.get("created", now)) <= float(it.get("ttl", OUTBOX_TTL))]
            dropped = len(self.outbox) - len(fresh)
            if dropped:
                self.outbox = fresh
                save_json("telegram_outbox.json", self.outbox)
            token, _ = self.tg_creds()
            if token and self.outbox and not self.outbox_busy:
                item = self.outbox[0]
                delay = max(0.0, float(item.get("next_attempt", 0)) - now)
                self.outbox_busy = True
                start = True
        if dropped:
            self._tg_msg(f"Dropped {dropped} stale Telegram message(s): signals expire.")
        if start:
            threading.Thread(target=self._outbox_worker, args=(token, item, delay), daemon=True).start()

    def _outbox_done(self, item):
        with self.outbox_lock:
            self.outbox = [it for it in self.outbox if it is not item]
            self.outbox_busy = False
            save_json("telegram_outbox.json", self.outbox)

    def _outbox_worker(self, token, item, delay):
        if delay:
            time.sleep(min(delay, 3600))
        if time.time() - float(item.get("created", 0)) > float(item.get("ttl", OUTBOX_TTL)):
            self._outbox_done(item)
            Clock.schedule_once(lambda dt: self._tg_msg("Dropped a stale Telegram message: signals expire."), 0)
            Clock.schedule_once(lambda dt: self._drain_outbox(), 0)
            return
        try:
            tg_send(token, item["chat_id"], item["text"])
            self._outbox_done(item)
            Clock.schedule_once(lambda dt: self._tg_msg("Sent to Telegram."), 0)
            Clock.schedule_once(lambda dt: self._drain_outbox(), 0)
        except Exception as e:
            err = safe_err(e, token)
            if isinstance(e, TelegramError) and e.status in (400, 401, 403, 404):
                # permanent error (bad chat id / token / blocked bot): retrying would only block the queue
                self._outbox_done(item)
                Clock.schedule_once(lambda dt: self._tg_msg("Telegram rejected the message; removed: " + err), 0)
                Clock.schedule_once(lambda dt: self._drain_outbox(), 0)
                return
            attempts = int(item.get("attempts", 0)) + 1
            if isinstance(e, TelegramError) and e.retry_after:
                wait = float(e.retry_after)
            else:
                wait = float(min(900, 15 * 2 ** min(attempts, 6)))
            with self.outbox_lock:
                item["attempts"] = attempts
                item["next_attempt"] = time.time() + wait
                self.outbox_busy = False
                save_json("telegram_outbox.json", self.outbox)
            Clock.schedule_once(lambda dt: self._tg_msg(f"Telegram queued; retry in {int(wait)}s: " + err), 0)
            Clock.schedule_once(lambda dt: self._drain_outbox(), wait + 1)

    def tg_find_id(self):
        token, _ = self.tg_creds()
        if not token:
            self._tg_msg("Paste the bot token first.")
            return
        self._tg_msg("Looking for your chat...")
        threading.Thread(target=self._find_thread, args=(token,), daemon=True).start()

    def _find_thread(self, token):
        try:
            cid = tg_find_chat_id(token)
        except Exception as e:
            err = safe_err(e, token)
            Clock.schedule_once(lambda dt: self._tg_msg("Telegram error: " + err), 0)
            return
        if cid is None:
            Clock.schedule_once(lambda dt: self._tg_msg(
                "No messages found. Send /start to your bot, then try again."), 0)
            return

        def fill(dt):
            self.chat_in.text = str(cid)
            self._tg_msg(f"Chat ID found: {cid}. Press SAVE.")
        Clock.schedule_once(fill, 0)


if __name__ == "__main__":
    try:
        regression_test_timeframe_keys()
    except AssertionError as _e:
        print("Timeframe self-check failed:", _e)
    LabApp().run()
