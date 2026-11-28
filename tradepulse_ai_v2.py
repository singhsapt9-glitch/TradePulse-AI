"""TradePulse AI — educational market dashboard and SMA backtester.

This application uses Yahoo Finance data through yfinance. It is an educational
backtesting example, not a broker, live execution system, or investment advice.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


# -----------------------------------------------------------------------------
# App configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TradePulse AI",
    page_icon="📈",
    layout="wide",
)

SYMBOLS = {
    "HDFC Bank": "HDFCBANK.NS",
    "Reliance Industries": "RELIANCE.NS",
    "Tata Consultancy Services": "TCS.NS",
    "Infosys": "INFY.NS",
    "State Bank of India": "SBIN.NS",
    "Bitcoin (USD)": "BTC-USD",
}

PERIODS = ["3mo", "6mo", "1y", "2y", "5y"]
REQUIRED_OHLC = ["Open", "High", "Low", "Close"]


# -----------------------------------------------------------------------------
# Data download and validation
# -----------------------------------------------------------------------------
@st.cache_data(ttl=300, max_entries=24, show_spinner=False)
def load_market_data(ticker: str, period: str) -> pd.DataFrame:
    """Download adjusted daily OHLC data and validate its shape and values."""
    raw = yf.download(
        tickers=ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=False,
        threads=False,
        timeout=15,
        multi_level_index=False,
    )

    if raw is None or raw.empty:
        raise ValueError("Market-data provider returned no rows.")

    # Some yfinance versions/responses can still return MultiIndex columns.
    if isinstance(raw.columns, pd.MultiIndex):
        extracted = None
        for level in range(raw.columns.nlevels):
            level_values = raw.columns.get_level_values(level)
            if ticker in level_values:
                extracted = raw.xs(ticker, axis=1, level=level, drop_level=True)
                break
        if extracted is not None:
            raw = extracted
        elif raw.columns.nlevels == 1:
            raw.columns = raw.columns.get_level_values(0)
        else:
            # For a single-ticker response, remove only singleton levels.
            while isinstance(raw.columns, pd.MultiIndex) and raw.columns.nlevels > 1:
                singleton_level = next(
                    (i for i in range(raw.columns.nlevels)
                     if len(raw.columns.get_level_values(i).unique()) == 1),
                    None,
                )
                if singleton_level is None:
                    break
                raw.columns = raw.columns.droplevel(singleton_level)

    if isinstance(raw.columns, pd.MultiIndex):
        raise ValueError("Unexpected multi-ticker column layout from data provider.")

    raw.columns = [str(column).strip() for column in raw.columns]
    missing = [column for column in REQUIRED_OHLC if column not in raw.columns]
    if missing:
        raise ValueError(f"Required OHLC fields are missing: {', '.join(missing)}")

    data = raw.loc[:, REQUIRED_OHLC].copy()
    for column in REQUIRED_OHLC:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=REQUIRED_OHLC)
    data = data[~data.index.duplicated(keep="last")].sort_index()

    # Reject impossible or non-positive OHLC rows rather than silently backtesting them.
    positive = (data[REQUIRED_OHLC] > 0).all(axis=1)
    valid_ohlc = (
        (data["High"] >= data[["Open", "Close", "Low"]].max(axis=1))
        & (data["Low"] <= data[["Open", "Close", "High"]].min(axis=1))
    )
    data = data.loc[positive & valid_ohlc].copy()

    if len(data) < 25:
        raise ValueError(
            f"Only {len(data)} valid daily candles were returned. "
            "Choose a longer timeframe or try again later."
        )

    return data


# -----------------------------------------------------------------------------
# Backtest engine
# -----------------------------------------------------------------------------
def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def run_sma_backtest(
    market_data: pd.DataFrame,
    starting_capital: float,
    fast_window: int,
    slow_window: int,
    commission_bps: float,
    slippage_bps: float,
    fractional_units: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any] | None]:
    """Long-only SMA crossover backtest.

    A signal is calculated from a completed daily close and is executed at the
    following day's open. Costs are charged on both entry and exit. Any position
    still open at the end is marked to estimated net liquidation value, not
    counted as a closed trade.
    """
    if starting_capital <= 0 or not math.isfinite(starting_capital):
        raise ValueError("Starting capital must be a positive finite number.")
    if fast_window < 2 or slow_window < 3 or fast_window >= slow_window:
        raise ValueError("Fast SMA must be at least 2 and smaller than slow SMA.")
    if commission_bps < 0 or slippage_bps < 0:
        raise ValueError("Commission and slippage cannot be negative.")

    df = market_data.copy().sort_index()
    for col in REQUIRED_OHLC:
        if col not in df.columns:
            raise ValueError(f"Missing market-data column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED_OHLC)

    if len(df) <= slow_window:
        raise ValueError("Not enough candles for the selected slow SMA window.")

    df["SMA_Fast"] = df["Close"].rolling(window=fast_window, min_periods=fast_window).mean()
    df["SMA_Slow"] = df["Close"].rolling(window=slow_window, min_periods=slow_window).mean()

    # Signal at close t; target is only acted on at open t+1.
    valid_sma = df["SMA_Fast"].notna() & df["SMA_Slow"].notna()
    df["Signal_Target"] = (
        valid_sma & (df["SMA_Fast"] > df["SMA_Slow"])
    ).astype(int)
    df["Execution_Target"] = df["Signal_Target"].shift(1).fillna(0).astype(int)

    commission_rate = commission_bps / 10_000.0
    slippage_rate = slippage_bps / 10_000.0
    if commission_rate >= 1 or slippage_rate >= 1:
        raise ValueError("Cost assumptions are unrealistically high.")

    cash = float(starting_capital)
    units = 0.0
    entry_date = None
    entry_fill = 0.0
    entry_commission = 0.0
    entry_total_cost = 0.0
    entry_index = None

    closed_trades: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    equity_values: list[float] = []
    invested_flags: list[bool] = []

    for i, (date, row) in enumerate(df.iterrows()):
        open_price = _safe_float(row["Open"])
        close_price = _safe_float(row["Close"])
        target = int(row["Execution_Target"])

        # Enter at next session's open, including estimated adverse slippage.
        if target == 1 and units == 0 and open_price > 0:
            buy_fill = open_price * (1.0 + slippage_rate)
            unit_cost_with_fee = buy_fill * (1.0 + commission_rate)
            affordable_units = cash / unit_cost_with_fee if unit_cost_with_fee > 0 else 0.0
            buy_units = affordable_units if fractional_units else float(math.floor(affordable_units))

            if buy_units > 0:
                gross_buy = buy_units * buy_fill
                entry_commission = gross_buy * commission_rate
                entry_total_cost = gross_buy + entry_commission
                cash -= entry_total_cost
                # Avoid tiny negative floating-point residue.
                if cash < 0 and abs(cash) < 1e-8:
                    cash = 0.0
                units = buy_units
                entry_date = date
                entry_fill = buy_fill
                entry_index = i
                events.append({"Date": date, "Type": "BUY", "Price": buy_fill})

        # Exit at next session's open when the previous close produced a flat signal.
        elif target == 0 and units > 0 and open_price > 0:
            sell_fill = open_price * (1.0 - slippage_rate)
            gross_sell = units * sell_fill
            exit_commission = gross_sell * commission_rate
            net_proceeds = gross_sell - exit_commission
            net_pnl = net_proceeds - entry_total_cost
            holding_days = max(0, i - (entry_index if entry_index is not None else i))

            closed_trades.append({
                "Entry Date": entry_date,
                "Exit Date": date,
                "Units": units,
                "Entry Price": entry_fill,
                "Exit Price": sell_fill,
                "Entry Commission": entry_commission,
                "Exit Commission": exit_commission,
                "Net P&L": net_pnl,
                "Return %": (net_pnl / entry_total_cost * 100.0) if entry_total_cost else 0.0,
                "Holding Sessions": holding_days,
            })
            cash += net_proceeds
            events.append({"Date": date, "Type": "SELL", "Price": sell_fill})

            units = 0.0
            entry_date = None
            entry_fill = 0.0
            entry_commission = 0.0
            entry_total_cost = 0.0
            entry_index = None

        # Mark-to-market using an estimated net liquidation value for any open holding.
        if units > 0:
            estimated_exit_fill = close_price * (1.0 - slippage_rate)
            estimated_exit_fee = units * estimated_exit_fill * commission_rate
            equity = cash + units * estimated_exit_fill - estimated_exit_fee
        else:
            equity = cash

        equity_values.append(float(equity))
        invested_flags.append(units > 0)

    df["Strategy_Equity"] = equity_values
    df["Invested"] = invested_flags

    # Buy-and-hold benchmark: buy at the first available open and hold.
    first_open = _safe_float(df["Open"].iloc[0])
    benchmark_cash = float(starting_capital)
    benchmark_units = 0.0
    if first_open > 0:
        benchmark_fill = first_open * (1.0 + slippage_rate)
        benchmark_unit_cost = benchmark_fill * (1.0 + commission_rate)
        affordable = benchmark_cash / benchmark_unit_cost
        benchmark_units = affordable if fractional_units else float(math.floor(affordable))
        benchmark_gross = benchmark_units * benchmark_fill
        benchmark_fee = benchmark_gross * commission_rate
        benchmark_cash -= benchmark_gross + benchmark_fee

    benchmark_equity = []
    for close_price in df["Close"].astype(float):
        if benchmark_units > 0:
            exit_fill = close_price * (1.0 - slippage_rate)
            benchmark_value = benchmark_cash + benchmark_units * exit_fill * (1.0 - commission_rate)
        else:
            benchmark_value = benchmark_cash
        benchmark_equity.append(float(benchmark_value))
    df["Buy_Hold_Equity"] = benchmark_equity

    trades_df = pd.DataFrame(closed_trades)
    events_df = pd.DataFrame(events, columns=["Date", "Type", "Price"])

    final_equity = float(df["Strategy_Equity"].iloc[-1])
    net_pnl = final_equity - starting_capital
    total_return_pct = net_pnl / starting_capital * 100.0

    equity = df["Strategy_Equity"].astype(float)
    running_peak = equity.cummax()
    drawdown = (equity / running_peak.replace(0, np.nan)) - 1.0
    max_drawdown_pct = float(drawdown.min() * 100.0) if drawdown.notna().any() else 0.0

    daily_returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    annual_volatility_pct = (
        float(daily_returns.std(ddof=1) * math.sqrt(252) * 100.0)
        if len(daily_returns) > 1 else 0.0
    )
    daily_std = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
    sharpe = (
        float(daily_returns.mean() / daily_std * math.sqrt(252))
        if daily_std > 0 else 0.0
    )

    elapsed_days = max(0, (df.index[-1] - df.index[0]).days)
    years = elapsed_days / 365.25
    cagr_pct = (
        ((final_equity / starting_capital) ** (1.0 / years) - 1.0) * 100.0
        if years > 0 and final_equity > 0 else 0.0
    )

    if not trades_df.empty:
        winning = trades_df.loc[trades_df["Net P&L"] > 0, "Net P&L"]
        losing = trades_df.loc[trades_df["Net P&L"] < 0, "Net P&L"]
        win_rate_pct = float((len(winning) / len(trades_df)) * 100.0)
        gross_wins = float(winning.sum()) if not winning.empty else 0.0
        gross_losses = abs(float(losing.sum())) if not losing.empty else 0.0
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else (math.inf if gross_wins > 0 else 0.0)
        largest_win = float(winning.max()) if not winning.empty else 0.0
        largest_loss = float(losing.min()) if not losing.empty else 0.0
    else:
        win_rate_pct = 0.0
        profit_factor = 0.0
        largest_win = 0.0
        largest_loss = 0.0

    open_position = None
    if units > 0 and entry_date is not None:
        last_close = float(df["Close"].iloc[-1])
        estimated_exit_fill = last_close * (1.0 - slippage_rate)
        estimated_net_value = units * estimated_exit_fill * (1.0 - commission_rate)
        open_unrealized_pnl = estimated_net_value - entry_total_cost
        open_position = {
            "Entry Date": entry_date,
            "Units": units,
            "Entry Price": entry_fill,
            "Last Close": last_close,
            "Estimated Unrealized P&L": open_unrealized_pnl,
        }

    benchmark_final = float(df["Buy_Hold_Equity"].iloc[-1])
    benchmark_return_pct = (benchmark_final / starting_capital - 1.0) * 100.0

    metrics = {
        "Starting Capital": float(starting_capital),
        "Final Equity": final_equity,
        "Net P&L": float(net_pnl),
        "Total Return %": float(total_return_pct),
        "CAGR %": float(cagr_pct),
        "Max Drawdown %": max_drawdown_pct,
        "Annual Volatility %": annual_volatility_pct,
        "Sharpe Ratio (0% risk-free)": sharpe,
        "Closed Trades": int(len(trades_df)),
        "Win Rate %": win_rate_pct,
        "Profit Factor": profit_factor,
        "Largest Win": largest_win,
        "Largest Loss": largest_loss,
        "Benchmark Final Equity": benchmark_final,
        "Benchmark Return %": float(benchmark_return_pct),
        "Exposure %": float(np.mean(invested_flags) * 100.0),
    }

    return df, trades_df, events_df, metrics, open_position


# -----------------------------------------------------------------------------
# Formatting and visualisations
# -----------------------------------------------------------------------------
def money(value: float, currency: str) -> str:
    return f"{currency}{value:,.2f}"


def build_price_chart(
    df: pd.DataFrame,
    ticker: str,
    events: pd.DataFrame,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Adjusted OHLC",
    ))
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["SMA_Fast"],
        mode="lines",
        name="Fast SMA",
        line=dict(width=1.6),
    ))
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["SMA_Slow"],
        mode="lines",
        name="Slow SMA",
        line=dict(width=1.6),
    ))

    if not events.empty:
        buys = events[events["Type"] == "BUY"]
        sells = events[events["Type"] == "SELL"]
        if not buys.empty:
            fig.add_trace(go.Scatter(
                x=buys["Date"], y=buys["Price"],
                mode="markers", name="BUY (next open)",
                marker=dict(symbol="triangle-up", size=12),
            ))
        if not sells.empty:
            fig.add_trace(go.Scatter(
                x=sells["Date"], y=sells["Price"],
                mode="markers", name="SELL (next open)",
                marker=dict(symbol="triangle-down", size=12),
            ))

    fig.update_layout(
        title=f"{ticker} — Adjusted Daily Price and SMA Signals",
        height=560,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=70, b=10),
    )
    return fig


def build_equity_chart(df: pd.DataFrame, currency: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["Strategy_Equity"],
        mode="lines",
        name="SMA Strategy",
        line=dict(width=2),
    ))
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["Buy_Hold_Equity"],
        mode="lines",
        name="Buy & Hold Benchmark",
        line=dict(width=2, dash="dash"),
    ))
    fig.update_layout(
        title=f"Portfolio Equity Curve ({currency})",
        height=380,
        template="plotly_dark",
        yaxis_title=f"Portfolio value ({currency})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=70, b=10),
    )
    return fig


# -----------------------------------------------------------------------------
# Streamlit interface
# -----------------------------------------------------------------------------
st.title("📈 TradePulse AI")
st.caption(
    "Daily market dashboard and SMA strategy backtester · "
    "Educational use only — not financial advice or a trading service."
)

with st.sidebar:
    st.header("⚙️ Strategy Settings")
    company_name = st.selectbox("Company / Market", list(SYMBOLS.keys()))
    symbol = SYMBOLS[company_name]
    currency = "$" if symbol == "BTC-USD" else "₹"

    period = st.selectbox("Historical period", PERIODS, index=2)
    starting_capital = st.number_input(
        f"Starting capital ({currency})",
        min_value=1_000.0,
        value=100_000.0,
        step=10_000.0,
    )

    st.subheader("SMA Parameters")
    fast_window = st.number_input("Fast SMA window", min_value=2, max_value=100, value=10, step=1)
    slow_window = st.number_input("Slow SMA window", min_value=3, max_value=250, value=20, step=1)

    st.subheader("Estimated Trading Costs")
    commission_bps = st.number_input(
        "Commission / fees per side (basis points)",
        min_value=0.0, max_value=200.0, value=5.0, step=0.5,
        help="1 basis point = 0.01%. This is an illustrative estimate, not a broker fee quote.",
    )
    slippage_bps = st.number_input(
        "Slippage per side (basis points)",
        min_value=0.0, max_value=200.0, value=5.0, step=0.5,
        help="An assumed adverse execution-price adjustment on each buy and sell.",
    )

    fractional_units = symbol == "BTC-USD"
    st.caption(
        "Fractional units: enabled for BTC-USD. Whole shares/units: used for the listed Indian stocks."
    )
    run_button = st.button("🔄 Refresh data and run backtest", type="primary", use_container_width=True)

if run_button:
    # Clear cached public market data before this run so the request is fresh.
    load_market_data.clear()

if fast_window >= slow_window:
    st.error("Fast SMA window must be smaller than Slow SMA window.")
    st.stop()

# The button is an explicit refresh control; normal Streamlit reruns use cached data.
try:
    with st.spinner("Loading market data and calculating the backtest..."):
        market_df = load_market_data(symbol, period)
        result_df, trades_df, events_df, metrics, open_position = run_sma_backtest(
            market_data=market_df,
            starting_capital=float(starting_capital),
            fast_window=int(fast_window),
            slow_window=int(slow_window),
            commission_bps=float(commission_bps),
            slippage_bps=float(slippage_bps),
            fractional_units=fractional_units,
        )
except Exception as exc:
    st.error(f"Could not complete the market-data/backtest step: {type(exc).__name__}: {exc}")
    st.info("Check the ticker, internet connection, selected period, and yfinance availability. Then try again.")
    st.stop()

latest_close = float(result_df["Close"].iloc[-1])
latest_date = result_df.index[-1]

st.caption(
    f"Instrument: {company_name} ({symbol}) · "
    f"Latest available daily candle: {latest_date:%Y-%m-%d} · "
    "Prices are Yahoo Finance auto-adjusted daily OHLC values."
)

# Main metrics
metric_cols = st.columns(5)
metric_cols[0].metric("Latest available daily close", money(latest_close, currency))
metric_cols[1].metric("Final portfolio equity", money(metrics["Final Equity"], currency))
metric_cols[2].metric("Net P&L", money(metrics["Net P&L"], currency))
metric_cols[3].metric("Total return", f"{metrics['Total Return %']:.2f}%")
metric_cols[4].metric("Closed trades", f"{metrics['Closed Trades']}")

metric_cols_2 = st.columns(5)
metric_cols_2[0].metric("Win rate", f"{metrics['Win Rate %']:.2f}%")
metric_cols_2[1].metric("Maximum drawdown", f"{metrics['Max Drawdown %']:.2f}%")
metric_cols_2[2].metric("CAGR (approx.)", f"{metrics['CAGR %']:.2f}%")
metric_cols_2[3].metric("Sharpe (0% risk-free)", f"{metrics['Sharpe Ratio (0% risk-free)']:.2f}")
metric_cols_2[4].metric("Buy & hold return", f"{metrics['Benchmark Return %']:.2f}%")

st.subheader("📊 Price Action and Trade Signals")
st.plotly_chart(build_price_chart(result_df, symbol, events_df), use_container_width=True)

st.subheader("📈 Portfolio Performance")
st.plotly_chart(build_equity_chart(result_df, currency), use_container_width=True)

# Additional performance statistics
with st.expander("Detailed performance statistics", expanded=False):
    detail_rows = {
        "Starting capital": money(metrics["Starting Capital"], currency),
        "Final equity (estimated liquidation value)": money(metrics["Final Equity"], currency),
        "Net P&L": money(metrics["Net P&L"], currency),
        "Annualized volatility (approx.)": f"{metrics['Annual Volatility %']:.2f}%",
        "Profit factor": "∞ (no losing closed trades)" if math.isinf(metrics["Profit Factor"]) else f"{metrics['Profit Factor']:.2f}",
        "Largest winning closed trade": money(metrics["Largest Win"], currency),
        "Largest losing closed trade": money(metrics["Largest Loss"], currency),
        "Market exposure": f"{metrics['Exposure %']:.2f}% of daily observations",
        "Benchmark final equity": money(metrics["Benchmark Final Equity"], currency),
    }
    st.table(pd.DataFrame({"Metric": list(detail_rows.keys()), "Value": list(detail_rows.values())}))

if open_position:
    st.subheader("Open position at the end of the test")
    open_cols = st.columns(4)
    open_cols[0].metric("Entry date", str(open_position["Entry Date"])[:10])
    open_cols[1].metric("Units held", f"{open_position['Units']:,.8f}" if fractional_units else f"{open_position['Units']:,.0f}")
    open_cols[2].metric("Entry price", money(open_position["Entry Price"], currency))
    open_cols[3].metric("Estimated unrealized P&L", money(open_position["Estimated Unrealized P&L"], currency))
    st.caption("The open position is marked to estimated net liquidation value; it is not counted as a closed trade.")

st.subheader("📋 Closed Trade History")
if trades_df.empty:
    st.info("No completed trades occurred for this symbol, period, and SMA configuration.")
else:
    display_trades = trades_df.copy()
    for col in ["Entry Price", "Exit Price", "Entry Commission", "Exit Commission", "Net P&L"]:
        display_trades[col] = display_trades[col].map(lambda value: money(float(value), currency))
    display_trades["Units"] = display_trades["Units"].map(
        lambda value: f"{value:,.8f}" if fractional_units else f"{value:,.0f}"
    )
    display_trades["Return %"] = display_trades["Return %"].map(lambda value: f"{value:.2f}%")
    st.dataframe(display_trades, use_container_width=True, hide_index=True)

st.download_button(
    "⬇️ Download backtest results (CSV)",
    data=result_df.reset_index(names="Date").to_csv(index=False).encode("utf-8"),
    file_name=f"tradepulse_{symbol.replace('.', '_').replace('-', '_')}_backtest.csv",
    mime="text/csv",
)

st.info(
    "⚠️ Educational backtest only. This is not a live price feed or trading system. "
    "Yahoo Finance data may be delayed, incomplete, adjusted, or rate-limited. "
    "Backtest results are hypothetical and do not include every real-world cost, "
    "tax, liquidity constraint, market impact, corporate-action detail, or execution risk. "
    "Past simulated performance does not predict future results."
)
