from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .indicators import add_indicators, max_drawdown


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: int
    accuracy: float
    metrics: Dict[str, float]
    per_symbol: Dict[str, Dict[str, pd.Series | pd.DataFrame]]


def _enforce_rebalance(signal: pd.Series, freq: str) -> pd.Series:
    rebalance_dates = signal.resample(freq).last().index
    position = []
    current = False
    for idx, val in signal.items():
        if idx in rebalance_dates:
            current = bool(val)
        position.append(current)
    return pd.Series(position, index=signal.index, name="position")


def run_strategy(
    df: pd.DataFrame,
    tx_cost: float,
    freq: str,
    rsi_bounds: Tuple[int, int],
    vol_max: float | None = None,
    stop_loss: float | None = None,
) -> Tuple[pd.Series, int, float, pd.Series, pd.Series]:
    rsi_lower, rsi_upper = rsi_bounds
    signal_raw = (df["ma_short"] > df["ma_long"]) & (df["rsi"].between(rsi_lower, rsi_upper))
    if vol_max is not None and "vol_annual" in df.columns:
        signal_raw &= df["vol_annual"] <= vol_max
    # Trailing stop based on price drawdown (0.1 = 10% abaixo do topo recente)
    if stop_loss is not None and "drawdown" in df.columns:
        signal_raw &= df["drawdown"] >= -stop_loss
    position = _enforce_rebalance(signal_raw, freq=freq)
    trades = position.ne(position.shift(1)).fillna(False)
    ret = df["ret"].fillna(0)
    strat_ret = position.shift(1).fillna(False) * ret
    strat_ret -= trades.astype(float) * tx_cost
    equity = (1 + strat_ret).cumprod()
    trade_points = ret[trades].index
    wins = 0
    for t in trade_points:
        idx = df.index.get_loc(t)
        if idx + 1 < len(df.index):
            wins += 1 if ret.iloc[idx + 1] > 0 else 0
    accuracy = wins / trades.sum() if trades.sum() else 0.0
    return equity, trades.sum(), accuracy, position, strat_ret


def backtest_all(
    data: Dict[str, pd.DataFrame],
    capital: float,
    tx_cost: float = 0.001,
    freq: str = "W-FRI",
    rsi_bounds: Tuple[int, int] = (40, 70),
    vol_max: float | None = None,
    stop_loss: float | None = None,
) -> BacktestResult:
    equities: List[pd.Series] = []
    trade_counts = 0
    accuracies: List[float] = []
    per_symbol: Dict[str, Dict[str, pd.Series | pd.DataFrame]] = {}
    for sym, df in data.items():
        equity, trades, acc, position, strat_ret = run_strategy(
            df,
            tx_cost=tx_cost,
            freq=freq,
            rsi_bounds=rsi_bounds,
            vol_max=vol_max,
            stop_loss=stop_loss,
        )
        equities.append(equity.rename(sym))
        trade_counts += trades
        accuracies.append(acc)
        per_symbol[sym] = {
            "df": df,
            "equity": equity,
            "position": position,
            "strat_ret": strat_ret,
        }
    equity_df = pd.concat(equities, axis=1).fillna(method="ffill").fillna(1.0)
    avg_equity = equity_df.mean(axis=1) * (capital / 1.0)
    final = avg_equity.iloc[-1]
    days = len(avg_equity)
    cagr = (final / capital) ** (365 / days) - 1 if days else 0
    daily_ret = avg_equity.pct_change().fillna(0)
    vol = daily_ret.std(ddof=0) * (365 ** 0.5)
    sharpe = daily_ret.mean() / daily_ret.std(ddof=0) * (365 ** 0.5) if daily_ret.std(ddof=0) > 0 else 0
    mdd = max_drawdown(avg_equity)
    corr = equity_df.pct_change().corr().replace({np.nan: 0}).mean().mean()
    metrics = {
        "capital_inicial": capital,
        "capital_final": float(final),
        "retorno_total": float(final / capital - 1),
        "cagr": float(cagr),
        "vol_annual": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(mdd),
        "trades": int(trade_counts),
        "acuracia_media": float(np.mean(accuracies) if accuracies else 0.0),
        "correlacao_media": float(corr),
    }
    return BacktestResult(
        equity=avg_equity,
        trades=trade_counts,
        accuracy=float(np.mean(accuracies) if accuracies else 0.0),
        metrics=metrics,
        per_symbol=per_symbol,
    )


def save_outputs(result: BacktestResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    equity = result.equity
    dd = equity / equity.cummax() - 1
    metrics_df = pd.DataFrame([result.metrics])
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)
    metrics_df.to_json(out_dir / "metrics.json", orient="records", indent=2)

    # Portfolio equity / P&L (PNG + HTML)
    plt.figure(figsize=(10, 5))
    plt.plot(equity.index, equity.values, label="Equity")
    plt.fill_between(
        dd.index,
        equity.values * (1 + dd.values),
        equity.values,
        color="red",
        alpha=0.2,
        label="Drawdown",
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "equity.png", dpi=200)
    plt.close()

    # Importa plotly apenas quando necessário para economizar memória
    try:
        import plotly.express as px  # type: ignore

        fig = px.line(equity, title="Equity Curve (Portfolio P&L)")
        fig.add_scatter(
            x=dd.index,
            y=equity.values * (1 + dd.values),
            name="Drawdown",
            mode="lines",
            fill="tonexty",
            opacity=0.2,
            line=dict(color="red"),
        )
        fig.write_html(out_dir / "equity.html")
    except MemoryError:
        # Se não houver memória suficiente para importar/usar plotly,
        # apenas não gera o HTML interativo.
        print("Aviso: sem memória para gerar gráfico interativo (plotly).")

    # Per-coin price + indicators + entry/exit markers
    for sym, payload in result.per_symbol.items():
        df_sym = payload["df"]
        eq_sym = payload["equity"]
        pos_sym = payload["position"]
        strat_ret_sym = payload["strat_ret"]

        # Trade points: where position changes
        trades_sym = pos_sym.ne(pos_sym.shift(1)).fillna(False)
        entries = df_sym.index[(trades_sym) & (pos_sym)]
        exits = df_sym.index[(trades_sym) & (~pos_sym)]

        # Matplotlib static chart
        plt.figure(figsize=(10, 6))
        ax1 = plt.gca()
        ax1.plot(df_sym.index, df_sym["close"], label="Close", color="black")
        if "ma_short" in df_sym.columns:
            ax1.plot(df_sym.index, df_sym["ma_short"], label="MA Short", color="blue", alpha=0.7)
        if "ma_long" in df_sym.columns:
            ax1.plot(df_sym.index, df_sym["ma_long"], label="MA Long", color="orange", alpha=0.7)
        ax1.scatter(
            entries,
            df_sym.loc[entries, "close"],
            marker="^",
            color="green",
            label="Entry",
        )
        ax1.scatter(
            exits,
            df_sym.loc[exits, "close"],
            marker="v",
            color="red",
            label="Exit",
        )
        ax1.set_title(f"{sym.upper()} - Price & MAs with Entries/Exits")
        ax1.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(out_dir / f"{sym}_price_signals.png", dpi=200)
        plt.close()

        # Plotly interactive per-coin chart with RSI and equity
        fig_sym = px.line(
            df_sym,
            x=df_sym.index,
            y="close",
            title=f"{sym.upper()} - Price, Indicators, and Signals",
        )
        if "ma_short" in df_sym.columns:
            fig_sym.add_scatter(
                x=df_sym.index,
                y=df_sym["ma_short"],
                name="MA Short",
                mode="lines",
            )
        if "ma_long" in df_sym.columns:
            fig_sym.add_scatter(
                x=df_sym.index,
                y=df_sym["ma_long"],
                name="MA Long",
                mode="lines",
            )
        # Entry/exit markers
        fig_sym.add_scatter(
            x=entries,
            y=df_sym.loc[entries, "close"],
            mode="markers",
            name="Entry",
            marker=dict(symbol="triangle-up", color="green", size=10),
        )
        fig_sym.add_scatter(
            x=exits,
            y=df_sym.loc[exits, "close"],
            mode="markers",
            name="Exit",
            marker=dict(symbol="triangle-down", color="red", size=10),
        )

        # Equity curve for this coin as a separate y-axis
        fig_sym.add_scatter(
            x=eq_sym.index,
            y=eq_sym.values,
            name="Strategy Equity (coin)",
            mode="lines",
            yaxis="y2",
        )
        fig_sym.update_layout(
            yaxis=dict(title="Price"),
            yaxis2=dict(
                title="Equity",
                overlaying="y",
                side="right",
                showgrid=False,
            ),
        )
        fig_sym.write_html(out_dir / f"{sym}_report.html")
