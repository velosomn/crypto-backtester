from pathlib import Path
from typing import List

import itertools
import pandas as pd
import typer

from .config import DEFAULT_LONG, DEFAULT_RSI, DEFAULT_SHORT
from .data import fetch_many
from .indicators import add_indicators
from .strategy import backtest_all, save_outputs

app = typer.Typer(help="Analisador e backtester simples para criptomoedas (CoinGecko).")


@app.command()
def run(
    moedas: List[str] = typer.Argument(
        ..., help="Símbolos: btc eth sol bnb xrp ada doge matic dot ltc"
    ),
    dias: int = typer.Option(365, help="Dias históricos"),
    short_window: int = typer.Option(DEFAULT_SHORT, help="Janela MA curta"),
    long_window: int = typer.Option(DEFAULT_LONG, help="Janela MA longa"),
    rsi_period: int = typer.Option(DEFAULT_RSI, help="Período do RSI"),
    rsi_lower: int = typer.Option(40, help="RSI mínimo para compra"),
    rsi_upper: int = typer.Option(70, help="RSI máximo para compra"),
    freq_rebalance: str = typer.Option("W-FRI", help="Frequência de rebalance"),
    stop_loss: float = typer.Option(
        0.0,
        help="Stop loss percentual baseado em drawdown de preço (0.1 = 10%%). 0 desativa.",
    ),
    capital: float = typer.Option(100.0, help="Capital inicial em USD"),
    tx_custo: float = typer.Option(0.001, help="Custo por trade (0.001 = 0,1%)"),
    saida: Path = typer.Option(Path("data"), help="Pasta de saída"),
):
    """Roda um único backtest com um conjunto de parâmetros."""
    typer.echo(f"Baixando dados para: {', '.join(moedas)}")
    raw = fetch_many(moedas, days=dias)
    with_ind = {}
    for sym, df in raw.items():
        with_ind[sym] = add_indicators(
            df, short=short_window, long=long_window, rsi_period=rsi_period
        )
    typer.echo("Rodando backtest...")
    result = backtest_all(
        with_ind,
        capital=capital,
        tx_cost=tx_custo,
        freq=freq_rebalance,
        rsi_bounds=(rsi_lower, rsi_upper),
        stop_loss=stop_loss if stop_loss > 0 else None,
    )
    save_outputs(result, saida)
    typer.echo(f"Concluído. Métricas: {result.metrics}")
    typer.echo(f"Arquivos salvos em: {saida}")


def _parse_int_list(expr: str) -> List[int]:
    return [int(x) for x in expr.split(",") if x.strip()]


def _parse_float_list(expr: str) -> List[float]:
    return [float(x) for x in expr.split(",") if x.strip()]


def _parse_str_list(expr: str) -> List[str]:
    return [x.strip() for x in expr.split(",") if x.strip()]


@app.command()
def tune(
    moedas: List[str] = typer.Argument(
        ..., help="Símbolos: btc eth sol bnb xrp ada doge matic dot ltc"
    ),
    dias: int = typer.Option(365, help="Dias históricos"),
    short_grid: str = typer.Option(
        "10,20,50", help="Lista de MAs curtas (ex: '10,20,50')"
    ),
    long_grid: str = typer.Option(
        "50,100,200", help="Lista de MAs longas (ex: '50,100,200')"
    ),
    rsi_lower_grid: str = typer.Option(
        "35,45", help="Lista de limites inferiores do RSI (ex: '35,45')"
    ),
    rsi_upper_grid: str = typer.Option(
        "60,70", help="Lista de limites superiores do RSI (ex: '60,70')"
    ),
    freq_grid: str = typer.Option(
        "W-FRI", help="Lista de frequências de rebalance (ex: 'W-FRI,2W-FRI')"
    ),
    tx_grid: str = typer.Option(
        "0.001", help="Lista de custos de trade (ex: '0.0005,0.001')"
    ),
    vol_max_grid: str = typer.Option(
        "",
        help="Lista de vol_max anual (ex: '1.0,1.5') ou vazio para ignorar filtro",
    ),
    stop_loss_grid: str = typer.Option(
        "0.0,0.1",
        help="Lista de stops (ex: '0.0,0.1,0.2'), 0 desativa o stop loss.",
    ),
    rsi_period: int = typer.Option(DEFAULT_RSI, help="Período do RSI"),
    capital: float = typer.Option(100.0, help="Capital inicial em USD"),
    saida: Path = typer.Option(Path("data"), help="Pasta base de saída"),
    min_gain: float = typer.Option(
        0.10,
        help="Retorno mínimo desejado (ex: 0.10 = 10% de ganho). "
        "Será escolhida a melhor estratégia com retorno_total >= min_gain.",
    ),
):
    """
    Faz uma busca em grade (grid search) sobre vários parâmetros
    e salva um CSV com os resultados ordenados.
    """
    typer.echo(f"Baixando dados para: {', '.join(moedas)}")
    raw = fetch_many(moedas, days=dias)

    shorts = _parse_int_list(short_grid)
    longs = _parse_int_list(long_grid)
    rsi_lowers = _parse_int_list(rsi_lower_grid)
    rsi_uppers = _parse_int_list(rsi_upper_grid)
    freqs = _parse_str_list(freq_grid)
    txs = _parse_float_list(tx_grid)
    vol_max_vals = (
        _parse_float_list(vol_max_grid) if vol_max_grid.strip() else [None]
    )
    stop_vals = _parse_float_list(stop_loss_grid)

    combos = list(
        itertools.product(
            shorts, longs, rsi_lowers, rsi_uppers, freqs, txs, vol_max_vals, stop_vals
        )
    )
    typer.echo(f"Rodando {len(combos)} combinações de parâmetros...")

    rows = []
    for short_w, long_w, rsi_lo, rsi_hi, freq, tx, vol_max, stop in combos:
        if rsi_lo >= rsi_hi:
            continue
        with_ind = {
            sym: add_indicators(df, short=short_w, long=long_w, rsi_period=rsi_period)
            for sym, df in raw.items()
        }
        stop_param = stop if stop > 0 else None
        result = backtest_all(
            with_ind,
            capital=capital,
            tx_cost=tx,
            freq=freq,
            rsi_bounds=(rsi_lo, rsi_hi),
            vol_max=vol_max,
            stop_loss=stop_param,
        )
        row = {
            "short_window": short_w,
            "long_window": long_w,
            "rsi_lower": rsi_lo,
            "rsi_upper": rsi_hi,
            "freq_rebalance": freq,
            "tx_custo": tx,
        "vol_max": vol_max,
        "stop_loss_raw": stop,  # para referência na escolha da melhor estratégia
            "stop_loss": stop_param,
        }
        row.update(result.metrics)
        rows.append(row)

    if not rows:
        typer.echo("Nenhuma combinação válida de parâmetros foi gerada.")
        raise typer.Exit(code=1)

    df_results = pd.DataFrame(rows)
    df_results = df_results.sort_values(
        by=["sharpe", "retorno_total"], ascending=[False, False]
    ).reset_index(drop=True)

    saida.mkdir(parents=True, exist_ok=True)
    out_csv = saida / "tuning_results.csv"
    df_results.to_csv(out_csv, index=False)

    # Filtra estratégias que atingem o ganho mínimo desejado
    df_pass = df_results[df_results["retorno_total"] >= min_gain]
    if df_pass.empty:
        typer.echo(
            f"Nenhuma combinação atingiu retorno_total >= {min_gain:.2%}. "
            "Usando a melhor combinação global."
        )
        best_row = df_results.iloc[0]
    else:
        typer.echo(
            f"{len(df_pass)} combinações atingiram retorno_total >= {min_gain:.2%}. "
            "Escolhendo a melhor por Sharpe e retorno_total."
        )
        best_row = df_pass.iloc[0]

    best = best_row.to_dict()
    typer.echo("Melhor combinação selecionada:")
    for k, v in best.items():
        typer.echo(f"  {k}: {v}")
    typer.echo(f"Resultados completos salvos em: {out_csv}")

    # Roda novamente o backtest com os melhores parâmetros e gera gráficos na pasta `best_min_gain`.
    best_short = int(best["short_window"])
    best_long = int(best["long_window"])
    best_rsi_lower = int(best["rsi_lower"])
    best_rsi_upper = int(best["rsi_upper"])
    best_freq = str(best["freq_rebalance"])
    best_tx = float(best["tx_custo"])
    best_vol_max = best.get("vol_max", None)
    if pd.isna(best_vol_max):
        best_vol_max = None
    best_stop_raw = float(best.get("stop_loss_raw", 0.0))
    best_stop = best_stop_raw if best_stop_raw > 0 else None

    typer.echo("Rodando backtest final com a melhor combinação de parâmetros...")
    with_ind_best = {
        sym: add_indicators(df, short=best_short, long=best_long, rsi_period=rsi_period)
        for sym, df in raw.items()
    }
    result_best = backtest_all(
        with_ind_best,
        capital=capital,
        tx_cost=best_tx,
        freq=best_freq,
        rsi_bounds=(best_rsi_lower, best_rsi_upper),
        vol_max=best_vol_max,
        stop_loss=best_stop,
    )
    best_dir = saida / "best_min_gain"
    save_outputs(result_best, best_dir)
    typer.echo(f"Backtest da melhor estratégia salvo em: {best_dir}")


@app.command()
def tune_per_coin(
    moedas: List[str] = typer.Argument(
        ..., help="Símbolos: btc eth sol bnb xrp ada doge matic dot ltc"
    ),
    dias: int = typer.Option(365, help="Dias históricos"),
    short_grid: str = typer.Option(
        "10,20,50", help="Lista de MAs curtas (ex: '10,20,50')"
    ),
    long_grid: str = typer.Option(
        "50,100,200", help="Lista de MAs longas (ex: '50,100,200')"
    ),
    rsi_lower_grid: str = typer.Option(
        "35,45", help="Lista de limites inferiores do RSI (ex: '35,45')"
    ),
    rsi_upper_grid: str = typer.Option(
        "60,70", help="Lista de limites superiores do RSI (ex: '60,70')"
    ),
    freq_grid: str = typer.Option(
        "W-FRI", help="Lista de frequências de rebalance (ex: 'W-FRI,2W-FRI')"
    ),
    tx_grid: str = typer.Option(
        "0.001", help="Lista de custos de trade (ex: '0.0005,0.001')"
    ),
    vol_max_grid: str = typer.Option(
        "",
        help="Lista de vol_max anual (ex: '1.0,1.5') ou vazio para ignorar filtro",
    ),
    stop_loss_grid: str = typer.Option(
        "0.0,0.1",
        help="Lista de stops (ex: '0.0,0.1,0.2'), 0 desativa o stop loss.",
    ),
    rsi_period: int = typer.Option(DEFAULT_RSI, help="Período do RSI"),
    capital: float = typer.Option(100.0, help="Capital inicial em USD por moeda"),
    saida: Path = typer.Option(Path("data"), help="Pasta base de saída"),
    min_gain: float = typer.Option(
        0.10,
        help="Retorno mínimo desejado por moeda (ex: 0.10 = 10% de ganho). "
        "Será escolhida a melhor estratégia com retorno_total >= min_gain para cada moeda.",
    ),
):
    """
    Faz uma busca em grade (grid search) separadamente para cada moeda
    e encontra, por moeda, a melhor combinação que atinge pelo menos
    `min_gain` de retorno_total (se existir).
    """
    typer.echo(f"Baixando dados para: {', '.join(moedas)}")
    raw = fetch_many(moedas, days=dias)

    shorts = _parse_int_list(short_grid)
    longs = _parse_int_list(long_grid)
    rsi_lowers = _parse_int_list(rsi_lower_grid)
    rsi_uppers = _parse_int_list(rsi_upper_grid)
    freqs = _parse_str_list(freq_grid)
    txs = _parse_float_list(tx_grid)
    vol_max_vals = (
        _parse_float_list(vol_max_grid) if vol_max_grid.strip() else [None]
    )
    stop_vals = _parse_float_list(stop_loss_grid)

    for sym, df_raw in raw.items():
        typer.echo(f"\n=== Otimizando parâmetros para {sym.upper()} ===")
        combos = list(
            itertools.product(
                shorts, longs, rsi_lowers, rsi_uppers, freqs, txs, vol_max_vals, stop_vals
            )
        )
        typer.echo(f"{len(combos)} combinações para {sym.upper()}...")

        rows = []
        for short_w, long_w, rsi_lo, rsi_hi, freq, tx, vol_max, stop in combos:
            if rsi_lo >= rsi_hi:
                continue
            df_ind = add_indicators(df_raw, short=short_w, long=long_w, rsi_period=rsi_period)
            stop_param = stop if stop > 0 else None
            result = backtest_all(
                {sym: df_ind},
                capital=capital,
                tx_cost=tx,
                freq=freq,
                rsi_bounds=(rsi_lo, rsi_hi),
                vol_max=vol_max,
                stop_loss=stop_param,
            )
            row = {
                "symbol": sym,
                "short_window": short_w,
                "long_window": long_w,
                "rsi_lower": rsi_lo,
                "rsi_upper": rsi_hi,
                "freq_rebalance": freq,
                "tx_custo": tx,
                "vol_max": vol_max,
                "stop_loss_raw": stop,
                "stop_loss": stop_param,
            }
            row.update(result.metrics)
            rows.append(row)

        if not rows:
            typer.echo(f"Nenhuma combinação válida para {sym.upper()}. Pulando.")
            continue

        df_results = pd.DataFrame(rows)
        df_results = df_results.sort_values(
            by=["sharpe", "retorno_total"], ascending=[False, False]
        ).reset_index(drop=True)

        # salva resultados por moeda
        saida.mkdir(parents=True, exist_ok=True)
        per_coin_csv = saida / f"{sym}_tuning_results.csv"
        df_results.to_csv(per_coin_csv, index=False)

        # Filtra estratégias que atingem o ganho mínimo desejado para essa moeda
        df_pass = df_results[df_results["retorno_total"] >= min_gain]
        if df_pass.empty:
            typer.echo(
                f"[{sym.upper()}] Nenhuma combinação atingiu retorno_total >= {min_gain:.2%}. "
                "Usando a melhor combinação global para esta moeda."
            )
            best_row = df_results.iloc[0]
        else:
            typer.echo(
                f"[{sym.upper()}] {len(df_pass)} combinações atingiram retorno_total >= {min_gain:.2%}. "
                "Escolhendo a melhor por Sharpe e retorno_total."
            )
            best_row = df_pass.iloc[0]

        best = best_row.to_dict()
        typer.echo(f"[{sym.upper()}] Melhor combinação selecionada:")
        for k, v in best.items():
            typer.echo(f"  {k}: {v}")
        typer.echo(f"[{sym.upper()}] Resultados completos salvos em: {per_coin_csv}")

        # Roda novamente o backtest com os melhores parâmetros e gera gráficos na pasta específica da moeda
        best_short = int(best["short_window"])
        best_long = int(best["long_window"])
        best_rsi_lower = int(best["rsi_lower"])
        best_rsi_upper = int(best["rsi_upper"])
        best_freq = str(best["freq_rebalance"])
        best_tx = float(best["tx_custo"])
        best_vol_max = best.get("vol_max", None)
        if pd.isna(best_vol_max):
            best_vol_max = None
        best_stop_raw = float(best.get("stop_loss_raw", 0.0))
        best_stop = best_stop_raw if best_stop_raw > 0 else None

        typer.echo(f"[{sym.upper()}] Rodando backtest final com a melhor combinação...")
        df_ind_best = add_indicators(df_raw, short=best_short, long=best_long, rsi_period=rsi_period)
        result_best = backtest_all(
            {sym: df_ind_best},
            capital=capital,
            tx_cost=best_tx,
            freq=best_freq,
            rsi_bounds=(best_rsi_lower, best_rsi_upper),
            vol_max=best_vol_max,
            stop_loss=best_stop,
        )
        best_dir = saida / f"{sym}_best_min_gain"
        save_outputs(result_best, best_dir)
        typer.echo(f"[{sym.upper()}] Backtest da melhor estratégia salvo em: {best_dir}")

if __name__ == "__main__":
    app()
