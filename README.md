# Analisador de Criptomoedas (CLI)

Aplicação Python 3.10+ que baixa OHLCV diário via CoinGecko (sem chave de API), calcula indicadores, gera sinais, roda backtest simulando US$100 com rebalanceamento semanal e salva métricas/plots.

## Estrutura
- `src/crypto_app/`: código principal (fetch, indicadores, estratégia, CLI)
- `tests/`: testes unitários básicos
- `data/`: saídas (CSV/JSON/PNG/HTML)

## Instalação
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
# opcional: instalação editável para facilitar imports
pip install -e .
```

## Uso rápido
```bash
python -m crypto_app.cli run --moedas btc eth sol --dias 365 --saida data --tx-custo 0.001
```

Parâmetros principais:
- `--moedas`: símbolos (btc, eth, sol, bnb, xrp, ada, doge, matic, dot, ltc)
- `--dias`: janela histórica (padrão 365)
- `--tx-custo`: custo por trade (0.001 = 0,1%)
- `--freq-rebalance`: frequência (ex.: `W-FRI`)
- `--short-window` / `--long-window`: janelas das MAs (20/50 padrão)
- `--rsi-lower` / `--rsi-upper`: limites do RSI (40/70 padrão)
- `--saida`: pasta para CSV/JSON/PNG/HTML

## Saídas
- `metrics.json` / `metrics.csv`: retorno total, CAGR, vol, Sharpe, max drawdown, trades, acurácia média.
- `equity.png` / `equity.html`: curva de patrimônio e períodos de drawdown.

## Estratégia (simplificada)
- Compra: MA curta > MA longa **e** RSI entre 40–70.
- Saída: RSI > 70 **ou** MA curta < MA longa.
- Backtest com capital inicial de US$100 distribuído igualmente entre os ativos e rebalanceamento semanal; custo de transação configurável.

## Testes
```bash
pytest
```

## Notas
- Respeite rate limits da API pública (há pausa entre requisições).
- Não há dependência de chaves de API.
- Se não instalar em modo editável, exporte `PYTHONPATH=src` ao rodar localmente.
