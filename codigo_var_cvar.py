import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

def download_symbols(symbols, start, end, pause=1.0, retries=3):
    """
    Download adjusted close for each symbol sequentially, with pauses and retries.
    Returns a DataFrame of shape (dates × symbols).
    """
    all_data = {}
    for symbol in symbols:
        success = False
        for attempt in range(1, retries + 1):
            try:
                df = yf.Ticker(symbol).history(
                    start=start,
                    end=end,
                    auto_adjust=True,
                    actions=False
                )
                all_data[symbol] = df["Close"]
                print(f"[OK]   {symbol}: {len(df)} rows")
                success = True
                break
            except Exception as e:
                print(f"[FAIL] {symbol} attempt {attempt}/{retries} failed: {e}")
                if attempt < retries:
                    time.sleep(pause * attempt)  # exponential back-off
        if not success:
            print(f"[DROP] Giving up on {symbol}")
        time.sleep(pause)  # always sleep between symbols
    return pd.DataFrame(all_data)

if __name__ == "__main__":
    # --- parâmetros ---
    stocks = ["UNIP6.SA", "VIVA3.SA", "SBFG3.SA", "CEAB3.SA", "ROMI3.SA"]
    cryptos = ["BTC-USD", "ETH-USD", "LTC-USD", "BCH-USD", "XMR-USD"]
    start_date = "2020-01-13"
    end_date   = "2020-05-14"

    # Baixar dados sequencialmente
    print("Downloading stocks...")
    stocks_data = download_symbols(stocks, start_date, end_date, pause=1.5, retries=5)

    print("\nDownloading cryptos...")
    cryptos_data = download_symbols(cryptos, start_date, end_date, pause=2.0, retries=5)

    # Preparar dados
    data = pd.concat([stocks_data, cryptos_data], axis=1).ffill().dropna()

    # Calcular retornos diários
    returns = data.pct_change().dropna()

    # Pesos iguais
    n_assets = returns.shape[1]
    weights = np.ones(n_assets) / n_assets

    # Retorno da carteira
    portfolio_returns = returns.dot(weights)

    # -------------------------------
    # MÉTRICAS EX-ANTE
    # -------------------------------
    mean_ret = portfolio_returns.mean()
    std_ret  = portfolio_returns.std()
    var_99   = mean_ret - 2.33 * std_ret
    cvar_95  = portfolio_returns[portfolio_returns <= portfolio_returns.quantile(0.05)].mean()

    # -------------------------------
    # BACKTEST ROLLING (janela 20 dias)
    # -------------------------------
    rm = portfolio_returns.shift(1).rolling(window=20).mean()
    rs = portfolio_returns.shift(1).rolling(window=20).std()
    rolling_var  = rm - 2.33 * rs
    rolling_cvar = portfolio_returns.shift(1).rolling(window=20).apply(
        lambda x: x[x <= np.quantile(x, 0.05)].mean() if len(x) > 0 else np.nan
    )

    violations_var  = portfolio_returns < rolling_var
    violations_cvar = portfolio_returns < rolling_cvar

    error_var  = (rolling_var[violations_var] - portfolio_returns[violations_var]).mean()
    error_cvar = (rolling_cvar[violations_cvar] - portfolio_returns[violations_cvar]).mean()

    # -------------------------------
    # RESULTADOS
    # -------------------------------
    print("\n--- MÉTRICAS EX-ANTE ---")
    print(f"VaR (99%):   {var_99:.4%}")
    print(f"CVaR (95%):  {cvar_95:.4%}")

    print("\n--- BACKTEST ---")
    print(f"Violações de VaR:   {violations_var.sum()}")
    print(f"Violações de CVaR:  {violations_cvar.sum()}")
    print(f"Erro médio VaR:     {error_var:.4%}")
    print(f"Erro médio CVaR:    {error_cvar:.4%}")

    # -------------------------------
    # PLOT
    # -------------------------------
    plt.figure(figsize=(12, 6))
    plt.plot(portfolio_returns.index, portfolio_returns, label="Retorno Diário")
    plt.plot(rolling_var,   label="VaR Rolling (99%)", linestyle='--')
    plt.plot(rolling_cvar,  label="CVaR Rolling (95%)", linestyle='--')
    plt.axhline(y=var_99,  linestyle=':', label='VaR Ex-Ante')
    plt.axhline(y=cvar_95, linestyle=':', label='CVaR Ex-Ante')
    plt.title("Backtest de VaR e CVaR — Crise da COVID (2020)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

