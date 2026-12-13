import argparse
from datetime import datetime
from pathlib import Path

import yfinance as yf


def baixar_dados(ticker, periodo="1y", auto_adjust=False):
    """Baixa dados diarios, com eventos corporativos e precos ajustados ou nominais."""
    dados = yf.download(
        ticker,
        period=periodo,
        auto_adjust=auto_adjust,
        actions=True,
        progress=False,
    )

    if dados.empty:
        raise RuntimeError(
            f"Nao foi possivel baixar dados para {ticker}. "
            "Verifique o ticker e a conexao com o Yahoo Finance."
        )

    # Algumas versoes do yfinance retornam MultiIndex mesmo para um ticker.
    if getattr(dados.columns, "nlevels", 1) > 1:
        dados = dados.droplevel("Ticker", axis=1)

    colunas_necessarias = {"Open", "Low", "Close", "Volume"}
    if not colunas_necessarias.issubset(dados.columns):
        raise ValueError(
            "Os dados baixados nao possuem as colunas necessarias: "
            f"{', '.join(sorted(colunas_necessarias))}."
        )

    # O yfinance pode omitir uma coluna de eventos quando ela nao existir no periodo.
    for coluna_evento in ("Dividends", "Stock Splits"):
        if coluna_evento not in dados.columns:
            dados[coluna_evento] = 0.0

    dados = dados.sort_index().dropna(subset=["Open", "Low", "Close", "Volume"])
    if len(dados) < 2:
        raise RuntimeError("Sao necessarios pelo menos dois pregoes para o backtest.")

    return dados


def calcular_preco_limite(close_anterior, queda_para_compra, dividendo=0.0):
    """Calcula o preco limite ajustando o fechamento anterior por proventos na data ex."""
    close_referencia = max(0.0, close_anterior - dividendo)
    return close_referencia * (1 - queda_para_compra)


def executar_backtest(dados, queda_para_compra=0.01):
    """Compra em queda do fechamento anterior e vende no fechamento do dia."""
    if not 0 < queda_para_compra < 1:
        raise ValueError("queda_para_compra deve ser um valor entre 0 e 1.")

    tem_dividends = "Dividends" in dados.columns
    trades_realizados = []

    for i in range(1, len(dados)):
        preco_fechamento_anterior = float(dados["Close"].iloc[i - 1])
        dividendo = float(dados["Dividends"].iloc[i]) if tem_dividends else 0.0
        preco_abertura = float(dados["Open"].iloc[i])
        preco_minimo = float(dados["Low"].iloc[i])
        preco_venda = float(dados["Close"].iloc[i])
        preco_limite = calcular_preco_limite(
            preco_fechamento_anterior,
            queda_para_compra,
            dividendo=dividendo,
        )

        if preco_abertura <= preco_limite:
            preco_compra = preco_abertura
            execucao = "abertura (gap)"
        elif preco_minimo <= preco_limite:
            preco_compra = preco_limite
            execucao = "limite intradiario"
        else:
            continue

        lucro = preco_venda - preco_compra
        retorno = lucro / preco_compra
        trades_realizados.append(
            {
                "data": dados.index[i],
                "preco_compra": preco_compra,
                "preco_venda": preco_venda,
                "lucro": lucro,
                "retorno": retorno,
                "execucao": execucao,
            }
        )

    return trades_realizados


def calcular_estatisticas(trades_realizados, dados):
    """Calcula metricas percentuais dos trades e volume financeiro medio."""
    total_trades = len(trades_realizados)
    volume_financeiro_medio = float((dados["Volume"] * dados["Close"]).mean())

    if total_trades == 0:
        return {
            "total_gain": 0,
            "percentual_gain": 0.0,
            "total_loss": 0,
            "percentual_loss": 0.0,
            "total_trades": 0,
            "resultado": 0.0,
            "maior_drawdown": 0.0,
            "max_drawdown": 0.0,
            "retorno_max_drawdown": 0.0,
            "data_max_drawdown": None,
            "ganho_maximo": 0.0,
            "ganho_medio": 0.0,
            "volume_financeiro_medio": volume_financeiro_medio,
            "trades_zero_a_zero": 0,
        }

    retornos = [trade["retorno"] for trade in trades_realizados]
    total_gain = sum(retorno > 0 for retorno in retornos)
    total_loss = sum(retorno < 0 for retorno in retornos)

    # Nesta implementacao alinhada a plataforma de referencia:
    # "max_drawdown" e "maior_drawdown" representam a MAIOR PERDA PERCENTUAL DE UMA UNICA OPERACAO
    # (menor retorno individual), e nao o drawdown classico de uma curva acumulada de pico a fundo.
    trade_pior = min(trades_realizados, key=lambda t: t["retorno"])
    menor_retorno = float(trade_pior["retorno"])
    max_drawdown = min(0.0, menor_retorno)
    data_max_drawdown = trade_pior["data"]
    retorno_max_drawdown = menor_retorno

    resultado = sum(retornos)
    return {
        "total_gain": total_gain,
        "percentual_gain": total_gain / total_trades * 100,
        "total_loss": total_loss,
        "percentual_loss": total_loss / total_trades * 100,
        "total_trades": total_trades,
        "resultado": resultado,
        "maior_drawdown": max_drawdown,
        "max_drawdown": max_drawdown,
        "retorno_max_drawdown": retorno_max_drawdown,
        "data_max_drawdown": data_max_drawdown,
        "ganho_maximo": max(retornos),
        "ganho_medio": resultado / total_trades,
        "volume_financeiro_medio": volume_financeiro_medio,
        "trades_zero_a_zero": total_trades - total_gain - total_loss,
    }


def obter_eventos_corporativos(dados, trades_realizados, queda_para_compra):
    """Relaciona eventos corporativos aos precos e ao eventual trade do dia."""
    trades_por_data = {trade["data"]: trade for trade in trades_realizados}
    eventos = []

    for i in range(1, len(dados)):
        dividendo = float(dados["Dividends"].iloc[i])
        split = float(dados["Stock Splits"].iloc[i])
        if dividendo == 0 and split == 0:
            continue

        data = dados.index[i]
        trade = trades_por_data.get(data)
        close_anterior = float(dados["Close"].iloc[i - 1])
        preco_limite = calcular_preco_limite(
            close_anterior,
            queda_para_compra,
            dividendo=dividendo,
        )
        eventos.append(
            {
                "data": data,
                "close_anterior": close_anterior,
                "open": float(dados["Open"].iloc[i]),
                "low": float(dados["Low"].iloc[i]),
                "close": float(dados["Close"].iloc[i]),
                "preco_limite": preco_limite,
                "dividendo": dividendo,
                "split": split,
                "gerou_trade": trade is not None,
                "preco_compra": trade["preco_compra"] if trade else None,
                "retorno": trade["retorno"] if trade else None,
            }
        )

    return eventos


def relatorio(estatisticas, titulo="RELATORIO"):
    """Apresenta as estatisticas calculadas do backtest."""
    print(f"========== {titulo} ==========")
    print(f"Total Gain: {estatisticas['total_gain']}")
    print(f"% Gain: {estatisticas['percentual_gain']:.2f}%")
    print(f"Total Loss: {estatisticas['total_loss']}")
    print(f"% Loss: {estatisticas['percentual_loss']:.2f}%")
    print(f"Total Trades: {estatisticas['total_trades']}")
    print(f"Resultado: {estatisticas['resultado'] * 100:.2f}%")
    print(f"Max DrawDown: {estatisticas['max_drawdown'] * 100:.3f}%")

    print(f"Ganho Maximo: {estatisticas['ganho_maximo'] * 100:.2f}%")
    print(f"Ganho Medio: {estatisticas['ganho_medio'] * 100:.2f}%")
    print(
        "Volume Financeiro Medio: "
        f"{estatisticas['volume_financeiro_medio']:.2f}"
    )
    print(f"Trades no zero a zero: {estatisticas['trades_zero_a_zero']}")


def relatorio_eventos_corporativos(eventos):
    """Exibe o diagnostico dos dias com dividendo ou split."""
    print("========== EVENTOS CORPORATIVOS ==========")
    if not eventos:
        print("Nenhum dividendo ou split foi encontrado no periodo.")
        return

    for evento in eventos:
        preco_compra = (
            f"{evento['preco_compra']:.2f}"
            if evento["preco_compra"] is not None
            else "-"
        )
        retorno = (
            f"{evento['retorno'] * 100:.4f}%"
            if evento["retorno"] is not None
            else "-"
        )
        print(
            f"Data: {evento['data'].date()} | "
            f"Close anterior: {evento['close_anterior']:.2f} | "
            f"Open: {evento['open']:.2f} | Low: {evento['low']:.2f} | "
            f"Close: {evento['close']:.2f} | "
            f"Limite: {evento['preco_limite']:.2f} | "
            f"Dividendo: {evento['dividendo']:.4f} | "
            f"Split: {evento['split']:.4f} | "
            f"Trade: {'sim' if evento['gerou_trade'] else 'nao'} | "
            f"Compra: {preco_compra} | Retorno: {retorno}"
        )


def relatorio_comparativo(estatisticas_ajustadas, estatisticas_nominais):
    """Compara as metricas pedidas entre precos ajustados e nominais."""
    print("========== COMPARACAO DE PRECOS ==========")
    print(f"{'Metrica':<20} {'Ajustados':>15} {'Nominais':>15}")

    metricas = (
        ("Total Trades", "total_trades", "numero"),
        ("Total Gain", "total_gain", "numero"),
        ("Total Loss", "total_loss", "numero"),
        ("Resultado", "resultado", "percentual"),
        ("Max DrawDown", "max_drawdown", "percentual"),
        ("Ganho Maximo", "ganho_maximo", "percentual"),
        ("Ganho Medio", "ganho_medio", "percentual"),
    )
    for nome, chave, formato in metricas:
        valor_ajustado = estatisticas_ajustadas[chave]
        valor_nominal = estatisticas_nominais[chave]
        if formato == "percentual":
            texto_ajustado = f"{valor_ajustado * 100:.3f}%"
            texto_nominal = f"{valor_nominal * 100:.3f}%"
        else:
            texto_ajustado = str(valor_ajustado)
            texto_nominal = str(valor_nominal)
        print(f"{nome:<20} {texto_ajustado:>15} {texto_nominal:>15}")


def carregar_tickers(caminho="config/tickers.txt"):
    """Carrega a lista de tickers a partir de um arquivo texto (um por linha)."""
    arquivo = Path(caminho)
    if not arquivo.is_file():
        raise FileNotFoundError(
            f"Arquivo de tickers nao encontrado: {arquivo}."
        )

    tickers = []
    vistos = set()
    for linha in arquivo.read_text(encoding="utf-8").splitlines():
        conteudo = linha.strip()
        if not conteudo or conteudo.startswith("#"):
            continue
        ticker = conteudo.upper()
        if ticker not in vistos:
            vistos.add(ticker)
            tickers.append(ticker)

    if not tickers:
        raise ValueError(f"Nenhum ticker valido encontrado em {arquivo}.")

    return tickers


def validar_ticker_b3(ticker):
    """Valida se o ticker pertence ao universo B3 (sufixo .SA no Yahoo Finance)."""
    if not isinstance(ticker, str):
        raise ValueError("Ticker deve ser uma string.")
    codigo = ticker.strip().upper()
    if not codigo.endswith(".SA") or len(codigo) <= 3:
        raise ValueError(
            f"Ticker '{ticker}' nao pertence ao universo B3 (esperado sufixo '.SA')."
        )
    return codigo


def _consolidar_lote(resultados_individuais, operacoes_consolidadas):
    """Consolida metricas individuais e operacoes do lote sem misturar curvas."""
    total_ativos = len(resultados_individuais)
    ativos_ok = [r for r in resultados_individuais if r["status"] == "ok"]
    ativos_sem_op = [
        r for r in resultados_individuais if r["status"] == "sem_operacoes"
    ]
    ativos_erro = [r for r in resultados_individuais if r["status"] == "erro"]
    ativos_validos = ativos_ok + ativos_sem_op

    total_operacoes = len(operacoes_consolidadas)
    soma_lucros = sum(op["lucro"] for op in operacoes_consolidadas)
    soma_resultados = sum(
        r["estatisticas"]["resultado"] for r in ativos_validos
    )
    resultado_medio_por_ativo = (
        soma_resultados / len(ativos_validos) if ativos_validos else 0.0
    )

    melhor_ativo = None
    pior_ativo = None
    pior_max_drawdown = None
    if ativos_ok:
        melhor = max(ativos_ok, key=lambda r: r["estatisticas"]["resultado"])
        pior = min(ativos_ok, key=lambda r: r["estatisticas"]["resultado"])
        pior_dd = min(
            ativos_ok, key=lambda r: r["estatisticas"]["max_drawdown"]
        )
        melhor_ativo = {
            "ticker": melhor["ticker"],
            "resultado": melhor["estatisticas"]["resultado"],
            "total_trades": melhor["estatisticas"]["total_trades"],
        }
        pior_ativo = {
            "ticker": pior["ticker"],
            "resultado": pior["estatisticas"]["resultado"],
            "total_trades": pior["estatisticas"]["total_trades"],
        }
        pior_max_drawdown = {
            "ticker": pior_dd["ticker"],
            "max_drawdown": pior_dd["estatisticas"]["max_drawdown"],
            "data_max_drawdown": pior_dd["estatisticas"]["data_max_drawdown"],
        }

    melhor_operacao = (
        max(operacoes_consolidadas, key=lambda op: op["retorno"])
        if operacoes_consolidadas
        else None
    )
    pior_operacao = (
        min(operacoes_consolidadas, key=lambda op: op["retorno"])
        if operacoes_consolidadas
        else None
    )

    return {
        "total_ativos_processados": total_ativos,
        "total_ativos_com_operacoes": len(ativos_ok),
        "total_ativos_sem_operacoes": len(ativos_sem_op),
        "total_ativos_com_erro": len(ativos_erro),
        "total_operacoes": total_operacoes,
        "soma_lucros_prejuizos": soma_lucros,
        "soma_resultados": soma_resultados,
        "resultado_medio_por_ativo": resultado_medio_por_ativo,
        "melhor_ativo": melhor_ativo,
        "pior_ativo": pior_ativo,
        "melhor_operacao": melhor_operacao,
        "pior_operacao": pior_operacao,
        "pior_max_drawdown": pior_max_drawdown,
    }


def executar_lote(tickers, periodo="1y", queda_para_compra=0.01):
    """Executa o backtest individualmente para uma lista de acoes da B3."""
    if not 0 < queda_para_compra < 1:
        raise ValueError("queda_para_compra deve ser um valor entre 0 e 1.")

    lista_tickers = []
    vistos = set()
    for item in tickers:
        chave = item.strip().upper() if isinstance(item, str) else item
        if chave not in vistos:
            vistos.add(chave)
            lista_tickers.append(item)

    total = len(lista_tickers)
    resultados_individuais = []
    operacoes_consolidadas = []
    erros = []

    for indice, ticker_bruto in enumerate(lista_tickers, start=1):
        ticker = (
            ticker_bruto.strip().upper()
            if isinstance(ticker_bruto, str)
            else str(ticker_bruto)
        )
        print(f"[{indice}/{total}] Processando {ticker}...")

        etapa = "validacao_ticker"
        try:
            ticker = validar_ticker_b3(ticker_bruto)

            etapa = "coleta_dados"
            dados = baixar_dados(ticker, periodo, auto_adjust=False)

            etapa = "execucao_backtest"
            trades = executar_backtest(dados, queda_para_compra)

            etapa = "calculo_estatisticas"
            estatisticas = calcular_estatisticas(trades, dados)

            etapa = "eventos_corporativos"
            eventos = obter_eventos_corporativos(
                dados,
                trades,
                queda_para_compra,
            )

            operacoes_ticker = [{"ticker": ticker, **trade} for trade in trades]
            eventos_ticker = [{"ticker": ticker, **evento} for evento in eventos]
            status = "ok" if operacoes_ticker else "sem_operacoes"

            resultados_individuais.append(
                {
                    "ticker": ticker,
                    "status": status,
                    "estatisticas": estatisticas,
                    "trades": operacoes_ticker,
                    "eventos": eventos_ticker,
                    "erro": None,
                }
            )
            operacoes_consolidadas.extend(operacoes_ticker)
        except Exception as exc:
            erro = {
                "ticker": ticker,
                "etapa": etapa,
                "tipo": type(exc).__name__,
                "mensagem": str(exc),
                "data_hora": datetime.now().isoformat(timespec="seconds"),
            }
            erros.append(erro)
            resultados_individuais.append(
                {
                    "ticker": ticker,
                    "status": "erro",
                    "estatisticas": None,
                    "trades": [],
                    "eventos": [],
                    "erro": erro,
                }
            )

    consolidado = _consolidar_lote(
        resultados_individuais,
        operacoes_consolidadas,
    )
    return {
        "parametros": {
            "periodo": periodo,
            "queda_para_compra": queda_para_compra,
            "auto_adjust": False,
        },
        "resultados_individuais": resultados_individuais,
        "operacoes": operacoes_consolidadas,
        "erros": erros,
        "consolidado": consolidado,
    }


def _formatar_data(data):
    """Formata data de operacao para exibicao em relatorios."""
    if data is None:
        return "-"
    if hasattr(data, "date"):
        return str(data.date())
    return str(data)


def relatorio_lote(resultado_lote):
    """Exibe o resumo individual por ativo e o consolidado geral do lote."""
    print("\n========== RESUMO INDIVIDUAL POR ATIVO ==========")
    print(
        f"{'Ticker':<10} {'Status':<15} {'Trades':>6} {'Gain':>5} {'Loss':>5} "
        f"{'Resultado':>11} {'MaxDD':>10} {'GanhoMed':>10}"
    )

    for item in resultado_lote["resultados_individuais"]:
        if item["status"] == "erro":
            print(
                f"{item['ticker']:<10} {'erro':<15} {'-':>6} {'-':>5} {'-':>5} "
                f"{'-':>11} {'-':>10} {'-':>10}"
            )
            continue

        est = item["estatisticas"]
        print(
            f"{item['ticker']:<10} {item['status']:<15} "
            f"{est['total_trades']:>6} {est['total_gain']:>5} {est['total_loss']:>5} "
            f"{est['resultado'] * 100:>10.2f}% "
            f"{est['max_drawdown'] * 100:>9.3f}% "
            f"{est['ganho_medio'] * 100:>9.2f}%"
        )

    c = resultado_lote["consolidado"]
    print("\n========== RESUMO CONSOLIDADO DO LOTE ==========")
    print(f"Total de ativos processados: {c['total_ativos_processados']}")
    print(f"Total de ativos com operacoes: {c['total_ativos_com_operacoes']}")
    print(f"Total de ativos sem operacoes: {c['total_ativos_sem_operacoes']}")
    print(f"Total de ativos com erro: {c['total_ativos_com_erro']}")
    print(f"Total de operacoes: {c['total_operacoes']}")
    print(
        f"Soma dos lucros e prejuizos (unitario R$): {c['soma_lucros_prejuizos']:.2f}"
    )
    print(
        f"Soma dos resultados individuais (%): {c['soma_resultados'] * 100:.2f}%"
    )
    print(
        f"Resultado medio por ativo: {c['resultado_medio_por_ativo'] * 100:.2f}%"
    )

    if c["melhor_ativo"] is not None:
        ma = c["melhor_ativo"]
        print(
            f"Melhor ativo: {ma['ticker']} "
            f"({ma['resultado'] * 100:.2f}% em {ma['total_trades']} trades)"
        )
    else:
        print("Melhor ativo: -")

    if c["pior_ativo"] is not None:
        pa = c["pior_ativo"]
        print(
            f"Pior ativo: {pa['ticker']} "
            f"({pa['resultado'] * 100:.2f}% em {pa['total_trades']} trades)"
        )
    else:
        print("Pior ativo: -")

    if c["melhor_operacao"] is not None:
        mo = c["melhor_operacao"]
        print(
            f"Melhor operacao individual: {mo['ticker']} em {_formatar_data(mo['data'])} "
            f"({mo['retorno'] * 100:.2f}% | lucro {mo['lucro']:.2f})"
        )
    else:
        print("Melhor operacao individual: -")

    if c["pior_operacao"] is not None:
        po = c["pior_operacao"]
        print(
            f"Pior operacao individual: {po['ticker']} em {_formatar_data(po['data'])} "
            f"({po['retorno'] * 100:.2f}% | lucro {po['lucro']:.2f})"
        )
    else:
        print("Pior operacao individual: -")

    if c["pior_max_drawdown"] is not None:
        pdd = c["pior_max_drawdown"]
        print(
            f"Pior Max DrawDown individual: {pdd['ticker']} "
            f"({pdd['max_drawdown'] * 100:.3f}% em {_formatar_data(pdd['data_max_drawdown'])})"
        )
    else:
        print("Pior Max DrawDown individual: -")

    if resultado_lote["erros"]:
        print("\n========== ERROS NO PROCESSAMENTO ==========")
        for erro in resultado_lote["erros"]:
            print(
                f"{erro['data_hora']} | {erro['ticker']} | "
                f"Etapa: {erro['etapa']} | {erro['tipo']}: {erro['mensagem']}"
            )


def executar_individual(ticker="VALE3.SA", periodo="1y", queda_para_compra=0.01):
    """Executa o fluxo individual completo com comparacao nominal vs ajustado."""
    # Configuracao principal: precos nominais, sem usar Adj Close na estrategia.
    dados_nominais = baixar_dados(ticker, periodo, auto_adjust=False)
    trades_nominais = executar_backtest(dados_nominais, queda_para_compra)
    estatisticas_nominais = calcular_estatisticas(trades_nominais, dados_nominais)

    # Comparacao diagnostica: os mesmos campos Open, Low e Close ajustados.
    dados_ajustados = baixar_dados(ticker, periodo, auto_adjust=True)
    trades_ajustados = executar_backtest(dados_ajustados, queda_para_compra)
    estatisticas_ajustadas = calcular_estatisticas(trades_ajustados, dados_ajustados)

    eventos = obter_eventos_corporativos(
        dados_nominais,
        trades_nominais,
        queda_para_compra,
    )

    relatorio(estatisticas_nominais, f"RELATORIO - PRECOS NOMINAIS ({ticker})")
    relatorio_eventos_corporativos(eventos)
    relatorio_comparativo(estatisticas_ajustadas, estatisticas_nominais)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Backtest-B3: estrategia day trade de compra na queda."
    )
    parser.add_argument(
        "-t",
        "--ticker",
        help="Executa o fluxo individual para um ticker (inclui comparacao ajustado vs nominal).",
    )
    parser.add_argument(
        "-p",
        "--periodo",
        default="1y",
        help="Periodo historico do Yahoo Finance (padrao: 1y).",
    )
    parser.add_argument(
        "-q",
        "--queda",
        type=float,
        default=0.01,
        help="Queda percentual decimal para compra (padrao: 0.01).",
    )
    parser.add_argument(
        "-f",
        "--arquivo-tickers",
        default="config/tickers.txt",
        help="Caminho do arquivo de tickers para processamento em lote.",
    )
    args = parser.parse_args(argv)

    if args.ticker:
        executar_individual(
            ticker=args.ticker.strip().upper(),
            periodo=args.periodo,
            queda_para_compra=args.queda,
        )
        return

    tickers = carregar_tickers(args.arquivo_tickers)
    resultado_lote = executar_lote(
        tickers,
        periodo=args.periodo,
        queda_para_compra=args.queda,
    )
    relatorio_lote(resultado_lote)


if __name__ == "__main__":
    main()
