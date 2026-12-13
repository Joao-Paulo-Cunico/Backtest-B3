import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from main import (
    calcular_preco_limite,
    carregar_tickers,
    executar_backtest,
    executar_lote,
    main,
    relatorio_lote,
)


def criar_dados_artificiais(linhas):
    """Cria um DataFrame OHLCV com eventos corporativos para testes sem rede."""
    datas = pd.date_range("2025-01-02", periods=len(linhas), freq="B")
    return pd.DataFrame(linhas, index=datas)


class TestEventosCorporativos(unittest.TestCase):
    def test_split_2_para_1_sem_sinal_artificial(self):
        # No yfinance, OHLC historico ja vem ajustado por splits.
        dados = criar_dados_artificiais(
            [
                {
                    "Open": 50.0,
                    "Low": 49.8,
                    "Close": 50.0,
                    "Volume": 1000,
                    "Dividends": 0.0,
                    "Stock Splits": 0.0,
                },
                {
                    "Open": 50.0,
                    "Low": 49.7,
                    "Close": 50.2,
                    "Volume": 2000,
                    "Dividends": 0.0,
                    "Stock Splits": 2.0,
                },
            ]
        )
        trades = executar_backtest(dados, queda_para_compra=0.01)
        self.assertEqual(trades, [])

    def test_grupamento_sem_sinal_artificial(self):
        # Grupamento 10:1 (0.1 no yfinance) com OHLC ja normalizado.
        dados = criar_dados_artificiais(
            [
                {
                    "Open": 20.0,
                    "Low": 19.9,
                    "Close": 20.0,
                    "Volume": 1000,
                    "Dividends": 0.0,
                    "Stock Splits": 0.0,
                },
                {
                    "Open": 20.0,
                    "Low": 19.85,
                    "Close": 20.1,
                    "Volume": 100,
                    "Dividends": 0.0,
                    "Stock Splits": 0.1,
                },
            ]
        )
        trades = executar_backtest(dados, queda_para_compra=0.01)
        self.assertEqual(trades, [])

    def test_dividendo_sem_sinal_artificial(self):
        # Close anterior = 100.00, Dividendo = 5.00 -> referencia ex = 95.00 -> limite = 94.05.
        # Abertura em 95.00 (desconto mecanico do dividendo) nao deve gerar compra.
        dados = criar_dados_artificiais(
            [
                {
                    "Open": 100.0,
                    "Low": 99.5,
                    "Close": 100.0,
                    "Volume": 1000,
                    "Dividends": 0.0,
                    "Stock Splits": 0.0,
                },
                {
                    "Open": 95.0,
                    "Low": 94.5,
                    "Close": 95.5,
                    "Volume": 1000,
                    "Dividends": 5.0,
                    "Stock Splits": 0.0,
                },
            ]
        )
        trades = executar_backtest(dados, queda_para_compra=0.01)
        self.assertEqual(trades, [])

    def test_jcp_sem_sinal_artificial(self):
        # JCP informado na coluna Dividends (ex: 2.00) -> referencia ex = 48.00 -> limite = 47.52.
        dados = criar_dados_artificiais(
            [
                {
                    "Open": 50.0,
                    "Low": 49.8,
                    "Close": 50.0,
                    "Volume": 1000,
                    "Dividends": 0.0,
                    "Stock Splits": 0.0,
                },
                {
                    "Open": 48.3,
                    "Low": 48.0,
                    "Close": 48.5,
                    "Volume": 1000,
                    "Dividends": 2.0,
                    "Stock Splits": 0.0,
                },
            ]
        )
        trades = executar_backtest(dados, queda_para_compra=0.01)
        self.assertEqual(trades, [])

    def test_queda_real_apos_evento_corporativo_identificada(self):
        # Close anterior = 100.00, Dividendo = 5.00 -> referencia ex = 95.00 -> limite = 94.05.
        # Low = 93.80 <= 94.05 -> compra intradiaria exatamente em 94.05 (nominal).
        dados = criar_dados_artificiais(
            [
                {
                    "Open": 100.0,
                    "Low": 99.5,
                    "Close": 100.0,
                    "Volume": 1000,
                    "Dividends": 0.0,
                    "Stock Splits": 0.0,
                },
                {
                    "Open": 95.0,
                    "Low": 93.8,
                    "Close": 96.0,
                    "Volume": 1000,
                    "Dividends": 5.0,
                    "Stock Splits": 0.0,
                },
            ]
        )
        trades = executar_backtest(dados, queda_para_compra=0.01)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["execucao"], "limite intradiario")
        self.assertAlmostEqual(trades[0]["preco_compra"], 94.05)
        self.assertAlmostEqual(trades[0]["preco_venda"], 96.0)
        # Nao soma dividendo ao lucro da operacao day trade.
        self.assertAlmostEqual(trades[0]["lucro"], 96.0 - 94.05)

    def test_entrada_por_gap_preservada_e_precos_nominais(self):
        # Close anterior = 100.00, Dividendo = 5.00 -> referencia ex = 95.00 -> limite = 94.05.
        # Open = 93.00 <= 94.05 -> compra na abertura em 93.00 (nominal).
        dados = criar_dados_artificiais(
            [
                {
                    "Open": 100.0,
                    "Low": 99.5,
                    "Close": 100.0,
                    "Volume": 1000,
                    "Dividends": 0.0,
                    "Stock Splits": 0.0,
                },
                {
                    "Open": 93.0,
                    "Low": 92.5,
                    "Close": 94.0,
                    "Volume": 1000,
                    "Dividends": 5.0,
                    "Stock Splits": 0.0,
                },
            ]
        )
        trades = executar_backtest(dados, queda_para_compra=0.01)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["execucao"], "abertura (gap)")
        self.assertAlmostEqual(trades[0]["preco_compra"], 93.0)
        self.assertAlmostEqual(trades[0]["preco_venda"], 94.0)

    def test_eventos_simultaneos_no_mesmo_pregao(self):
        # Dividendo + JCP consolidados em Dividends (1.20 + 0.80 = 2.00) junto com split 2.0.
        # Close anterior = 40.00 -> referencia ex = 38.00 -> limite = 37.62.
        dados = criar_dados_artificiais(
            [
                {
                    "Open": 40.0,
                    "Low": 39.8,
                    "Close": 40.0,
                    "Volume": 1000,
                    "Dividends": 0.0,
                    "Stock Splits": 0.0,
                },
                {
                    "Open": 38.0,
                    "Low": 37.8,
                    "Close": 38.2,
                    "Volume": 2000,
                    "Dividends": 2.0,
                    "Stock Splits": 2.0,
                },
            ]
        )
        trades = executar_backtest(dados, queda_para_compra=0.01)
        self.assertEqual(trades, [])
        self.assertAlmostEqual(calcular_preco_limite(40.0, 0.01, dividendo=2.0), 37.62)


class TestProcessamentoEmLote(unittest.TestCase):
    def test_carregar_tickers_ignora_comentarios_vazios_e_duplicados(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            caminho = Path(tmpdir) / "tickers.txt"
            caminho.write_text(
                "# Comentario\n\n petr4.sa \nVALE3.SA\nPETR4.SA\n",
                encoding="utf-8",
            )
            tickers = carregar_tickers(caminho)
            self.assertEqual(tickers, ["PETR4.SA", "VALE3.SA"])

    def test_lote_multiplos_ativos_status_operacoes_e_consolidacao(self):
        # PETR4.SA: 2 trades (1 positivo, 1 negativo -> define pior operacao e pior max_drawdown)
        dados_petr4 = criar_dados_artificiais(
            [
                {"Open": 100.0, "Low": 99.5, "Close": 100.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 99.0, "Low": 98.5, "Close": 101.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 98.0, "Low": 97.5, "Close": 96.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
            ]
        )
        # VALE3.SA: 1 trade positivo (melhor ativo e melhor operacao)
        dados_vale3 = criar_dados_artificiais(
            [
                {"Open": 50.0, "Low": 49.5, "Close": 50.0, "Volume": 2000, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 49.0, "Low": 48.5, "Close": 51.0, "Volume": 2000, "Dividends": 0.0, "Stock Splits": 0.0},
            ]
        )
        # ITUB4.SA: sem operacoes (status sem_operacoes)
        dados_itub4 = criar_dados_artificiais(
            [
                {"Open": 30.0, "Low": 29.8, "Close": 30.0, "Volume": 1500, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 30.2, "Low": 29.9, "Close": 30.5, "Volume": 1500, "Dividends": 0.0, "Stock Splits": 0.0},
            ]
        )

        chamadas = []

        def fake_baixar_dados(ticker, periodo="1y", auto_adjust=False):
            chamadas.append((ticker, periodo, auto_adjust))
            if ticker == "PETR4.SA":
                return dados_petr4
            if ticker == "VALE3.SA":
                return dados_vale3
            if ticker == "ITUB4.SA":
                return dados_itub4
            if ticker == "ERRO4.SA":
                raise RuntimeError("Falha simulada no Yahoo Finance")
            raise AssertionError(f"Ticker inesperado: {ticker}")

        buffer_saida = io.StringIO()
        with patch("main.baixar_dados", side_effect=fake_baixar_dados):
            with redirect_stdout(buffer_saida):
                resultado = executar_lote(
                    ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "ERRO4.SA", "AAPL"],
                    periodo="1y",
                    queda_para_compra=0.01,
                )

        saida = buffer_saida.getvalue()
        self.assertIn("[1/5] Processando PETR4.SA...", saida)
        self.assertIn("[5/5] Processando AAPL...", saida)

        # Garante uso exclusivo de auto_adjust=False no lote.
        self.assertTrue(all(auto_adj is False for _, _, auto_adj in chamadas))
        self.assertEqual(len(chamadas), 4)  # AAPL falha antes em validacao_ticker

        # Status por ativo
        por_ticker = {r["ticker"]: r for r in resultado["resultados_individuais"]}
        self.assertEqual(por_ticker["PETR4.SA"]["status"], "ok")
        self.assertEqual(por_ticker["VALE3.SA"]["status"], "ok")
        self.assertEqual(por_ticker["ITUB4.SA"]["status"], "sem_operacoes")
        self.assertEqual(por_ticker["ERRO4.SA"]["status"], "erro")
        self.assertEqual(por_ticker["AAPL"]["status"], "erro")

        # Registro detalhado de erros e isolamento de falhas
        self.assertEqual(len(resultado["erros"]), 2)
        erro_rede = por_ticker["ERRO4.SA"]["erro"]
        self.assertEqual(erro_rede["ticker"], "ERRO4.SA")
        self.assertEqual(erro_rede["etapa"], "coleta_dados")
        self.assertEqual(erro_rede["tipo"], "RuntimeError")
        self.assertIn("Falha simulada", erro_rede["mensagem"])
        self.assertTrue(erro_rede["data_hora"])

        erro_b3 = por_ticker["AAPL"]["erro"]
        self.assertEqual(erro_b3["etapa"], "validacao_ticker")
        self.assertEqual(erro_b3["tipo"], "ValueError")

        # Identificacao do ticker em todas as operacoes consolidadas
        operacoes = resultado["operacoes"]
        self.assertEqual(len(operacoes), 3)
        self.assertEqual(
            [op["ticker"] for op in operacoes],
            ["PETR4.SA", "PETR4.SA", "VALE3.SA"],
        )

        # Consolidado
        c = resultado["consolidado"]
        self.assertEqual(c["total_ativos_processados"], 5)
        self.assertEqual(c["total_ativos_com_operacoes"], 2)
        self.assertEqual(c["total_ativos_sem_operacoes"], 1)
        self.assertEqual(c["total_ativos_com_erro"], 2)
        self.assertEqual(c["total_operacoes"], 3)

        # PETR4: trade1 (+2.00, +2/99), trade2 (-2.00, -2/98) -> resultado ~ -0.000206
        # VALE3: trade1 (+2.00, +2/49) -> resultado ~ +0.040816
        # ITUB4: 0.0
        res_petr4 = (2.0 / 99.0) + (-2.0 / 98.0)
        res_vale3 = 2.0 / 49.0
        self.assertAlmostEqual(c["soma_lucros_prejuizos"], 2.0)
        self.assertAlmostEqual(c["soma_resultados"], res_petr4 + res_vale3)
        self.assertAlmostEqual(
            c["resultado_medio_por_ativo"],
            (res_petr4 + res_vale3) / 3,
        )
        self.assertEqual(c["melhor_ativo"]["ticker"], "VALE3.SA")
        self.assertEqual(c["pior_ativo"]["ticker"], "PETR4.SA")
        self.assertEqual(c["melhor_operacao"]["ticker"], "VALE3.SA")
        self.assertEqual(c["pior_operacao"]["ticker"], "PETR4.SA")
        self.assertEqual(c["pior_max_drawdown"]["ticker"], "PETR4.SA")
        self.assertAlmostEqual(c["pior_max_drawdown"]["max_drawdown"], -2.0 / 98.0)

        # Garante que o relatorio em lote imprime sem excecoes
        buffer_relatorio = io.StringIO()
        with redirect_stdout(buffer_relatorio):
            relatorio_lote(resultado)
        texto_relatorio = buffer_relatorio.getvalue()
        self.assertIn("RESUMO INDIVIDUAL POR ATIVO", texto_relatorio)
        self.assertIn("RESUMO CONSOLIDADO DO LOTE", texto_relatorio)
        self.assertIn("ERROS NO PROCESSAMENTO", texto_relatorio)

    def test_falha_durante_executar_backtest_registra_etapa_e_continua(self):
        dados_validos = criar_dados_artificiais(
            [
                {"Open": 50.0, "Low": 49.5, "Close": 50.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 49.0, "Low": 48.5, "Close": 51.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
            ]
        )

        def fake_backtest(dados, queda_para_compra=0.01):
            if getattr(dados, "_simular_erro_backtest", False):
                raise ValueError("Erro simulado no backtest")
            return executar_backtest(dados, queda_para_compra)

        dados_erro = dados_validos.copy()
        dados_erro._simular_erro_backtest = True

        def fake_baixar(ticker, periodo="1y", auto_adjust=False):
            return dados_erro if ticker == "PETR4.SA" else dados_validos

        with patch("main.baixar_dados", side_effect=fake_baixar), patch(
            "main.executar_backtest", side_effect=fake_backtest
        ), redirect_stdout(io.StringIO()):
            resultado = executar_lote(["PETR4.SA", "VALE3.SA"])

        por_ticker = {r["ticker"]: r for r in resultado["resultados_individuais"]}
        self.assertEqual(por_ticker["PETR4.SA"]["status"], "erro")
        self.assertEqual(por_ticker["PETR4.SA"]["erro"]["etapa"], "execucao_backtest")
        self.assertEqual(por_ticker["PETR4.SA"]["erro"]["tipo"], "ValueError")
        self.assertEqual(por_ticker["VALE3.SA"]["status"], "ok")

    def test_lote_todos_ativos_com_erro(self):
        with patch("main.baixar_dados", side_effect=RuntimeError("Sem rede")), redirect_stdout(
            io.StringIO()
        ):
            resultado = executar_lote(["PETR4.SA", "VALE3.SA"])

        c = resultado["consolidado"]
        self.assertEqual(c["total_ativos_processados"], 2)
        self.assertEqual(c["total_ativos_com_erro"], 2)
        self.assertEqual(c["total_ativos_com_operacoes"], 0)
        self.assertEqual(c["resultado_medio_por_ativo"], 0.0)
        self.assertIsNone(c["melhor_ativo"])
        self.assertIsNone(c["pior_ativo"])
        self.assertIsNone(c["melhor_operacao"])
        self.assertIsNone(c["pior_operacao"])
        self.assertIsNone(c["pior_max_drawdown"])

        with redirect_stdout(io.StringIO()):
            relatorio_lote(resultado)

    def test_lote_todos_ativos_sem_operacoes(self):
        dados_sem_op = criar_dados_artificiais(
            [
                {"Open": 30.0, "Low": 29.8, "Close": 30.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 30.2, "Low": 29.9, "Close": 30.5, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
            ]
        )
        with patch("main.baixar_dados", return_value=dados_sem_op), redirect_stdout(
            io.StringIO()
        ):
            resultado = executar_lote(["ITUB4.SA", "BBDC4.SA"])

        c = resultado["consolidado"]
        self.assertEqual(c["total_ativos_processados"], 2)
        self.assertEqual(c["total_ativos_sem_operacoes"], 2)
        self.assertEqual(c["total_ativos_com_operacoes"], 0)
        self.assertEqual(c["resultado_medio_por_ativo"], 0.0)
        self.assertIsNone(c["melhor_ativo"])
        self.assertIsNone(c["pior_ativo"])
        self.assertIsNone(c["pior_max_drawdown"])

        with redirect_stdout(io.StringIO()):
            relatorio_lote(resultado)

    def test_execucao_individual_via_cli_com_ticker(self):
        dados = criar_dados_artificiais(
            [
                {"Open": 50.0, "Low": 49.5, "Close": 50.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 49.0, "Low": 48.5, "Close": 51.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
            ]
        )
        chamadas = []

        def fake_baixar(ticker, periodo="1y", auto_adjust=False):
            chamadas.append((ticker, periodo, auto_adjust))
            return dados

        buffer_saida = io.StringIO()
        with patch("main.baixar_dados", side_effect=fake_baixar), redirect_stdout(
            buffer_saida
        ):
            main(["--ticker", "vale3.sa"])

        self.assertEqual(
            chamadas,
            [("VALE3.SA", "1y", False), ("VALE3.SA", "1y", True)],
        )
        saida = buffer_saida.getvalue()
        self.assertIn("RELATORIO - PRECOS NOMINAIS (VALE3.SA)", saida)
        self.assertIn("COMPARACAO DE PRECOS", saida)

    def test_deduplicacao_de_tickers_em_executar_lote(self):
        dados = criar_dados_artificiais(
            [
                {"Open": 50.0, "Low": 49.5, "Close": 50.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 49.0, "Low": 48.5, "Close": 51.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
            ]
        )
        with patch("main.baixar_dados", return_value=dados) as mock_baixar, redirect_stdout(
            io.StringIO()
        ):
            resultado = executar_lote(["PETR4.SA", "petr4.sa", "VALE3.SA", "PETR4.SA"])

        self.assertEqual(mock_baixar.call_count, 2)
        self.assertEqual(
            [r["ticker"] for r in resultado["resultados_individuais"]],
            ["PETR4.SA", "VALE3.SA"],
        )

    def test_identificacao_ticker_nos_eventos_corporativos_do_lote(self):
        dados = criar_dados_artificiais(
            [
                {"Open": 100.0, "Low": 99.5, "Close": 100.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0},
                {"Open": 95.0, "Low": 94.5, "Close": 95.5, "Volume": 1000, "Dividends": 5.0, "Stock Splits": 0.0},
            ]
        )
        with patch("main.baixar_dados", return_value=dados), redirect_stdout(
            io.StringIO()
        ):
            resultado = executar_lote(["PETR4.SA"])

        eventos = resultado["resultados_individuais"][0]["eventos"]
        self.assertEqual(len(eventos), 1)
        self.assertEqual(eventos[0]["ticker"], "PETR4.SA")
        self.assertAlmostEqual(eventos[0]["dividendo"], 5.0)


if __name__ == "__main__":
    unittest.main()
