"""Comprehensive offline unit, storage, API, static-export, and populated-DB tests for financials."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import UTC, date, datetime, tzinfo
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.api.db import AppStateDB
from backend.api.main import create_app
from backend.api.routes_charts import MarketRuntime

from . import financials as financials_mod
from .corporate_actions import CorporateAction
from .export_static import export_static_bundle
from .financials import (
    FINANCIALS_SCHEMA_VERSION,
    FinancialStatementRow,
    FinancialStatementsRecord,
    FinancialStatementTable,
    ScreenerRatios,
    _existing_statement_is_fresh,
    fetch_company_financials,
    parse_screener_html,
    sync_financial_statements,
)
from .fundamentals import FundamentalRecord, apply_price_adjustment
from .storage import DEFAULT_DB_DIR, MarketDataStore


def _build_screener_html(
    *,
    roce: str = "63.0 %",
    book_value: str = "₹ 329",
    cagr_3y: str | None = "11%",
    view_standalone_link: bool = True,
    pl_subtitle: str = "Consolidated Figures in Rs. Crores",
    pl_headers: list[str] | None = None,
    pl_rows: list[tuple[str, list[str]]] | None = None,
    bs_headers: list[str] | None = None,
    bs_rows: list[tuple[str, list[str]]] | None = None,
    cf_headers: list[str] | None = None,
    cf_rows: list[tuple[str, list[str]]] | None = None,
) -> str:
    def _render_table(headers: list[str], rows: list[tuple[str, list[str]]]) -> str:
        ths = "".join(f"<th>{h}</th>" for h in ["", *headers])
        trs = []
        for label, vals in rows:
            tds = f"<td>{label}</td>" + "".join(f"<td>{v}</td>" for v in vals)
            trs.append(f"<tr>{tds}</tr>")
        return f'<table class="data-table"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'

    pl_h = pl_headers if pl_headers is not None else [
        "Mar 2021", "Mar 2022", "Mar 2023", "Mar 2024", "Mar 2025", "Mar 2026", "TTM"
    ]
    pl_r = pl_rows if pl_rows is not None else [
        ("Sales +", ["164,177", "191,754", "225,458", "240,893", "255,324", "267,021", "270,500"]),
        ("Expenses +", ["117,631", "138,697", "166,199", "176,597", "187,896", "195,900", "198,200"]),
        ("Operating Profit", ["46,546", "53,057", "59,259", "64,296", "67,428", "71,121", "72,300"]),
        ("OPM %", ["28%", "28%", "26%", "27%", "26%", "27%", "27%"]),
        ("Other Income +", ["3,134", "4,018", "3,449", "4,422", "3,962", "4,100", "4,200"]),
        ("Interest", ["637", "784", "779", "778", "796", "810", "820"]),
        ("Profit before tax", ["44,978", "51,687", "56,907", "62,955", "65,353", "69,111", "70,180"]),
        ("Net Profit +", ["32,562", "38,449", "42,303", "46,099", "48,797", "51,800", "52,600"]),
        ("EPS in Rs", ["87.67", "104.75", "115.19", "126.88", "134.19", "142.50", "144.80"]),
    ]
    bs_h = bs_headers if bs_headers is not None else [
        "Mar 2021", "Mar 2022", "Mar 2023", "Mar 2024", "Mar 2025", "Mar 2026", "Sep 2026"
    ]
    bs_r = bs_rows if bs_rows is not None else [
        ("Equity Capital", ["370", "366", "366", "362", "362", "362", "362"]),
        ("Reserves", ["86,063", "88,773", "90,058", "90,127", "94,394", "102,000", "105,000"]),
        ("Borrowings +", ["7,795", "7,818", "7,688", "8,021", "9,392", "9,500", "9,600"]),
        ("Other Liabilities +", ["36,531", "44,557", "45,539", "47,939", "55,481", "58,138", "59,038"]),
        ("Total Liabilities", ["130,759", "141,514", "143,651", "146,449", "159,629", "170,000", "174,000"]),
        ("Fixed Assets +", ["21,021", "21,298", "20,515", "19,604", "21,679", "22,500", "23,000"]),
        ("CWIP", ["926", "1,205", "1,234", "1,564", "2,102", "2,500", "2,600"]),
        ("Investments", ["29,373", "30,485", "37,163", "31,762", "31,089", "35,000", "36,000"]),
        ("Other Assets +", ["79,439", "88,526", "84,739", "93,519", "104,759", "110,000", "112,400"]),
        ("Total Assets", ["130,759", "141,514", "143,651", "146,449", "159,629", "170,000", "174,000"]),
    ]
    cf_h = cf_headers if cf_headers is not None else [
        "Mar 2021", "Mar 2022", "Mar 2023", "Mar 2024", "Mar 2025", "Mar 2026"
    ]
    cf_r = cf_rows if cf_rows is not None else [
        ("Cash from Operating Activity +", ["38,802", "39,949", "41,965", "44,338", "48,908", "52,094"]),
        ("Cash from Investing Activity +", ["-7,956", "-738", "548", "6,091", "-1,226", "-4,100"]),
        ("Cash from Financing Activity +", ["-32,634", "-33,581", "-47,878", "-48,536", "-47,128", "-46,000"]),
        ("Net Cash Flow", ["-1,788", "5,630", "-5,365", "1,893", "554", "1,994"]),
        ("Free Cash Flow", ["35,663", "36,985", "38,865", "41,664", "44,965", "47,500"]),
    ]

    link_html = '<a href="/company/TCS/">View Standalone</a>' if view_standalone_link else ""
    cagr_row = f"<tr><td>3 Years:</td><td>{cagr_3y}</td></tr>" if cagr_3y is not None else "<tr><td>3 Years:</td><td>%</td></tr>"
    return f"""
    <html><body>
      <ul id="top-ratios">
        <li><span class="name">ROCE</span><span class="value">{roce}</span></li>
        <li><span class="name">Book Value</span><span class="value">{book_value}</span></li>
      </ul>
      <section id="profit-loss">
        <p class="sub">{pl_subtitle} {link_html}</p>
        {_render_table(pl_h, pl_r)}
        <table class="ranges-table">
          <tr><th>Compounded Sales Growth</th></tr>
          {cagr_row}
        </table>
      </section>
      <section id="balance-sheet">
        <p class="sub">{pl_subtitle}</p>
        {_render_table(bs_h, bs_r)}
      </section>
      <section id="cash-flow">
        <p class="sub">{pl_subtitle}</p>
        {_render_table(cf_h, cf_r)}
      </section>
    </body></html>
    """


def _make_sample_statements(
    symbol: str,
    *,
    basis: str = "consolidated",
    updated_at: str = "2026-12-17T10:00:00Z",
    eps_vals: list[float | None] | None = None,
) -> FinancialStatementsRecord:
    return FinancialStatementsRecord(
        symbol=symbol,
        basis="standalone" if basis == "standalone" else "consolidated",
        unit="₹ Cr",
        profit_loss=FinancialStatementTable(
            basis="standalone" if basis == "standalone" else "consolidated",
            unit="₹ Cr",
            years=["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26", "TTM"],
            rows=[
                FinancialStatementRow("revenue", "Sales", [100.0, 120.0, 140.0, 165.0, 190.0, 200.0], "cr", "normal"),
                FinancialStatementRow("operating_profit", "Operating Profit", [20.0, 25.0, 30.0, 36.0, 42.0, 44.0], "cr", "subtotal"),
                FinancialStatementRow("opm_pct", "OPM %", [20.0, 20.8, 21.4, 21.8, 22.1, 22.0], "pct", "normal"),
                FinancialStatementRow("net_profit", "Net Profit", [12.0, 15.0, 18.0, 22.0, 26.0, 28.0], "cr", "total"),
                FinancialStatementRow(
                    "eps",
                    "EPS (₹)",
                    eps_vals if eps_vals is not None else [10.0, 12.0, 15.0, 18.0, 20.0, 22.0],
                    "eps",
                    "normal",
                ),
            ],
        ),
        balance_sheet=FinancialStatementTable(
            basis="standalone" if basis == "standalone" else "consolidated",
            unit="₹ Cr",
            years=["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26"],
            rows=[
                FinancialStatementRow("equity_reserves", "Equity & Reserves", [80.0, 95.0, 110.0, 130.0, 150.0], "cr", "normal"),
                FinancialStatementRow("borrowings", "Borrowings", [20.0, 20.0, 15.0, 10.0, 10.0], "cr", "normal"),
                FinancialStatementRow("other_liabilities", "Other Liabilities", [10.0, 15.0, 15.0, 20.0, 20.0], "cr", "normal"),
                FinancialStatementRow("total_liabilities", "Total Liabilities", [110.0, 130.0, 140.0, 160.0, 180.0], "cr", "total"),
                FinancialStatementRow("fixed_assets", "Fixed Assets", [50.0, 55.0, 60.0, 65.0, 70.0], "cr", "normal"),
                FinancialStatementRow("investments", "Investments", [20.0, 25.0, 30.0, 35.0, 40.0], "cr", "normal"),
                FinancialStatementRow("other_assets", "Other Assets", [40.0, 50.0, 50.0, 60.0, 70.0], "cr", "normal"),
                FinancialStatementRow("total_assets", "Total Assets", [110.0, 130.0, 140.0, 160.0, 180.0], "cr", "total"),
            ],
        ),
        cash_flow=FinancialStatementTable(
            basis="standalone" if basis == "standalone" else "consolidated",
            unit="₹ Cr",
            years=["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26"],
            rows=[
                FinancialStatementRow("cfo", "Operating Cash Flow", [18.0, 22.0, 26.0, 30.0, 35.0], "cr", "normal"),
                FinancialStatementRow("cfi", "Investing Cash Flow", [-8.0, -10.0, -12.0, -14.0, -15.0], "cr", "normal"),
                FinancialStatementRow("cff", "Financing Cash Flow", [-5.0, -6.0, -8.0, -9.0, -10.0], "cr", "normal"),
                FinancialStatementRow("net_cash_flow", "Net Cash Flow", [5.0, 6.0, 6.0, 7.0, 10.0], "cr", "subtotal"),
                FinancialStatementRow("free_cash_flow", "Free Cash Flow", [12.0, 15.0, 18.0, 21.0, 25.0], "cr", "total"),
            ],
        ),
        source="screener",
        updated_at=updated_at,
    )


def _make_flat_daily(dates: pd.DatetimeIndex, price: float, volume: float = 500_000.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": [price] * len(dates),
            "high": [price * 1.02] * len(dates),
            "low": [price * 0.98] * len(dates),
            "close": [price] * len(dates),
            "volume": [volume] * len(dates),
        }
    )


class _FrozenDatetime(datetime):
    """Pin `financials.datetime.now(UTC)` so fixed `Mar 2026` fixtures stay timeless past 2027."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        base = datetime(2026, 12, 22, 0, 0, 0, tzinfo=UTC)
        return base.astimezone(tz) if tz is not None else base.replace(tzinfo=None)


class TestParseScreenerHTML:
    @pytest.fixture(autouse=True)
    def _freeze_financials_clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(financials_mod, "datetime", _FrozenDatetime)

    def test_standard_corporate_5y_plus_ttm_h1_bs_dropped_and_sums(self) -> None:
        html = _build_screener_html()
        rec, ratios, meta = parse_screener_html(html, "TCS", default_basis="consolidated")

        assert rec.symbol == "TCS"
        assert rec.basis == "consolidated"
        assert rec.source == "screener"
        assert not meta["needs_standalone_fallback"]
        assert not ratios.is_bank_template

        # Ratios
        assert ratios.roce_pct == pytest.approx(63.0)
        assert ratios.book_value == pytest.approx(329.0)
        assert ratios.operating_margin_pct == pytest.approx(27.0)
        assert ratios.sales_cagr_3y_pct == pytest.approx(11.0)

        # P&L: last 5 completed FYs + TTM
        assert rec.profit_loss is not None
        assert rec.profit_loss.years == ["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26", "TTM"]
        pl_by_key = {r.key: r for r in rec.profit_loss.rows}
        assert pl_by_key["revenue"].values[-1] == pytest.approx(270500.0)
        assert pl_by_key["operating_profit"].emphasis == "subtotal"
        assert pl_by_key["net_profit"].emphasis == "total"
        assert pl_by_key["eps"].values[-2] == pytest.approx(142.5)

        # BS: trailing Sep 2026 interim dropped -> exactly Mar 22..Mar 26
        assert rec.balance_sheet is not None
        assert rec.balance_sheet.years == ["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26"]
        bs_by_key = {r.key: r for r in rec.balance_sheet.rows}
        assert "deposits" not in bs_by_key
        # Equity & Reserves = Equity Capital + Reserves (Mar 26: 362 + 102,000 = 102,362)
        assert bs_by_key["equity_reserves"].values[-1] == pytest.approx(102362.0)
        # Fixed Assets = Fixed Assets + CWIP (Mar 26: 22,500 + 2,500 = 25,000)
        assert bs_by_key["fixed_assets"].values[-1] == pytest.approx(25000.0)
        assert bs_by_key["total_assets"].values[-1] == pytest.approx(170000.0)
        assert bs_by_key["total_liabilities"].values[-1] == pytest.approx(170000.0)

        # CF: 5 completed FYs including Free Cash Flow
        assert rec.cash_flow is not None
        assert rec.cash_flow.years == ["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26"]
        cf_by_key = {r.key: r for r in rec.cash_flow.rows}
        assert cf_by_key["cfo"].values[-1] == pytest.approx(52094.0)
        assert cf_by_key["free_cash_flow"].values[-1] == pytest.approx(47500.0)
        assert cf_by_key["free_cash_flow"].emphasis == "total"

    def test_banking_template_deposits_and_yfinance_opm_enrichment(self) -> None:
        bank_html = _build_screener_html(
            roce="7.8 %",
            book_value="₹ 660",
            cagr_3y="24%",
            pl_headers=["Mar 2022", "Mar 2023", "Mar 2024", "Mar 2025", "Mar 2026", "TTM"],
            pl_rows=[
                ("Revenue", ["135,936", "170,754", "283,649", "336,367", "348,615", "355,000"]),
                ("Interest", ["58,584", "77,780", "154,139", "190,120", "194,200", "197,000"]),
                ("Expenses +", ["86,431", "105,638", "175,858", "198,100", "205,300", "209,000"]),
                ("Financing Profit", ["-9,079", "-12,664", "-46,348", "-51,853", "-50,885", "-51,000"]),
                ("Financing Margin %", ["-7%", "-7%", "-16%", "-15%", "-15%", "-14%"]),
                ("Other Income +", ["31,759", "33,912", "124,344", "134,500", "140,000", "143,000"]),
                ("Profit before tax", ["50,873", "61,498", "84,964", "95,000", "101,000", "104,000"]),
                ("Net Profit +", ["38,151", "46,149", "65,446", "73,440", "78,200", "80,500"]),
                ("EPS in Rs", ["68.7", "82.6", "85.8", "95.9", "101.8", "104.5"]),
            ],
            bs_headers=["Mar 2022", "Mar 2023", "Mar 2024", "Mar 2025", "Mar 2026"],
            bs_rows=[
                ("Equity Capital", ["555", "558", "760", "765", "768"]),
                ("Reserves", ["246,772", "288,880", "455,636", "510,000", "560,000"]),
                ("Deposits", ["1,558,003", "1,882,663", "2,376,887", "2,700,000", "2,980,000"]),
                ("Borrowings +", ["226,967", "256,549", "730,615", "620,000", "590,000"]),
                ("Other Liabilities +", ["90,637", "101,782", "466,296", "480,000", "500,000"]),
                ("Total Liabilities", ["2,122,934", "2,530,432", "4,030,194", "4,310,765", "4,630,768"]),
                ("Fixed Assets +", ["6,432", "8,431", "12,604", "13,500", "14,200"]),
                ("CWIP", ["0", "0", "0", "0", "0"]),
                ("Investments", ["449,264", "511,582", "1,005,682", "1,080,000", "1,150,000"]),
                ("Other Assets +", ["1,667,238", "2,010,419", "3,011,908", "3,217,265", "3,466,568"]),
                ("Total Assets", ["2,122,934", "2,530,432", "4,030,194", "4,310,765", "4,630,768"]),
            ],
        )

        rec, ratios, meta = parse_screener_html(bank_html, "HDFCBANK", default_basis="consolidated")
        assert ratios.is_bank_template is True
        assert meta["has_deposits"] is True
        assert rec.profit_loss is not None
        assert [r.key for r in rec.profit_loss.rows[:5]] == [
            "revenue", "interest", "expenses", "operating_profit", "opm_pct"
        ]
        assert rec.profit_loss.rows[3].label == "Financing Profit"
        assert rec.profit_loss.rows[4].label == "Financing Margin %"
        assert rec.balance_sheet is not None
        bs_keys = [r.key for r in rec.balance_sheet.rows]
        assert "deposits" in bs_keys

        # fetch_company_financials enriches negative Financing Margin % via yfinance operatingMargins
        with (
            patch.object(financials_mod, "_screener_get", return_value=(200, bank_html)),
            patch.object(
                financials_mod,
                "_fetch_yfinance_info_fields",
                return_value={"operatingMargins": 0.366, "bookValue": 661.2},
            ),
        ):
            rec_f, rat_f = fetch_company_financials("HDFCBANK", "HDFCBANK.NS", session=MagicMock())
        assert rec_f.basis == "consolidated"
        assert rat_f.operating_margin_pct == pytest.approx(36.6)
        assert rat_f.book_value == pytest.approx(660.0)

        # If yfinance info unavailable, falls back to positive bank_adjusted_opm_pct
        with (
            patch.object(financials_mod, "_screener_get", return_value=(200, bank_html)),
            patch.object(financials_mod, "_fetch_yfinance_info_fields", return_value={}),
        ):
            _, rat_fallback = fetch_company_financials("HDFCBANK", "HDFCBANK.NS", session=MagicMock())
        assert rat_fallback.operating_margin_pct is not None
        assert rat_fallback.operating_margin_pct > 0.0

    def test_standalone_only_trap_triggers_fallback_to_standalone_url(self) -> None:
        # Screener /consolidated/ page for a standalone-only insurer like SBILIFE:
        # no "View Standalone" link, blank #top-ratios, and (S) column tags.
        cons_stub_html = _build_screener_html(
            roce="%",
            book_value="₹",
            cagr_3y=None,
            view_standalone_link=False,
            pl_subtitle="Standalone Figures in Rs. Crores",
            pl_headers=["Mar 2022 (S)", "Mar 2023 (S)", "Mar 2024 (S)", "Mar 2025 (S)", "Mar 2026 (S)"],
            pl_rows=[
                ("Sales +", ["80,000", "85,000", "90,000", "95,000", "100,000"]),
                ("Net Profit +", ["1,500", "1,700", "1,900", "2,100", "2,400"]),
            ],
        )
        standalone_full_html = _build_screener_html(
            roce="14.2 %",
            book_value="₹ 175",
            cagr_3y="12%",
            view_standalone_link=False,
            pl_subtitle="Standalone Figures in Rs. Crores",
        )

        _, _, meta_c = parse_screener_html(cons_stub_html, "SBILIFE", default_basis="consolidated")
        assert meta_c["is_standalone_stub"] is True
        assert meta_c["needs_standalone_fallback"] is True

        seen_urls: list[str] = []

        def _fake_get(_sess: object, url: str) -> tuple[int, str]:
            seen_urls.append(url)
            if url.endswith("/consolidated/"):
                return 200, cons_stub_html
            return 200, standalone_full_html

        with (
            patch.object(financials_mod, "_screener_get", side_effect=_fake_get),
            patch.object(financials_mod.time, "sleep"),
        ):
            rec, rat = fetch_company_financials("SBILIFE", "SBILIFE.NS", session=MagicMock())

        assert len(seen_urls) == 2
        assert seen_urls[0].endswith("/company/SBILIFE/consolidated/")
        assert seen_urls[1].endswith("/company/SBILIFE/")
        assert rec.basis == "standalone"
        assert rat.roce_pct == pytest.approx(14.2)
        assert rat.book_value == pytest.approx(175.0)

    def test_sparse_consolidated_abb_trap_falls_back_to_5y_standalone(self) -> None:
        sparse_cons_html = _build_screener_html(
            roce="31.0 %",
            book_value="₹ 334",
            view_standalone_link=True,
            pl_headers=["Dec 2012", "Dec 2024", "Dec 2025"],
            pl_rows=[
                ("Sales +", ["7,500", "12,188", "13,200"]),
                ("Operating Profit", ["600", "2,300", "2,500"]),
                ("OPM %", ["8%", "19%", "19%"]),
                ("Net Profit +", ["140", "1,874", "2,050"]),
            ],
            bs_headers=["Dec 2012", "Dec 2024", "Dec 2025"],
            bs_rows=[
                ("Equity Capital", ["42", "42", "42"]),
                ("Reserves", ["2,500", "7,000", "8,000"]),
                ("Total Liabilities", ["6,000", "12,000", "13,500"]),
                ("Total Assets", ["6,000", "12,000", "13,500"]),
            ],
            cf_headers=["Dec 2012", "Dec 2024", "Dec 2025"],
            cf_rows=[("Cash from Operating Activity +", ["300", "1,900", "2,100"])],
        )
        full_standalone_html = _build_screener_html(
            roce="32.5 %",
            book_value="₹ 340",
            view_standalone_link=False,
            pl_subtitle="Standalone Figures in Rs. Crores",
            pl_headers=["Dec 2021", "Dec 2022", "Dec 2023", "Dec 2024", "Dec 2025", "TTM"],
            pl_rows=[
                ("Sales +", ["6,934", "8,568", "10,447", "12,188", "13,200", "13,500"]),
                ("Operating Profit", ["557", "962", "1,490", "2,300", "2,500", "2,550"]),
                ("OPM %", ["8%", "11%", "14%", "19%", "19%", "19%"]),
                ("Net Profit +", ["532", "1,026", "1,248", "1,874", "2,050", "2,100"]),
            ],
            bs_headers=["Dec 2021", "Dec 2022", "Dec 2023", "Dec 2024", "Dec 2025", "Jun 2026"],
            bs_rows=[
                ("Equity Capital", ["42", "42", "42", "42", "42", "42"]),
                ("Reserves", ["4,000", "4,900", "5,900", "7,000", "8,000", "8,500"]),
                ("Total Liabilities", ["8,000", "9,000", "10,500", "12,000", "13,500", "14,000"]),
                ("Total Assets", ["8,000", "9,000", "10,500", "12,000", "13,500", "14,000"]),
            ],
            cf_headers=["Dec 2021", "Dec 2022", "Dec 2023", "Dec 2024", "Dec 2025"],
            cf_rows=[("Cash from Operating Activity +", ["600", "800", "1,350", "1,900", "2,100"])],
        )

        _, _, meta_c = parse_screener_html(sparse_cons_html, "ABB", default_basis="consolidated")
        assert meta_c["is_sparse_consolidated"] is True
        assert meta_c["recent_consecutive_years"] == 2

        with (
            patch.object(
                financials_mod,
                "_screener_get",
                side_effect=lambda _s, u: (200, sparse_cons_html if "/consolidated/" in u else full_standalone_html),
            ),
            patch.object(financials_mod.time, "sleep"),
        ):
            rec, rat = fetch_company_financials("ABB", "ABB.NS", session=MagicMock())

        assert rec.basis == "standalone"
        assert rec.profit_loss is not None
        assert rec.profit_loss.years == ["Dec 21", "Dec 22", "Dec 23", "Dec 24", "Dec 25", "TTM"]
        # Trailing Jun 2026 H1 interim BS column dropped for Dec-FY company
        assert rec.balance_sheet is not None
        assert rec.balance_sheet.years == ["Dec 21", "Dec 22", "Dec 23", "Dec 24", "Dec 25"]
        assert rat.roce_pct == pytest.approx(32.5)

    def test_stale_consolidated_colpal_trap_falls_back_to_current_standalone(self) -> None:
        stale_cons_html = _build_screener_html(
            roce="95.0 %",
            book_value="₹ 45",
            view_standalone_link=True,
            pl_headers=["Mar 2006", "Mar 2007", "Mar 2008", "Mar 2009", "Mar 2010"],
            pl_rows=[
                ("Sales +", ["1,100", "1,300", "1,500", "1,700", "2,000"]),
                ("Operating Profit", ["220", "260", "300", "350", "420"]),
                ("OPM %", ["20%", "20%", "20%", "21%", "21%"]),
                ("Net Profit +", ["140", "170", "210", "260", "320"]),
            ],
            bs_headers=["Mar 2006", "Mar 2007", "Mar 2008", "Mar 2009", "Mar 2010"],
            bs_rows=[
                ("Equity Capital", ["27", "27", "27", "27", "27"]),
                ("Reserves", ["250", "280", "300", "330", "360"]),
                ("Total Liabilities", ["500", "550", "600", "650", "700"]),
                ("Total Assets", ["500", "550", "600", "650", "700"]),
            ],
            cf_headers=["Mar 2006", "Mar 2007", "Mar 2008", "Mar 2009", "Mar 2010"],
            cf_rows=[("Cash from Operating Activity +", ["180", "210", "250", "290", "340"])],
        )
        current_standalone_html = _build_screener_html(
            roce="108.0 %",
            book_value="₹ 59.5",
            view_standalone_link=False,
            pl_subtitle="Standalone Figures in Rs. Crores",
        )
        _, _, meta_stale = parse_screener_html(stale_cons_html, "COLPAL", default_basis="consolidated")
        assert meta_stale["is_stale_consolidated"] is True
        assert meta_stale["needs_standalone_fallback"] is True

        with (
            patch.object(
                financials_mod,
                "_screener_get",
                side_effect=lambda _s, u: (200, stale_cons_html if "/consolidated/" in u else current_standalone_html),
            ),
            patch.object(financials_mod.time, "sleep"),
        ):
            rec, rat = fetch_company_financials("COLPAL", "COLPAL.NS", session=MagicMock())

        assert rec.basis == "standalone"
        assert rec.profit_loss is not None
        assert rec.profit_loss.years == ["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26", "TTM"]
        assert rat.roce_pct == pytest.approx(108.0)

    def test_transitional_15m_18m_headers_and_computed_3y_cagr_fallback(self) -> None:
        html = _build_screener_html(
            cagr_3y=None,  # Blank Screener 3Y CAGR box -> must compute from P&L revenue
            pl_headers=["Sep 2021", "Sep 2022", "Sep 2023", "Sep 2024", "Mar 2026 18m", "TTM"],
            pl_rows=[
                # 3-yr growth from Sep 2022 (1000) -> Mar 2026 18m (1728): (1728/1000)^(1/3)-1 = 20.0%
                ("Sales +", ["800", "1,000", "1,200", "1,400", "1,728", "1,900"]),
                ("Operating Profit", ["100", "120", "150", "180", "220", "240"]),
                ("OPM %", ["12.5%", "12%", "12.5%", "12.9%", "12.7%", "12.6%"]),
                ("Net Profit +", ["70", "85", "110", "130", "160", "175"]),
            ],
            bs_headers=["Sep 2021", "Sep 2022", "Sep 2023", "Sep 2024", "Mar 2026 18m"],
            bs_rows=[
                ("Equity Capital", ["71", "71", "71", "71", "71"]),
                ("Reserves", ["10,000", "11,000", "12,000", "13,000", "15,000"]),
                ("Total Liabilities", ["15,000", "16,000", "17,000", "18,000", "21,000"]),
                ("Total Assets", ["15,000", "16,000", "17,000", "18,000", "21,000"]),
            ],
            cf_headers=["Sep 2021", "Sep 2022", "Sep 2023", "Sep 2024", "Mar 2026 18m"],
            cf_rows=[("Cash from Operating Activity +", ["90", "110", "130", "150", "200"])],
        )
        rec, ratios, _ = parse_screener_html(html, "SIEMENS", default_basis="consolidated")
        assert rec.profit_loss is not None
        assert rec.profit_loss.years[-2:] == ["Mar 26 18m", "TTM"]
        assert rec.balance_sheet is not None
        assert rec.balance_sheet.years[-1] == "Mar 26 18m"
        assert ratios.sales_cagr_3y_pct == pytest.approx(20.0)

    def test_yfinance_4y_fallback_when_screener_fails_and_url_encoding(self) -> None:
        cols_5 = [
            pd.Timestamp("2022-03-31"),
            pd.Timestamp("2023-03-31"),
            pd.Timestamp("2024-03-31"),
            pd.Timestamp("2025-03-31"),
            pd.Timestamp("2026-03-31"),
        ]
        # 5th col (2022) intentionally sparse (2 non-null rows < 10) -> must be dropped!
        inc_data: dict[pd.Timestamp, list[float | None]] = {}
        row_names = [
            "Total Revenue",
            "EBITDA",
            "EBIT",
            "Other Income Expense",
            "Interest Expense",
            "Pretax Income",
            "Net Income",
            "Diluted EPS",
            "Cost Of Revenue",
            "Gross Profit",
            "Operating Expense",
        ]
        for idx, col in enumerate(cols_5):
            if idx == 0:
                inc_data[col] = [100e7, None, None, None, None, None, 10e7, None, None, None, None]
            else:
                rev = (1000.0 * (1.1 ** (idx - 1))) * 1e7
                inc_data[col] = [
                    rev,
                    rev * 0.25,
                    rev * 0.20,
                    20e7,
                    10e7,
                    rev * 0.21,
                    rev * 0.16,
                    25.0 + idx,
                    rev * 0.50,
                    rev * 0.50,
                    rev * 0.25,
                ]
        inc_df = pd.DataFrame(inc_data, index=row_names)

        bs_rows = [
            "Stockholders Equity",
            "Total Debt",
            "Total Assets",
            "Current Liabilities",
            "Net PPE",
            "Investments And Advances",
            "Cash And Cash Equivalents",
            "Inventory",
            "Accounts Receivable",
            "Retained Earnings",
        ]
        bs_df = pd.DataFrame(
            {
                col: [
                    600e7, 200e7, 1000e7, 200e7, 350e7, 150e7, 100e7, 80e7, 90e7, 500e7
                ]
                for col in cols_5[1:]
            },
            index=bs_rows,
        )
        cf_rows = [
            "Operating Cash Flow",
            "Investing Cash Flow",
            "Financing Cash Flow",
            "Changes In Cash",
            "Free Cash Flow",
            "Capital Expenditure",
            "Depreciation",
            "Dividends Paid",
            "Issuance Of Debt",
            "Repayment Of Debt",
        ]
        cf_df = pd.DataFrame(
            {
                col: [200e7, -80e7, -50e7, 70e7, 140e7, -60e7, 40e7, -30e7, 10e7, -20e7]
                for col in cols_5[1:]
            },
            index=cf_rows,
        )
        fake_ticker = SimpleNamespace(
            info={"operatingMargins": 0.224, "bookValue": 412.5},
            income_stmt=inc_df,
            balance_sheet=bs_df,
            cashflow=cf_df,
        )

        seen_urls: list[str] = []

        def _fail_screener(_sess: object, url: str) -> tuple[int, str]:
            seen_urls.append(url)
            return 503, ""

        with (
            patch.object(financials_mod, "_screener_get", side_effect=_fail_screener),
            patch("yfinance.Ticker", return_value=fake_ticker),
        ):
            rec, rat = fetch_company_financials("M&M", "M&M.NS", session=MagicMock())

        # Special char '&' properly URL-encoded in Screener request
        assert any("M%26M" in u for u in seen_urls)
        assert rec.source == "yfinance"
        assert rec.profit_loss is not None
        assert rec.profit_loss.years == ["Mar 23", "Mar 24", "Mar 25", "Mar 26"]
        assert rec.balance_sheet is not None
        assert len(rec.balance_sheet.years) == 4
        assert rec.cash_flow is not None
        assert len(rec.cash_flow.years) == 4
        # ROCE = latest EBIT (1331 * 0.20 = 266.2 Cr) / (1000 - 200 = 800 Cr) = 33.28%
        assert rat.roce_pct == pytest.approx(33.28, abs=0.1)
        assert rat.operating_margin_pct == pytest.approx(22.4)
        assert rat.book_value == pytest.approx(412.5)
        assert rat.sales_cagr_3y_pct == pytest.approx(10.0, abs=0.1)


class TestStorageAndFundamentalsFinancials:
    def test_idempotent_migration_from_legacy_17col_sqlite(self, tmp_path: Path) -> None:
        db_path = tmp_path / "market_meta.sqlite"
        with sqlite3.connect(db_path) as conn:
            conn.executescript(
                """
                CREATE TABLE symbols (
                    symbol TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    industry TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    isin TEXT DEFAULT '',
                    yf_ticker TEXT DEFAULT ''
                );
                CREATE TABLE sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE fundamentals (
                    symbol TEXT PRIMARY KEY REFERENCES symbols(symbol) ON DELETE CASCADE,
                    instrument_type TEXT NOT NULL DEFAULT 'equity',
                    industry TEXT,
                    summary TEXT,
                    headquarters TEXT,
                    website TEXT,
                    market_cap_cr REAL,
                    pe_ratio REAL,
                    pb_ratio REAL,
                    roe_pct REAL,
                    debt_to_equity REAL,
                    dividend_yield_pct REAL,
                    eps_ttm REAL,
                    profit_margin_pct REAL,
                    ref_price REAL,
                    source TEXT NOT NULL DEFAULT 'metadata_only',
                    updated_at TEXT NOT NULL
                );
                INSERT INTO symbols VALUES ('TCS', 'TCS Ltd.', 'IT', 'IT', 'stock', 'INE467B01029', 'TCS.NS');
                INSERT INTO fundamentals VALUES (
                    'TCS', 'equity', 'IT Services', 'Legacy overview.', 'Mumbai, India', 'https://tcs.com',
                    1400000.0, 28.5, 14.0, 50.0, 0.08, 1.5, 135.0, 19.0, 3850.0, 'yfinance', '2026-12-20T03:00:00Z'
                );
                """
            )

        # First open runs migration
        store1 = MarketDataStore(db_dir=tmp_path)
        with sqlite3.connect(db_path) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(fundamentals)").fetchall()}
            has_stmt_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='financial_statements'"
            ).fetchone()
        assert {"roce_pct", "operating_margin_pct", "book_value", "sales_cagr_3y_pct"}.issubset(cols)
        assert has_stmt_tbl is not None

        legacy_fund = store1.get_fundamentals("TCS", apply_daily_price_scale=False)
        assert legacy_fund is not None
        assert legacy_fund.summary == "Legacy overview."
        assert legacy_fund.pe_ratio == pytest.approx(28.5)
        assert legacy_fund.roce_pct is None

        # Second open is idempotent (no duplicate column errors, data preserved)
        store2 = MarketDataStore(db_dir=tmp_path)
        assert store2.get_fundamentals("TCS", apply_daily_price_scale=False).summary == "Legacy overview."  # type: ignore[union-attr]

    def test_save_statements_duck_typed_and_update_fundamental_metrics_preserves_fields(
        self, tmp_path: Path
    ) -> None:
        store = MarketDataStore(db_dir=tmp_path)
        store.save_universe_symbols(
            [
                {
                    "symbol": "TCS",
                    "name": "Tata Consultancy Services Ltd.",
                    "sector": "IT",
                    "industry": "IT",
                    "asset_type": "stock",
                    "isin": "INE467B01029",
                    "yf_ticker": "TCS.NS",
                }
            ]
        )
        store.save_fundamentals(
            [
                {
                    "symbol": "TCS",
                    "summary": "Keep this exact summary.",
                    "ref_price": 3850.0,
                    "pe_ratio": 28.5,
                    "roce_pct": 60.0,
                    "source": "yfinance",
                    "updated_at": "2026-12-20T03:00:00Z",
                }
            ],
            update_sync_meta=False,
        )

        # Merge ScreenerRatios: updates non-None fields, leaves None fields & summary/ref_price/updated_at intact
        n_upd = store.update_fundamental_metrics(
            {
                "TCS": ScreenerRatios(
                    roce_pct=None,  # Must NOT clobber existing 60.0!
                    operating_margin_pct=26.8,
                    book_value=329.0,
                    sales_cagr_3y_pct=11.0,
                )
            }
        )
        assert n_upd == 1
        raw_f = store.get_stored_fundamentals()["TCS"]
        assert raw_f["summary"] == "Keep this exact summary."
        assert raw_f["ref_price"] == pytest.approx(3850.0)
        assert raw_f["updated_at"] == "2026-12-20T03:00:00Z"
        assert raw_f["roce_pct"] == pytest.approx(60.0)
        assert raw_f["operating_margin_pct"] == pytest.approx(26.8)
        assert raw_f["book_value"] == pytest.approx(329.0)
        assert raw_f["sales_cagr_3y_pct"] == pytest.approx(11.0)

        # Save statements using a duck-typed __main__-like object (not exact class identity)
        sample = _make_sample_statements("TCS")

        class _DuckMainStatements:
            def to_db_row(self) -> dict[str, object]:
                return sample.to_db_row()

        saved = store.save_financial_statements([_DuckMainStatements()], last_sync_iso="2026-12-22T06:00:00Z")
        assert saved == 1
        assert store.get_financials_last_sync() == "2026-12-22T06:00:00Z"

        reloaded = MarketDataStore(db_dir=tmp_path)
        got = reloaded.get_financial_statements("tcs.ns")
        assert got is not None
        assert got["symbol"] == "TCS"
        assert got["profit_loss"]["years"] == ["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26", "TTM"]
        assert len(reloaded.get_all_financial_statements()) == 1

    def test_daily_price_adjustment_keeps_accounting_metrics_unchanged(self) -> None:
        rec = FundamentalRecord(
            symbol="TCS",
            name="TCS Ltd.",
            instrument_type="equity",
            sector="IT",
            market_cap_cr=1_000_000.0,
            pe_ratio=25.0,
            pb_ratio=10.0,
            roe_pct=45.0,
            debt_to_equity=0.05,
            dividend_yield_pct=2.0,
            eps_ttm=140.0,
            profit_margin_pct=19.5,
            roce_pct=63.0,
            operating_margin_pct=26.8,
            book_value=329.0,
            sales_cagr_3y_pct=11.0,
            ref_price=3500.0,
            source="yfinance",
            updated_at="2026-12-20T03:00:00Z",
        )
        # +10% daily move (within [0.65, 1.50] guard)
        scaled = apply_price_adjustment(rec, last_close=3850.0, latest_date="2026-12-21")
        assert scaled.market_cap_cr == pytest.approx(1_100_000.0)
        assert scaled.pe_ratio == pytest.approx(27.5)
        assert scaled.pb_ratio == pytest.approx(11.0)
        assert scaled.dividend_yield_pct == pytest.approx(1.82, abs=0.02)
        # Accounting & growth metrics MUST remain untouched
        assert scaled.roce_pct == pytest.approx(63.0)
        assert scaled.operating_margin_pct == pytest.approx(26.8)
        assert scaled.book_value == pytest.approx(329.0)
        assert scaled.sales_cagr_3y_pct == pytest.approx(11.0)
        assert scaled.eps_ttm == pytest.approx(140.0)

    def test_corporate_action_scales_book_value_and_pl_eps_only_when_pre_action(
        self, tmp_path: Path
    ) -> None:
        days = pd.bdate_range("2026-12-08", "2026-12-18")
        df_pre_post = _make_flat_daily(days, 800.0, 1_000_000.0)
        df_pre_post.loc[df_pre_post["timestamp"] == pd.Timestamp("2026-12-18"), ["open", "high", "low", "close"]] = [
            405.0, 410.0, 395.0, 402.0
        ]

        store = MarketDataStore(db_dir=tmp_path)
        store.save_universe_symbols(
            [
                {
                    "symbol": "PRECO",
                    "name": "Pre-Action Synced Co",
                    "sector": "Finance",
                    "industry": "Finance",
                    "asset_type": "stock",
                    "isin": "INE101A01010",
                    "yf_ticker": "PRECO.NS",
                },
                {
                    "symbol": "POSTCO",
                    "name": "Post-Action Synced Co",
                    "sector": "Finance",
                    "industry": "Finance",
                    "asset_type": "stock",
                    "isin": "INE102A01010",
                    "yf_ticker": "POSTCO.NS",
                },
            ]
        )
        store.save_daily_dataset({"PRECO": df_pre_post, "POSTCO": df_pre_post.copy()})
        store.save_fundamentals(
            [
                {
                    "symbol": "PRECO",
                    "ref_price": 800.0,
                    "eps_ttm": 20.0,
                    "book_value": 160.0,
                    "roce_pct": 24.0,
                    "source": "yfinance",
                    "updated_at": "2026-12-17T10:00:00Z",  # Pre-ex IST
                },
                {
                    "symbol": "POSTCO",
                    "ref_price": 400.0,
                    "eps_ttm": 10.0,
                    "book_value": 80.0,
                    "roce_pct": 24.0,
                    "source": "yfinance",
                    "updated_at": "2026-12-19T04:00:00Z",  # Post-ex IST
                },
            ],
            update_sync_meta=False,
        )
        store.save_financial_statements(
            [
                _make_sample_statements("PRECO", updated_at="2026-12-17T10:00:00Z", eps_vals=[10.0, 12.0, 14.0, 16.0, 18.0, 20.0]),
                _make_sample_statements("POSTCO", updated_at="2026-12-19T04:00:00Z", eps_vals=[5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
            ]
        )

        actions = [
            CorporateAction("PRECO", "2026-12-18", "bonus", 0.5, 2.0),
            CorporateAction("POSTCO", "2026-12-18", "bonus", 0.5, 2.0),
        ]
        res = store.apply_corporate_actions(actions)
        assert set(res["adjusted_symbols"]) == {"PRECO", "POSTCO"}

        # PRECO: fundamentals book_value/ref_price/eps_ttm halved + P&L eps row halved (revenue untouched!)
        pre_f = store.get_stored_fundamentals()["PRECO"]
        assert pre_f["ref_price"] == pytest.approx(400.0)
        assert pre_f["eps_ttm"] == pytest.approx(10.0)
        assert pre_f["book_value"] == pytest.approx(80.0)
        assert pre_f["roce_pct"] == pytest.approx(24.0)

        pre_stmt = store.get_financial_statements("PRECO")
        assert pre_stmt is not None
        pre_pl_rows = {r["key"]: r["values"] for r in pre_stmt["profit_loss"]["rows"]}
        assert pre_pl_rows["eps"] == [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        assert pre_pl_rows["revenue"] == [100.0, 120.0, 140.0, 165.0, 190.0, 200.0]

        # POSTCO: already post-action -> fundamentals & P&L EPS MUST NOT be double-halved!
        post_f = store.get_stored_fundamentals()["POSTCO"]
        assert post_f["ref_price"] == pytest.approx(400.0)
        assert post_f["eps_ttm"] == pytest.approx(10.0)
        assert post_f["book_value"] == pytest.approx(80.0)

        post_stmt = store.get_financial_statements("POSTCO")
        assert post_stmt is not None
        post_pl_rows = {r["key"]: r["values"] for r in post_stmt["profit_loss"]["rows"]}
        assert post_pl_rows["eps"] == [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

        # Reload from SQLite confirms P&L EPS persistence
        reloaded = MarketDataStore(db_dir=tmp_path)
        rel_rows = {r["key"]: r["values"] for r in reloaded.get_financial_statements("PRECO")["profit_loss"]["rows"]}  # type: ignore[index]
        assert rel_rows["eps"] == [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

    def test_statement_freshness_ca_invalidation_and_sync_skips_etf_and_index(
        self, tmp_path: Path
    ) -> None:
        now_utc = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
        # Pre-action IST timestamp -> stale even within stale_days
        assert not _existing_statement_is_fresh(
            {"source": "screener", "profit_loss": {"years": ["Mar 26"]}, "updated_at": "2026-12-18T18:00:00Z"},
            now_utc=now_utc,
            stale_days=13,
            latest_action_date=date(2026, 12, 18),
        )
        # Post-action IST timestamp -> fresh
        assert _existing_statement_is_fresh(
            {"source": "screener", "profit_loss": {"years": ["Mar 26"]}, "updated_at": "2026-12-18T19:00:00Z"},
            now_utc=now_utc,
            stale_days=13,
            latest_action_date=date(2026, 12, 18),
        )

        store = MarketDataStore(db_dir=tmp_path)
        store.save_universe_symbols(
            [
                {"symbol": "NIFTY 50", "name": "Nifty 50", "sector": "Index", "industry": "Index", "asset_type": "index", "yf_ticker": "^NSEI"},
                {"symbol": "GOLDBEES", "name": "Nippon India ETF Gold BeES", "sector": "Gold ETF", "industry": "Gold ETF", "asset_type": "stock", "yf_ticker": "GOLDBEES.NS"},
                {"symbol": "TCS", "name": "TCS Ltd.", "sector": "IT", "industry": "IT", "asset_type": "stock", "yf_ticker": "TCS.NS"},
            ]
        )
        with patch.object(
            financials_mod,
            "fetch_company_financials",
            return_value=(_make_sample_statements("TCS"), ScreenerRatios(roce_pct=63.0, book_value=329.0)),
        ):
            summary = sync_financial_statements(store=store, force=True, delay_seconds=0.0)

        assert summary["status"] == "ok"
        assert summary["updated_count"] == 1
        assert summary["skipped_non_equity"] == 2
        assert store.get_financial_statements("TCS") is not None
        assert store.get_financial_statements("GOLDBEES") is None

        # Second sync with force=False skips fresh TCS without hitting fetcher
        store.save_financial_statements(
            [_make_sample_statements("TCS", updated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))]
        )
        mock_fetch = MagicMock()
        with patch.object(financials_mod, "fetch_company_financials", mock_fetch):
            summary_fresh = sync_financial_statements(store=store, force=False, delay_seconds=0.0)
        assert summary_fresh["updated_count"] == 0
        assert summary_fresh["skipped_fresh"] == 1
        mock_fetch.assert_not_called()

        # Symbol filter normalizes .NS/.BO suffixes & deduplicates cleanly
        fetched_syms: list[str] = []

        def _record_fetch(sym: str, _yf: str, **_kwargs: object) -> tuple[FinancialStatementsRecord, ScreenerRatios]:
            fetched_syms.append(sym)
            return _make_sample_statements(sym), ScreenerRatios(roce_pct=60.0)

        with patch.object(financials_mod, "fetch_company_financials", side_effect=_record_fetch):
            summary_norm = sync_financial_statements(
                store=store,
                symbols=["tcs.ns", "TCS.BO", "TCS", "  tcs "],
                force=True,
                delay_seconds=0.0,
            )
        assert summary_norm["updated_count"] == 1
        assert fetched_syms == ["TCS"]

    def test_update_fundamental_metrics_dict_and_nonfinite_rejection(self, tmp_path: Path) -> None:
        store = MarketDataStore(db_dir=tmp_path)
        store.save_universe_symbols(
            [
                {
                    "symbol": "INFY",
                    "name": "Infosys Ltd.",
                    "sector": "IT",
                    "industry": "IT",
                    "asset_type": "stock",
                    "isin": "INE009A01021",
                    "yf_ticker": "INFY.NS",
                }
            ]
        )
        store.save_fundamentals(
            [
                {
                    "symbol": "INFY",
                    "summary": "Infosys summary.",
                    "roce_pct": 38.5,
                    "book_value": 210.0,
                    "ref_price": 1500.0,
                    "source": "yfinance",
                    "updated_at": "2026-12-20T03:00:00Z",
                }
            ],
            update_sync_meta=False,
        )
        n = store.update_fundamental_metrics(
            {
                "INFY": {
                    "roce_pct": float("nan"),
                    "operating_margin_pct": 21.4,
                    "book_value": float("inf"),
                    "sales_cagr_3y_pct": 9.2,
                }
            }
        )
        assert n == 1
        row = store.get_stored_fundamentals()["INFY"]
        assert row["summary"] == "Infosys summary."
        assert row["roce_pct"] == pytest.approx(38.5)
        assert row["book_value"] == pytest.approx(210.0)
        assert row["operating_margin_pct"] == pytest.approx(21.4)
        assert row["sales_cagr_3y_pct"] == pytest.approx(9.2)

    def test_corporate_action_scales_negative_and_preserves_null_pl_eps(self, tmp_path: Path) -> None:
        days = pd.bdate_range("2026-12-08", "2026-12-18")
        df = _make_flat_daily(days, 1000.0, 500_000.0)
        df.loc[df["timestamp"] == pd.Timestamp("2026-12-18"), ["open", "high", "low", "close"]] = [
            200.0, 205.0, 198.0, 202.0
        ]
        store = MarketDataStore(db_dir=tmp_path)
        store.save_universe_symbols(
            [
                {
                    "symbol": "SPLITCO",
                    "name": "Split Co",
                    "sector": "Tech",
                    "industry": "Tech",
                    "asset_type": "stock",
                    "isin": "INE777A01010",
                    "yf_ticker": "SPLITCO.NS",
                }
            ]
        )
        store.save_daily_dataset({"SPLITCO": df})
        store.save_fundamentals(
            [
                {
                    "symbol": "SPLITCO",
                    "ref_price": 1000.0,
                    "book_value": 250.0,
                    "source": "yfinance",
                    "updated_at": "2026-12-17T10:00:00Z",
                }
            ],
            update_sync_meta=False,
        )
        store.save_financial_statements(
            [
                _make_sample_statements(
                    "SPLITCO",
                    updated_at="2026-12-17T10:00:00Z",
                    eps_vals=[-10.0, None, 0.0, 5.0, 15.0, 20.0],
                )
            ]
        )
        # 5:1 stock split -> price_factor = 0.2, volume_factor = 5.0
        store.apply_corporate_actions([CorporateAction("SPLITCO", "2026-12-18", "split", 0.2, 5.0)])
        assert store.get_stored_fundamentals()["SPLITCO"]["book_value"] == pytest.approx(50.0)
        pl_rows = {r["key"]: r["values"] for r in store.get_financial_statements("SPLITCO")["profit_loss"]["rows"]}  # type: ignore[index]
        assert pl_rows["eps"] == [-2.0, None, 0.0, 1.0, 3.0, 4.0]


class TestFinancialsAPIAndStaticExport:
    def test_rest_endpoints_and_static_export_financials_json(self, tmp_path: Path) -> None:
        db_dir = tmp_path / "db"
        out_dir = tmp_path / "static_out"
        days = pd.bdate_range("2026-09-01", "2026-12-21")

        store = MarketDataStore(db_dir=db_dir)
        store.save_universe_symbols(
            [
                {"symbol": "NIFTY 50", "name": "Nifty 50", "sector": "Benchmark Index", "industry": "Benchmark Index", "asset_type": "index", "isin": "", "yf_ticker": "^NSEI"},
                {"symbol": "RELIANCE", "name": "Reliance Industries Ltd.", "sector": "Energy", "industry": "Oil & Gas", "asset_type": "stock", "isin": "INE002A01018", "yf_ticker": "RELIANCE.NS"},
                {"symbol": "M&M", "name": "Mahindra & Mahindra Ltd.", "sector": "Auto", "industry": "Auto", "asset_type": "stock", "isin": "INE101A01026", "yf_ticker": "M&M.NS"},
                {"symbol": "NOSTMTS", "name": "No Statements Co", "sector": "Other", "industry": "Other", "asset_type": "stock", "isin": "INE999A01010", "yf_ticker": "NOSTMTS.NS"},
            ]
        )
        store.save_daily_dataset(
            {
                "NIFTY 50": _make_flat_daily(days, 24000.0, 0.0),
                "RELIANCE": _make_flat_daily(days, 1320.0, 5_000_000.0),
                "M&M": _make_flat_daily(days, 3000.0, 2_000_000.0),
                "NOSTMTS": _make_flat_daily(days, 500.0, 200_000.0),
            }
        )
        store.save_fundamentals(
            [
                {
                    "symbol": "RELIANCE",
                    "market_cap_cr": 1_600_000.0,
                    "pe_ratio": 20.0,
                    "roce_pct": 10.5,
                    "operating_margin_pct": 17.8,
                    "book_value": 640.0,
                    "sales_cagr_3y_pct": 9.4,
                    "ref_price": 1200.0,
                    "source": "yfinance",
                    "updated_at": "2026-12-20T03:00:00Z",
                },
                {
                    "symbol": "M&M",
                    "market_cap_cr": 370_000.0,
                    "pe_ratio": 24.0,
                    "roce_pct": 15.2,
                    "operating_margin_pct": 14.5,
                    "book_value": 580.0,
                    "sales_cagr_3y_pct": 16.0,
                    "ref_price": 3000.0,
                    "source": "yfinance",
                    "updated_at": "2026-12-20T03:00:00Z",
                },
            ],
            update_sync_meta=True,
        )
        store.save_financial_statements(
            [_make_sample_statements("RELIANCE"), _make_sample_statements("M&M")],
            last_sync_iso="2026-12-22T06:10:00Z",
        )

        # 1. REST API tests
        app_db = AppStateDB(db_path=tmp_path / "state.db")
        rt = MarketRuntime(db=app_db, storage=store)
        rt.warm_caches()
        with TestClient(create_app(db=app_db, runtime=rt, warm_on_startup=False)) as tc:
            health = tc.get("/api/health").json()
            assert health["financials_last_sync"] == "2026-12-22T06:10:00Z"

            # /api/universe exposes high_52w & low_52w in live FastAPI parity with static export
            uni_by_sym = {item["symbol"]: item for item in tc.get("/api/universe").json()["items"]}
            assert uni_by_sym["RELIANCE"]["high_52w"] == pytest.approx(1346.4)
            assert uni_by_sym["RELIANCE"]["low_52w"] == pytest.approx(1293.6)
            assert uni_by_sym["M&M"]["high_52w"] == pytest.approx(3060.0)
            assert uni_by_sym["M&M"]["low_52w"] == pytest.approx(2940.0)

            # Default /api/fundamentals omits statements but exposes the 4 new ratios
            f_all = tc.get("/api/fundamentals").json()
            assert f_all["items"]["RELIANCE"]["roce_pct"] == pytest.approx(10.5)
            assert f_all["items"]["RELIANCE"]["book_value"] == pytest.approx(640.0)
            assert f_all["items"]["RELIANCE"].get("statements") is None
            # Daily 1.1x scaling scaled PE (20 -> 22) without touching roce_pct/book_value
            assert f_all["items"]["RELIANCE"]["pe_ratio"] == pytest.approx(22.0)

            # include_statements=true attaches statements inline
            f_inc = tc.get("/api/fundamentals?symbols=RELIANCE,M%26M&include_statements=true").json()
            assert set(f_inc["items"].keys()) == {"RELIANCE", "M&M"}
            assert f_inc["items"]["M&M"]["statements"]["profit_loss"]["years"][-1] == "TTM"

            # Single-symbol /api/fundamentals/{symbol} includes statements by default
            mm_fund = tc.get("/api/fundamentals/M%26M").json()
            assert mm_fund["symbol"] == "M&M"
            assert mm_fund["roce_pct"] == pytest.approx(15.2)
            assert mm_fund["statements"]["balance_sheet"]["years"][-1] == "Mar 26"

            mm_no_stmt = tc.get("/api/fundamentals/M%26M?include_statements=false").json()
            assert mm_no_stmt.get("statements") is None

            # Dedicated /api/financials bundle + single symbol + special chars + 404
            fin_all = tc.get("/api/financials").json()
            assert fin_all["version"] == FINANCIALS_SCHEMA_VERSION
            assert fin_all["financials_last_sync"] == "2026-12-22T06:10:00Z"
            assert set(fin_all["items"].keys()) == {"RELIANCE", "M&M"}

            fin_filt = tc.get("/api/financials?symbols=M%26M").json()
            assert list(fin_filt["items"].keys()) == ["M&M"]

            fin_mm = tc.get("/api/financials/M%26M").json()
            assert fin_mm["symbol"] == "M&M"
            assert fin_mm["basis"] == "consolidated"
            assert len(fin_mm["cash_flow"]["years"]) == 5

            # Valid universe symbol without statements returns source="none"
            fin_none = tc.get("/api/financials/NOSTMTS")
            assert fin_none.status_code == 200
            assert fin_none.json()["source"] == "none"

            # Unknown symbols return 404
            assert tc.get("/api/financials/UNKNOWN_TICKER_404").status_code == 404
            assert tc.get("/api/fundamentals/UNKNOWN_TICKER_404").status_code == 404

        # 2. Static export writes financials.json cleanly alongside fundamentals.json
        summary = export_static_bundle(
            out_dir=out_dir,
            db_dir=db_dir,
            refresh_bhavcopy=False,
            refresh_hourly=False,
        )
        assert summary["financials_bytes"] > 0
        assert summary["financials_gzip_bytes"] > 0
        fin_json = json.loads((out_dir / "financials.json").read_text(encoding="utf-8"))
        assert fin_json["version"] == FINANCIALS_SCHEMA_VERSION
        assert fin_json["financials_last_sync"] == "2026-12-22T06:10:00Z"
        assert set(fin_json["items"].keys()) == {"RELIANCE", "M&M"}

        fund_json = json.loads((out_dir / "fundamentals.json").read_text(encoding="utf-8"))
        assert fund_json["items"]["M&M"]["roce_pct"] == pytest.approx(15.2)
        assert fund_json["items"]["M&M"]["sales_cagr_3y_pct"] == pytest.approx(16.0)

        # No-op skip_export_if_unchanged returns 0 defaults for financials bytes
        skip_summary = export_static_bundle(
            out_dir=out_dir,
            db_dir=db_dir,
            refresh_bhavcopy=False,
            refresh_hourly=False,
            skip_export_if_unchanged=True,
        )
        assert skip_summary["export_skipped"] is True
        assert skip_summary["financials_bytes"] == 0
        assert skip_summary["financials_gzip_bytes"] == 0


def _populated_statements_count() -> int:
    db_path = DEFAULT_DB_DIR / "market_meta.sqlite"
    if not db_path.is_file():
        return 0
    try:
        with sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True) as conn:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='financial_statements'"
            ).fetchone()
            if not has_tbl:
                return 0
            return int(conn.execute("SELECT COUNT(*) FROM financial_statements").fetchone()[0])
    except sqlite3.Error:
        return 0


@pytest.mark.skipif(
    _populated_statements_count() < 400,
    reason="Full 500-stock financial_statements dataset not yet populated in backend/db/market_meta.sqlite",
)
class TestPopulatedDBFinancials:
    def test_universe_coverage_and_key_benchmark_stocks(self) -> None:
        store = MarketDataStore(db_dir=DEFAULT_DB_DIR)
        all_stmts = store.get_all_financial_statements()
        assert len(all_stmts) >= 485

        all_funds = store.get_all_fundamentals(apply_daily_price_scale=False)
        stocks = [
            f
            for f in all_funds.values()
            if f.instrument_type not in ("index", "etf")
        ]
        roce_cov = sum(1 for f in stocks if f.roce_pct is not None) / max(1, len(stocks))
        opm_cov = sum(1 for f in stocks if f.operating_margin_pct is not None) / max(1, len(stocks))
        bv_cov = sum(1 for f in stocks if f.book_value is not None) / max(1, len(stocks))
        assert roce_cov >= 0.90
        assert opm_cov >= 0.90
        assert bv_cov >= 0.95

        # Benchmark stocks spanning IT, Private Bank, Midcap Bonus, Standalone Insurer,
        # Sparse Consol MNC, Stale-Consol Standalone, and '&' ticker
        expected_basis = {
            "TCS": "consolidated",
            "HDFCBANK": "consolidated",
            "CHOICEIN": "consolidated",
            "SBILIFE": "standalone",
            "ABB": "standalone",
            "COLPAL": "standalone",
            "TATAELXSI": "standalone",
            "M&M": "consolidated",
        }
        for sym, exp_basis in expected_basis.items():
            stmt = store.get_financial_statements(sym)
            assert stmt is not None, f"Missing financial_statements for {sym}"
            assert stmt["basis"] == exp_basis, f"{sym}: expected basis={exp_basis}, got {stmt['basis']}"
            for key in ("profit_loss", "balance_sheet", "cash_flow"):
                tbl = stmt[key]
                assert tbl is not None and len(tbl["years"]) >= 5, f"{sym} {key} has < 5 years"
                assert len(tbl["rows"]) >= 4, f"{sym} {key} missing rows"

            fund = store.get_fundamentals(sym, apply_daily_price_scale=False)
            assert fund is not None
            assert fund.roce_pct is not None, f"Missing ROCE for {sym}"
            assert fund.operating_margin_pct is not None, f"Missing OPM for {sym}"
            assert fund.book_value is not None and fund.book_value > 0, f"Missing book_value for {sym}"

        # Non-equity instruments (indices & ETFs) must not leak into financial_statements
        assert store.get_financial_statements("NIFTY 50") is None
        assert store.get_financial_statements("GOLDBEES") is None

        # Structural & numerical invariants across EVERY populated stock
        for sym, stmt in all_stmts.items():
            assert stmt["basis"] in ("consolidated", "standalone"), f"{sym}: bad basis {stmt['basis']}"
            for tkey in ("profit_loss", "balance_sheet", "cash_flow"):
                tbl = stmt.get(tkey)
                assert tbl is not None and tbl["years"] and tbl["rows"], f"{sym}: empty {tkey}"
                n_cols = len(tbl["years"])
                for row in tbl["rows"]:
                    assert len(row["values"]) == n_cols, f"{sym} {tkey}.{row['key']} length mismatch"
                    for val in row["values"]:
                        if val is not None:
                            assert not isinstance(val, bool) and math.isfinite(float(val)), (
                                f"{sym} {tkey}.{row['key']} non-finite {val}"
                            )

            bs_rows = {r["key"]: r["values"] for r in stmt["balance_sheet"]["rows"]}
            # Balance Sheet Assets == Liabilities across all stocks within rounding tolerance
            for ta, tl in zip(
                bs_rows.get("total_assets", []), bs_rows.get("total_liabilities", []), strict=False
            ):
                if ta is not None and tl is not None:
                    assert abs(ta - tl) <= max(5.0, 0.01 * abs(ta)), (
                        f"{sym}: BS imbalance Assets={ta} vs Liabilities={tl}"
                    )

            # Banks (balance sheet contains Deposits) must never store negative Financing Margin as OPM
            if "deposits" in bs_rows:
                bfund = all_funds.get(sym)
                assert bfund is not None and bfund.operating_margin_pct is not None
                assert bfund.operating_margin_pct > 0.0, f"Bank {sym} has non-positive OPM {bfund.operating_margin_pct}"

        # HDFCBANK specifically must use Bank template (Deposits present)
        hdfc_bs_keys = {r["key"] for r in store.get_financial_statements("HDFCBANK")["balance_sheet"]["rows"]}  # type: ignore[index]
        assert "deposits" in hdfc_bs_keys
