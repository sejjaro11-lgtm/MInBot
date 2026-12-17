"""
Modul pro bezplatné získávání oficiálních účetních dat US firem z SEC EDGAR XBRL API.
Nezávislý na Streamlitu (připraveno pro Adapter Pattern a automatické testy pytest).
"""

import math
import time
from datetime import datetime
import requests

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_COMPANY_PAGE = "https://www.sec.gov/edgar/browse/?CIK={cik}"

DEFAULT_USER_AGENT = "MInBotInvest/1.0 (contact@minbot.eu)"

# Cache mapy ticker -> CIK na 24 hodin (šetrné vůči limitu SEC 10 dotazů/s)
_TICKER_CACHE = {"ts": 0.0, "map": {}}
_CACHE_TTL_SEC = 86400


def _to_float(val):
    if val is None or val == "" or val == "HODNOTA_NEEXISTUJE":
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (ValueError, TypeError):
        return None


def _normalize_ticker(ticker):
    return ticker.strip().upper().replace(".", "-")


def _format_usd(val):
    num = _to_float(val)
    if num is None:
        return "HODNOTA_NEEXISTUJE"
    sign = "-" if num < 0 else ""
    abs_val = abs(num)
    if abs_val >= 1e12:
        return f"{sign}{abs_val / 1e12:.2f} bil. USD"
    if abs_val >= 1e9:
        return f"{sign}{abs_val / 1e9:.2f} mld. USD"
    if abs_val >= 1e6:
        return f"{sign}{abs_val / 1e6:.2f} mil. USD"
    return f"{sign}{abs_val:,.2f} USD"


def _sec_headers(user_agent=None):
    ua = (user_agent or DEFAULT_USER_AGENT).strip()
    return {
        "User-Agent": ua,
        "Accept-Encoding": "gzip, deflate",
    }


def get_cik_for_ticker(ticker, user_agent=None):
    """Vrátí (cik10, title, error). Používá 24h cache pro seznam SEC tickerů."""
    norm = _normalize_ticker(ticker)
    now = time.time()

    if not _TICKER_CACHE["map"] or (now - _TICKER_CACHE["ts"]) > _CACHE_TTL_SEC:
        try:
            resp = requests.get(SEC_TICKERS_URL, headers=_sec_headers(user_agent), timeout=15)
            resp.raise_for_status()
            raw = resp.json()
            mapping = {}
            for entry in raw.values():
                t = str(entry.get("ticker", "")).strip().upper()
                cik_str = str(entry.get("cik_str", "")).strip()
                title = str(entry.get("title", "")).strip()
                if t and cik_str.isdigit():
                    mapping[t] = (cik_str.zfill(10), title)
            _TICKER_CACHE["map"] = mapping
            _TICKER_CACHE["ts"] = now
            # Krátká pauza, ať bezprostřední další dotaz dodrží rate limit SEC
            time.sleep(0.15)
        except Exception as e:
            return None, None, f"Nepodařilo se stáhnout SEC mapu tickerů: {e}"

    match = _TICKER_CACHE["map"].get(norm)
    if not match:
        return None, None, f"Ticker {ticker} nebyl v databázi SEC nalezen (může jít o neamerickou firmu nebo ETF)."
    return match[0], match[1], None


def _parse_date(date_str):
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except Exception:
        return None


def _extract_latest_annual_fact(us_gaap, tags, unit="USD"):
    """
    Vybere nejnovější celoroční (FY) údaj z 10-K / 10-K/A (délka období 330–385 dnů).
    Při shodě období upřednostní nejnovější datum podání (řeší opravy/restatementy).
    """
    for tag in tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        entries = node.get("units", {}).get(unit, [])
        valid = []
        for it in entries:
            if it.get("form") not in ("10-K", "10-K/A"):
                continue
            start_dt = _parse_date(it.get("start", ""))
            end_dt = _parse_date(it.get("end", ""))
            val = _to_float(it.get("val"))
            if not start_dt or not end_dt or val is None:
                continue
            days = (end_dt - start_dt).days
            if 330 <= days <= 385:
                valid.append({
                    "tag": tag,
                    "val": val,
                    "start": it["start"],
                    "end": it["end"],
                    "filed": it.get("filed", ""),
                    "form": it.get("form", "10-K"),
                    "fy": it.get("fy"),
                })
        if valid:
            valid.sort(key=lambda x: (x["end"], x["filed"]), reverse=True)
            return valid[0]
    return None


def _extract_instant_fact(us_gaap, tags, unit="USD", target_end=None):
    """
    Vybere nejnovější rozvahový údaj (bez pole 'start') z 10-K/10-Q (včetně /A).
    Pokud je zadán target_end, hledá údaj přesně k témuž dni, aby se nemíchala období.
    """
    for tag in tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        entries = node.get("units", {}).get(unit, [])
        valid = []
        for it in entries:
            if it.get("form") not in ("10-K", "10-K/A", "10-Q", "10-Q/A"):
                continue
            if it.get("start"):
                continue
            end_str = it.get("end", "")
            if target_end and end_str != target_end:
                continue
            val = _to_float(it.get("val"))
            if not end_str or val is None:
                continue
            valid.append({
                "tag": tag,
                "val": val,
                "end": end_str,
                "filed": it.get("filed", ""),
                "form": it.get("form", ""),
            })
        if valid:
            valid.sort(key=lambda x: (x["end"], x["filed"]), reverse=True)
            return valid[0]
    return None


def _extract_total_debt(us_gaap, preferred_end=None):
    """
    Bezpečně sečte dluhové položky k jednomu datu bez dvojího započítání stejného dluhu.
    Samostatně vyhledá i leasingové závazky (pro vysvětlení rozdílů proti Yahoo Finance).
    """
    anchor = _extract_instant_fact(
        us_gaap,
        ["LongTermDebtNoncurrent", "LongTermDebtAndFinanceLeaseObligations", "LongTermDebt"],
        target_end=preferred_end,
    )
    if not anchor and preferred_end:
        anchor = _extract_instant_fact(
            us_gaap,
            ["LongTermDebtNoncurrent", "LongTermDebtAndFinanceLeaseObligations", "LongTermDebt"],
        )

    bs_date = anchor["end"] if anchor else preferred_end
    parts = []
    total = 0.0

    lt_noncurr = _extract_instant_fact(us_gaap, ["LongTermDebtNoncurrent"], target_end=bs_date) if bs_date else None
    if lt_noncurr:
        total += lt_noncurr["val"]
        parts.append(f"{lt_noncurr['tag']}={_format_usd(lt_noncurr['val'])}")
        lt_curr = _extract_instant_fact(us_gaap, ["LongTermDebtCurrent"], target_end=bs_date)
        if lt_curr:
            total += lt_curr["val"]
            parts.append(f"{lt_curr['tag']}={_format_usd(lt_curr['val'])}")
    elif anchor:
        total += anchor["val"]
        parts.append(f"{anchor['tag']}={_format_usd(anchor['val'])}")

    if bs_date:
        cp = _extract_instant_fact(us_gaap, ["CommercialPaper"], target_end=bs_date)
        if cp:
            total += cp["val"]
            parts.append(f"{cp['tag']}={_format_usd(cp['val'])}")
        st_borrow = _extract_instant_fact(us_gaap, ["ShortTermBorrowings"], target_end=bs_date)
        if st_borrow and (not cp or abs(st_borrow["val"] - cp["val"]) > 1.0):
            total += st_borrow["val"]
            parts.append(f"{st_borrow['tag']}={_format_usd(st_borrow['val'])}")

    # Informativní vyhledání provozních leasingů (Yahoo je někdy do totalDebt zahrnuje)
    lease_note = None
    if bs_date:
        ol_curr = _extract_instant_fact(us_gaap, ["OperatingLeaseLiabilityCurrent"], target_end=bs_date)
        ol_noncurr = _extract_instant_fact(us_gaap, ["OperatingLeaseLiabilityNoncurrent"], target_end=bs_date)
        lease_sum = (ol_curr["val"] if ol_curr else 0.0) + (ol_noncurr["val"] if ol_noncurr else 0.0)
        if lease_sum > 0:
            lease_note = f"Provozní leasingy mimo součet výše: {_format_usd(lease_sum)} (některé portály je do celkového dluhu započítávají)"

    if not parts:
        return None
    return {
        "val": total,
        "end": bs_date,
        "filed": anchor["filed"] if anchor else "",
        "form": anchor["form"] if anchor else "",
        "detail": ", ".join(parts),
        "lease_note": lease_note,
    }


def _compare_numeric(label, sec_val, yf_val, tolerance_pct=5.0, is_money=False, is_pct=False, note=""):
    if sec_val is None or yf_val is None:
        return None
    if yf_val == 0:
        return None
    diff_pct = abs(sec_val - yf_val) / abs(yf_val) * 100.0

    def _fmt(v):
        if is_money:
            return _format_usd(v)
        if is_pct:
            return f"{v:.2f} %"
        return f"{v:.2f}"

    if diff_pct <= tolerance_pct:
        return {
            "status": "OK",
            "label": label,
            "diff_pct": diff_pct,
            "text": f"- ✅ **{label}:** Shoda – SEC {_fmt(sec_val)} vs. Yahoo {_fmt(yf_val)} (rozdíl {diff_pct:.1f} %){note}",
        }
    return {
        "status": "WARN",
        "label": label,
        "diff_pct": diff_pct,
        "text": f"- ⚠️ **{label}:** ROZPOR {diff_pct:.1f} % – SEC {_fmt(sec_val)} vs. Yahoo {_fmt(yf_val)}{note}",
    }


def get_sec_edgar_verification(ticker, yf_snapshot=None, user_agent=None):
    """
    Hlavní vstupní bod (jednotný datový kontrakt Adapter Patternu).
    Stáhne oficiální US GAAP fakta z SEC EDGAR a provede křížovou kontrolu proti Yahoo Finance.
    """
    yf_snapshot = yf_snapshot or {}
    norm_ticker = _normalize_ticker(ticker)

    base_resp = {
        "schema_version": "1.0",
        "provider": "SEC EDGAR XBRL",
        "ok": False,
        "ticker": norm_ticker,
        "cik": None,
        "entity_name": None,
        "sec_url": None,
        "fiscal_period_end": None,
        "fiscal_filed_date": None,
        "balance_sheet_end": None,
        "currency": "USD",
        "facts": {},
        "derived": {},
        "discrepancies": [],
        "report_text": "",
        "error": "",
    }

    cik10, title, err = get_cik_for_ticker(norm_ticker, user_agent=user_agent)
    if err:
        base_resp["error"] = err
        base_resp["report_text"] = f"[OFICIÁLNÍ KONTROLA SEC EDGAR XBRL]: Nedostupné ({err})."
        return base_resp

    sec_url = SEC_COMPANY_PAGE.format(cik=cik10)
    base_resp["cik"] = cik10
    base_resp["entity_name"] = title
    base_resp["sec_url"] = sec_url

    try:
        resp = requests.get(SEC_FACTS_URL.format(cik=cik10), headers=_sec_headers(user_agent), timeout=15)
        if resp.status_code == 404:
            base_resp["error"] = "Firma nemá v SEC EDGAR publikované strojové XBRL výkazy."
            base_resp["report_text"] = f"[OFICIÁLNÍ KONTROLA SEC EDGAR XBRL]: CIK {cik10} nalezen, ale strojová XBRL fakta nejsou k dispozici ({sec_url})."
            return base_resp
        resp.raise_for_status()
        payload = resp.json()
    except Exception as e:
        base_resp["error"] = f"Chyba při stahování SEC XBRL faktů: {e}"
        base_resp["report_text"] = f"[SEC_EDGAR_ERROR] Nepodařilo se stáhnout oficiální data ze SEC EDGAR ({e})."
        return base_resp

    us_gaap = payload.get("facts", {}).get("us-gaap", {})
    if not us_gaap:
        base_resp["error"] = "Firma nepodává výkazy ve standardu US GAAP (10-K) – může používat IFRS (20-F)."
        base_resp["report_text"] = f"[OFICIÁLNÍ KONTROLA SEC EDGAR XBRL]: {title} (CIK {cik10}) nepoužívá americký standard US GAAP ({sec_url})."
        return base_resp

    # --- 1. ROČNÍ (FY) TOKOVÉ ÚDAJE Z POSLEDNÍHO 10-K ---
    revenue = _extract_latest_annual_fact(us_gaap, [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "TotalRevenuesAndOtherIncome",
    ])
    net_income = _extract_latest_annual_fact(us_gaap, ["NetIncomeLoss", "ProfitLoss"])
    eps_diluted = _extract_latest_annual_fact(us_gaap, ["EarningsPerShareDiluted", "EarningsPerShareBasic"], unit="USD/shares")
    ocf = _extract_latest_annual_fact(us_gaap, ["NetCashProvidedByUsedInOperatingActivities"])
    capex = _extract_latest_annual_fact(us_gaap, ["PaymentsToAcquirePropertyPlantAndEquipment"])

    # --- 2. NEJNOVĚJŠÍ ROZVAHOVÉ ÚDAJE (10-K / 10-Q) ---
    cash_eq = _extract_instant_fact(us_gaap, [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ])
    bs_end = cash_eq["end"] if cash_eq else None

    st_inv = _extract_instant_fact(
        us_gaap,
        ["MarketableSecuritiesCurrent", "ShortTermInvestments", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
        target_end=bs_end,
    ) if bs_end else None

    cash_total = None
    if cash_eq:
        cash_total = cash_eq["val"] + (st_inv["val"] if st_inv else 0.0)

    curr_assets = _extract_instant_fact(us_gaap, ["AssetsCurrent"], target_end=bs_end) if bs_end else _extract_instant_fact(us_gaap, ["AssetsCurrent"])
    curr_liab_target = curr_assets["end"] if curr_assets else bs_end
    curr_liab = _extract_instant_fact(us_gaap, ["LiabilitiesCurrent"], target_end=curr_liab_target) if curr_liab_target else None
    equity = _extract_instant_fact(
        us_gaap,
        ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
        target_end=curr_liab_target,
    ) if curr_liab_target else None
    if not equity:
        equity = _extract_instant_fact(us_gaap, ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"])

    debt_info = _extract_total_debt(us_gaap, preferred_end=bs_end)

    # --- 3. ODVOZENÉ UKAZATELE (VÝPOČET V PYTHONU) ---
    current_ratio_sec = None
    if curr_assets and curr_liab and curr_liab["val"] > 0:
        current_ratio_sec = curr_assets["val"] / curr_liab["val"]

    fcf_fy = None
    if ocf and capex and ocf["end"] == capex["end"]:
        fcf_fy = ocf["val"] - abs(capex["val"])

    net_margin_fy = None
    if net_income and revenue and revenue["val"] != 0 and net_income["end"] == revenue["end"]:
        net_margin_fy = (net_income["val"] / revenue["val"]) * 100.0

    roe_fy = None
    if net_income and equity and equity["val"] > 0:
        roe_fy = (net_income["val"] / equity["val"]) * 100.0

    dte_sec = None
    if debt_info and equity and equity["val"] > 0:
        dte_sec = debt_info["val"] / equity["val"]

    fy_end = revenue["end"] if revenue else (net_income["end"] if net_income else None)
    fy_filed = revenue["filed"] if revenue else (net_income["filed"] if net_income else None)

    # --- 4. KŘÍŽOVÁ KONTROLA PROTI YAHOO FINANCE ---
    checks = []
    yf_cash = _to_float(yf_snapshot.get("cash"))
    yf_debt = _to_float(yf_snapshot.get("debt"))
    yf_cr = _to_float(yf_snapshot.get("current_ratio"))
    yf_margin = _to_float(yf_snapshot.get("profit_margin_pct"))
    yf_fcf = _to_float(yf_snapshot.get("fcf"))
    yf_eps = _to_float(yf_snapshot.get("eps_ttm"))

    c_cash = _compare_numeric("Hotovost + krátkodobé investice (rozvaha)", cash_total, yf_cash, tolerance_pct=5.0, is_money=True)
    if c_cash:
        checks.append(c_cash)

    c_cr = _compare_numeric("Běžná likvidita / Current Ratio (rozvaha)", current_ratio_sec, yf_cr, tolerance_pct=5.0)
    if c_cr:
        checks.append(c_cr)

    debt_note = " (pozor: rozdíl často tvoří leasingové závazky)" if (debt_info and debt_info.get("lease_note")) else ""
    c_debt = _compare_numeric("Celkový dluh (rozvaha)", debt_info["val"] if debt_info else None, yf_debt, tolerance_pct=10.0, is_money=True, note=debt_note)
    if c_debt:
        checks.append(c_debt)

    discrepancies = [c for c in checks if c["status"] == "WARN"]

    # --- 5. SESTAVENÍ AUDIT-GRADE BLOKU PRO MOZEK 2 ---
    bs_lines = []
    if cash_eq:
        st_part = f" + krátkodobé investice {_format_usd(st_inv['val'])} = **{_format_usd(cash_total)}**" if st_inv else f" (**{_format_usd(cash_total)}**)"
        bs_lines.append(f"- Hotovost a ekvivalenty (k {cash_eq['end']}, {cash_eq['form']} podáno {cash_eq['filed']}): {_format_usd(cash_eq['val'])}{st_part}")
    if debt_info:
        extra = f" | {debt_info['lease_note']}" if debt_info.get("lease_note") else ""
        bs_lines.append(f"- Celkový finanční dluh (k {debt_info['end']}): {_format_usd(debt_info['val'])} [{debt_info['detail']}]{extra}")
    if equity:
        bs_lines.append(f"- Vlastní kapitál (k {equity['end']}): {_format_usd(equity['val'])}")
    if current_ratio_sec is not None:
        bs_lines.append(f"- Běžná likvidita (vypočteno v Pythonu): {current_ratio_sec:.2f} (oběžná aktiva {_format_usd(curr_assets['val'])} / krátkodobé závazky {_format_usd(curr_liab['val'])})")
    if dte_sec is not None:
        bs_lines.append(f"- Debt-to-Equity (vypočteno v Pythonu): {dte_sec:.2f} ({dte_sec * 100:.1f} %)")

    fy_lines = []
    if revenue:
        fy_lines.append(f"- Tržby FY ({revenue['start']} až {revenue['end']}, {revenue['form']} podáno {revenue['filed']}): {_format_usd(revenue['val'])}")
    if net_income:
        margin_txt = f" | Čistá marže FY: {net_margin_fy:.2f} %" if net_margin_fy is not None else ""
        margin_cmp = f" (vs. Yahoo TTM marže {yf_margin:.2f} %)" if (net_margin_fy is not None and yf_margin is not None) else ""
        fy_lines.append(f"- Čistý zisk FY: {_format_usd(net_income['val'])}{margin_txt}{margin_cmp}")
    if eps_diluted:
        eps_cmp = f" (vs. Yahoo EPS TTM {yf_eps:.2f} USD)" if yf_eps is not None else ""
        fy_lines.append(f"- Zředěný zisk na akcii / EPS FY: {eps_diluted['val']:.2f} USD{eps_cmp}")
    if fcf_fy is not None:
        fcf_cmp = f" (vs. Yahoo FCF TTM {_format_usd(yf_fcf)})" if yf_fcf is not None else ""
        fy_lines.append(f"- Volné cash flow FY (OCF {_format_usd(ocf['val'])} − CapEx {_format_usd(abs(capex['val']))}): {_format_usd(fcf_fy)}{fcf_cmp}")
    if roe_fy is not None:
        fy_lines.append(f"- Orientační ROE (čistý zisk FY / poslední vlastní kapitál): {roe_fy:.2f} %")

    check_lines = [c["text"] for c in checks] if checks else ["- Křížové porovnání s Yahoo nebylo možné (chybí srovnatelná položka)."]

    report_text = (
        f"[OFICIÁLNÍ KŘÍŽOVÁ KONTROLA SEC EDGAR XBRL | VLÁDNÍ DATABÁZE USA]\n"
        f"Subjekt: {payload.get('entityName') or title} | CIK: {cik10} | Odkaz: {sec_url}\n"
        f"Poslední auditovaný fiskální rok (10-K): do {fy_end or 'neznámé'} (podáno {fy_filed or 'neznámé'})\n"
        f"Nejnovější rozvaha (10-K/10-Q): k {bs_end or 'neznámé'}\n\n"
        f"OFICIÁLNÍ ROZVAHA (SEC):\n" + ("\n".join(bs_lines) if bs_lines else "- Rozvahové položky nejsou v XBRL dostupné.") + "\n\n"
        f"POSLEDNÍ AUDITOVANÝ FISKÁLNÍ ROK 10-K (FY – pozor na rozdíl oproti klouzavým 12 měsícům TTM z Yahoo):\n"
        + ("\n".join(fy_lines) if fy_lines else "- Roční výsledovka není v XBRL dostupná.") + "\n\n"
        f"VÝSLEDEK KŘÍŽOVÉ KONTROLY (SEC vs. YAHOO FINANCE):\n" + "\n".join(check_lines)
    )

    base_resp.update({
        "ok": True,
        "entity_name": payload.get("entityName") or title,
        "fiscal_period_end": fy_end,
        "fiscal_filed_date": fy_filed,
        "balance_sheet_end": bs_end,
        "facts": {
            "revenue_fy": revenue,
            "net_income_fy": net_income,
            "eps_diluted_fy": eps_diluted,
            "ocf_fy": ocf,
            "capex_fy": capex,
            "cash_eq": cash_eq,
            "short_term_investments": st_inv,
            "cash_total": cash_total,
            "debt_info": debt_info,
            "equity": equity,
            "current_assets": curr_assets,
            "current_liabilities": curr_liab,
        },
        "derived": {
            "current_ratio": current_ratio_sec,
            "fcf_fy": fcf_fy,
            "net_margin_fy_pct": net_margin_fy,
            "roe_fy_pct": roe_fy,
            "debt_to_equity": dte_sec,
        },
        "discrepancies": discrepancies,
        "report_text": report_text,
    })
    return base_resp
