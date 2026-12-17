import streamlit as st
import pandas as pd
import openai
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
import os
from pypdf import PdfReader
import yfinance as yf
import re
import json
import requests
import math
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus
from datetime import datetime, timezone, timedelta

try:
    from zoneinfo import ZoneInfo
    PRAGUE_TZ = ZoneInfo("Europe/Prague")
except Exception:
    PRAGUE_TZ = timezone(timedelta(hours=1))

# Bezpečný import zálohového vyhledávače (nový balíček ddgs + fallback na starý duckduckgo_search)
DDG_AVAILABLE = False
try:
    from ddgs import DDGS
    DDG_AVAILABLE = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        DDG_AVAILABLE = True
    except ImportError:
        DDG_AVAILABLE = False

# --- 1. ZÁKLADNÍ NASTAVENÍ ---
st.set_page_config(page_title="MInBot - Investiční Rádce", page_icon="📈", layout="wide")
st.title("📈 MInBot - Investiční Rádce")

def format_prague_time(dt_obj=None):
    if dt_obj is None:
        dt_obj = datetime.now(timezone.utc)
    if getattr(dt_obj, "tzinfo", None) is None:
        dt_obj = dt_obj.replace(tzinfo=timezone.utc)
    local_dt = dt_obj.astimezone(PRAGUE_TZ)
    tz_label = local_dt.tzname() or "SEČ"
    if tz_label == "CET":
        tz_label = "SEČ"
    elif tz_label == "CEST":
        tz_label = "SELČ"
    return local_dt.strftime(f"%Y-%m-%d %H:%M {tz_label}")

def clean_company_name(name):
    """Odstraní právní přípony (Inc., AG, Corp., SE...) pro přesnější vyhledávání zpráv."""
    if not name:
        return ""
    cleaned = re.sub(
        r",?\s*\b(Inc\.?|Incorporated|Corp\.?|Corporation|Ltd\.?|Limited|PLC|AG|SE|N\.V\.?|S\.A\.?|Co\.?|Company|Holdings?|Group)\b\.?",
        "",
        name,
        flags=re.IGNORECASE
    )
    return re.sub(r"\s+", " ", cleaned).strip() or name

# --- 2. NAČTENÍ KLÍČŮ (SECRETS) ---
try:
    PINECONE_KEY = st.secrets["PINECONE_API_KEY"]
    OPENAI_KEY = st.secrets["OPENAI_API_KEY"]
    FMP_KEY = st.secrets.get("FMP_API_KEY")
    AV_KEY = st.secrets.get("ALPHA_VANTAGE_KEY")
    pc = Pinecone(api_key=PINECONE_KEY)
    client = openai.OpenAI(api_key=OPENAI_KEY)
    index_name = "minbot-index"
    index = pc.Index(index_name)
except Exception as e:
    st.error(f"Chyba v klíčích nebo připojení k AI: {e}")
    st.stop()

@st.cache_resource
def get_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = get_model()

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9"
}

# --- 3. NAČTENÍ DAT Z GOOGLE SHEETS (Skrytě) ---
SHEET_ID = "1gAp2_XHEiNzQB7uODtcK2FmLrEXFm2yQ0wPNo6sJTds"

def load_google_sheet(sheet_name):
    url = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&sheet={sheet_name}"
    return pd.read_csv(url)

portfolio_context = ""
try:
    df_portfolio = load_google_sheet("Portfolio")
    df_sledovane = load_google_sheet("Sledovane")
    portfolio_txt = df_portfolio.to_string(index=False)
    sledovane_txt = df_sledovane.to_string(index=False)
    portfolio_context = f"DATA Z PORTFOLIA:\n{portfolio_txt}\n\nDATA ZE SLEDOVANÝCH:\n{sledovane_txt}"
except Exception:
    portfolio_context = "Data z Google Sheets se nepodařilo načíst."

# --- 4. FUNKCE PRO VYKRESLENÍ A ANALÝZU GRAFU ---
def infer_unit_label(ticker_symbol, provided_unit=None):
    if provided_unit:
        return provided_unit
    if ticker_symbol.startswith("^"):
        return "bodů"
    try:
        fi = yf.Ticker(ticker_symbol).fast_info
        if fi and fi.get("currency"):
            return str(fi["currency"]).upper()
    except Exception:
        pass
    try:
        info = yf.Ticker(ticker_symbol).info
        if info:
            if info.get("quoteType", "").upper() == "INDEX":
                return "bodů"
            return (info.get("currency") or "USD").upper()
    except Exception:
        pass
    return "USD"

def analyze_and_plot(ticker_symbol, start_date=None, end_date=None, unit_label=None):
    stats_summary = None
    try:
        with st.spinner(f"Vykresluji graf pro {ticker_symbol}..."):
            data = yf.download(ticker_symbol, period="max", progress=False)
            if data.empty:
                st.warning(f"⚠️ Pro graf {ticker_symbol} se nepodařilo stáhnout historická data.")
                return None

            y_data = data['Close']
            if isinstance(y_data, pd.DataFrame):
                y_data = y_data.iloc[:, 0]
            y_data = y_data.dropna()

            if start_date:
                start_date = start_date.strip()
                if len(start_date) == 4 and start_date.isdigit():
                    y_data = y_data[y_data.index.year >= int(start_date)]
                else:
                    try:
                        start_dt = pd.to_datetime(start_date)
                        if y_data.index.tz is not None and start_dt.tzinfo is None:
                            start_dt = start_dt.tz_localize(y_data.index.tz)
                        y_data = y_data[y_data.index >= start_dt]
                    except Exception:
                        pass

            if end_date:
                end_date = end_date.strip()
                if len(end_date) == 4 and end_date.isdigit():
                    y_data = y_data[y_data.index.year <= int(end_date)]
                else:
                    try:
                        end_dt = pd.to_datetime(end_date)
                        if y_data.index.tz is not None and end_dt.tzinfo is None:
                            end_dt = end_dt.tz_localize(y_data.index.tz)
                        y_data = y_data[y_data.index <= end_dt]
                    except Exception:
                        pass

            if y_data.empty:
                st.warning(f"⚠️ Pro zvolené období ({start_date} – {end_date}) nejsou u {ticker_symbol} dostupná data.")
                return None

            unit = infer_unit_label(ticker_symbol, unit_label)
            first_dt_str = y_data.index[0].strftime("%Y-%m-%d")
            last_dt_str = y_data.index[-1].strftime("%Y-%m-%d")

            st.subheader(f"📈 Vývoj ceny: {ticker_symbol} ({first_dt_str} až {last_dt_str})")
            st.line_chart(y_data)

            try:
                last_price = float(y_data.iloc[-1])
                first_price = float(y_data.iloc[0])
                change_pct = ((last_price - first_price) / first_price) * 100
                max_price = float(y_data.max())
                col1, col2, col3 = st.columns(3)
                col1.metric("Hodnota na konci", f"{last_price:,.2f} {unit}")
                col2.metric("Změna za zvolené období", f"{change_pct:+.2f} %")
                col3.metric("Maximum ve výběru", f"{max_price:,.2f} {unit}")

                stats_summary = (
                    f"[GRAF PRO {ticker_symbol} ({first_dt_str} až {last_dt_str})] "
                    f"Počáteční hodnota: {first_price:.2f} {unit}, Konečná hodnota: {last_price:.2f} {unit}, "
                    f"Změna v tomto období: {change_pct:+.2f}%"
                )
            except Exception:
                pass
    except Exception as e:
        st.warning(f"⚠️ Nepodařilo se vykreslit graf pro {ticker_symbol}: {e}")
    return stats_summary

# --- 4.0 ŽIVÁ / INTRADENNÍ / PRE-MARKET CENA (5MIN DATA + FAST_INFO) ---
def get_live_price_snapshot(ticker_symbol):
    snap = {
        "live_price": None,
        "live_time_str": None,
        "fast_price": None,
        "fast_prev_close": None,
        "fast_currency": None
    }
    try:
        fi = yf.Ticker(ticker_symbol).fast_info
        if fi:
            if fi.get("lastPrice") is not None:
                snap["fast_price"] = float(fi["lastPrice"])
            elif fi.get("last_price") is not None:
                snap["fast_price"] = float(fi["last_price"])
            if fi.get("previousClose") is not None:
                snap["fast_prev_close"] = float(fi["previousClose"])
            elif fi.get("previous_close") is not None:
                snap["fast_prev_close"] = float(fi["previous_close"])
            if fi.get("currency"):
                snap["fast_currency"] = str(fi["currency"]).upper()
    except Exception:
        pass

    try:
        intraday = yf.download(ticker_symbol, period="5d", interval="5m", prepost=True, progress=False)
        if not intraday.empty:
            close = intraday["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.dropna()
            if not close.empty:
                snap["live_price"] = float(close.iloc[-1])
                last_ts = close.index[-1]
                if hasattr(last_ts, "to_pydatetime"):
                    last_ts = last_ts.to_pydatetime()
                snap["live_time_str"] = format_prague_time(last_ts)
    except Exception:
        pass
    return snap

# --- 4.1 PŘEPISY HOVORŮ S MANAGEMENTEM (FMP) ---
def get_fmp_transcript(ticker):
    if not FMP_KEY:
        return "Přepis hovoru není dostupný (chybí FMP API klíč)."
    try:
        url = f"https://financialmodelingprep.com/api/v3/earning_call_transcript/{ticker}?apikey={FMP_KEY}"
        resp = requests.get(url, timeout=10).json()
        if isinstance(resp, list) and len(resp) > 0:
            return f"(Zdroj: FMP | Datum hovoru: {resp[0].get('date', 'Neznámé')})\n{resp[0].get('content', '')[:3000]}..."
        return "Přepis hovoru s managementem není v bezplatném API pro tento titul dostupný."
    except Exception as e:
        return f"[TRANSCRIPT_ERROR: {str(e)}]"

# --- 4.2 ZPRÁVY Z WEBU (BEZPLATNÁ KASKÁDA: YAHOO NEWS -> GOOGLE NEWS RSS -> DDGS | FAIL-CLOSED) ---
TIER1_PUBLISHERS = [
    "reuters", "bloomberg", "cnbc", "wall street journal", "wsj",
    "financial times", "ft", "yahoo finance", "marketwatch",
    "associated press", "ap news", "bbc", "barron's", "morningstar", "investing.com"
]

def _fetch_yahoo_news(ticker_symbol, max_items=5):
    items = []
    try:
        raw_news = yf.Ticker(ticker_symbol).news or []
        for entry in raw_news:
            if isinstance(entry, dict) and isinstance(entry.get("content"), dict):
                c = entry["content"]
                title = c.get("title") or ""
                publisher = (c.get("provider") or {}).get("displayName") or "Yahoo Finance"
                pub_date = (c.get("pubDate") or "")[:10] or "Neznámé datum"
                url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or ""
            elif isinstance(entry, dict):
                title = entry.get("title") or ""
                publisher = entry.get("publisher") or "Yahoo Finance"
                ts = entry.get("providerPublishTime")
                pub_date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") if ts else "Neznámé datum"
                url = entry.get("link") or ""
            else:
                continue

            if title:
                items.append({
                    "title": title.strip(),
                    "publisher": publisher.strip(),
                    "date": pub_date,
                    "url": url,
                    "is_tier1": any(t in publisher.lower() for t in TIER1_PUBLISHERS)
                })
        items.sort(key=lambda x: (not x["is_tier1"], x["date"] == "Neznámé datum"))
        return items[:max_items], None
    except Exception as e:
        return [], f"Yahoo News chyba: {str(e)}"

def _fetch_google_news_rss(query, max_items=5, lang="en"):
    items = []
    try:
        encoded = quote_plus(query)
        if lang == "cs":
            rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=cs&gl=CZ&ceid=CZ:cs"
        else:
            rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"

        resp = requests.get(rss_url, headers=HTTP_HEADERS, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)

        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            source_el = item.find("source")
            publisher = source_el.text.strip() if (source_el is not None and source_el.text) else "Google News"

            pub_date = pub_raw[:16] if pub_raw else "Neznámé datum"
            try:
                dt = pd.to_datetime(pub_raw)
                pub_date = dt.strftime("%Y-%m-%d")
            except Exception:
                pass

            if title:
                items.append({
                    "title": title,
                    "publisher": publisher,
                    "date": pub_date,
                    "url": link,
                    "is_tier1": any(t in publisher.lower() for t in TIER1_PUBLISHERS)
                })
            if len(items) >= 20:
                break

        items.sort(key=lambda x: (not x["is_tier1"]))
        return items[:max_items], None
    except Exception as e:
        return [], f"Google News RSS chyba: {str(e)}"

def get_trusted_news(ticker_symbol, company_name):
    errors = []
    collected = []
    seen_titles = set()
    search_name = clean_company_name(company_name) or ticker_symbol

    yf_items, yf_err = _fetch_yahoo_news(ticker_symbol, max_items=5)
    if yf_err:
        errors.append(yf_err)
    for it in yf_items:
        key = it["title"].lower()[:60]
        if key not in seen_titles:
            seen_titles.add(key)
            collected.append(it)

    if len(collected) < 5:
        g_query = f'"{search_name}" OR {ticker_symbol} (stock OR shares OR earnings OR market) when:14d'
        gn_items, gn_err = _fetch_google_news_rss(g_query, max_items=5, lang="en")
        if gn_err:
            errors.append(gn_err)
        for it in gn_items:
            key = it["title"].lower()[:60]
            if key not in seen_titles:
                seen_titles.add(key)
                collected.append(it)

    if not collected and DDG_AVAILABLE:
        try:
            trusted_domains = ["reuters.com", "bloomberg.com", "cnbc.com", "ft.com", "wsj.com", "finance.yahoo.com"]
            sites_query = " OR ".join([f"site:{d}" for d in trusted_domains])
            with DDGS() as ddgs:
                results = list(ddgs.text(f'"{search_name}" ({sites_query})', max_results=4))
                for r in results:
                    collected.append({
                        "title": r.get("title", ""),
                        "publisher": "Web / DDGS",
                        "date": "Aktuální",
                        "url": r.get("href", ""),
                        "is_tier1": True
                    })
        except Exception as e:
            errors.append(f"DDGS chyba: {str(e)}")

    if collected:
        lines = []
        for it in collected[:6]:
            tier_tag = "Tier-1" if it["is_tier1"] else "Zpravodajství"
            if it["url"]:
                lines.append(f"- [{it['date']} | {it['publisher']} ({tier_tag})]: [{it['title']}]({it['url']})")
            else:
                lines.append(f"- [{it['date']} | {it['publisher']} ({tier_tag})]: {it['title']}")
        return "\n".join(lines)

    if errors:
        return f"[NEWS_SOURCE_ERROR] Zpravodajské zdroje selhaly ({' | '.join(errors)}). Analytik musí otevřeně uvést, že živé zprávy se nepodařilo načíst."
    return "Ověřeny zdroje Yahoo Finance News a Google News RSS (okno 14 dní) – pro tento titul nebyly nalezeny žádné čerstvé zprávy."

# --- 4.3 MAKRO A GEOPOLITICKÝ RADAR (GOOGLE NEWS RSS + ZÁLOHA DDGS | FAIL-CLOSED) ---
def get_social_macro_news(topic_name, lang="en"):
    errors = []
    clean_topic = clean_company_name(topic_name) if lang == "en" else topic_name

    if lang == "cs":
        query = f'"{clean_topic}" (inflace OR úrokové sazby OR ČNB OR ekonomika OR dotace) when:30d'
    else:
        query = f'"{clean_topic}" (tariffs OR Fed OR inflation OR geopolitics OR China OR supply chain OR regulation OR rates) when:14d'

    items, err = _fetch_google_news_rss(query, max_items=4, lang=lang)
    if err:
        errors.append(err)

    if not items and DDG_AVAILABLE:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(f'"{clean_topic}" macro geopolitics tariffs economy', max_results=3))
                for r in results:
                    items.append({
                        "title": r.get("title", ""),
                        "publisher": "Web / DDGS",
                        "date": "Aktuální",
                        "url": r.get("href", "")
                    })
        except Exception as e:
            errors.append(f"DDGS chyba: {str(e)}")

    if items:
        return "\n".join([
            f"- [{it['date']} | {it['publisher']}]: [{it['title']}]({it['url']})" if it.get("url") else f"- [{it['date']} | {it['publisher']}]: {it['title']}"
            for it in items
        ])

    if errors:
        return f"[MACRO_SOURCE_ERROR] Makro radar selhal ({' | '.join(errors)}). Analytik musí otevřeně uvést, že živé makro zprávy se nepodařilo stáhnout."
    return "Ve sledovaných zpravodajských kanálech nebyly za posledních 14 dní zaznamenány specifické nové makro zprávy k tomuto tématu."

# --- 4.4 TECHNICKÁ ANALÝZA (DETERMINISTICKÉ ŠTÍTKY SMA, RSI A MACD PŘÍMO V PYTHONU) ---
def get_technical_data(ticker_symbol):
    result = {
        "ok": False,
        "text": "[TECH_DATA_UNAVAILABLE] Technická data nejsou dostupná.",
        "last_close": None,
        "prev_close": None,
        "daily_change_pct": None,
        "last_trade_date": None,
        "high_52w": None,
        "low_52w": None,
        "ytd_pct": None
    }
    try:
        data = yf.download(ticker_symbol, period="2y", progress=False)
        if data.empty:
            return result

        close = data['Close']
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        if close.empty:
            return result

        current_price = float(close.iloc[-1])
        last_trade_date = close.index[-1].strftime("%Y-%m-%d")
        prev_close = float(close.iloc[-2]) if len(close) >= 2 else None
        daily_change_pct = ((current_price - prev_close) / prev_close) * 100 if prev_close else None

        last_1y = close.tail(252)
        high_52w = float(last_1y.max())
        low_52w = float(last_1y.min())

        current_year = close.index[-1].year
        ytd_series = close[close.index.year == current_year]
        ytd_pct = ((current_price - float(ytd_series.iloc[0])) / float(ytd_series.iloc[0])) * 100 if len(ytd_series) >= 2 else None

        sma_50 = float(close.rolling(window=50).mean().iloc[-1]) if len(close) >= 50 else float("nan")
        sma_200 = float(close.rolling(window=200).mean().iloc[-1]) if len(close) >= 200 else float("nan")

        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -1 * delta.clip(upper=0)
        ema_gain = gain.ewm(com=13, adjust=False).mean()
        ema_loss = loss.ewm(com=13, adjust=False).mean()
        rs = ema_gain / ema_loss
        rsi_val = float((100 - (100 / (1 + rs))).iloc[-1]) if len(close) >= 15 else float("nan")

        exp1 = close.ewm(span=12, adjust=False).mean()
        exp2 = close.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        macd_hist = float((macd - signal).iloc[-1]) if len(close) >= 26 else float("nan")

        # 1. Deterministické vyhodnocení SMA 50 vs SMA 200 A POZICE CENY (Konec zavádějícího "Zlatého kříže")
        if not pd.isna(sma_50) and not pd.isna(sma_200):
            cross_part = "SMA 50 je nad SMA 200 (historický Zlatý kříž)" if sma_50 > sma_200 else "SMA 50 je pod SMA 200 (Kříž smrti)"
            if current_price > sma_50 and current_price > sma_200:
                price_pos = "Cena je NAD SMA 50 i NAD SMA 200 → silný rostoucí trend"
            elif current_price < sma_50 and current_price > sma_200:
                price_pos = "Cena klesla POD SMA 50, ale drží se NAD SMA 200 → krátkodobé oslabení v rámci dlouhodobého růstu"
            elif current_price > sma_50 and current_price < sma_200:
                price_pos = "Cena se dostala NAD SMA 50, ale zůstává POD SMA 200 → krátkodobé zotavení v rámci delšího poklesu"
            else:
                price_pos = "⚠️ VAROVÁNÍ: Cena spadla POD SMA 50 i POD SMA 200 → trh výrazně oslabil pod dlouhodobý průměr"
            trend_verdict = f"{price_pos} | Struktura průměrů: {cross_part}"
        elif not pd.isna(sma_50):
            pos50 = "NAD SMA 50 (krátkodobě roste)" if current_price > sma_50 else "POD SMA 50 (krátkodobě oslabuje)"
            trend_verdict = f"Cena je {pos50} (nedostatek historie pro SMA 200)"
        else:
            trend_verdict = "Nedostatek historie pro výpočet klouzavých průměrů"

        # 2. Deterministické vyhodnocení RSI 14 (Přísně podle makléřských hranic 30 / 70)
        if pd.isna(rsi_val):
            rsi_verdict = "Nedostatek dat"
        elif rsi_val < 30:
            rsi_verdict = "Přeprodaná oblast (pod hranicí 30 – silný prodejní tlak, možný technický odraz)"
        elif rsi_val < 40:
            rsi_verdict = "Spodní část neutrálního pásma (30–40 – oslabený trh blízko přeprodanosti, ale ZATÍM NENÍ pod hranicí 30)"
        elif rsi_val <= 60:
            rsi_verdict = "Neutrální pásmo (40–60 – vyrovnaný boj mezi kupci a prodejci)"
        elif rsi_val <= 70:
            rsi_verdict = "Horní část neutrálního pásma (60–70 – silnější nákupní tlak, blíží se překoupenosti)"
        else:
            rsi_verdict = "Překoupená oblast (nad hranicí 70 – trh může být krátkodobě přehřátý, riziko korekce)"

        # 3. Deterministické vyhodnocení MACD Histogramu
        if pd.isna(macd_hist):
            macd_verdict = "Nedostatek dat"
        elif macd_hist > 0:
            macd_verdict = "Kladná hybnost (krátkodobý tlak směřuje spíše nahoru)"
        elif macd_hist < 0:
            macd_verdict = "Záporná hybnost (krátkodobý tlak směřuje spíše dolů)"
        else:
            macd_verdict = "Neutrální hybnost (bod zlomu)"

        def fmt(val):
            return f"{val:.2f}" if (val is not None and not pd.isna(val)) else "HODNOTA_NEEXISTUJE"

        result.update({
            "ok": True,
            "last_close": current_price,
            "prev_close": prev_close,
            "daily_change_pct": daily_change_pct,
            "last_trade_date": last_trade_date,
            "high_52w": high_52w,
            "low_52w": low_52w,
            "ytd_pct": ytd_pct,
            "text": (
                f"TECHNICKÁ ANALÝZA (Zdroj: Yahoo Finance historie | Poslední uzavřený obchodní den: {last_trade_date}):\n"
                f"- Poslední oficiální zavírací cena/hodnota: {fmt(current_price)}\n"
                f"- Denní změna (poslední uzavřený den): {f'{daily_change_pct:+.2f} %' if daily_change_pct is not None else 'HODNOTA_NEEXISTUJE'}\n"
                f"- 52týdenní rozmezí (Min – Max): {fmt(low_52w)} – {fmt(high_52w)}\n"
                f"- Výkonnost od začátku roku (YTD): {f'{ytd_pct:+.2f} %' if ytd_pct is not None else 'HODNOTA_NEEXISTUJE'}\n"
                f"- SMA 50 (50denní průměr): {fmt(sma_50)}\n"
                f"- SMA 200 (200denní průměr): {fmt(sma_200)}\n"
                f"- Deterministický verdikt trendu (SMA): {trend_verdict}\n"
                f"- RSI 14: {fmt(rsi_val)} → {rsi_verdict}\n"
                f"- MACD Histogram: {fmt(macd_hist)} → {macd_verdict}"
            )
        })
    except Exception as e:
        result["text"] = f"[TECH_DATA_ERROR] Chyba při výpočtu technické analýzy: {str(e)}"
    return result

# --- 4.5 AUDIT-GRADE TRŽNÍ A FUNDAMENTÁLNÍ DATA (AKCIE vs. ETF / INDEX / KOMODITA | FAIL-CLOSED) ---
def fetch_market_data(ticker_symbol, tech_dict, live_snap=None):
    ticker = ticker_symbol.upper().strip()
    timestamp_local = format_prague_time()
    sources_used = []
    error_log = []
    live_snap = live_snap or {}

    yf_info = {}
    quote_data = {}
    metrics_data = {}
    av_resp = {}

    try:
        stock = yf.Ticker(ticker)
        yf_info = stock.info if stock.info else {}
        if yf_info and len(yf_info) > 3:
            sources_used.append("Yahoo Finance")
    except Exception as e:
        error_log.append(f"Yahoo Finance .info: {str(e)}")

    if FMP_KEY:
        try:
            q_url = f"https://financialmodelingprep.com/api/v3/quote/{ticker}?apikey={FMP_KEY}"
            q_resp = requests.get(q_url, timeout=10).json()
            if isinstance(q_resp, list) and q_resp:
                quote_data = q_resp[0]
                if "FMP" not in sources_used:
                    sources_used.append("FMP")
            m_url = f"https://financialmodelingprep.com/api/v3/key-metrics-ttm/{ticker}?apikey={FMP_KEY}"
            m_resp = requests.get(m_url, timeout=10).json()
            if isinstance(m_resp, list) and m_resp:
                metrics_data = m_resp[0]
        except Exception as e:
            error_log.append(f"FMP: {str(e)}")

    if not yf_info and not quote_data and AV_KEY:
        try:
            av_url = f"https://www.alphavantage.co/query?function=OVERVIEW&symbol={ticker}&apikey={AV_KEY}"
            av_resp = requests.get(av_url, timeout=10).json()
            if isinstance(av_resp, dict) and av_resp.get("Symbol"):
                sources_used.append("Alpha Vantage")
        except Exception as e:
            error_log.append(f"Alpha Vantage: {str(e)}")

    raw_qtype = (yf_info.get("quoteType") or "").upper()
    if ticker.startswith("^") or raw_qtype == "INDEX":
        asset_type = "INDEX"
    elif raw_qtype in ("ETF", "MUTUALFUND") or ticker in ("SPY", "QQQ", "VOO", "VTI", "CNDX.L", "CSPX.L", "IS3N.DE", "VWCE.DE", "IWDA.AS", "EUNL.DE"):
        asset_type = "ETF"
    elif ticker.endswith("=F") or raw_qtype in ("FUTURE", "COMMODITY"):
        asset_type = "COMMODITY"
    elif raw_qtype == "CRYPTOCURRENCY" or ticker.endswith("-USD"):
        asset_type = "CRYPTO"
    else:
        asset_type = "EQUITY"

    company_name = (
        yf_info.get("longName")
        or yf_info.get("shortName")
        or quote_data.get("name")
        or av_resp.get("Name")
        or ticker
    )

    if asset_type == "INDEX":
        trade_currency = "bodů"
    else:
        trade_currency = (yf_info.get("currency") or live_snap.get("fast_currency") or "USD").upper()
    fin_currency = (yf_info.get("financialCurrency") or (trade_currency if trade_currency != "bodů" else "USD")).upper()

    market_state_raw = (yf_info.get("marketState") or "").upper()
    state_map = {
        "REGULAR": "🟢 Hlavní burza je otevřena (průběžný obchod)",
        "PRE": "🟡 Předobchodní fáze (Pre-market – hlavní burza v USA otevírá v 15:30 SEČ)",
        "POST": "🟡 Poobchodní fáze (After-hours)",
        "CLOSED": "🔴 Hlavní burza je momentálně zavřena",
        "PREPRE": "🔴 Hlavní burza je momentálně zavřena (před otevřením)",
        "POSTPOST": "🔴 Hlavní burza je momentálně zavřena (po uzavření)"
    }
    market_state_cz = state_map.get(market_state_raw, "ℹ️ Stav trhu nebyl burzou specifikován (US burza obchoduje 15:30–22:00 SEČ)")

    price_num = None
    price_source = "Neznámý"
    price_time_note = ""

    if live_snap.get("live_price") is not None:
        price_num = live_snap["live_price"]
        price_source = "Yahoo Finance (intradenní / pre-market 5min data)"
        if live_snap.get("live_time_str"):
            price_time_note = f"poslední obchod: {live_snap['live_time_str']}"
        if "Yahoo Finance" not in sources_used:
            sources_used.append("Yahoo Finance (intradenní)")
    elif live_snap.get("fast_price") is not None:
        price_num = live_snap["fast_price"]
        price_source = "Yahoo Finance (fast_info)"
        if "Yahoo Finance" not in sources_used:
            sources_used.append("Yahoo Finance")
    else:
        for field_name in ("preMarketPrice", "postMarketPrice", "currentPrice", "regularMarketPrice", "navPrice", "previousClose"):
            val = yf_info.get(field_name)
            if val is not None:
                try:
                    price_num = float(val)
                    price_source = f"Yahoo Finance ({field_name})"
                    break
                except Exception:
                    pass

    if price_num is None and quote_data.get("price") is not None:
        try:
            price_num = float(quote_data["price"])
            price_source = "FMP Quote"
        except Exception:
            pass

    if price_num is None and tech_dict.get("last_close") is not None:
        price_num = float(tech_dict["last_close"])
        price_source = f"Yahoo Finance denní historie ({tech_dict.get('last_trade_date')})"
        if "Yahoo Finance" not in sources_used:
            sources_used.append("Yahoo Finance historie")

    last_close_num = tech_dict.get("last_close")
    last_close_display = (
        f"{last_close_num:,.2f} {trade_currency} ({tech_dict.get('last_trade_date')})"
        if last_close_num is not None else "HODNOTA_NEEXISTUJE"
    )

    if price_num is None and not yf_info and not quote_data and not av_resp:
        return {
            "ok": False,
            "error": (
                f"Nepodařilo se získat žádná ověřená tržní data pro ticker **{ticker}** "
                f"(Čas pokusu: {timestamp_local}). Protokol FAIL-CLOSED zastavil analýzu, aby nedošlo k domýšlení dat.\n\n"
                f"Technický detail: {' | '.join(error_log) if error_log else 'Ticker nebyl na burze nalezen.'}"
            ),
            "asset_type": asset_type,
            "company_name": company_name,
            "trade_currency": trade_currency,
            "timestamp_local": timestamp_local
        }

    price_display = f"{price_num:,.2f} {trade_currency}" if price_num is not None else "HODNOTA_NEEXISTUJE"
    is_live_different = (
        price_num is not None and last_close_num is not None and abs(price_num - last_close_num) > 0.01
    )

    prev_ref = live_snap.get("fast_prev_close") or tech_dict.get("last_close")
    if is_live_different:
        daily_chg = ((price_num - last_close_num) / last_close_num) * 100
        daily_change_label = f"{daily_chg:+.2f} % (aktuální pohyb oproti poslednímu závěru {tech_dict.get('last_trade_date')})"
        price_clarity_note = (
            f"POZOR NA DVĚ CENY: Aktuální živá/pre-market cena je {price_display} ({price_time_note or price_source}), "
            f"zatímco poslední oficiální závěr burzy (základ pro P/E a technickou analýzu) je {last_close_display}. "
            f"Vždy uveď oba údaje srozumitelně vedle sebe, aby laik nebyl zmatený!"
        )
    elif tech_dict.get("daily_change_pct") is not None:
        daily_chg = tech_dict["daily_change_pct"]
        daily_change_label = f"{daily_chg:+.2f} % (poslední uzavřený obchodní den {tech_dict.get('last_trade_date')})"
        price_clarity_note = f"Aktuální cena se shoduje s posledním oficiálním závěrem ({last_close_display})."
    elif prev_ref and price_num is not None:
        daily_chg = ((price_num - prev_ref) / prev_ref) * 100
        daily_change_label = f"{daily_chg:+.2f} %"
        price_clarity_note = f"Aktuální cena: {price_display}."
    else:
        daily_change_label = "HODNOTA_NEEXISTUJE"
        price_clarity_note = f"Aktuální cena: {price_display}."

    def format_money(val, curr):
        if val is None or val == "HODNOTA_NEEXISTUJE" or val == "":
            return "HODNOTA_NEEXISTUJE"
        try:
            val_float = float(val)
            sign = "-" if val_float < 0 else ""
            abs_val = abs(val_float)
            if abs_val >= 1e12:
                return f"{sign}{abs_val/1e12:.2f} bil. {curr}"
            if abs_val >= 1e9:
                return f"{sign}{abs_val/1e9:.2f} mld. {curr}"
            if abs_val >= 1e6:
                return f"{sign}{abs_val/1e6:.2f} mil. {curr}"
            return f"{sign}{abs_val:,.2f} {curr}"
        except Exception:
            return "HODNOTA_NEEXISTUJE"

    def safe_fmt(v):
        if v is None or v == "HODNOTA_NEEXISTUJE" or v == "" or v == "None":
            return "HODNOTA_NEEXISTUJE"
        try:
            return f"{float(v):.2f}"
        except Exception:
            return "HODNOTA_NEEXISTUJE"

    sources_str = ", ".join(sources_used) if sources_used else "Yahoo Finance"

    # =========================================================================
    # VĚTEV A: ETF / INDEX / KOMODITA / KRYPTO
    # =========================================================================
    if asset_type in ("ETF", "INDEX", "COMMODITY", "CRYPTO"):
        ter_display = "HODNOTA_NEEXISTUJE"
        raw_ter = yf_info.get("netExpenseRatio")
        if raw_ter is not None:
            try:
                ter_val = float(raw_ter)
                ter_display = f"{ter_val:.2f} %" if ter_val > 0.02 else f"{ter_val * 100:.2f} %"
            except Exception:
                pass
        elif yf_info.get("annualReportExpenseRatio") is not None:
            try:
                ter_display = f"{float(yf_info['annualReportExpenseRatio']) * 100:.2f} %"
            except Exception:
                pass

        aum_display = format_money(yf_info.get("totalAssets"), trade_currency if trade_currency != "bodů" else "USD")
        category = yf_info.get("category") or yf_info.get("fundFamily") or "HODNOTA_NEEXISTUJE"
        beta_val = safe_fmt(yf_info.get("beta3Year") or yf_info.get("beta"))
        etf_pe = safe_fmt(yf_info.get("trailingPE"))

        etf_yield = "HODNOTA_NEEXISTUJE"
        if yf_info.get("yield") is not None:
            try:
                yv = float(yf_info["yield"])
                etf_yield = f"{yv * 100:.2f} %" if yv < 0.25 else f"{yv:.2f} %"
            except Exception:
                pass
        elif yf_info.get("trailingAnnualDividendYield") is not None:
            try:
                etf_yield = f"{float(yf_info['trailingAnnualDividendYield']) * 100:.2f} %"
            except Exception:
                pass

        report_text = f"""
[AUDIT-GRADE TRŽNÍ DATA | TYP: {asset_type}]
Ticker: {ticker}
Název: {company_name}
Stav trhu: {market_state_cz}
Zdroje dat: {sources_str}
Zdroj ceny: {price_source} {f'({price_time_note})' if price_time_note else ''}
Čas stažení dat: {timestamp_local}
{price_clarity_note}

KLÍČOVÉ PARAMETRY AKTIVA:
- Aktuální hodnota / živá cena: {price_display}
- Poslední oficiální zavírací cena: {last_close_display}
- Změna: {daily_change_label}
- 52týdenní rozmezí: {safe_fmt(tech_dict.get('low_52w'))} – {safe_fmt(tech_dict.get('high_52w'))} {trade_currency}
- Výkonnost od začátku roku (YTD): {f"{tech_dict['ytd_pct']:+.2f} %" if tech_dict.get('ytd_pct') is not None else 'HODNOTA_NEEXISTUJE'}
- Kategorie / Správce: {category}
- Celkový objem majetku fondu (AUM): {aum_display}
- Roční nákladovost fondu (TER): {ter_display}
- Dividendový / distribuční výnos: {etf_yield}
- Průměrné P/E koše (je-li dostupné): {etf_pe}
- Beta (citlivost na výkyvy trhu): {beta_val}
"""
        return {
            "ok": True,
            "error": "",
            "asset_type": asset_type,
            "company_name": company_name,
            "trade_currency": trade_currency,
            "price_display": price_display,
            "last_close_display": last_close_display,
            "daily_change_display": daily_change_label,
            "market_state_cz": market_state_cz,
            "price_source": price_source,
            "price_time_note": price_time_note,
            "sources_used": sources_used,
            "timestamp_local": timestamp_local,
            "report_text": report_text
        }

    # =========================================================================
    # VĚTEV B: JEDNOTLIVÁ AKCIE (EQUITY) – AUDIT-GRADE FUNDAMENTY A DETEKTOR ANOMÁLIÍ
    # =========================================================================
    def get_best_with_source(yf_key, fmp_q_key=None, av_key=None, m_key=None):
        if yf_info and yf_key and yf_info.get(yf_key) is not None:
            return yf_info.get(yf_key), "Yahoo Finance"
        if quote_data and fmp_q_key and quote_data.get(fmp_q_key) is not None:
            return quote_data.get(fmp_q_key), "FMP"
        if m_key and metrics_data and metrics_data.get(m_key) is not None:
            return metrics_data.get(m_key), "FMP"
        if av_resp and av_key and av_resp.get(av_key) not in (None, "None", ""):
            return av_resp.get(av_key), "Alpha Vantage"
        return "HODNOTA_NEEXISTUJE", "Nedostupné"

    pe_trailing, pe_src = get_best_with_source("trailingPE", "pe", "PERatio")
    pe_forward, pe_fwd_src = get_best_with_source("forwardPE")
    eps_ttm, eps_src = get_best_with_source("trailingEps", "eps", "EPS")
    bvps, bvps_src = get_best_with_source("bookValue", None, "BookValue")
    pb, pb_src = get_best_with_source("priceToBook", None, "PriceToBookRatio", "priceToBookValueRatioTTM")
    debt, debt_src = get_best_with_source("totalDebt", None, None, "totalDebtTTM")
    cash, cash_src = get_best_with_source("totalCash", None, None, "cashAndCashEquivalentsTTM")
    current_ratio, cr_src = get_best_with_source("currentRatio", None, None, "currentRatioTTM")
    fcf, fcf_src = get_best_with_source("freeCashflow")
    debt_to_equity_raw, dte_src = get_best_with_source("debtToEquity", None, None, "debtToEquityTTM")
    country = yf_info.get("country") or "Neznámá"
    sector = yf_info.get("sector") or "HODNOTA_NEEXISTUJE"

    # Křížová kontrola P/E = Oficiální závěr / EPS TTM (řeší rozpor pre-market vs. oficiální závěr)
    pe_audit_note = "Ověření P/E z EPS nebylo možné (chybí kladné EPS nebo se liší měna účetnictví)."
    ref_price_for_pe = last_close_num if last_close_num is not None else price_num
    try:
        if ref_price_for_pe is not None and eps_ttm != "HODNOTA_NEEXISTUJE" and trade_currency == fin_currency:
            eps_f = float(eps_ttm)
            if eps_f > 0:
                pe_calc = ref_price_for_pe / eps_f
                live_pe_extra = f" (při živé/pre-market ceně {price_num:.2f} by P/E činilo {price_num / eps_f:.2f})" if is_live_different else ""
                if pe_trailing != "HODNOTA_NEEXISTUJE":
                    pe_api = float(pe_trailing)
                    diff_pct = abs(pe_calc - pe_api) / pe_api * 100 if pe_api else 0
                    if diff_pct > 2.0:
                        pe_audit_note = (
                            f"⚠️ ROZPOR P/E (>2 %): Zdroj {pe_src} uvádí {pe_api:.2f}, "
                            f"přímý přepočet Závěr ({ref_price_for_pe:.2f}) / EPS TTM ({eps_f:.2f}) dává {pe_calc:.2f}{live_pe_extra}."
                        )
                    else:
                        pe_audit_note = f"✅ Křížově ověřeno: Oficiální závěr ({ref_price_for_pe:.2f}) / EPS TTM ({eps_f:.2f}) = {pe_calc:.2f} (shoda se zdrojem {pe_src}){live_pe_extra}."
                else:
                    pe_trailing = pe_calc
                    pe_src = "Vypočteno v Pythonu (Závěr / EPS TTM)"
                    pe_audit_note = f"✅ Dopočteno přímo v Pythonu: Oficiální závěr ({ref_price_for_pe:.2f}) / EPS TTM ({eps_f:.2f}) = {pe_calc:.2f}{live_pe_extra}."
    except Exception:
        pass

    # Normalizace Debt-to-Equity
    dte_display = "HODNOTA_NEEXISTUJE"
    dte_ratio = None
    if debt_to_equity_raw != "HODNOTA_NEEXISTUJE":
        try:
            dte_val = float(debt_to_equity_raw)
            if dte_src == "Yahoo Finance":
                dte_ratio = dte_val / 100.0
                dte_pct = dte_val
            else:
                dte_ratio = dte_val
                dte_pct = dte_val * 100.0
            dte_display = f"{dte_ratio:.2f} ({dte_pct:.2f} %) [Zdroj: {dte_src}]"
        except Exception:
            pass

    roe_num = None
    roe = "HODNOTA_NEEXISTUJE"
    if yf_info.get("returnOnEquity") is not None:
        roe_num = float(yf_info["returnOnEquity"]) * 100
        roe = f"{roe_num:.2f} % [Zdroj: Yahoo Finance]"
    elif metrics_data.get("roeTTM") is not None:
        roe_num = float(metrics_data["roeTTM"]) * 100
        roe = f"{roe_num:.2f} % [Zdroj: FMP]"

    margin_num = None
    profit_margin = "HODNOTA_NEEXISTUJE"
    if yf_info.get("profitMargins") is not None:
        margin_num = float(yf_info["profitMargins"]) * 100
        profit_margin = f"{margin_num:.2f} % [Zdroj: Yahoo Finance]"
    elif metrics_data.get("netProfitMarginTTM") is not None:
        margin_num = float(metrics_data["netProfitMarginTTM"]) * 100
        profit_margin = f"{margin_num:.2f} % [Zdroj: FMP]"

    div_yield_num = None
    dividend_yield = "HODNOTA_NEEXISTUJE"
    try:
        div_rate = yf_info.get("dividendRate")
        if div_rate is not None and ref_price_for_pe and ref_price_for_pe > 0:
            dy = (float(div_rate) / ref_price_for_pe) * 100
            if 0 <= dy <= 25:
                div_yield_num = dy
                dividend_yield = f"{dy:.2f} % (roční dividenda {float(div_rate):.2f} {trade_currency} / akcii)"
        if dividend_yield == "HODNOTA_NEEXISTUJE" and yf_info.get("trailingAnnualDividendYield") is not None:
            dy = float(yf_info["trailingAnnualDividendYield"]) * 100
            if 0 <= dy <= 25:
                div_yield_num = dy
                dividend_yield = f"{dy:.2f} % [Zdroj: Yahoo Finance]"
        if dividend_yield == "HODNOTA_NEEXISTUJE" and metrics_data.get("dividendYieldPercentageTTM") is not None:
            dy = float(metrics_data["dividendYieldPercentageTTM"])
            div_yield_num = dy
            dividend_yield = f"{dy:.2f} % [Zdroj: FMP]"
        if dividend_yield == "HODNOTA_NEEXISTUJE" and yf_info.get("dividendYield") is not None:
            raw_dy = float(yf_info["dividendYield"])
            if 0 <= raw_dy <= 25:
                div_yield_num = raw_dy
                dividend_yield = f"{raw_dy:.2f} % [Zdroj: Yahoo Finance]"
    except Exception:
        pass

    net_debt_display = "HODNOTA_NEEXISTUJE"
    net_debt_val = None
    if debt != "HODNOTA_NEEXISTUJE" and cash != "HODNOTA_NEEXISTUJE":
        try:
            net_debt_val = float(debt) - float(cash)
            net_debt_display = format_money(net_debt_val, fin_currency)
        except Exception:
            pass

    intrinsic_limit_display = "HODNOTA_NEEXISTUJE (vyžaduje kladné EPS i účetní hodnotu na akcii)"
    try:
        if eps_ttm != "HODNOTA_NEEXISTUJE" and bvps != "HODNOTA_NEEXISTUJE":
            eps_f = float(eps_ttm)
            bvps_f = float(bvps)
            if eps_f > 0 and bvps_f > 0:
                intrinsic_price = math.sqrt(22.5 * eps_f * bvps_f)
                intrinsic_limit_display = f"{intrinsic_price:,.2f} {fin_currency} (výpočet √(22,5 × EPS {eps_f:.2f} × BVPS {bvps_f:.2f}))"
    except Exception:
        pass

    # HODNOTOVÝ TEST MINBOTA (5 PILÍŘŮ BEZPEČNOSTI)
    score = 0
    score_eval = []

    pe_float = None
    try:
        pe_float = float(pe_trailing)
        if 0 < pe_float <= 15:
            score += 1
            score_eval.append(f"- ✅ P/E za posledních 12 měsíců (Trailing P/E) je {pe_float:.2f} (pod konzervativním limitem 15)")
        elif pe_float <= 0:
            score_eval.append(f"- ❌ P/E za posledních 12 měsíců (Trailing P/E) je {pe_float:.2f} (firma je aktuálně ve ztrátě)")
        else:
            score_eval.append(f"- ❌ P/E za posledních 12 měsíců (Trailing P/E) je {pe_float:.2f} (nad konzervativním limitem 15)")
    except Exception:
        score_eval.append("- ❌ P/E za posledních 12 měsíců (Trailing P/E) chybí")

    pe_fwd_float = None
    try:
        pe_fwd_float = float(pe_forward)
    except Exception:
        pass

    pb_float = None
    try:
        pb_float = float(pb)
        if 0 < pb_float <= 1.5:
            score += 1
            score_eval.append(f"- ✅ Poměr ceny k účetní hodnotě (P/B) je {pb_float:.2f} (pod limitem 1,5)")
        else:
            score_eval.append(f"- ❌ Poměr ceny k účetní hodnotě (P/B) je {pb_float:.2f} (nad limitem 1,5)")
    except Exception:
        score_eval.append("- ❌ Poměr ceny k účetní hodnotě (P/B) chybí")

    try:
        if pe_float is not None and pb_float is not None:
            val_multiple = pe_float * pb_float
            if 0 < val_multiple <= 22.5 and pe_float > 0:
                score += 1
                score_eval.append(f"- ✅ Hodnotový násobek (P/E × P/B) je {val_multiple:.2f} (v limitu do 22,5)")
            else:
                score_eval.append(f"- ❌ Hodnotový násobek (P/E × P/B) je {val_multiple:.2f} (překračuje konzervativní limit 22,5)")
        else:
            score_eval.append("- ❌ Hodnotový násobek (P/E × P/B) nelze spočítat (chybí P/E nebo P/B)")
    except Exception:
        score_eval.append("- ❌ Hodnotový násobek (P/E × P/B) nelze spočítat")

    try:
        cr_float = float(current_ratio)
        if cr_float >= 2.0:
            score += 1
            score_eval.append(f"- ✅ Běžná likvidita (Current Ratio) je {cr_float:.2f} (nad bezpečným limitem 2,0)")
        else:
            score_eval.append(f"- ❌ Běžná likvidita (Current Ratio) je {cr_float:.2f} (pod konzervativním limitem 2,0)")
    except Exception:
        score_eval.append("- ❌ Běžná likvidita (Current Ratio) chybí")

    if net_debt_val is not None:
        if net_debt_val < 0:
            score += 1
            score_eval.append(f"- ✅ Hotovost převyšuje celkový dluh (čistý dluh je záporný: {net_debt_display})")
        else:
            score_eval.append(f"- ❌ Celkový dluh převyšuje hotovost (čistý dluh činí {net_debt_display})")
    else:
        score_eval.append("- ❌ Nelze porovnat dluh a hotovost (chybí data)")

    # DETERMINISTICKÝ DETEKTOR FINANČNÍCH ANOMÁLIÍ A PASTÍ (MAKLÉŘSKÁ KONTROLA)
    anomaly_warnings = []
    if roe_num is not None and roe_num > 50:
        anomaly_warnings.append(
            f"- ⚠️ Extrémně vysoké ROE ({roe_num:.2f} %): Takto vysoké číslo často nevzniká jen zázračnou efektivitou, "
            f"ale masivními zpětnými odkupy akcií nebo vyšším dluhem, které uměle zmenšují vlastní kapitál v účetnictví."
        )
    if div_yield_num is not None and div_yield_num >= 5.0 and (margin_num is not None and margin_num < 5.0):
        anomaly_warnings.append(
            f"- ⚠️ Riziko „dividendové pasti“: Dividendový výnos {div_yield_num:.2f} % je velmi vysoký, ale čistá zisková marže "
            f"je jen {margin_num:.2f} %. Pokud se zisky rychle nezlepší, firma nemusí takto vysokou dividendu udržet a může ji seškrtat."
        )
    if pe_float is not None and pe_fwd_float is not None and pe_float > 0 and pe_fwd_float > 0:
        rel_gap = abs(pe_float - pe_fwd_float) / pe_float * 100
        if rel_gap >= 35.0:
            direction = "prudkým zlepšením zisků (nebo odezněním jednorázových odpisů z minulého roku)" if pe_fwd_float < pe_float else "výrazným zpomalením zisků"
            anomaly_warnings.append(
                f"- ⚠️ Obrovský rozptyl mezi minulým P/E ({pe_float:.2f}) a očekávaným P/E ({pe_fwd_float:.2f}): "
                f"Analytici počítají s {direction}. Pro investora je klíčové ověřit, zda jsou tyto odhady realistické."
            )
    if pb_float is not None and 0 < pb_float < 1.0:
        anomaly_warnings.append(
            f"- ⚠️ Akcie pod účetní hodnotou (P/B {pb_float:.2f}): Trh firmu oceňuje levněji než její čistý účetní majetek. "
            f"Může jít o výraznou slevu, ale také o varování před hlubšími strukturálními problémy (tzv. hodnotová past)."
        )
    if pe_float is not None and pe_float <= 0:
        anomaly_warnings.append(
            f"- ⚠️ Firma je aktuálně ve ztrátě (záporné P/E {pe_float:.2f}): Nelze ji hodnotit klasickým násobkem zisku, zásadní je sledovat hotovost a cash flow."
        )

    anomalies_block = "\n".join(anomaly_warnings) if anomaly_warnings else "- ✅ Nebyly detekovány žádné extrémní účetní ani dividendové anomálie."

    # DYNAMICKÝ KONTEXT K 5BODOVÉMU TESTU (Konec nesmyslné věty o "růstové firmě" u cyklických firem)
    if score >= 4:
        score_context_hint = (
            "Firma prošla přísným hodnotovým testem velmi dobře – splňuje konzervativní nároky na cenu i finanční polštář."
        )
    elif (pe_float is not None and pe_float > 22) and (margin_num is not None and margin_num >= 15):
        score_context_hint = (
            "Jde o vysoce ziskovou, trhem ceněnou růstovou/kvalitní firmu. Takové společnosti v přísném konzervativním testu "
            "často získávají 0–1 bod, protože investoři platí prémii za jejich značku a budoucí růst, nikoliv za levný účetní majetek."
        )
    elif (pb_float is not None and pb_float <= 1.5) or (pe_fwd_float is not None and 0 < pe_fwd_float <= 10):
        score_context_hint = (
            "Jde o cyklickou nebo hodnotovou firmu, kterou trh oceňuje s velkou slevou kvůli slabším ziskům či vyššímu zadlužení. "
            "V testu boduje na nízkém ocenění, ale ztrácí body na finanční bezpečnosti rozvahy (dluh a likvidita)."
        )
    else:
        score_context_hint = (
            "Nízké skóre v tomto přísném testu upozorňuje na kombinaci vyššího ocenění nebo menšího finančního polštáře v rozvaze – "
            "investor musí pečlivě zvážit, zda riziko vyvažuje kvalita byznysu."
        )

    score_text = "\n".join(score_eval)
    currency_note = (
        f"Poznámka k měnám: Akcie se obchoduje v {trade_currency}, účetní výkazy firma reportuje v {fin_currency}."
        if trade_currency != fin_currency else f"Měna obchodování i výkazů: {trade_currency}."
    )
    is_us_company = "united states" in country.lower() or country.upper() in ("US", "USA")

    report_text = f"""
[AUDIT-GRADE FUNDAMENTÁLNÍ DATA | TYP: EQUITY (AKCIE)]
Ticker: {ticker}
Název společnosti: {company_name}
Země sídla: {country} ({'Americká firma – platí SEC 10-K' if is_us_company else 'Zahraniční firma mimo USA – lokální výroční zprávy'})
Sektor: {sector}
Stav trhu: {market_state_cz}
Zdroje dat: {sources_str}
Zdroj ceny: {price_source} {f'({price_time_note})' if price_time_note else ''}
Čas stažení dat: {timestamp_local}
{currency_note}
{price_clarity_note}

ZÁKLADNÍ OCENĚNÍ A RENTABILITA:
- Aktuální živá / pre-market cena akcie: {price_display}
- Poslední oficiální zavírací cena (základ pro P/E): {last_close_display}
- Změna: {daily_change_label}
- P/E za posledních 12 měsíců (Trailing P/E): {safe_fmt(pe_trailing)} [Zdroj: {pe_src}]
- Očekávané P/E pro příští rok (Forward P/E): {safe_fmt(pe_forward)} [Zdroj: {pe_fwd_src}]
- Zisk na akcii za 12 měsíců (EPS TTM): {safe_fmt(eps_ttm)} {fin_currency} [Zdroj: {eps_src}]
- Auditní kontrola P/E: {pe_audit_note}
- Poměr ceny k účetní hodnotě (P/B Ratio): {safe_fmt(pb)} [Zdroj: {pb_src}]
- Konzervativní vnitřní cenová hranice: {intrinsic_limit_display}
- Návratnost vlastního kapitálu (ROE): {roe}
- Čistá zisková marže: {profit_margin}
- Dividendový výnos: {dividend_yield}

AUDITNÍ UPOZORNĚNÍ NA ANOMÁLIE A RIZIKA (SPOČÍTÁNO V PYTHONU):
{anomalies_block}

ROZVAHA A HOTOVOST (v měně výkazů {fin_currency}):
- Hotovost a ekvivalenty: {format_money(cash, fin_currency)} [Zdroj: {cash_src}]
- Celkový dluh: {format_money(debt, fin_currency)} [Zdroj: {debt_src}]
- Čistý dluh (Dluh minus Hotovost): {net_debt_display}
- Běžná likvidita (Current Ratio): {safe_fmt(current_ratio)} [Zdroj: {cr_src}]
- Poměr dluhu k vlastnímu kapitálu (Debt-to-Equity): {dte_display}
- Volné cash flow (FCF): {format_money(fcf, fin_currency)} [Zdroj: {fcf_src}]

TVRDÁ FAKTA – HODNOTOVÝ TEST MINBOTA (5 PILÍŘŮ BEZPEČNOSTI): {score}/5
{score_text}
KONTEXT K HODNOTOVÉMU TESTU (DETERMINISTICKÝ): {score_context_hint}
"""
    return {
        "ok": True,
        "error": "",
        "asset_type": asset_type,
        "company_name": company_name,
        "trade_currency": trade_currency,
        "price_display": price_display,
        "last_close_display": last_close_display,
        "daily_change_display": daily_change_label,
        "market_state_cz": market_state_cz,
        "price_source": price_source,
        "price_time_note": price_time_note,
        "sources_used": sources_used,
        "timestamp_local": timestamp_local,
        "report_text": report_text
    }

# --- 4.6 DOTAZ DO KNIHOVNY PINECONE (S KONTROLOU RELEVANCE) ---
def query_pinecone_context(search_query, top_k=6):
    try:
        results = index.query(vector=model.encode(search_query).tolist(), top_k=top_k, include_metadata=True)
        matches = results.get("matches", [])
        relevant_chunks = []
        for r in matches:
            score = r.get("score", 0)
            meta = r.get("metadata", {})
            if "text" in meta and score >= 0.35:
                relevant_chunks.append(f"\n[Knihovna Pinecone | Soubor: {meta.get('source', 'neznámý')} | Shoda: {score:.2f}]: {meta['text']}\n")
        if relevant_chunks:
            return "".join(relevant_chunks)
        return "V lokální knihovně Pinecone nebyl pro tento konkrétní dotaz nalezen dostatečně relevantní dokument."
    except Exception as e:
        return f"Chyba při čtení knihovny Pinecone: {str(e)}"

# --- 5. FUNKCE PRO UČENÍ (PDF) ---
def index_documents():
    data_dir = "data"
    if not os.path.exists(data_dir):
        st.info("Složka 'data' zatím neexistuje.")
        return
    files = [f for f in os.listdir(data_dir) if f.endswith(".pdf")]
    if not files:
        st.info("Ve složce 'data' nejsou žádné PDF soubory.")
        return

    status = st.status("MInBot studuje hloubkové zprávy...")
    for filename in files:
        try:
            reader = PdfReader(os.path.join(data_dir, filename))
            text = "".join([page.extract_text() + " " for page in reader.pages if page.extract_text()])
            chunks = [text[i:i+800] for i in range(0, len(text), 600)]
            for i, chunk in enumerate(chunks):
                index.upsert(vectors=[{"id": f"{filename}_{i}", "values": model.encode(chunk).tolist(), "metadata": {"text": chunk, "source": filename}}])
        except Exception:
            pass
    status.update(label="✅ Studium dokončeno!", state="complete")

with st.sidebar:
    st.header("🧠 Správa znalostí")
    if st.button("Naučit se nové dokumenty"):
        index_documents()
    st.divider()
    st.caption(f"🛡️ Audit-Grade režim aktivní (FAIL-CLOSED)\n\nČas: {format_prague_time()}")

# --- 6. CHAT A LOGIKA ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    if msg.get("hidden"):
        continue
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chart_data") and msg["chart_data"][0]:
            analyze_and_plot(*msg["chart_data"])

if prompt := st.chat_input("Zeptej se mě na akcie, ETF, indexy (S&P 500), komodity, portfolio nebo spoření..."):
    st.session_state.messages.append({"role": "user", "content": prompt, "hidden": False})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        now_local = datetime.now(PRAGUE_TZ)
        today_str = now_local.strftime("%Y-%m-%d")
        one_year_ago_str = (now_local - timedelta(days=365)).strftime("%Y-%m-%d")

        # MOZEK 1: INTELIGENTNÍ DISPEČER V STRICT JSON REŽIMU
        system_prompt_router = f"""
        Jsi přesný burzovní a finanční dispečer. Dnešní datum je {today_str}.
        Vrať VÝHRADNĚ validní JSON objekt s klíči "route" a "ticker":
        {{"route": "PRICE" | "FETCH" | "PORTFOLIO" | "GENERAL", "ticker": "SYMBOL nebo null"}}

        SLOVNÍK ČASTÝCH TICKERŮ (Yahoo Finance formát):
        - S&P 500 (index) = ^GSPC | SPY (ETF na S&P 500) = SPY
        - Nasdaq 100 = ^NDX | Nasdaq Composite = ^IXIC
        - Dow Jones = ^DJI | DAX (Německo) = ^GDAXI | Euro Stoxx 50 = ^STOXX50E | Index PX (Praha) = ^PX
        - Zlato = GC=F | Stříbro = SI=F | Ropa WTI = CL=F | Ropa Brent = BZ=F | Bitcoin = BTC-USD
        - České akcie: ČEZ = CEZ.PR | Komerční banka = KOMB.PR | Moneta = MONET.PR | Colt CZ = CZG.PR
        - Volkswagen = VOW3.DE | Apple = AAPL | Nvidia = NVDA | Microsoft = MSFT

        PRAVIDLA PRO POLE "route":
        1. "PRICE" -> POUZE pokud se uživatel ptá jednoduše jen na aktuální cenu, kurz nebo hodnotu konkrétního aktiva (např. "Jaká je aktuální cena SPY?", "Kolik stojí Apple?"). Do "ticker" dej burzovní symbol.
        2. "FETCH" -> Pokud chce uživatel analýzu, výhled, graf, zhodnocení, rizika nebo "jak to vypadá s..." konkrétní akcií, ETF, indexem (např. "S&P 500" -> ticker "^GSPC") nebo komoditou. Do "ticker" dej burzovní symbol.
        3. "PORTFOLIO" -> Pokud se uživatel ptá na své vlastní portfolio, držené pozice nebo sledované akcie z Google Sheets. Do "ticker" dej null.
        4. "GENERAL" -> Pokud se uživatel ptá na obecné finanční produkty bez burzovního tickeru (stavební spoření, penzijko, české nemovitosti, hypotéky, obecné finanční principy). Do "ticker" dej null.
        """

        try:
            messages_router = [{"role": "system", "content": system_prompt_router}]
            for m in st.session_state.messages[-6:]:
                if not m.get("hidden"):
                    content_preview = m["content"][:300] if m["role"] == "assistant" else m["content"]
                    messages_router.append({"role": m["role"], "content": content_preview})

            response_router = client.chat.completions.create(
                model="gpt-4o",
                messages=messages_router,
                temperature=0,
                response_format={"type": "json_object"}
            )
            raw_answer = (response_router.choices[0].message.content or "").strip()

            route = "GENERAL"
            fund_ticker = None
            try:
                parsed_route = json.loads(raw_answer)
                route = str(parsed_route.get("route", "GENERAL")).strip().upper()
                raw_t = parsed_route.get("ticker")
                if raw_t and str(raw_t).lower() not in ("null", "none", ""):
                    fund_ticker = str(raw_t).strip().upper()
            except Exception:
                fb_match = re.search(r"\[?\s*(PRICE|FETCH)\s*:\s*([A-Za-z0-9\.\-=\^]+)\s*\]?", raw_answer, re.IGNORECASE)
                if fb_match:
                    route = fb_match.group(1).upper()
                    fund_ticker = fb_match.group(2).strip().upper()
                elif "PORTFOLIO" in raw_answer.upper():
                    route = "PORTFOLIO"
                else:
                    route = "GENERAL"

            # =================================================================
            # KOLEJ 1: RYCHLÝ DOTAZ POUZE NA CENU (route == "PRICE")
            # =================================================================
            if route == "PRICE" and fund_ticker:
                with st.spinner(f"Ověřuji nejčerstvější cenu pro {fund_ticker}..."):
                    live_snap = get_live_price_snapshot(fund_ticker)
                    tech_dict = get_technical_data(fund_ticker)
                    mdata = fetch_market_data(fund_ticker, tech_dict, live_snap)

                    if not mdata["ok"]:
                        st.error(f"⛔ {mdata['error']}")
                        st.session_state.messages.append({"role": "assistant", "content": f"⛔ {mdata['error']}", "hidden": False})
                    else:
                        low_52 = f"{tech_dict['low_52w']:,.2f}" if tech_dict.get("low_52w") is not None else "nedostupné"
                        high_52 = f"{tech_dict['high_52w']:,.2f}" if tech_dict.get("high_52w") is not None else "nedostupné"
                        time_detail = f" ({mdata['price_time_note']})" if mdata.get("price_time_note") else ""

                        quick_reply = (
                            f"**{mdata['company_name']} (`{fund_ticker}`)**\n\n"
                            f"- **Aktuální cena / hodnota:** **{mdata['price_display']}**\n"
                            f"- **Poslední oficiální závěr:** {mdata['last_close_display']}\n"
                            f"- **Změna:** {mdata['daily_change_display']}\n"
                            f"- **52týdenní rozmezí (min – max):** {low_52} – {high_52} {mdata['trade_currency']}\n"
                            f"- **Stav trhu:** {mdata['market_state_cz']}\n\n"
                            f"*Zdroj: {mdata['price_source']}{time_detail} | Staženo: {mdata['timestamp_local']}*"
                        )
                        st.markdown(quick_reply)
                        st.session_state.messages.append({"role": "assistant", "content": quick_reply, "hidden": False})

            # =================================================================
            # KOLEJ 2: KOMPLEXNÍ ANALÝZA AKTIVA (route == "FETCH")
            # =================================================================
            elif route == "FETCH" and fund_ticker:
                with st.spinner(f"Skenuji ověřená tržní data, techniku a zprávy pro {fund_ticker}..."):
                    live_snap = get_live_price_snapshot(fund_ticker)
                    tech_dict = get_technical_data(fund_ticker)
                    mdata = fetch_market_data(fund_ticker, tech_dict, live_snap)

                    if not mdata["ok"]:
                        st.error(f"⛔ {mdata['error']}")
                        st.session_state.messages.append({"role": "assistant", "content": f"⛔ {mdata['error']}", "hidden": False})
                    else:
                        company_name = mdata["company_name"]
                        asset_type = mdata["asset_type"]
                        context_books = query_pinecone_context(f"{fund_ticker} {company_name} {prompt}")
                        trusted_news_data = get_trusted_news(fund_ticker, company_name)
                        social_macro_data = get_social_macro_news(company_name, lang="en")
                        transcript_data = get_fmp_transcript(fund_ticker) if asset_type == "EQUITY" else "U ETF/indexů/komodit se firemní hovory s managementem nehodnotí."

                        if asset_type == "EQUITY":
                            system_prompt_analyst = f"""
                            Jsi MInBot – nekompromisní, 100% pravdivý investiční analytik na úrovni makléřské zkoušky, který vysvětluje složitý svět financí srozumitelně pro běžného dlouhodobého investora („laik pro laiky“).
                            DNEŠNÍ DATUM: {today_str} | DATUM PŘESNĚ PŘED 1 ROKEM: {one_year_ago_str}
                            ZNALOSTI Z KNIHOVNY (Pinecone): {context_books}
                            PORTFOLIO UŽIVATELE (Google Sheets): {portfolio_context}

                            TVÁ NEJTVRDŠÍ PRAVIDLA (AUDIT-GRADE & LAIK PRO LAIKY):
                            1. NULOVÉ HALUCINACE: Pracuj VÝHRADNĚ s čísly z dodaných dat. Kde je HODNOTA_NEEXISTUJE, upřímně uveď, že údaj není dostupný. Nikdy nevymýšlej žádná aktiva v portfoliu uživatele (zmiňuj jen tickery, které reálně vidíš v Google Sheets).
                            2. DVĚ CENY BEZ ZMATKU: Pokud se živá/pre-market cena liší od posledního oficiálního závěru, VŽDY vypiš obě hodnoty jasně vedle sebe a uveď, že P/E i technická analýza vychází z oficiálního závěru.
                            3. POVINNÉ AUDITNÍ PRVKY: V sekci Ocenění VŽDY uveď řádek **Auditní kontrola P/E** a vypiš všechna **Auditní upozornění na anomálie** dodaná Pythonem (nikdy je nevynechávej!).
                            4. PŘESNÁ TECHNIKA Z PYTHONU: Doslova respektuj **Deterministický verdikt trendu (SMA)** a pásmo **RSI 14** spočítané Pythonem. NIKDY neoznačuj RSI nad 30 za „přeprodané“!
                            5. ŽÁDNÉ LŽI O ZPRÁVÁCH: Pokud vidíš [NEWS_SOURCE_ERROR] nebo [MACRO_SOURCE_ERROR], otevřeně přiznej výpadek zdroje zpráv.
                            6. VŽDY MLUV ZA SEBE (MINBOT): Nikdy nepoužívej jméno „Benjamin Graham“ v textu ani v nadpisech.
                            7. KONKRÉTNÍ MAKRO ASOCIACE: V sekci Makroekonomika je ZAKÁZÁNO napsat jen jednu obecnou větu. Propoj konkrétní události z dodaných zpráv (např. cla, nové továrny, čipy, sazby Fedu, regulace) v jasném řetězci *Událost → Dopad na náklady/tržby firmy → Dopad pro investora*.
                            8. PŘESNÉ DATUM GRAFŮ: Pro graf za poslední rok vlož přesně [[GRAF: {fund_ticker} | {one_year_ago_str} | {today_str}]]. Vlož maximálně JEDNU značku GRAF.
                            9. KONTROLA 10-K / PINECONE: Použij POUZE úryvky z Pinecone, které prokazatelně patří firmě {company_name} ({fund_ticker}).

                            ŠABLONA ODPOVĚDI (JEDNOTLIVÁ AKCIE):
                            > **Auditní hlavička:** `{fund_ticker}` ({company_name}) | Typ: Akcie | Stav trhu: {mdata['market_state_cz']} | Zdroje: {', '.join(mdata['sources_used'])} | Staženo: {mdata['timestamp_local']}

                            ### Rychlé shrnutí pro člověka (na 30 vteřin)
                            [3–4 srozumitelné věty v čisté češtině bez žargonu: co firma dělá, aktuální cena (s rozlišením pre-market vs. závěr, pokud se liší), jestli je dnes levná/drahá a hlavní riziko.]

                            ### Základní ocenění a rentabilita
                            [Vypiš tvrdá data z dodaného balíčku do přehledných odrážek včetně obou cen (pokud se liší), Trailing vs. Forward P/E, EPS TTM, **Auditní kontroly P/E** a zdroje dat. Hned pod odrážky vypiš **Auditní upozornění na anomálie** z Pythonu a stručně vysvětli laikovi, co z těchto čísel plyne.]

                            ### Rozvaha, dluh a hotovost
                            [Vypiš data do odrážek (včetně normalizovaného Debt-to-Equity a FCF). Pod odrážky přidej lidské vysvětlení finančního zdraví firmy.]

                            ### Technická analýza a trend ceny
                            [Vypiš oficiální závěr, 52týdenní rozmezí, YTD, SMA 50, SMA 200, přesný verdikt trendu, RSI 14 s přesným pásmem a MACD Histogram do odrážek. Přelož laikovi, jestli trh akcii tlačí nahoru, nebo dolů.]

                            ### Hodnotový test MInBota (5 pilířů bezpečnosti)
                            [Uveď skóre X/5 a doslova opiš VŠECH 5 ODRÁŽEK z dat. Pod ně napiš vysvětlení vycházející z **KONTEXTU K HODNOTOVÉMU TESTU** dodaného Pythonem (nepřekrucuj typ firmy!).]

                            [ZVOL PŘESNĚ JEDEN NADPIS DLE ZEMĚ SÍDLA: ### Výroční zpráva 10-K a hovory s vedením NEBO ### Lokální výroční zprávy a hovory s vedením]
                            [Shrň pouze skutečně dostupné informace z Pinecone k této firmě a z přepisu hovoru. Pokud dokument chybí, řekni to na rovinu.]

                            ### Aktuální dění a zprávy z trhu
                            [Zanalyzuj dodané zprávy a ke každé uveď datum a zdroj/vydavatele.]

                            ### Makroekonomika a globální souvislosti
                            [Napiš 2–3 konkrétní souvislosti propojující dodané zprávy a makro radar s byznys modelem firmy (cla, úrokové sazby, dodavatelské řetězce, regulace). Sem vlož značku GRAF, pokud je relevantní nebo vyžádaná.]

                            ### Syntéza a vhodnost pro dlouhodobého investora
                            [Propoj fundamenty, anomálie, techniku a zprávy. Urči Profil investora, Horizont a Roli v dlouhodobém portfoliu (zmiňuj jen reálné pozice z Google Sheets, pokud jsou relevantní).]
                            """
                        else:
                            system_prompt_analyst = f"""
                            Jsi MInBot – nekompromisní, 100% pravdivý investiční analytik na úrovni makléřské zkoušky, který vysvětluje svět trhů srozumitelně pro běžného dlouhodobého investora („laik pro laiky“).
                            DNEŠNÍ DATUM: {today_str} | DATUM PŘESNĚ PŘED 1 ROKEM: {one_year_ago_str}
                            PORTFOLIO UŽIVATELE (Google Sheets): {portfolio_context}

                            DŮLEŽITÉ: Analyzuješ aktivum typu **{asset_type}** (`{fund_ticker}` – {company_name}). Toto NENÍ jednotlivá firma – nepoužívej firemní dluh, P/B ani 5bodové firemní skóre.

                            TVÁ NEJTVRDŠÍ PRAVIDLA:
                            1. NULOVÉ HALUCINACE: Používej VÝHRADNĚ dodaná čísla. Kde je HODNOTA_NEEXISTUJE, nic nevymýšlej. U portfolia uživatele jmenuj POUZE aktiva, která reálně vidíš v Google Sheets (nikdy si nevymýšlej krypto ani jiné položky!).
                            2. PŘESNÁ TECHNIKA Z PYTHONU: Doslova respektuj **Deterministický verdikt trendu (SMA)** (včetně varování, pokud cena spadla pod SMA 200!) a přesné pásmo **RSI 14**. NIKDY neoznačuj RSI nad 30 za „přeprodané“!
                            3. ŽÁDNÉ LŽI O ZPRÁVÁCH: Pokud vidíš [NEWS_SOURCE_ERROR] nebo [MACRO_SOURCE_ERROR], upřímně uveď výpadek zdroje.
                            4. KONKRÉTNÍ MAKRO ASOCIACE: V sekci Makroekonomika propoj konkrétní témata z dodaných zpráv (Fed, inflace, zisky firem, cla, geopolitika) s dopadem na tento trh (minimálně 2–3 konkrétní věty).
                            5. PŘESNÉ DATUM GRAFŮ: Pro graf za poslední rok použij přesně [[GRAF: {fund_ticker} | {one_year_ago_str} | {today_str}]]. Vlož maximálně JEDNU značku GRAF.

                            ŠABLONA ODPOVĚDI (ETF / INDEX / KOMODITA):
                            > **Auditní hlavička:** `{fund_ticker}` ({company_name}) | Typ: {asset_type} | Stav trhu: {mdata['market_state_cz']} | Zdroje: {', '.join(mdata['sources_used'])} | Staženo: {mdata['timestamp_local']}

                            ### Rychlé shrnutí pro člověka (na 30 vteřin)
                            [3–4 jasné věty bez žargonu: co tento index/fond/komodita představuje, aktuální hodnota/cena a hlavní nálada na trhu.]

                            ### Klíčové parametry a tržní data
                            [Vypiš dostupná tvrdá data do přehledných odrážek (aktuální hodnota, poslední závěr, změna, 52týdenní rozmezí, YTD, u ETF nákladovost TER, AUM, yield, P/E koše, Beta) a srozumitelně je okomentuj laikovi.]

                            ### Technická analýza a směr trhu
                            [Vypiš SMA 50, SMA 200, přesný verdikt trendu z Pythonu, RSI 14 s přesným pásmem a MACD Histogram do odrážek a přelož do lidštiny.]

                            ### Aktuální dění a zprávy
                            [Zanalyzuj dodané zprávy s uvedením data a zdroje.]

                            ### Makroekonomika a geopolitika
                            [Konkrétně propoj úrokové sazby, inflaci, geopolitiku a dodané zprávy s dopadem na toto aktivum. Vlož značku GRAF.]

                            ### Role v dlouhodobém portfoliu
                            [Pro jakého investora se hodí, jaká je jeho role (jádro vs. doplněk), hlavní rizika a případná vazba pouze na reálné položky z Google Sheets.]
                            """

                        hidden_injection = (
                            f"{mdata['report_text']}\n\n"
                            f"{tech_dict['text']}\n\n"
                            f"HOVORY S MANAGEMENTEM:\n{transcript_data}\n\n"
                            f"AKTUÁLNÍ ZPRÁVY (S DATEM A ZDROJEM):\n{trusted_news_data}\n\n"
                            f"MAKRO A GEOPOLITICKÝ RADAR:\n{social_macro_data}\n\n"
                            f"Pamatuj: Dnes je {today_str}, před rokem bylo {one_year_ago_str}. Dodrž přesnou šablonu, respektuj deterministické verdikty SMA/RSI a vypiš Auditní kontrolu P/E i Auditní upozornění na anomálie!"
                        )
                        st.session_state.messages.append({"role": "user", "content": hidden_injection, "hidden": True})

                        messages_analyst = [{"role": "system", "content": system_prompt_analyst}]
                        for m in st.session_state.messages[-10:]:
                            messages_analyst.append({"role": m["role"], "content": m["content"]})

                        response_analyst = client.chat.completions.create(model="gpt-4o", messages=messages_analyst, temperature=0.2)
                        final_answer = response_analyst.choices[0].message.content or ""

                        chart_match = re.search(r"\[{1,2}GRAF:\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\]{1,2}", final_answer, re.IGNORECASE)
                        chart_ticker = start_date = end_date = None
                        if chart_match:
                            final_answer = final_answer.replace(chart_match.group(0), "").strip()
                            chart_ticker = chart_match.group(1).strip()
                            start_date = chart_match.group(2).strip() or None
                            end_date = chart_match.group(3).strip() or None

                        st.markdown(final_answer)
                        chart_tuple = (chart_ticker, start_date, end_date, mdata["trade_currency"]) if chart_ticker else None
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": final_answer,
                            "hidden": False,
                            "chart_data": chart_tuple
                        })
                        if chart_ticker:
                            stats = analyze_and_plot(chart_ticker, start_date, end_date, mdata["trade_currency"])
                            if stats:
                                st.session_state.messages.append({"role": "user", "content": stats, "hidden": True})

            # =================================================================
            # KOLEJ 3: PRÁCE S PORTFOLIEM (route == "PORTFOLIO")
            # =================================================================
            elif route == "PORTFOLIO":
                with st.spinner("Načítám tvé portfolio z Google Sheets..."):
                    context_books = query_pinecone_context(prompt)
                    system_prompt_portfolio = f"""
                    Jsi MInBot, osobní dlouhodobý investiční poradce (filozofie „laik pro laiky“).
                    DNEŠNÍ DATUM: {today_str}
                    DATA Z GOOGLE SHEETS UŽIVATELE:
                    {portfolio_context}
                    KNIHOVNA PINECONE:
                    {context_books}

                    PRAVIDLA:
                    - Pracuj přesně s tím, co je zapsané v tabulce Google Sheets. Nic si nevymýšlej ani nedopočítávej odhadem, pokud údaj v tabulce chybí.
                    - Zohledňuj dlouhodobý horizont a české daňové prostředí (3letý časový test pro osvobození zisku z prodeje cenných papírů).
                    - Vysvětluj přehledně, srozumitelně a konkrétně.
                    """
                    messages_port = [{"role": "system", "content": system_prompt_portfolio}]
                    for m in st.session_state.messages[-8:]:
                        if not m.get("hidden"):
                            messages_port.append({"role": m["role"], "content": m["content"]})

                    resp_port = client.chat.completions.create(model="gpt-4o", messages=messages_port, temperature=0.2)
                    final_answer = resp_port.choices[0].message.content or ""
                    st.markdown(final_answer)
                    st.session_state.messages.append({"role": "assistant", "content": final_answer, "hidden": False})

            # =================================================================
            # KOLEJ 4: OBECNÉ FINANCE (SPOŘENÍ, NEMOVITOSTI, DŮCHODY)
            # =================================================================
            else:
                with st.spinner("Zpracovávám analýzu obecného investičního sektoru..."):
                    context_books = query_pinecone_context(prompt)
                    social_macro_data = get_social_macro_news(prompt, lang="cs")

                    system_prompt_analyst_general = f"""
                    Jsi MInBot, špičkový strategický poradce pro osobní finance a správu majetku (filozofie „laik pro laiky“).
                    DNEŠNÍ DATUM: {today_str}
                    ZNALOSTI Z KNIH (Pinecone): {context_books}
                    PORTFOLIO UŽIVATELE (Google Sheets): {portfolio_context}

                    TVŮJ ÚKOL: Uživatel se ptá na obecný investiční sektor (Spoření, Důchody, Nemovitosti, Hypotéky atd.). TOTO NENÍ AKCIE – nepoužívej P/E ani akciovou šablonu.
                    Pokud vidíš [MACRO_SOURCE_ERROR], poctivě přiznej nedostupnost živých zpráv. Vysvětluj lidsky a srozumitelně.

                    ŠABLONA PRO OBECNÉ FINANCE:
                    ### Rychlé shrnutí pro člověka (na 30 vteřin)
                    [3 věty jasně a bez žargonu.]
                    ### Princip a fungování sektoru
                    [Jak produkt funguje a na čem se reálně vydělává.]
                    ### Aktuální makro vlivy
                    [Dopad inflace, úrokových sazeb ČNB/centrálních bank, daní nebo státních dotací. Cituj zdroje z dodaných zpráv.]
                    ### Výhody a zásadní rizika
                    [Pro a proti, likvidita, poplatky a zdanění v ČR.]
                    ### Typologie investora a konečný verdikt MInBota
                    [Pro koho se nástroj nehodí, pro koho je klíčový a jasné doporučení.]
                    """

                    hidden_injection = (
                        f"DOTAZ: {prompt}\n\n"
                        f"AKTUÁLNÍ ČESKÉ MAKRO A ZPRÁVY K TÉMATU:\n{social_macro_data}\n\n"
                        f"Postupuj přesně podle Šablony pro obecné finance."
                    )
                    st.session_state.messages.append({"role": "user", "content": hidden_injection, "hidden": True})

                    messages_analyst = [{"role": "system", "content": system_prompt_analyst_general}]
                    for m in st.session_state.messages[-8:]:
                        messages_analyst.append({"role": m["role"], "content": m["content"]})

                    response_analyst = client.chat.completions.create(model="gpt-4o", messages=messages_analyst, temperature=0.2)
                    final_answer = response_analyst.choices[0].message.content or ""

                    st.markdown(final_answer)
                    st.session_state.messages.append({"role": "assistant", "content": final_answer, "hidden": False})

        except Exception as e:
            st.error(f"Chyba při komunikaci s AI: {e}")
