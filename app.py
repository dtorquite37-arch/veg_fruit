"""
Price Trend Classification and Interactive Alert Dashboard
for Evidence-Based Vegetable and Fruit Price Monitoring
San Francisco Public Market, Agusan del Sur

Run:  streamlit run app.py

Modules (Capstone 1 required dashboard features)
  1. Data Exploration            4. Interpretation & Insights
  2. Data Mining Analysis        5. Decision Support (Price Watch)
  3. Interactive Visualization   6. Reporting
"""
from __future__ import annotations

import html
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="SF Public Market Price Dashboard",
                   page_icon="🥬", layout="wide")

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DATA_PATH = Path(__file__).parent / "data" / "sf_veg_fruit_prices_clean.csv"
TARGET_WEEKS = 26            # proposal: at least 26 weekly monitoring forms
LABELS = ["Falling", "Stable", "Rising"]
TREND_COLORS = {"Rising": "#d62728", "Stable": "#7f7f7f", "Falling": "#2ca02c"}
PRICE_COLS = {"Prevailing": "prevailing_price", "Average": "average_price",
              "Low": "low_price", "High": "high_price"}
REQUIRED = ["date", "commodity_group", "commodity", "low_price", "high_price",
            "prevailing_price", "average_price", "available"]
PRIORITY_ICON = {"High": "🔴 High", "Medium": "🟠 Medium",
                 "Low": "🟡 Low", "Normal": "🟢 Normal"}
OFFICES = ["MAO", "Market Office", "LPCC"]

# alert type -> (responsible offices, recommended action)
ALERT_RULES = {
    "Price spike": (["MAO", "LPCC"],
                    "Verify supply, farm-gate prices and transport costs; consider a price advisory."),
    "Sharp price drop": (["MAO"],
                         "Check for oversupply or weak demand; explore market linkage support for farmers."),
    "Predicted to rise": (["LPCC", "Market Office"],
                          "Intensify monitoring next week and prepare a consumer price advisory."),
    "Wide stall price gap": (["Market Office"],
                             "Conduct stall-level price checks and remind vendors to post prices."),
    "Not available": (["MAO"],
                      "Check the supply source and seasonality; look for alternative suppliers."),
}


# ----------------------------------------------------------------------------
# Data loading and preparation
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    for col in PRICE_COLS.values():
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "specification" not in df.columns:
        df["specification"] = ""
    df["specification"] = df["specification"].fillna("")
    df["available"] = pd.to_numeric(df["available"], errors="coerce").fillna(0).astype(int)
    return df.sort_values(["commodity", "date"]).reset_index(drop=True)


def trend_label(change, thr: float) -> pd.Series:
    """Rising if change > +thr, Falling if change < -thr, otherwise Stable."""
    change = pd.Series(change)
    out = pd.Series(np.select([change > thr, change < -thr], ["Rising", "Falling"],
                              default="Stable"), index=change.index, dtype=object)
    return out.where(change.notna())


def _melt(x: pd.DataFrame, name: str) -> pd.DataFrame:
    x = x.copy()
    x.index.name = "date"
    return x.reset_index().melt(id_vars="date", var_name="commodity", value_name=name)


def build_features(df: pd.DataFrame, price_col: str, thr: float) -> pd.DataFrame:
    """One row per (date, commodity) with predictors and the NEXT-observation label."""
    def piv(col, agg="mean"):
        return df.pivot_table(index="date", columns="commodity", values=col, aggfunc=agg)

    T = piv(price_col).sort_index()
    Hi = piv("high_price").reindex(index=T.index, columns=T.columns)
    Lo = piv("low_price").reindex(index=T.index, columns=T.columns)
    Av = piv("available", "max").reindex(index=T.index, columns=T.columns).fillna(0)

    chg = T / T.shift(1) - 1                  # change vs previous monitoring date
    nxt = chg.shift(-1)                       # change at the next monitoring date (target)
    pvm = T / T.expanding().mean() - 1        # price relative to its own history
    avail = Av.expanding().mean()             # availability rate to date
    spread = (Hi - Lo) / T                    # stall-to-stall price range

    parts = {"price": T, "chg_prev": chg, "next_chg": nxt, "price_vs_mean": pvm,
             "avail_rate": avail, "spread_pct": spread}
    base = _melt(T, "price")
    for name, frame in parts.items():
        if name != "price":
            base = base.merge(_melt(frame, name), on=["date", "commodity"])
    gap = T.index.to_series().diff().dt.days
    base["days_gap"] = base["date"].map(gap).fillna(7)
    group_map = df.drop_duplicates("commodity").set_index("commodity")["commodity_group"]
    base["commodity_group"] = base["commodity"].map(group_map)
    base["spread_pct"] = base["spread_pct"].fillna(0)
    base = base[base["price"].notna()].copy()
    base["label"] = trend_label(base["next_chg"], thr)
    dummies = pd.get_dummies(base["commodity_group"], prefix="grp").astype(int)
    return pd.concat([base, dummies], axis=1).sort_values(["date", "commodity"]).reset_index(drop=True)


def feature_columns(feat: pd.DataFrame) -> list[str]:
    return ["price", "chg_prev", "price_vs_mean", "avail_rate", "spread_pct",
            "days_gap"] + [c for c in feat.columns if c.startswith("grp_")]


# ----------------------------------------------------------------------------
# Data mining
# ----------------------------------------------------------------------------
def make_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=2, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=2,
            class_weight="balanced", random_state=42),
    }


def _importance(model, feats: list[str]) -> pd.Series:
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
    else:                                    # logistic regression inside a pipeline
        coef = np.abs(model.steps[-1][1].coef_)
        imp = coef.mean(axis=0)
    total = imp.sum()
    imp = imp / total if total > 0 else imp
    return pd.Series(imp, index=feats).sort_values()


def train_and_evaluate(labeled: pd.DataFrame, feats: list[str]) -> dict:
    """Chronological split: the most recent labelled dates form the test set."""
    res = {"ok": False, "msg": "", "table": pd.DataFrame(), "cms": {}, "imps": {},
           "best": None, "n_train": 0, "n_test": 0, "test_dates": []}
    dates = sorted(labeled["date"].unique())
    if len(dates) < 2:
        res["msg"] = ("At least 2 labelled monitoring dates are needed for a chronological "
                      "train/test split. Add more weekly records to enable the models.")
        return res
    n_test_dates = max(1, int(round(len(dates) * 0.25)))
    test_dates = dates[-n_test_dates:]
    train = labeled[~labeled["date"].isin(test_dates)]
    test = labeled[labeled["date"].isin(test_dates)]
    res.update(n_train=len(train), n_test=len(test), test_dates=test_dates)
    if train["label"].nunique() < 2 or len(test) == 0:
        res["msg"] = ("The training period contains fewer than 2 trend classes, so a classifier "
                      "cannot be fitted. Try lowering the Rising/Falling threshold or add more weeks.")
        return res

    rows = []
    candidates = {"Majority-class baseline": DummyClassifier(strategy="most_frequent"),
                  **make_models()}
    for name, model in candidates.items():
        model.fit(train[feats], train["label"])
        pred = model.predict(test[feats])
        p, r, f1, _ = precision_recall_fscore_support(
            test["label"], pred, average="weighted", zero_division=0)
        rows.append({"Model": name, "Accuracy": accuracy_score(test["label"], pred),
                     "Precision": p, "Recall": r, "F1-score": f1})
        res["cms"][name] = pd.DataFrame(
            confusion_matrix(test["label"], pred, labels=LABELS),
            index=[f"Actual {l}" for l in LABELS], columns=[f"Pred. {l}" for l in LABELS])
        if name != "Majority-class baseline":
            res["imps"][name] = _importance(model, feats)
    table = pd.DataFrame(rows)
    real = table[table["Model"] != "Majority-class baseline"]
    best = real.sort_values(["F1-score", "Accuracy"], ascending=False).iloc[0]["Model"]
    res.update(ok=True, table=table, best=best)
    return res


def predict_next(latest: pd.DataFrame, labeled: pd.DataFrame, feats: list[str],
                 res: dict, eligible: set, thr: float) -> tuple[pd.DataFrame, str]:
    """Predict next-week trend for the latest monitoring date."""
    out = latest.copy()
    out["predicted"] = pd.Series([None] * len(out), index=out.index, dtype=object)
    out["confidence"] = np.nan
    mask = out["commodity"].isin(eligible) & out["chg_prev"].notna()
    method = "Persistence rule (no model could be fitted)"
    if mask.any():
        if res.get("ok") and labeled["label"].nunique() >= 2:
            model = make_models()[res["best"]]
            model.fit(labeled[feats], labeled["label"])
            out.loc[mask, "predicted"] = model.predict(out.loc[mask, feats])
            out.loc[mask, "confidence"] = model.predict_proba(out.loc[mask, feats]).max(axis=1)
            method = f"{res['best']} (trained on all labelled weeks)"
        else:
            out.loc[mask, "predicted"] = trend_label(out.loc[mask, "chg_prev"], thr)
    return out, method


# ----------------------------------------------------------------------------
# Decision support (rule-based alerts)
# ----------------------------------------------------------------------------
def build_price_watch(df: pd.DataFrame, price_col: str, preds: pd.DataFrame,
                      spike_thr: float, spread_thr: float) -> pd.DataFrame:
    latest_date = df["date"].max()
    pred_idx = preds.set_index("commodity") if not preds.empty else pd.DataFrame()
    rows = []
    for com, g in df.groupby("commodity"):
        g = g.sort_values("date")
        group = g["commodity_group"].iloc[0]
        cur = g[g["date"] == latest_date]
        cur_price = cur[price_col].iloc[0] if len(cur) else np.nan
        earlier = g[g["date"] < latest_date][price_col].dropna()
        chg = pred_idx["chg_prev"].get(com, np.nan) if len(pred_idx) else np.nan
        spread = pred_idx["spread_pct"].get(com, np.nan) if len(pred_idx) else np.nan
        pred = pred_idx["predicted"].get(com, np.nan) if len(pred_idx) else np.nan
        conf = pred_idx["confidence"].get(com, np.nan) if len(pred_idx) else np.nan

        alerts, points = [], 0
        if pd.notna(chg) and chg >= spike_thr:
            alerts.append("Price spike"); points += 3
        if pd.notna(chg) and chg <= -spike_thr:
            alerts.append("Sharp price drop"); points += 2
        if pred == "Rising":
            alerts.append("Predicted to rise"); points += 2 + (1 if pd.notna(conf) and conf >= 0.6 else 0)
        if pd.notna(spread) and spread >= spread_thr:
            alerts.append("Wide stall price gap"); points += 1
        if pd.isna(cur_price) and len(earlier):
            alerts.append("Not available"); points += 2

        level = "High" if points >= 4 else "Medium" if points >= 2 else "Low" if points >= 1 else "Normal"
        offices = [o for o in OFFICES if any(o in ALERT_RULES[a][0] for a in alerts)]
        actions = " ".join(ALERT_RULES[a][1] for a in alerts) if alerts else "No action needed; continue routine monitoring."
        rows.append({
            "Priority": PRIORITY_ICON[level], "Score": points, "Commodity": com, "Group": group,
            f"Latest price (₱/kg)": cur_price,
            "Change vs previous (%)": chg * 100 if pd.notna(chg) else np.nan,
            "Predicted next week": pred if isinstance(pred, str) else "Not modelled",
            "Confidence": conf, "Alerts": ", ".join(alerts) if alerts else "None",
            "Responsible office(s)": ", ".join(offices) if offices else "—",
            "Recommended action": actions,
        })
    out = pd.DataFrame(rows).sort_values(["Score", "Commodity"], ascending=[False, True])
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Insights and reports
# ----------------------------------------------------------------------------
def make_insights(dff, price_col, feat, preds, watch, res, method, thr) -> list[str]:
    notes = []
    latest_date = dff["date"].max()
    cur = feat[(feat["date"] == latest_date) & feat["chg_prev"].notna()]
    if not cur.empty:
        up = cur.sort_values("chg_prev", ascending=False).iloc[0]
        dn = cur.sort_values("chg_prev").iloc[0]
        notes.append(f"**Biggest rise** at the latest monitoring ({latest_date:%b %d, %Y}): "
                     f"{up['commodity']} ({up['chg_prev']*100:+.1f}% vs the previous record, now ₱{up['price']:.2f}/kg).")
        notes.append(f"**Biggest fall**: {dn['commodity']} ({dn['chg_prev']*100:+.1f}%, now ₱{dn['price']:.2f}/kg).")
        grp = cur.groupby("commodity_group")["chg_prev"].mean() * 100
        notes.append("**Average change by group**: " + "; ".join(f"{g} {v:+.1f}%" for g, v in grp.items()) + ".")
        counts = trend_label(cur["chg_prev"], thr).value_counts()
        notes.append("**Observed trend mix** (latest vs previous, ±{:.0f}% rule): ".format(thr*100) +
                     ", ".join(f"{counts.get(l, 0)} {l}" for l in ["Rising", "Stable", "Falling"]) + ".")
    stats = dff.groupby("commodity")[price_col].agg(["mean", "std", "count"])
    stats = stats[stats["count"] >= 3]
    if not stats.empty:
        cv = (stats["std"] / stats["mean"] * 100).sort_values(ascending=False).head(3)
        notes.append("**Most volatile commodities** (coefficient of variation): " +
                     ", ".join(f"{c} ({v:.0f}%)" for c, v in cv.items()) + ".")
    n_unavail = int(watch["Alerts"].str.contains("Not available").sum())
    if n_unavail:
        notes.append(f"**Supply**: {n_unavail} commodity(ies) had no recorded price at the latest monitoring but were priced earlier.")
    if res.get("ok"):
        best = res["table"].set_index("Model").loc[res["best"]]
        base = res["table"].set_index("Model").loc["Majority-class baseline"]
        notes.append(f"**Best model**: {res['best']} (accuracy {best['Accuracy']:.0%}, weighted F1 {best['F1-score']:.2f}) "
                     f"versus a majority-class baseline of {base['Accuracy']:.0%} accuracy. "
                     f"Test set: {res['n_test']} records.")
        if res["n_test"] < 30:
            notes.append("⚠️ **Caution**: the test set is very small, so these metrics are indicative only. "
                         "They will become meaningful once the full 26+ weeks of data are loaded.")
    else:
        notes.append(f"**Model status**: {res.get('msg', 'not available')}")
    if preds["predicted"].notna().any():
        pc = preds["predicted"].value_counts()
        notes.append(f"**Predicted next-week trend** ({method}): " +
                     ", ".join(f"{pc.get(l, 0)} {l}" for l in ["Rising", "Stable", "Falling"]) + ".")
    n_high = int(watch["Priority"].str.contains("High").sum())
    notes.append(f"**Price Watch**: {n_high} commodity(ies) are High priority and "
                 f"{int(watch['Priority'].str.contains('Medium').sum())} are Medium priority.")
    return notes


def build_html_report(title, meta, notes, watch, table) -> str:
    def md(s):  # minimal **bold** support
        parts = html.escape(s).split("**")
        return "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(parts))
    top = watch[watch["Alerts"] != "None"].head(15).drop(columns=["Score"])
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;color:#222}}h1{{font-size:20px}}h2{{font-size:16px;
border-bottom:1px solid #ccc;padding-bottom:4px;margin-top:28px}}table{{border-collapse:collapse;font-size:12px;width:100%}}
th,td{{border:1px solid #ccc;padding:4px 6px;text-align:left}}th{{background:#f0f4f0}}.note{{color:#777;font-size:12px}}</style></head><body>
<h1>{html.escape(title)}</h1><p class="note">{html.escape(meta)}</p>
<h2>Key findings</h2><ul>{''.join(f'<li>{md(n)}</li>' for n in notes)}</ul>
<h2>Price Watch (priority commodities)</h2>{top.to_html(index=False, float_format=lambda x: f'{x:.2f}', escape=True) if len(top) else '<p>No alerts triggered.</p>'}
<h2>Model comparison</h2>{table.to_html(index=False, float_format=lambda x: f'{x:.3f}') if len(table) else '<p>Models not available.</p>'}
<p class="note">Predictions are decision-support indicators, not guarantees. Prices come from DA Bantay Presyo monitoring forms;
blank entries are treated as unavailable, not zero.</p></body></html>"""


def to_excel(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, frame in sheets.items():
            frame.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def hex_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ----------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------
def main():
    st.title("🥬 Price Trend Classification and Interactive Alert Dashboard")
    st.caption("Vegetable and fruit price monitoring · San Francisco Public Market, Agusan del Sur · "
               "Source: DA Caraga Bantay Presyo monitoring forms")

    # ---- data source --------------------------------------------------------
    st.sidebar.header("📁 Data")
    upload = st.sidebar.file_uploader("Upload a CSV with the same columns (optional)", type="csv")
    if upload is not None:
        raw = upload.getvalue()
    elif DATA_PATH.exists():
        raw = DATA_PATH.read_bytes()
    else:
        st.error(f"Dataset not found at {DATA_PATH}. Upload a CSV in the sidebar.")
        st.stop()
    try:
        df = load_data(raw)
    except Exception as exc:                                     # noqa: BLE001
        st.error(f"Could not read the dataset: {exc}")
        st.stop()

    # ---- filters --------------------------------------------------------------
    st.sidebar.header("🔎 Filters")
    price_label = st.sidebar.selectbox("Price measure", list(PRICE_COLS), index=0,
                                       help="The proposal uses the Prevailing Price as the primary variable.")
    price_col = PRICE_COLS[price_label]
    all_groups = sorted(df["commodity_group"].unique())
    sel_groups = st.sidebar.multiselect("Commodity group", all_groups, default=all_groups)
    pool = sorted(df[df["commodity_group"].isin(sel_groups)]["commodity"].unique())
    sel_coms = st.sidebar.multiselect("Commodities (empty = all)", pool, default=[])
    dates = sorted(df["date"].dt.date.unique())
    if len(dates) > 1:
        d_from, d_to = st.sidebar.select_slider(
            "Monitoring dates", options=dates, value=(dates[0], dates[-1]),
            format_func=lambda d: d.strftime("%b %d, %Y"))
    else:
        d_from = d_to = dates[0]

    st.sidebar.header("⚙️ Analysis settings")
    thr = st.sidebar.slider("Rising / Falling threshold (±%)", 1, 20, 5,
                            help="Next-week change above +x% = Rising, below -x% = Falling, else Stable.") / 100
    spike_thr = st.sidebar.slider("Price spike / drop alert (±%)", 5, 50, 15) / 100
    spread_thr = st.sidebar.slider("Stall price-gap alert (High-Low ÷ price, %)", 20, 150, 50) / 100
    min_avail = st.sidebar.slider("Min. price availability for modelling (%)", 0, 100, 80, step=5,
                                  help="Proposal rule: commodities priced in at least 80% of weeks are modelled; "
                                       "others are used for descriptive analysis only.") / 100

    dff = df[df["commodity_group"].isin(sel_groups)
             & (df["date"].dt.date >= d_from) & (df["date"].dt.date <= d_to)]
    if sel_coms:
        dff = dff[dff["commodity"].isin(sel_coms)]
    if dff.empty:
        st.warning("No records match the current filters.")
        st.stop()

    # ---- analytics pipeline -----------------------------------------------------
    n_dates = dff["date"].nunique()
    latest_date = dff["date"].max()
    coverage = dff.groupby("commodity")[price_col].apply(lambda s: s.notna().mean())
    eligible = set(coverage[coverage >= min_avail].index)

    feat = build_features(dff, price_col, thr)
    feats = feature_columns(feat)
    feat_el = feat[feat["commodity"].isin(eligible)]
    labeled = feat_el.dropna(subset=["chg_prev", "next_chg"])
    res = train_and_evaluate(labeled, feats) if len(labeled) else {
        "ok": False, "msg": "No labelled records yet: each commodity needs at least 3 priced "
                            "monitoring dates, or lower the availability threshold.", "table": pd.DataFrame()}
    latest = feat[(feat["date"] == latest_date)]
    preds, method = predict_next(latest, labeled, feats, res, eligible, thr)
    watch = build_price_watch(dff, price_col, preds, spike_thr, spread_thr)
    notes = make_insights(dff, price_col, feat, preds, watch, res, method, thr)

    # ---- headline KPIs -----------------------------------------------------------
    k = st.columns(5)
    k[0].metric("Latest monitoring", f"{latest_date:%b %d, %Y}")
    k[1].metric("Commodities", dff["commodity"].nunique())
    k[2].metric("🔴 High priority", int(watch["Priority"].str.contains("High").sum()))
    k[3].metric("🟠 Medium priority", int(watch["Priority"].str.contains("Medium").sum()))
    k[4].metric("Predicted to rise", int((preds["predicted"] == "Rising").sum()))
    if n_dates < TARGET_WEEKS:
        st.info(f"This dataset has **{n_dates}** monitoring date(s); the study targets at least **{TARGET_WEEKS}** weeks. "
                "Model metrics are indicative only until more weeks are added.")

    tabs = st.tabs(["1 · Data Exploration", "2 · Data Mining", "3 · Visualization",
                    "4 · Insights", "5 · Decision Support", "6 · Reporting"])

    # =========================================================================
    # 1. DATA EXPLORATION
    # =========================================================================
    with tabs[0]:
        priced = dff[price_col].notna().mean() * 100
        c = st.columns(5)
        c[0].metric("Records", f"{len(dff):,}")
        c[1].metric("Commodities", dff["commodity"].nunique())
        c[2].metric("Monitoring dates", n_dates)
        c[3].metric("Priced records", f"{priced:.0f}%")
        c[4].metric("Missing / unavailable", f"{100 - priced:.0f}%")
        st.progress(min(n_dates / TARGET_WEEKS, 1.0), text=f"Data coverage: {n_dates} of {TARGET_WEEKS} target weeks")

        st.subheader("Dataset overview")
        show_cols = ["date", "commodity_group", "commodity", "specification", "unit", "low_price",
                     "high_price", "prevailing_price", "average_price", "available"]
        st.dataframe(dff[[c_ for c_ in show_cols if c_ in dff.columns]].head(100), hide_index=True)

        st.subheader(f"Summary statistics ({price_label} price, ₱/kg)")
        summ = dff.groupby("commodity_group")[price_col].describe().round(2).reset_index()
        st.dataframe(summ, hide_index=True)

        a, b = st.columns(2)
        with a:
            st.subheader("Price distribution")
            fig = px.histogram(dff.dropna(subset=[price_col]), x=price_col, color="commodity_group",
                               nbins=20, barmode="overlay", opacity=0.7,
                               labels={price_col: f"{price_label} price (₱/kg)"})
            st.plotly_chart(fig)
        with b:
            st.subheader("Price spread by group")
            fig = px.box(dff.dropna(subset=[price_col]), x="commodity_group", y=price_col, points="all",
                         color="commodity_group", labels={price_col: f"{price_label} price (₱/kg)",
                                                          "commodity_group": ""})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig)

        st.subheader("Average price trend by group")
        gt = dff.groupby(["date", "commodity_group"])[price_col].mean().reset_index()
        st.plotly_chart(px.line(gt, x="date", y=price_col, color="commodity_group", markers=True,
                                labels={price_col: "Avg price (₱/kg)", "date": ""}))

        st.subheader("Missing-value analysis")
        cols = [c_ for c_ in show_cols if c_ in dff.columns]
        mv = pd.DataFrame({"Column": cols, "Missing": dff[cols].replace("", np.nan).isna().sum().values})
        mv["Missing (%)"] = (mv["Missing"] / len(dff) * 100).round(1)
        m1, m2 = st.columns([1, 2])
        m1.dataframe(mv, hide_index=True)
        av = dff.pivot_table(index="commodity", columns="date", values=price_col, aggfunc="mean").notna().astype(int)
        av.columns = [d.strftime("%b %d") for d in av.columns]
        fig = px.imshow(av, aspect="auto", color_continuous_scale=[[0, "#f4c7c3"], [1, "#2ca02c"]],
                        labels=dict(color="Priced"), height=max(320, 18 * len(av) + 120))
        fig.update_coloraxes(showscale=False)
        m2.caption("Green = priced, red = blank/unavailable (blank entries are treated as unavailable, not zero).")
        m2.plotly_chart(fig)

        st.subheader("Modelling eligibility")
        el = coverage.rename("Price availability").reset_index()
        el["Eligible for modelling"] = el["commodity"].isin(eligible)
        el["Price availability"] = (el["Price availability"] * 100).round(0)
        st.caption(f"Commodities priced in at least {min_avail:.0%} of monitoring dates are modelled; "
                   f"{len(eligible)} of {len(coverage)} qualify.")
        st.dataframe(el.sort_values("Price availability", ascending=False), hide_index=True)

    # =========================================================================
    # 2. DATA MINING ANALYSIS
    # =========================================================================
    with tabs[1]:
        st.subheader("Supervised classification of next-week price trend")
        st.markdown(
            f"**Target:** next change in {price_label.lower()} price → **Rising** (> +{thr:.0%}), "
            f"**Falling** (< −{thr:.0%}) or **Stable**.  \n"
            "**Predictors:** current price, change vs previous record, price relative to its own history, "
            "availability rate, stall price spread (High−Low), days between records, commodity group.  \n"
            "**Models:** Logistic Regression (baseline), Decision Tree (readable rules), Random Forest (ensemble).  \n"
            "**Validation:** chronological split (latest dates held out for testing, no shuffling).")
        if len(labeled):
            lc = labeled["label"].value_counts().reindex(LABELS).fillna(0).reset_index()
            lc.columns = ["Trend", "Records"]
            st.plotly_chart(px.bar(lc, x="Trend", y="Records", color="Trend", color_discrete_map=TREND_COLORS,
                                   title="Class distribution of labelled records", height=300))
        if not res.get("ok"):
            st.warning(res.get("msg", "Models not available."))
        else:
            st.markdown(f"Train: **{res['n_train']}** records · Test: **{res['n_test']}** records "
                        f"(dates: {', '.join(pd.Timestamp(d).strftime('%b %d') for d in res['test_dates'])})")
            tbl = res["table"].copy()
            st.dataframe(tbl.style.format({c_: "{:.3f}" for c_ in ["Accuracy", "Precision", "Recall", "F1-score"]})
                         .highlight_max(subset=["Accuracy", "F1-score"], color="#d9f2d9"), hide_index=True)
            st.success(f"Selected model for the alert dashboard: **{res['best']}** (highest weighted F1-score).")
            st.caption("Precision, recall and F1 are weighted by class support. The majority-class baseline shows "
                       "what a model with no real skill would achieve.")
            st.subheader("Confusion matrices (test set)")
            cm_cols = st.columns(3)
            for col, name in zip(cm_cols, ["Logistic Regression", "Decision Tree", "Random Forest"]):
                with col:
                    fig = px.imshow(res["cms"][name], text_auto=True, aspect="auto", title=name,
                                    color_continuous_scale="Greens")
                    fig.update_coloraxes(showscale=False)
                    st.plotly_chart(fig)
            st.subheader(f"What drives the prediction? ({res['best']})")
            imp = res["imps"][res["best"]].reset_index()
            imp.columns = ["Feature", "Relative importance"]
            st.plotly_chart(px.bar(imp, x="Relative importance", y="Feature", orientation="h", height=350))

    # =========================================================================
    # 3. INTERACTIVE VISUALIZATION
    # =========================================================================
    with tabs[2]:
        st.subheader("Price trend comparison")
        options = sorted(dff["commodity"].unique())
        default = list(coverage.sort_values(ascending=False).index[:4])
        chosen = st.multiselect("Compare commodities", options, default=default)
        band = st.checkbox("Show Low–High price band", value=False)
        fig = go.Figure()
        palette = px.colors.qualitative.Plotly
        for i, com in enumerate(chosen):
            g = dff[dff["commodity"] == com].sort_values("date")
            colr = palette[i % len(palette)]
            if band:
                fig.add_trace(go.Scatter(x=g["date"], y=g["high_price"], mode="lines", line=dict(width=0),
                                         showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=g["date"], y=g["low_price"], mode="lines", line=dict(width=0),
                                         fill="tonexty", fillcolor=hex_rgba(colr, 0.15),
                                         showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=g["date"], y=g[price_col], mode="lines+markers", name=com,
                                     line=dict(color=colr), connectgaps=False))
        fig.update_layout(yaxis_title=f"{price_label} price (₱/kg)", xaxis_title="", hovermode="x unified")
        st.plotly_chart(fig)

        a, b = st.columns(2)
        with a:
            st.subheader("Latest prices")
            lp = dff[dff["date"] == latest_date].dropna(subset=[price_col]).sort_values(price_col)
            st.plotly_chart(px.bar(lp, x=price_col, y="commodity", color="commodity_group", orientation="h",
                                   labels={price_col: "₱/kg", "commodity": ""},
                                   height=max(350, 20 * len(lp) + 100)))
        with b:
            st.subheader("Week-to-week change heatmap (%)")
            hm = feat.pivot(index="commodity", columns="date", values="chg_prev") * 100
            if hm.notna().any().any():
                fig = go.Figure(go.Heatmap(z=hm.values, x=[d.strftime("%b %d") for d in hm.columns], y=hm.index,
                                           colorscale="RdYlGn_r", zmid=0, colorbar=dict(title="%")))
                fig.update_layout(height=max(350, 20 * len(hm) + 100))
                st.plotly_chart(fig)
            else:
                st.info("Need at least 2 monitoring dates to compute changes.")

        st.subheader("Drill-down: commodity detail")
        d1, d2 = st.columns(2)
        grp_pick = d1.selectbox("Group", sorted(dff["commodity_group"].unique()))
        com_pick = d2.selectbox("Commodity", sorted(dff[dff["commodity_group"] == grp_pick]["commodity"].unique()))
        g = dff[dff["commodity"] == com_pick].sort_values("date")
        fig = go.Figure()
        for col, nm, colr in [("high_price", "High", "#d62728"), ("prevailing_price", "Prevailing", "#1f77b4"),
                              ("average_price", "Average", "#9467bd"), ("low_price", "Low", "#2ca02c")]:
            fig.add_trace(go.Scatter(x=g["date"], y=g[col], mode="lines+markers", name=nm, line=dict(color=colr)))
        fig.update_layout(yaxis_title="₱/kg", xaxis_title="", title=f"{com_pick}: Low / Prevailing / Average / High")
        st.plotly_chart(fig)
        st.dataframe(g[["date", "specification", "low_price", "high_price", "prevailing_price",
                        "average_price", "available"]], hide_index=True)

    # =========================================================================
    # 4. INTERPRETATION AND INSIGHTS
    # =========================================================================
    with tabs[3]:
        st.subheader("Plain-language findings")
        for n in notes:
            st.markdown(f"- {n}")
        st.subheader("How to read the results")
        st.markdown(
            "- **Rising / Stable / Falling** is the expected direction of the *next* price record, using the "
            f"±{thr:.0%} rule.\n"
            "- **Confidence** is the model's probability for the predicted class; low values mean the call is uncertain.\n"
            "- A model is only useful if it beats the **majority-class baseline** on the test period.\n"
            "- Predictions support monitoring decisions; they do not replace field verification by the MAO.")
        if preds["predicted"].notna().any():
            st.subheader("Predicted next-week trend")
            pp = preds.dropna(subset=["predicted"])[["commodity", "commodity_group", "price", "chg_prev",
                                                       "predicted", "confidence"]].copy()
            pp["chg_prev"] = (pp["chg_prev"] * 100).round(1)
            pp.columns = ["Commodity", "Group", "Latest price", "Change vs previous (%)", "Predicted", "Confidence"]
            st.caption(f"Method: {method}")
            st.dataframe(pp.sort_values("Confidence", ascending=False), hide_index=True)

    # =========================================================================
    # 5. DECISION SUPPORT
    # =========================================================================
    with tabs[4]:
        st.subheader("Price Watch: priority indicators and recommended actions")
        f1, f2 = st.columns(2)
        pri = f1.multiselect("Priority", list(PRIORITY_ICON.values()),
                             default=[PRIORITY_ICON[p] for p in ["High", "Medium", "Low"]])
        off = f2.selectbox("Responsible office", ["All"] + OFFICES)
        view = watch[watch["Priority"].isin(pri)]
        if off != "All":
            view = view[view["Responsible office(s)"].str.contains(off)]
        st.dataframe(view.drop(columns=["Score"]), hide_index=True)
        st.caption("Rules: spike/drop ≥ alert threshold, predicted Rising, wide stall price gap, or commodity "
                   "unavailable at the latest monitoring. Scores are summed into High / Medium / Low priority.")
        st.subheader("Action list by office")
        for o in OFFICES:
            sub = watch[watch["Responsible office(s)"].str.contains(o) & (watch["Alerts"] != "None")]
            with st.expander(f"{o}: {len(sub)} commodity(ies) need attention", expanded=(o == "MAO")):
                if sub.empty:
                    st.write("No actions required this period.")
                for _, r in sub.head(10).iterrows():
                    rel = [ALERT_RULES[a][1] for a in r["Alerts"].split(", ") if a in ALERT_RULES
                           and o in ALERT_RULES[a][0]]
                    st.markdown(f"**{r['Commodity']}** ({r['Priority']}): {r['Alerts']}  \n→ " + " ".join(rel))

    # =========================================================================
    # 6. REPORTING
    # =========================================================================
    with tabs[5]:
        st.subheader("Downloadable reports")
        title = "Price Trend Classification and Alert Report: San Francisco Public Market, Agusan del Sur"
        meta = (f"Latest monitoring: {latest_date:%B %d, %Y} · Price measure: {price_label} · "
                f"Dates analysed: {n_dates} · Trend threshold ±{thr:.0%} · Method: {method}")
        report_html = build_html_report(title, meta, notes, watch, res.get("table", pd.DataFrame()))
        watch_csv = watch.drop(columns=["Score"])
        sheets = {"Price Watch": watch_csv,
                  "Predictions": preds.dropna(subset=["predicted"])[["commodity", "commodity_group", "price",
                                                                      "chg_prev", "predicted", "confidence"]],
                  "Model metrics": res.get("table", pd.DataFrame()),
                  "Insights": pd.DataFrame({"Finding": [n.replace("**", "") for n in notes]}),
                  "Filtered data": dff.drop(columns=[c_ for c_ in ["source_file"] if c_ in dff.columns])}
        r1, r2, r3 = st.columns(3)
        r1.download_button("⬇️ Summary report (HTML)", report_html.encode("utf-8"),
                           file_name=f"price_report_{latest_date:%Y%m%d}.html", mime="text/html")
        r2.download_button("⬇️ Full workbook (Excel)", to_excel(sheets),
                           file_name=f"price_analysis_{latest_date:%Y%m%d}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        r3.download_button("⬇️ Price Watch (CSV)", watch_csv.to_csv(index=False).encode("utf-8"),
                           file_name=f"price_watch_{latest_date:%Y%m%d}.csv", mime="text/csv")
        st.caption("Open the HTML report in a browser and use Print → Save as PDF for a printable copy.")
        st.subheader("Report preview")
        st.markdown(f"**{title}**  \n{meta}")
        for n in notes:
            st.markdown(f"- {n}")


if __name__ == "__main__":
    main()
