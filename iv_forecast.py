import pandas as pd
import yfinance as yf
import numpy as np
from arch import arch_model
import warnings
warnings.filterwarnings("ignore")
import sys

# ops = pd.read_csv('C:/Users/joe126/dolt/options/op.csv')
# ops['date'] = pd.to_datetime(ops['date'])
# ops = ops.set_index('date')

# vols = pd.read_csv('C:/Users/joe126/dolt/options/vol.csv')
# vols['date'] = pd.to_datetime(vols['date'])
# vols = vols.set_index('date')

# prices = yf.download(['SPY', 'DOW', 'NDAQ'], start = '2025-01-01', end = '2025-12-31')
# prices.to_csv('prices.csv')

########################################################################
TICKERS = ["SPY", "DOW"]; CARRY = {"SPY": 0.0025, "DOW": 0.0}
MIN_OBS, REFIT, TARGET, MIN_DTE = 60, 5, 30, 14

raw_p = pd.read_csv("prices.csv", skiprows=3, header=None)
cols = pd.read_csv("prices.csv", nrows=2, header=None)
names = [f"{a}_{b}" for a, b in zip(cols.iloc[0], cols.iloc[1])]
raw_p.columns = names
raw_p["Price_Ticker"] = pd.to_datetime(raw_p["Price_Ticker"])
raw_p = raw_p.set_index("Price_Ticker")
PX = {t: raw_p[f"Close_{t}"].astype(float) for t in TICKERS}
VOL = pd.read_csv("vol.csv", parse_dates=["date"])
OP = pd.read_csv("op.csv", parse_dates=["date", "expiration"])

def garch_fc(px, win):
    ret = np.log(px).diff().dropna() * 100
    out = {}
    params = None
    for i, t in enumerate(ret.index):
        if i + 1 < MIN_OBS: continue
        r = ret.iloc[max(0, i + 1 - win):i + 1]
        if params is None or i % REFIT == 0:
            try: params = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off").params
            except Exception: pass
        f = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fix(params).forecast(horizon=21, reindex=False).variance.values[0]
        out[t] = np.sqrt(252 * f.mean()) / 100
    return pd.Series(out)

def scale_factor(tk, px, op, vol):
    rat = {}
    for t in px.index:
        c = op[(op.date == t) & ((op.expiration - t).dt.days.between(14, 45))]
        if c.empty: continue
        w = c.pivot_table(index=["expiration", "strike"], columns="call_put", values=["bid", "ask"]).dropna().reset_index()
        w = w[(w.strike / px[t]).between(0.95, 1.12)]
        if w.empty: continue
        S = (w.strike + (w[("bid", "Call")] + w[("ask", "Call")]) / 2 - (w[("bid", "Put")] + w[("ask", "Put")]) / 2).median()
        rat[t] = S / px[t] - CARRY[tk]
    return pd.Series(rat).rolling(15, min_periods=5, center=True).median().reindex(px.index).interpolate().bfill().ffill()

def build_all(tk, win):
    px = PX[tk].dropna()
    op = OP[OP.act_symbol == tk]
    vol = VOL[VOL.act_symbol == tk].set_index("date")
    opi = op.set_index(["date", "expiration", "strike", "call_put"]).sort_index()
    dates = set(opi.index.get_level_values(0))
    F = scale_factor(tk, px, op, vol)
    raw = px * F
    LAST = px.index[-1]
    fc = garch_fc(px, win)
    lr = np.log(px).diff()
    rows = []
    for t in fc.index:
        if t not in dates or t not in vol.index or np.isnan(vol.loc[t, "iv_current"]): continue
        c = opi.loc[t]; S = raw[t]
        exps = [e for e in sorted(set(c.index.get_level_values(0))) if (e - t).days >= MIN_DTE and e <= LAST]
        if not exps: continue
        e = min(exps, key=lambda e: abs((e - t).days - TARGET))
        k = c.loc[e]
        ks = sorted({x for x in k.index.get_level_values(0) if (x, "Call") in k.index and (x, "Put") in k.index})
        lo = [x for x in ks if x <= S]
        hi = [x for x in ks if x > S]
        if not lo or not hi: continue
        Kl, Kh = lo[-1], hi[0]
        w = (Kh - S) / (Kh - Kl)
        def leg(K):
            a, b = k.loc[(K, "Call")], k.loc[(K, "Put")]
            if min(a.ask, b.ask) <= 0 or a.ask < a.bid or b.ask < b.bid: return None
            return a.bid + b.bid, a.ask + b.ask
        l1, l2 = leg(Kl), leg(Kh)
        if l1 is None or l2 is None: continue
        bid = w * l1[0] + (1 - w) * l2[0]; ask = w * l1[1] + (1 - w) * l2[1]
        ST = raw[px.index[px.index <= e][-1]]
        r = lr.loc[t + pd.Timedelta(days=1): e].dropna()
        rows.append(dict(date=t, tk=tk, exp=e, dte=(e - t).days, Kl=Kl, Kh=Kh, w=w, bid=bid, ask=ask, mid=(bid + ask) / 2,
                         payoff = w * abs(ST - Kl) + (1 - w) * abs(ST - Kh), S=S, ST=ST, garch=fc[t],
                         hv = vol.loc[t, "hv_current"], iv=vol.loc[t, "iv_current"], rv=r.std() * np.sqrt(252) if len(r) > 3 else np.nan,
                         gap=(Kh - Kl) / S))
    return pd.DataFrame(rows)

def stats(T, L, Sx, name, tk, win):
    out = []
    for cost in ("mid", "bidask"):
        pl = (T.payoff - (T.ask if cost == "bidask" else T.mid))[L]; ps = ((T.bid if cost == "bidask" else T.mid) - T.payoff)[Sx]
        p = pd.concat([pl, ps]) * 100
        if len(p) == 0: continue
        prem = pd.concat([T.ask[L], T.bid[Sx]]) * 100; ex = pd.concat([T.exp[L], T.exp[Sx]])
        cl = p.groupby(ex.values).mean()
        out.append(dict(ticker=tk, window=win, strategy=name, cost=cost, n=len(p), nL=int(L.sum()), nS=int(Sx.sum()), n_exp=len(cl),
                        avg_pnl=round(p.mean(), 1), total=round(p.sum()), hit=round((p > 0).mean(), 3),
                        ret_on_prem=round((p / prem).mean(), 4), t_cluster=round(cl.mean() / (cl.std() / np.sqrt(len(cl))), 2) if len(cl) > 2 else np.nan))
    return out

THR = {"SPY": 0.20, "DOW": 0.10}   # threshold per ticker (also used for the HV-vs-IV rule)
WIN = 90                           # rolling GARCH window (trading days)

def run(build=build_all):
    res, allT = [], []
    for tk in TICKERS:
        T = build(tk, WIN).reset_index(drop=True); allT.append(T)
        thr = THR[tk]; none = pd.Series(False, index=T.index); every = ~none
        rules = {
            f"GARCH vs IV {int(thr*100)}%": (T.garch > T.iv * (1 + thr), T.garch < T.iv * (1 - thr)),
            "Always short": (none, every),
            f"HV vs IV {int(thr*100)}%": (T.hv > T.iv * (1 + thr), T.hv < T.iv * (1 - thr)),
        }
        for name, (L, S) in rules.items():
            res += stats(T, L, S, name, tk, f"roll{WIN}")
    R = pd.DataFrame(res).drop(columns="window")
    pd.concat(allT).to_csv("straddles_summary.csv", index=False); R.to_csv("results_summary.csv", index=False)
    return R

# if __name__ == "__main__":
pd.set_option("display.width", 250)
print(run().to_string())
