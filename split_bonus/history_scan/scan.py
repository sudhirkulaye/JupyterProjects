import sys, math, pickle
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\split_bonus")
import config, dbstate
cur = dbstate.connect().cursor()
cur.execute("SELECT nse_ticker, date, open_price, high_price, low_price, close_price, last_price, previous_close_price, series FROM nse_price_history ORDER BY nse_ticker, date")
data = {}
for r in cur:
    data.setdefault(r[0], []).append((r[1],) + tuple(float(x or 0) for x in r[2:8]) + (r[8],))
pickle.dump(data, open(sys.argv[1], "wb"))
print(len(data), sum(len(v) for v in data.values()))
