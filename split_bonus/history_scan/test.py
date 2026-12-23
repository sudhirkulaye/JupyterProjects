import re, sys, collections
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\DataBaseAccess")
import db_config

sql = open(sys.argv[1], encoding="utf-8").read()
pre, body = sql.split("\n/* sql updates\n", 1)
body = body.rsplit("sql updates */", 1)[0]
checks = [x for x in ("\n".join(l for l in s.splitlines() if not l.startswith("--")).strip() for s in pre.split(";\n")) if x.startswith("SELECT")]
T = ["nse_price_history", "daily_data_s", "stock_analyst_reco", "stock_split_probability"]
def zz(s):
    for t in T:
        s = re.sub(r"\b%s\b" % t, "zz_test_" + t, s)
    return s
stmts = ["\n".join(l for l in s.splitlines() if not l.startswith("--")).strip() for s in body.split(";\n")]
stmts = [zz(s) for s in stmts if s and not s.upper().startswith(("START TRANSACTION", "COMMIT"))]
checks = [zz(c) for c in checks]
syms = set(re.findall(r"nse_ticker = '([^']+)'", body))
names = set(re.findall(r"a\.name = '([^']+)'", body)); tick = set(re.findall(r"r\.ticker = '([^']+)'", body))
mk = lambda xs: ",".join("'" + x.replace("'", "''") + "'" for x in xs) or "'~none~'"
c = db_config.get_connection(autocommit=False); cur = c.cursor()
try:
    for t in T:
        cur.execute("DROP TABLE IF EXISTS zz_test_" + t); cur.execute(f"CREATE TABLE zz_test_{t} LIKE {t}")
    cur.execute(f"INSERT INTO zz_test_nse_price_history SELECT * FROM nse_price_history WHERE nse_ticker IN ({mk(syms)})")
    cur.execute(f"INSERT INTO zz_test_daily_data_s SELECT * FROM daily_data_s WHERE name IN ({mk(names)})")
    cur.execute(f"INSERT INTO zz_test_stock_analyst_reco SELECT * FROM stock_analyst_reco WHERE ticker IN ({mk(tick)})")
    cur.execute("INSERT INTO zz_test_stock_split_probability SELECT * FROM stock_split_probability"); c.commit()
    print(len(syms), "symbols", len(stmts), "statements")
    def st():
        cur.execute(checks[0]); a = cur.fetchall()
        cur.execute(checks[1]); b = collections.Counter(r[-1] for r in cur.fetchall())
        return a, b
    print("before", st())
    cur.execute("SELECT SUM(previous_close_price), SUM(total_traded_quantity) FROM zz_test_nse_price_history"); base = cur.fetchall()
    for run in (1, 2, 3):
        n = 0; per = collections.Counter()
        for s in stmts:
            k = cur.execute(s) or 0; n += k
            if k: per[s.split()[1]] += k
        c.commit(); print("run", run, "rows changed", n, dict(per))
    print("after", st())
    cur.execute(checks[1]); print([r for r in cur.fetchall() if r[-1] != "adjusted"][:10])
    cur.execute("SELECT SUM(previous_close_price), SUM(total_traded_quantity) FROM zz_test_nse_price_history")
    print("prev close / qty unchanged:", cur.fetchall() == base)
    cur.execute("SELECT SUM(low_price > close_price * 1.02), SUM(high_price < close_price * 0.98) FROM zz_test_nse_price_history WHERE high_price > 0 AND low_price > 0 AND close_price > 0")
    print("low>close / high<close after:", cur.fetchall())
    for t, a, b in (("DIXON", "2019-12-27", "2020-01-02"), ("CHOLAFIN", "2019-06-12", "2019-06-17"), ("NIFTYBEES", "2019-12-17", "2019-12-20"), ("REDINGTON", "2021-06-25", "2021-07-01")):
        cur.execute("SELECT nse_ticker, date, open_price, high_price, low_price, close_price FROM zz_test_nse_price_history WHERE nse_ticker=%s AND date BETWEEN %s AND %s", (t, a, b))
        for r in cur.fetchall(): print(r)
finally:
    for t in T:
        cur.execute("DROP TABLE IF EXISTS zz_test_" + t)
    cur.execute("show tables like 'zz%'"); print("left", cur.fetchall())
