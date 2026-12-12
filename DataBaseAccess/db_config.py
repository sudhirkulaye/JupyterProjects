"""
One place for the MySQL (timelineofwealth) credentials used by every Python program in JupyterProjects.

Credentials live in db_config.ini next to this file (not in git). Change the database there only.

Use from a program in JupyterProjects/<Project>/ :

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DataBaseAccess"))
    import db_config

    conn = db_config.get_connection()        # pymysql connection
    engine = db_config.get_engine()          # SQLAlchemy engine (pandas.read_sql)

From a notebook use Path.cwd().parent / "DataBaseAccess" instead of Path(__file__)... .

Command line:
    python db_config.py              test the connection
    python db_config.py --password   store a new (encrypted) password in db_config.ini
"""
import configparser
import getpass
import sys
from pathlib import Path

CONFIG_FILE = Path(__file__).resolve().parent / "db_config.ini"
SECTION = "mysql"


def _read():
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"{CONFIG_FILE} not found - see the example in DataBaseAccess/README.md")
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(CONFIG_FILE)
    return cfg


def get_db_params():
    """dict(host, port, user, password, database). Password is decrypted if stored encrypted."""
    s = _read()[SECTION]
    if s.get("password_enc"):
        from cryptography.fernet import Fernet
        password = Fernet(s["encryption_key"].encode()).decrypt(s["password_enc"].encode()).decode()
    else:
        password = s.get("password", "")
    return {"host": s.get("host", "localhost"), "port": s.getint("port", 3306),
            "user": s["user"], "password": password, "database": s["database"]}


def get_connection(**kwargs):
    """pymysql connection (autocommit on unless overridden)."""
    import pymysql
    p = get_db_params()
    kwargs.setdefault("autocommit", True)
    # No SSL, like the site (useSSL=false): older MySQL servers offer TLS versions newer Pythons refuse
    # ("SSL: WRONG_VERSION_NUMBER"), and the database is on this laptop anyway.
    kwargs.setdefault("ssl_disabled", True)
    return pymysql.connect(host=p["host"], port=p["port"], user=p["user"], password=p["password"],
                           database=p["database"], **kwargs)


def get_engine(**kwargs):
    """SQLAlchemy engine for pandas.read_sql etc."""
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL
    p = get_db_params()
    url = URL.create("mysql+pymysql", username=p["user"], password=p["password"],
                     host=p["host"], port=p["port"], database=p["database"])
    connect_args = kwargs.pop("connect_args", {})
    connect_args.setdefault("ssl_disabled", True)  # same reason as get_connection
    return create_engine(url, connect_args=connect_args, **kwargs)


def set_password(password):
    """Encrypt `password` with a new key and save it in db_config.ini (removes any plain password)."""
    from cryptography.fernet import Fernet
    cfg = _read()
    key = Fernet.generate_key()
    cfg[SECTION]["encryption_key"] = key.decode()
    cfg[SECTION]["password_enc"] = Fernet(key).encrypt(password.encode()).decode()
    cfg[SECTION].pop("password", None)
    with open(CONFIG_FILE, "w") as f:
        cfg.write(f)


if __name__ == "__main__":
    if "--password" in sys.argv:
        set_password(getpass.getpass("New database password: "))
        print(f"Saved (encrypted) in {CONFIG_FILE}")
    p = get_db_params()
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute("SELECT MAX(date) FROM nse_price_history")
        print(f"Connected to {p['user']}@{p['host']}:{p['port']}/{p['database']} - "
              f"latest NSE date {cur.fetchone()[0]}")
    conn.close()
