# DataBaseAccess

`db_config.py` is the one place every Python program in JupyterProjects gets its MySQL connection from.
Credentials are in `db_config.ini` next to it (not in git; copy it to each laptop). If the database
user/password/host changes, edit only that file.

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DataBaseAccess"))  # notebook: Path.cwd().parent / "DataBaseAccess"
import db_config

conn = db_config.get_connection()   # pymysql
engine = db_config.get_engine()     # SQLAlchemy, for pandas.read_sql
```

- `python db_config.py` - test the connection.
- `python db_config.py --password` - store a new password (encrypted, new key) in `db_config.ini`.

## db_config.ini

```ini
[mysql]
host = localhost
port = 3306
database = timelineofwealth
user = towdevuser
password_enc = <Fernet-encrypted password>
encryption_key = <Fernet key>
; or instead of the two lines above:  password = <plain password>
```

The key sits next to the encrypted password, so this only keeps the password from being read at a glance;
the real protection is that the file stays off git.

`database_access.ipynb` is the older notebook that produced `DBConfig.env` (in the Windows user folder);
it is no longer used by the programs.
