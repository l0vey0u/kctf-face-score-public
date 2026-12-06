def connection():
    db = sqlite3.connect(DB_PATH, timeout=5)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("PRAGMA secure_delete=ON")
        with db:
            yield db
    finally:
        db.close()


def checkpoint():
    try:
        with connection() as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.OperationalError:
        pass


def cache_secret():
    path = os.path.join(os.path.dirname(DB_PATH), "cache.key")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(descriptor, "wb") as secret_file:
            secret_file.write(secrets.token_bytes(32))
            secret_file.flush()
            os.fsync(secret_file.fileno())
    with open(path, "rb") as secret_file:
        secret = secret_file.read()
    if len(secret) != 32:
        raise ValueError("invalid cache key")
    return secret


def cached_score(namespace, image_digest):
    with connection() as db:
        row = db.execute("""SELECT response FROM score_cache
            WHERE namespace=? AND image_digest=? AND expires_at>?""",
            (namespace, image_digest, time.time())).fetchone()
    return row["response"] if row else None


def cache_score(namespace, image_digest, response, ttl):
    expiry = time.time() + ttl
    with connection() as db:
        db.execute("""INSERT INTO score_cache(namespace,image_digest,response,expires_at)
            VALUES(?,?,?,?) ON CONFLICT(namespace,image_digest)
            DO UPDATE SET response=excluded.response, expires_at=excluded.expires_at""",
            (namespace, image_digest, response, expiry))
        db.execute("DELETE FROM score_cache WHERE expires_at<=?", (time.time(),))
        db.execute("""DELETE FROM score_cache WHERE rowid IN (
            SELECT rowid FROM score_cache ORDER BY expires_at DESC LIMIT -1 OFFSET 40000
        )""")


def expire_score_cache():
    """Remove expired photo-derived cache rows even without new scores."""
    with connection() as db:
        removed = db.execute("DELETE FROM score_cache WHERE expires_at<=?", (time.time(),)).rowcount
    if removed:
        checkpoint()
    return removed


def add_history(user_id, score, comment, thumbnail):
    with connection() as db:
        cursor = db.execute("""INSERT INTO history(user_id,score,comment,thumbnail,created_at)
            VALUES(?,?,?,?,?)""", (user_id, score, comment, thumbnail, time.time()))
        return cursor.lastrowid


def history_thumbnail(user_id, entry_id):
    with connection() as db:
        row = db.execute("SELECT thumbnail FROM history WHERE id=? AND user_id=?", (entry_id, user_id)).fetchone()
    return row["thumbnail"] if row else None


def remove_history(user_id, entry_id):
    with connection() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT ranking_id FROM history WHERE id=? AND user_id=?", (entry_id, user_id)).fetchone()
        if not row:
            return False
        if row["ranking_id"]:
            db.execute("DELETE FROM rankings WHERE id=? AND owner_user_id=?", (row["ranking_id"], user_id))
        db.execute("DELETE FROM history WHERE id=? AND user_id=?", (entry_id, user_id))
    checkpoint()
    return True


def ranking_thumbnail(rank_id):
    with connection() as db:
        row = db.execute("SELECT thumbnail FROM rankings WHERE id=?", (rank_id,)).fetchone()
    return row["thumbnail"] if row else None


def remove_ranking(user_id, rank_id):
    with connection() as db:
        cursor = db.execute("DELETE FROM rankings WHERE id=? AND owner_user_id=?", (rank_id, user_id))
        removed = cursor.rowcount == 1
    if removed:
        checkpoint()
    return removed
