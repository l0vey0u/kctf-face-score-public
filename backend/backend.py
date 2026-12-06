TTL = 12 * 60 * 60

def digest(data):
    global SECRET
    if SECRET is None:
        SECRET = store.cache_secret()
    return hmac.new(SECRET, data, hashlib.sha256).digest()


def inspect(photo, request_id):
    try:
        with Image.open(io.BytesIO(photo)) as image:
            width, height, format_name = image.width, image.height, image.format
    except Exception:
        trace(request_id, "image_decode_failed")
        return "invalid_image"
    trace(request_id, "image_inspected", width=width, height=height, format=format_name)
    if format_name not in ("JPEG", "PNG", "WEBP") or min(width, height) < 64:
        return "invalid_image"
    if max(width, height) > 8192 or width * height > 24_000_000:
        return "image_too_large"
    return None


def clean_cache(now):
    for key, (expiry, _) in list(raw_cache.items()):
        if expiry <= now:
            del raw_cache[key]
    face_cache[:] = [entry for entry in face_cache if entry["expiry"] > now or not entry["event"].is_set()]
    while len(raw_cache) > 10_000:
        raw_cache.popitem(last=False)
    while len(face_cache) > MAX_ENTRIES and face_cache[0]["event"].is_set():
        face_cache.pop(0)


def call_core(crop, request_id):
    request = urllib.request.Request(
        CORE_URL,
        data=crop,
        headers={"Content-Type": "image/jpeg", "X-Request-Id": request_id},
        method="POST",
    )
    start = time.monotonic()
    trace(request_id, "core_start", crop_bytes=len(crop))
    try:
        with opener.open(request, timeout=52) as response:
            body = response.read(16 * 1024)
    except urllib.error.HTTPError as error:
        logging.warning("core request failed: req=%s status=%d elapsed_ms=%d", request_id, error.code, round((time.monotonic() - start) * 1000))
        return error_response("model_unavailable")
    except (urllib.error.URLError, TimeoutError) as error:
        logging.warning("core request failed: req=%s error_type=%s elapsed_ms=%d", request_id, type(error).__name__, round((time.monotonic() - start) * 1000))
        return error_response("model_unavailable")
    trace(request_id, "core_response", elapsed_ms=round((time.monotonic() - start) * 1000), body_bytes=len(body))
    try:
        result = json.loads(body)
        if not 0 <= result["score"] <= 100 or not isinstance(result["comment"], str):
            raise ValueError("bad score")
    except (ValueError, KeyError, TypeError) as error:
        trace(request_id, "core_json_invalid", error_type=type(error).__name__)
        return error_response("model_unavailable")
    return 200, body


def evaluate(photo, request_id, member=False, quota_subjects=(), reservation=None):
    key = digest(photo)
    now = time.monotonic()
    with cache_lock:
        clean_cache(now)
        cached = raw_cache.get(key)
        if cached:
            raw_cache.move_to_end(key)
            trace(request_id, "raw_cache_hit")
            return cached[1]
        pending = raw_inflight.get(key)
        if pending is None:
            pending = {"event": threading.Event(), "response": None}
            raw_inflight[key] = pending
            owner = True
        else:
            owner = False
    if not owner:
        trace(request_id, "raw_inflight_wait")
        if pending["event"].wait(40):
            return pending["response"]
        trace(request_id, "raw_inflight_timeout")
        return error_response("model_unavailable")

    response = error_response("model_unavailable")
    candidate = None
    try:
        try:
            saved = store.cached_score(CACHE_NAMESPACE, b"r" + key)
        except sqlite3.Error:
            saved = None
            logging.warning("persistent cache read failed: req=%s", request_id)
        if saved is not None:
            trace(request_id, "persistent_cache_hit")
            response = (200, saved)
            return response
        invalid = inspect(photo, request_id)
        if invalid:
            trace(request_id, "image_rejected", reason=invalid)
            response = error_response(invalid)
            return response
        with (member_detection_slots if member else guest_detection_slots):
            outcome, crop, _count, focus = process_image(photo)
        trace(request_id, "face_detected", outcome=outcome, count=_count, crop_bytes=len(crop))
        if outcome != "accepted":
            response = error_response(outcome)
            return response
        face_hash, descriptors = features(crop)
        candidate = {
            "digest": digest(crop),
            "hash": face_hash,
            "descriptors": descriptors,
            "expiry": time.monotonic() + TTL,
            "event": threading.Event(),
            "response": None,
        }
        with cache_lock:
            match = next((entry for entry in reversed(face_cache) if same_face_photo(entry, candidate)), None)
            if match is None:
                face_cache.append(candidate)
        if match is not None:
            trace(request_id, "face_cache_hit")
            if match["event"].wait(40):
                response = with_focus(match["response"], focus)
            else:
                trace(request_id, "face_inflight_timeout")
            return response
        trace(request_id, "face_cache_miss")
        try:
            saved_face = store.cached_score(CACHE_NAMESPACE, b"f" + candidate["digest"])
        except sqlite3.Error:
            saved_face = None
            logging.warning("persistent face cache read failed: req=%s", request_id)
        if saved_face is not None:
            trace(request_id, "persistent_face_cache_hit")
            core_response = (200, saved_face)
        else:
            reservation.extend(store.reserve_score_quota(quota_subjects))
            with (member_core_slots if member else guest_core_slots):
                core_response = call_core(crop, request_id)
            if core_response[0] == 200:
                try:
                    store.cache_score(CACHE_NAMESPACE, b"f" + candidate["digest"], core_response[1], TTL)
                except sqlite3.Error:
                    logging.warning("persistent face cache write failed: req=%s", request_id)
        with cache_lock:
            candidate["response"] = core_response
            candidate["event"].set()
            if core_response[0] != 200:
                face_cache[:] = [entry for entry in face_cache if entry is not candidate]
        response = with_focus(core_response, focus)
        return response
    except Exception as error:
        if isinstance(error, store.QuotaExceeded):
            response = quota_response(error.kind, quota_subjects)
        else:
            logging.error("backend evaluation failed: req=%s error_type=%s", request_id, type(error).__name__)
        if candidate is not None:
            with cache_lock:
                candidate["response"] = response
                candidate["event"].set()
                face_cache[:] = [entry for entry in face_cache if entry is not candidate]
        return response
    finally:
        with cache_lock:
            if response[0] == 200:
                raw_cache[key] = (time.monotonic() + TTL, response)
            pending["response"] = response
            pending["event"].set()
            raw_inflight.pop(key, None)
        if response[0] == 200:
            try:
                store.cache_score(CACHE_NAMESPACE, b"r" + key, response[1], TTL)
            except sqlite3.Error:
                logging.warning("persistent cache write failed: req=%s", request_id)


def evaluate_private(photo, request_id, quota_subjects, reservation):
    """Never read or populate the shared photo/result caches."""
    invalid = inspect(photo, request_id)
    if invalid:
        return error_response(invalid)
    with member_detection_slots:
        outcome, crop, count, focus = process_image(photo)
    trace(request_id, "private_face_detected", outcome=outcome, count=count)
    if outcome != "accepted":
        return error_response(outcome)
    reservation.extend(store.reserve_score_quota(quota_subjects))
    with member_core_slots:
        return with_focus(call_core(crop, request_id), focus)


def thumbnail_for(photo, member=False):
    with (member_detection_slots if member else guest_detection_slots):
        outcome, crop, _count, _focus = process_image(photo)
    if outcome != "accepted":
        return None
    with Image.open(io.BytesIO(crop)) as image:
        image = image.convert("RGB")
        image.thumbnail((256, 256))
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=78, optimize=True)
        return output.getvalue()


def pending_add(owner, result, thumbnail, history_id):
    ticket = secrets.token_urlsafe(24)
    with pending_lock:
        now = time.monotonic()
        for key, entry in list(pending_scores.items()):
            if entry["expires"] <= now:
                del pending_scores[key]
        while len(pending_scores) >= 1000:
            pending_scores.popitem(last=False)
        pending_scores[ticket] = {
            "owner": owner,
            "score": result["score"],
            "thumbnail": thumbnail,
            "history_id": history_id,
            "expires": now + 10 * 60,
        }
    return ticket


def expire_pending():
    """Drop expired registration thumbnails even when no new request arrives."""
    with pending_lock:
        now = time.monotonic()
        for ticket, entry in list(pending_scores.items()):
            if entry["expires"] <= now:
                del pending_scores[ticket]


def pending_reaper():
    while True:
        time.sleep(30)
        expire_pending()
        with cache_lock:
            clean_cache(time.monotonic())
        try:
            store.expire_score_cache()
        except sqlite3.Error:
            logging.warning("expired score cache cleanup failed")
