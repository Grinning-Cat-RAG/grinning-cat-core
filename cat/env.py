import os


def get_supported_env_variables():
    return {
        "CAT_ADMIN_DEFAULT_PASSWORD": None,  # REQUIRED: no default, the app refuses to start without a strong secret,
        "CAT_API_KEY": None,
        "CAT_DEBUG": "true",
        "CAT_LOG_LEVEL": "INFO",
        "CAT_CORS_ENABLED": "true",
        "CAT_CORS_ALLOWED_ORIGINS": None,
        "CAT_CORS_FORWARDED_ALLOW_IPS": "*",
        "CAT_REDIS_HOST": None,
        "CAT_REDIS_PORT": "6379",
        "CAT_REDIS_PASSWORD": "",
        "CAT_REDIS_DB": "0",
        "CAT_REDIS_TLS": False,
        "CAT_QDRANT_HOST": "grinning_cat_vector_memory",
        "CAT_QDRANT_API_KEY": None,
        "CAT_JWT_SECRET": None,  # REQUIRED: no default, the app refuses to start without a strong secret
        "CAT_JWT_EXPIRE_MINUTES": str(60 * 24),  # JWT expires after 1 day (with refresh tokens, 15 is recommended)
        "CAT_JWT_REFRESH_EXPIRE_MINUTES": str(60 * 24 * 7),  # refresh token idle lifetime: 7 days
        "CAT_JWT_REFRESH_MAX_LIFETIME_MINUTES": str(60 * 24 * 30),  # absolute session lifetime: 30 days
        # brute-force protection on /auth/token and /auth/refresh (fixed window)
        "CAT_AUTH_RATE_LIMIT_WINDOW_SECONDS": "900",  # 15 minutes
        "CAT_AUTH_MAX_ATTEMPTS_PER_IP": "30",  # login attempts per IP per window
        "CAT_AUTH_MAX_FAILURES_PER_USER": "10",  # failed logins per username per window
        "CAT_AUTH_MAX_REFRESH_PER_IP": "120",  # refresh calls per IP per window
        "CAT_HTTPS_PROXY_MODE": "false",
        "CAT_HISTORY_EXPIRATION": None,  # in minutes
        "CAT_MAX_REPETITION_CHARS": "2000",  # collapse periodic runs at least this long
        "CAT_CRYPTO_KEY": None, # REQUIRED: no default, the app refuses to start without a strong secret
        "CAT_CRYPTO_SALT": None, # REQUIRED: no default, the app refuses to start without a strong secret
        "CAT_INGESTION_MAX_CONCURRENCY": "2",
        "CAT_INGESTION_WORKERS": "2",
        "CAT_DELETE_COMPLETION_ON_BOOT": "true",
        "CAT_INGESTION_NICENESS": "5",
        "CAT_INGESTION_HEARTBEAT_SECONDS": "30",
        "CAT_INGESTION_DELETE_QUIESCE_SECONDS": "180",
        "CAT_INGESTION_DELETE_POLL_SECONDS": "5",
        "CAT_INGESTION_LOCK_TIMEOUT_SECONDS": "300",
        "CAT_INGESTION_NOT_READY_MAX_SECONDS": "3600",
        "CAT_INGESTION_RESUME_INTERVAL_SECONDS": "60",
        # opt-in token-budget split of oversized chunks in the embedding phase
        "CAT_INGESTION_SPLIT_OVERSIZED": "false",
        "CAT_INGESTION_SPLIT_MAX_TOKENS": "512",
        # batch sizes of the embedding phase (texts per embed call, points per vector-DB write/delete)
        "CAT_INGESTION_EMBED_BATCH_SIZE": "64",
        "CAT_INGESTION_POINT_BATCH_SIZE": "256",
    }


def get_env(name):
    """Utility to get an environment variable value: any variable (e.g. of a plugin), None when not set.
    - covers default supported variables and their default value
    """
    cat_default_env_variables = get_supported_env_variables()

    default = None
    if name in cat_default_env_variables:
        default = cat_default_env_variables[name]

    return os.getenv(name, default)


def get_env_bool(name):
    return get_env(name) in ("1", "true")


def get_env_float(name: str) -> float | None:
    value = get_env(name)
    if value is None:
        return None

    return float(value)


def get_env_int(name: str) -> int | None:
    value = get_env(name)
    if value is None:
        return None

    return int(value)
