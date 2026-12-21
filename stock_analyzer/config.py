"""
Configuration loader and startup validator for Indian Stock Analyzer.
"""
import os
import yaml

_DEFAULT_CONFIG = {
    "MAX_PRICE": 2000,
    "MIN_PRICE": 1,
    "BUDGET": 2000,
    "TOP_N": 20,
    "WEIGHTS": {
        "fundamentals": 0.40,
        "technical": 0.40,
        "risk": 0.20,
    },
    "USE_SCREENER": True,
    "USE_MONEYCONTROL": True,
    "USE_NSE": True,
    "PRICE_MISMATCH_PCT": 5.0,
    "CACHE_TTL_HOURS": 4,
    "CACHE_DIR": ".cache",
    "REQUEST_DELAY_SEC": 0.35,
    "REQUEST_TIMEOUT_SEC": 15,
    "MAX_WORKERS": 4,
    "TEST_STOCK_LIMIT": 0,
    "BACKTEST_YEARS": 2,
    "BACKTEST_COST_BPS": 15.0,
    "BACKTEST_SLIPPAGE_BPS": 10.0,
    "SCHEDULE_TIME_IST": "15:35",
}

_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")


def validate_config(cfg: dict) -> dict:
    """Validate configuration values at startup. Raises ValueError on invalid config."""
    min_p = float(cfg.get("MIN_PRICE", 0))
    max_p = float(cfg.get("MAX_PRICE", 0))
    if min_p < 0:
        raise ValueError(f"Invalid config: MIN_PRICE ({min_p}) must be >= 0.")
    if min_p >= max_p:
        raise ValueError(f"Invalid config: MIN_PRICE ({min_p}) must be strictly less than MAX_PRICE ({max_p}).")

    budget = float(cfg.get("BUDGET", 0))
    if budget <= 0:
        raise ValueError(f"Invalid config: BUDGET ({budget}) must be > 0.")

    top_n = int(cfg.get("TOP_N", 0))
    if top_n < 1:
        raise ValueError(f"Invalid config: TOP_N ({top_n}) must be >= 1.")

    max_workers = int(cfg.get("MAX_WORKERS", 4))
    if not (1 <= max_workers <= 16):
        raise ValueError(f"Invalid config: MAX_WORKERS ({max_workers}) must be between 1 and 16.")

    req_timeout = float(cfg.get("REQUEST_TIMEOUT_SEC", 15))
    if req_timeout <= 0:
        raise ValueError(f"Invalid config: REQUEST_TIMEOUT_SEC ({req_timeout}) must be > 0.")

    weights = cfg.get("WEIGHTS")
    if not isinstance(weights, dict):
        raise ValueError("Invalid config: WEIGHTS must be a mapping of fundamentals, technical, risk.")

    required_keys = ("fundamentals", "technical", "risk")
    for k in required_keys:
        if k not in weights:
            raise ValueError(f"Invalid config: WEIGHTS missing required key '{k}'.")
        w_val = float(weights[k])
        if w_val < 0:
            raise ValueError(f"Invalid config: WEIGHTS['{k}'] ({w_val}) cannot be negative.")
        weights[k] = w_val

    w_sum = sum(weights[k] for k in required_keys)
    if abs(w_sum - 1.0) > 1e-4:
        raise ValueError(
            f"Invalid config: WEIGHTS must sum to 1.0 (got {w_sum:.4f}: {weights})."
        )

    return cfg


def load_config(path: str = _CONFIG_PATH) -> dict:
    """Load config from YAML, fall back to defaults for missing keys, and validate."""
    cfg = {
        k: (dict(v) if isinstance(v, dict) else v)
        for k, v in _DEFAULT_CONFIG.items()
    }
    try:
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        for k, v in user_cfg.items():
            if k == "WEIGHTS" and isinstance(v, dict):
                cfg["WEIGHTS"].update(v)
            else:
                cfg[k] = v
    except FileNotFoundError:
        print(f"[config] config.yaml not found at {path}, using defaults.")
    except Exception as e:
        raise ValueError(f"Error reading config.yaml at {path}: {e}") from e

    return validate_config(cfg)


CONFIG = load_config()
