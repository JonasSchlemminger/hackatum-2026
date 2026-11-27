"""Challenge constants (from the hackaTUM 2026 Optibook challenge page)."""
STOCKS = ["AMD", "AVGO", "CRWV", "MU", "NBIS", "NVDA", "SNDK", "VRT"]
TICK = 0.10
POSITION_LIMIT = 100          # +-100 per instrument
OUTSTANDING_LIMIT = 200       # outstanding order volume per instrument
EXCHANGE_RATE_LIMIT = 25      # req/s across all instruments -> disconnect if exceeded
SAFE_RATE = 15                # what we actually allow ourselves (headroom for bursts/clock jitter)

# Words used to map social-media posts to tickers. Extend after reading real posts.
ALIASES = {
    "AMD": ["amd", "advanced micro", "lisa su", "ryzen", "radeon", "instinct"],
    "AVGO": ["avgo", "broadcom", "hock tan", "vmware"],
    "CRWV": ["crwv", "coreweave"],
    "MU": ["micron", "$mu", " mu ", "hbm"],
    "NBIS": ["nbis", "nebius"],
    "NVDA": ["nvda", "nvidia", "jensen", "cuda", "blackwell", "rubin"],
    "SNDK": ["sndk", "sandisk", "nand", "flash memory"],
    "VRT": ["vrt", "vertiv", "liquid cooling", "data center power"],
}
