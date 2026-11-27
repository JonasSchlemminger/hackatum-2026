"""Risk guard: call before sending anything. Losing the bot to a limit breach is the #1 hackathon fail."""
from dataclasses import dataclass


@dataclass
class RiskLimits:
    max_position: int = 100
    max_order_volume: int = 20
    max_loss: float = -5_000.0


def allowed(position: int, side: str, volume: int, pnl: float, lim: RiskLimits) -> bool:
    if pnl < lim.max_loss or volume > lim.max_order_volume:
        return False
    new_pos = position + volume if side == "bid" else position - volume
    return abs(new_pos) <= lim.max_position
