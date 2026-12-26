"""Hand-written risk sizing helpers for the Pump.fun paper sprint.

Paper trading only: nothing here moves real funds. The helpers turn a
raw momentum signal into a capped stake and decide exits from a small
set of explicit rules, so the strategy's behaviour can be reasoned
about (and unit-checked) without the live feed.

Design notes
------------
* Stakes are a fixed fraction of the paper bankroll, hard-capped, and
  shrink when recent realised volatility is high.
* A reserve floor is never crossed: if the bankroll would dip below
  it, no new position opens.
* Exits are evaluated in a fixed priority order -- stop-loss first,
  then take-profit, then the trailing stop -- so a position can never
  be kept alive by a later, weaker rule.
* All thresholds are plain floats; there is no hidden state.
"""

from dataclasses import dataclass

SOL = 1_000_000_000  # lamports per SOL, for readability of constants


@dataclass
class Position:
    """One open paper position."""

    mint: str
    entry_price: float
    stake_sol: float
    peak_price: float
    opened_at: float

    def pnl_fraction(self, price: float) -> float:
        if self.entry_price <= 0:
            return 0.0
        return price / self.entry_price - 1.0

    def observe(self, price: float) -> None:
        if price > self.peak_price:
            self.peak_price = price

    def drawdown_from_peak(self, price: float) -> float:
        if self.peak_price <= 0:
            return 0.0
        return 1.0 - price / self.peak_price


@dataclass
class RiskLimits:
    reserve_floor_sol: float = 2.0  # never spend below this paper reserve
    stake_fraction: float = 0.08
    max_stake_sol: float = 1.5
    min_stake_sol: float = 0.05
    growth_min: float = 0.09
    stop_loss: float = -0.24
    take_profit: float = 0.75
    trail_drop: float = 0.22
    max_positions: int = 6


def volatility_scale(recent_returns: list[float]) -> float:
    """Shrink stakes when recent moves are wild; never grow past 1."""
    if len(recent_returns) < 3:
        return 1.0
    mean = sum(recent_returns) / len(recent_returns)
    variance = sum((r - mean) ** 2 for r in recent_returns) / len(recent_returns)
    stdev = variance ** 0.5
    if stdev <= 0.05:
        return 1.0
    if stdev >= 0.40:
        return 0.35
    # Linear taper between the two anchor points above.
    return 1.0 - (stdev - 0.05) / 0.35 * 0.65


def stake_for(bankroll_sol: float, limits: RiskLimits,
              recent_returns: list[float]) -> float:
    """Paper stake for a new position, or 0.0 when none may open."""
    spendable = bankroll_sol - limits.reserve_floor_sol
    if spendable <= 0:
        return 0.0
    raw = bankroll_sol * limits.stake_fraction
    scaled = raw * volatility_scale(recent_returns)
    capped = min(scaled, limits.max_stake_sol, spendable)
    if capped < limits.min_stake_sol:
        return 0.0
    return round(capped, 6)


def growth_ok(reserve_before: float, reserve_now: float,
              limits: RiskLimits) -> bool:
    """Momentum gate: quote reserves must be rising fast enough."""
    if reserve_before <= 0:
        return False
    return reserve_now / reserve_before - 1.0 >= limits.growth_min


def exit_reason(position: Position, price: float,
                limits: RiskLimits) -> str | None:
    """Why a position should close now, or None to keep holding."""
    pnl = position.pnl_fraction(price)
    if pnl <= limits.stop_loss:
        return "stop_loss"
    if pnl >= limits.take_profit:
        return "take_profit"
    if (position.peak_price > position.entry_price
            and position.drawdown_from_peak(price) >= limits.trail_drop):
        return "trailing_stop"
    return None


def can_open(open_positions: int, bankroll_sol: float,
             limits: RiskLimits) -> bool:
    if open_positions >= limits.max_positions:
        return False
    return bankroll_sol > limits.reserve_floor_sol


def summarise(positions: list[Position], prices: dict[str, float]) -> dict:
    """Small diagnostic summary; missing prices count as flat."""
    total_stake = sum(p.stake_sol for p in positions)
    unrealised = 0.0
    for p in positions:
        price = prices.get(p.mint, p.entry_price)
        unrealised += p.stake_sol * p.pnl_fraction(price)
    return {
        "positions": len(positions),
        "total_stake_sol": round(total_stake, 6),
        "unrealised_sol": round(unrealised, 6),
    }


if __name__ == "__main__":
    limits = RiskLimits()
    demo = Position("demo", entry_price=1.0, stake_sol=0.5,
                    peak_price=1.4, opened_at=0.0)
    assert stake_for(10.0, limits, [0.01, -0.02, 0.015]) > 0
    assert stake_for(2.0, limits, []) == 0.0
    assert growth_ok(100.0, 112.0, limits)
    assert not growth_ok(100.0, 104.0, limits)
    assert exit_reason(demo, 0.7, limits) == "stop_loss"
    assert exit_reason(demo, 1.8, limits) == "take_profit"
    assert exit_reason(demo, 1.05, limits) == "trailing_stop"
    assert exit_reason(demo, 1.3, limits) is None
    print("risk_sizing self-check passed")
