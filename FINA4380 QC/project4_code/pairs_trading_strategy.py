"""
Pairs trading strategy implementation with multiple entry/exit signals.

Combines z-score, Kalman filter, and technical indicators for signals.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PairsPosition:
    """Represents a single pairs trading position."""

    def __init__(
        self,
        symbol1: str,
        symbol2: str,
        entry_date: pd.Timestamp,
        entry_price_1: float,
        entry_price_2: float,
        position_type: str,
        hedge_ratio: float,
        position_size: float,
    ):
        """
        Initialize position.

        Args:
            symbol1: First symbol
            symbol2: Second symbol
            entry_date: Entry date
            entry_price_1: Entry price for symbol 1
            entry_price_2: Entry price for symbol 2
            position_type: 'long' or 'short'
            hedge_ratio: Hedging ratio (units of symbol2 per unit of symbol1)
            position_size: Position size in symbol1
        """
        self.symbol1 = symbol1
        self.symbol2 = symbol2
        self.entry_date = entry_date
        self.entry_price_1 = entry_price_1
        self.entry_price_2 = entry_price_2
        self.position_type = position_type
        self.hedge_ratio = hedge_ratio
        self.position_size = position_size
        self.exit_date = None
        self.exit_price_1 = None
        self.exit_price_2 = None
        self.reason = None

    def pnl(self, price_1: float, price_2: float) -> float:
        """Calculate unrealized P&L."""
        if self.position_type == "long":
            pnl1 = self.position_size * (price_1 - self.entry_price_1)
            pnl2 = -self.position_size * self.hedge_ratio * (price_2 - self.entry_price_2)
        else:  # short
            pnl1 = -self.position_size * (price_1 - self.entry_price_1)
            pnl2 = self.position_size * self.hedge_ratio * (price_2 - self.entry_price_2)

        return pnl1 + pnl2

    def close(
        self,
        exit_date: pd.Timestamp,
        exit_price_1: float,
        exit_price_2: float,
        reason: str = "exit",
    ):
        """Close the position."""
        self.exit_date = exit_date
        self.exit_price_1 = exit_price_1
        self.exit_price_2 = exit_price_2
        self.reason = reason

    def is_open(self) -> bool:
        """Check if position is still open."""
        return self.exit_date is None

    def realized_pnl(self) -> float:
        """Calculate realized P&L."""
        if self.exit_date is None:
            return 0

        if self.position_type == "long":
            pnl1 = self.position_size * (self.exit_price_1 - self.entry_price_1)
            pnl2 = -self.position_size * self.hedge_ratio * (self.exit_price_2 - self.entry_price_2)
        else:  # short
            pnl1 = -self.position_size * (self.exit_price_1 - self.entry_price_1)
            pnl2 = self.position_size * self.hedge_ratio * (self.exit_price_2 - self.entry_price_2)

        return pnl1 + pnl2


class PairsTradingStrategy:
    """Pairs trading strategy with dynamic position management."""

    def __init__(
        self,
        symbol1: str,
        symbol2: str,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.0,
        stop_loss_z_score: float = 3.5,
        stop_loss_pct: float = 0.05,
        position_sizing: str = "fixed",
        kelly_fraction: float = 0.25,
    ):
        """
        Initialize strategy.

        Args:
            symbol1: Long symbol
            symbol2: Short symbol
            entry_threshold: Z-score threshold for entry (absolute value)
            exit_threshold: Z-score threshold for exit
            stop_loss_z_score: Z-score for stop-loss
            stop_loss_pct: Percentage stop-loss
            position_sizing: 'fixed' or 'kelly'
            kelly_fraction: Kelly fraction if using Kelly sizing
        """
        self.symbol1 = symbol1
        self.symbol2 = symbol2
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.stop_loss_z_score = stop_loss_z_score
        self.stop_loss_pct = stop_loss_pct
        self.position_sizing = position_sizing
        self.kelly_fraction = kelly_fraction

        self.positions: List[PairsPosition] = []
        self.signals = pd.DataFrame()

    def generate_signals(
        self,
        z_score: pd.Series,
        kalman_beta: Optional[np.ndarray] = None,
        kalman_innovation: Optional[np.ndarray] = None,
        technical_signal: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Generate trading signals.

        Args:
            z_score: Z-score of spread
            kalman_beta: Kalman filter estimates (optional)
            kalman_innovation: Kalman innovations (optional)
            technical_signal: Technical indicator signal (optional)

        Returns:
            DataFrame with signals
        """
        signals = pd.DataFrame(index=z_score.index)

        # Z-score based signals
        signals["z_score"] = z_score
        signals["z_score_entry"] = (np.abs(z_score) > self.entry_threshold).astype(int)
        signals["z_score_exit"] = (np.abs(z_score) < self.exit_threshold).astype(int)

        # Direction signals
        signals["entry_long"] = (z_score < -self.entry_threshold).astype(int)
        signals["entry_short"] = (z_score > self.entry_threshold).astype(int)

        # Kalman filter signals
        if kalman_beta is not None:
            signals["kalman_beta"] = kalman_beta
            signals["kalman_beta_direction"] = np.sign(kalman_beta)

        if kalman_innovation is not None:
            signals["kalman_innovation"] = kalman_innovation

        # Technical signals
        if technical_signal is not None:
            signals["technical_signal"] = technical_signal

        self.signals = signals
        return signals

    def compute_position_size(
        self,
        current_capital: float,
        sharpe_ratio: Optional[float] = None,
        win_rate: Optional[float] = None,
    ) -> float:
        """
        Compute position size using fixed or Kelly criterion.

        Args:
            current_capital: Current account capital
            sharpe_ratio: Sharpe ratio (for Kelly)
            win_rate: Win rate (for Kelly)

        Returns:
            Position size fraction
        """
        if self.position_sizing == "fixed":
            return 0.01  # 1% of capital

        elif self.position_sizing == "kelly":
            if sharpe_ratio is None or win_rate is None:
                return 0.01

            # Kelly formula: f = (p * b - q) / b, simplified for pairs
            # where p is win probability
            if win_rate == 0 or win_rate == 1:
                return 0.01

            kelly_fraction = (win_rate * sharpe_ratio) / (1 - win_rate)
            kelly_fraction = max(0, min(kelly_fraction, 0.25))  # Cap at 25%

            return kelly_fraction * self.kelly_fraction

        return 0.01

    def check_entry_signal(
        self,
        z_score: float,
        kalman_beta: Optional[float] = None,
    ) -> Optional[str]:
        """
        Check if entry signal is generated.

        Args:
            z_score: Current z-score
            kalman_beta: Kalman filter beta (optional)

        Returns:
            'long', 'short', or None
        """
        if z_score < -self.entry_threshold:
            return "long"
        elif z_score > self.entry_threshold:
            return "short"

        return None

    def check_exit_signal(
        self,
        z_score: float,
        position: PairsPosition,
    ) -> Optional[str]:
        """
        Check if exit signal is generated.

        Args:
            z_score: Current z-score
            position: Current position

        Returns:
            Reason for exit or None
        """
        # Exit when z-score crosses zero
        if np.abs(z_score) < self.exit_threshold:
            return "z_score_mean_reversion"

        return None

    def check_stop_loss(
        self,
        pnl: float,
        initial_capital: float,
        z_score: float,
    ) -> Optional[str]:
        """
        Check if stop-loss is triggered.

        Args:
            pnl: Current P&L
            initial_capital: Initial capital
            z_score: Current z-score

        Returns:
            Reason for stop or None
        """
        # Percentage stop-loss
        pnl_pct = pnl / initial_capital
        if pnl_pct < -self.stop_loss_pct:
            return "stop_loss_pct"

        # Z-score stop-loss
        if np.abs(z_score) > self.stop_loss_z_score:
            return "stop_loss_z_score"

        return None


class MultiPairStrategy:
    """Manages multiple pairs trading simultaneously."""

    def __init__(self, pairs: List[Tuple[str, str]], **strategy_kwargs):
        """
        Initialize multi-pair strategy.

        Args:
            pairs: List of (symbol1, symbol2) tuples
            **strategy_kwargs: Arguments for PairsTradingStrategy
        """
        self.strategies: Dict[str, PairsTradingStrategy] = {}
        self.pair_names = []

        for sym1, sym2 in pairs:
            pair_name = f"{sym1}_{sym2}"
            self.pair_names.append(pair_name)
            self.strategies[pair_name] = PairsTradingStrategy(sym1, sym2, **strategy_kwargs)

        self.all_positions: List[PairsPosition] = []

    def generate_all_signals(
        self,
        z_scores: Dict[str, pd.Series],
        kalman_results: Optional[Dict] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate signals for all pairs.

        Args:
            z_scores: Dictionary mapping pair names to z-score series
            kalman_results: Optional Kalman filter results

        Returns:
            Dictionary of signal DataFrames
        """
        all_signals = {}

        for pair_name, strategy in self.strategies.items():
            if pair_name not in z_scores:
                continue

            z_score = z_scores[pair_name]
            kalman_beta = None

            if kalman_results and pair_name in kalman_results:
                result = kalman_results[pair_name]
                if 'states' in result:
                    kalman_beta = result['states'][:, 0]

            signals = strategy.generate_signals(z_score, kalman_beta=kalman_beta)
            all_signals[pair_name] = signals

        return all_signals

    def add_position(self, position: PairsPosition) -> None:
        """Add position to tracking."""
        self.all_positions.append(position)

    def get_open_positions(self) -> List[PairsPosition]:
        """Get all currently open positions."""
        return [p for p in self.all_positions if p.is_open()]

    def close_position(
        self,
        position: PairsPosition,
        exit_date: pd.Timestamp,
        exit_price_1: float,
        exit_price_2: float,
        reason: str = "exit",
    ) -> None:
        """Close a position."""
        position.close(exit_date, exit_price_1, exit_price_2, reason)

    def get_portfolio_pnl(
        self,
        price_1_dict: Dict[str, float],
        price_2_dict: Dict[str, float],
    ) -> float:
        """
        Get total P&L from all open positions.

        Args:
            price_1_dict: Current prices for symbol1 by pair
            price_2_dict: Current prices for symbol2 by pair

        Returns:
            Total P&L
        """
        total_pnl = 0

        for position in self.get_open_positions():
            pair_name = f"{position.symbol1}_{position.symbol2}"

            if pair_name in price_1_dict and pair_name in price_2_dict:
                p1 = price_1_dict[pair_name]
                p2 = price_2_dict[pair_name]
                total_pnl += position.pnl(p1, p2)

        return total_pnl

    def summary_statistics(self) -> pd.DataFrame:
        """
        Calculate summary statistics for all closed positions.

        Returns:
            DataFrame with statistics
        """
        closed_positions = [p for p in self.all_positions if not p.is_open()]

        if not closed_positions:
            return pd.DataFrame()

        stats_list = []

        for position in closed_positions:
            pnl = position.realized_pnl()
            duration = (position.exit_date - position.entry_date).days

            stats_list.append({
                "pair": f"{position.symbol1}_{position.symbol2}",
                "entry_date": position.entry_date,
                "exit_date": position.exit_date,
                "position_type": position.position_type,
                "pnl": pnl,
                "duration_days": duration,
                "reason": position.reason,
            })

        return pd.DataFrame(stats_list)
