# Crypto Portfolio Optimization ML Pipeline: Complete Tutorial

A comprehensive guide to building, training, and deploying machine learning models for cryptocurrency portfolio optimization.

---

## Section 1: Overview & Architecture

### System Architecture

The pipeline flows through multiple integrated stages:

```
Data Collection → SQLite Database → Data Loader → Feature Engineering →
ML Models (Return Prediction) → Risk Models (Volatility & Correlation) →
Portfolio Optimizer → Backtest Engine → Performance Analysis
```

### Module Overview

**Data Layer:**
- `collector.py`: Fetches 11 categories of crypto metrics (100+ indicators). Includes price data, on-chain metrics, market structure, and derived technical indicators.
- `crypto_data_loader.py`: Loads data from SQLite, handles resampling, and preprocessing.

**Feature Layer:**
- `feature_207.py`: Factory for 207 engineered features including technical indicators, cross-asset relationships, and sentiment measures.
- Feature selection tools using Information Coefficient (IC) analysis.

**Model Layer:**
- `models/`: Houses Random Forest, XGBoost, LSTM, Multi-Stage CNN-BiLSTM-Attention, and ensemble models.
- Each model predicts next-period returns for input cryptocurrencies.

**Risk Layer:**
- `risk_models.py`: Covariance estimation (Historical, EWMA, Ledoit-Wolf Shrinkage, DCC-GARCH).
- Volatility forecasting and dynamic correlation estimation.

**Optimization Layer:**
- `portfolio_optimizer.py`: Mean-Variance, Risk Parity, Hierarchical Risk Parity, Black-Litterman, Minimum Variance.
- Constraints handling and portfolio rebalancing.

**Evaluation Layer:**
- `backtest_engine.py`: Walk-forward backtesting with transaction cost modeling.
- Performance metrics: Sharpe ratio, Sortino, max drawdown, Calmar, VaR, CVaR.

### Prerequisites & Installation

```bash
# Clone repository
git clone <repo_url>
cd crypto-portfolio-ml

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import xgboost, tensorflow, numpy; print('All core packages installed')"
```

**Key Dependencies:** numpy, pandas, scikit-learn, xgboost, tensorflow/keras, statsmodels, cvxpy, SQLAlchemy, ccxt.

---

## Section 2: Quick Start

### 3-Step Getting Started

**Step 1: Collect Data (first time only)**
```bash
python -m scripts.collect_data --symbols BTC ETH XRP --days 30
```
This collects 30 days of data across 11 metric categories for Bitcoin, Ethereum, and Ripple.

**Step 2: Train Models**
```bash
python -m scripts.train_models --model xgboost --symbols BTC ETH XRP
```
Trains an XGBoost model on the collected data using 207 engineered features.

**Step 3: Run Backtest**
```bash
python -m scripts.backtest --model xgboost --optimizer hrp --symbols BTC ETH XRP
```
Backtests the trained model using Hierarchical Risk Parity portfolio optimization.

### What to Expect

- **Data collection:** ~5-10 minutes for 30 days of data (depends on network and exchange API)
- **Training:** ~2-5 minutes for XGBoost, ~15-30 minutes for LSTM on GPU
- **Backtesting:** ~1-2 minutes
- **Output:** CSV with daily returns, weights, and performance metrics

---

## Section 3: Data Pipeline

### Data Collector: The 11 Categories

The collector gathers comprehensive market and on-chain data:

1. **Price Data:** OHLCV (Open, High, Low, Close, Volume)
2. **Returns & Volatility:** Simple returns, log returns, realized volatility
3. **Volume Metrics:** Dollar volume, volume vs previous day, volume trend
4. **On-Chain Metrics:** Active addresses, transaction volume, exchange inflows/outflows
5. **Sentiment:** Social media sentiment, news mentions, fear & greed index
6. **Market Structure:** Bid-ask spread, order book imbalance
7. **Technical Indicators:** RSI, MACD, Stochastic
8. **Derived Metrics:** Price momentum, volatility of volatility
9. **Cross-Asset:** Correlations with BTC, dominance metrics
10. **Funding Rates:** Perpetual futures funding (for derivative-aware trading)
11. **Regime Indicators:** Market regime classification, volatility regimes

### Database Schema Overview

```
Table: crypto_metrics
├── timestamp (DateTime) - Price timestamp
├── symbol (String) - Cryptocurrency symbol (BTC, ETH, etc.)
├── category (String) - Metric category
├── metric_name (String) - Specific indicator name
├── value (Float) - The metric value
├── source (String) - Data source (exchange, blockchain, news API)
└── collection_time (DateTime) - When data was collected

Table: portfolio_snapshots
├── timestamp (DateTime)
├── weights (JSON) - Portfolio weights {symbol: weight}
├── expected_return (Float)
├── volatility (Float)
└── sharpe_ratio (Float)
```

### Loading Data with CryptoDataLoader

```python
from crypto_data_loader import CryptoDataLoader

# Initialize loader
loader = CryptoDataLoader(db_path='crypto_data.db')

# Load price data for multiple symbols
symbols = ['BTC', 'ETH', 'XRP', 'SOL']
start_date = '2024-01-01'
end_date = '2024-02-01'

price_data = loader.get_prices(
    symbols=symbols,
    start_date=start_date,
    end_date=end_date,
    interval='1h'  # Hourly data
)

# Load all metrics for feature engineering
metrics_data = loader.get_metrics(
    symbols=symbols,
    start_date=start_date,
    end_date=end_date,
    categories=['technical_indicators', 'on_chain', 'sentiment']
)

# Handle missing data
metrics_clean = loader.fill_missing_values(metrics_data, method='forward_fill')

print(f"Loaded price data shape: {price_data.shape}")
print(f"Loaded metrics shape: {metrics_data.shape}")
```

---

## Section 4: Feature Engineering

### Why Features Matter for ML

In cryptocurrency markets, raw OHLCV data alone provides limited predictive power. Features capture:
- **Momentum patterns** that predict short-term reversals or continuations
- **Volatility regimes** that affect risk and return relationships
- **Cross-asset relationships** reflecting market structure
- **Market microstructure** information that algorithms exploit

Good features increase Information Coefficient (IC), the correlation between feature and future returns—the foundation of profitable ML strategies.

### Technical Features

Momentum and volatility indicators that capture time-series patterns:

```python
from feature_207 import TechnicalFeatures

# Initialize feature generator
tech_features = TechnicalFeatures()

# Generate momentum features
momentum_features = {
    'rsi_14': compute_rsi(close_prices, period=14),
    'momentum_20': close_prices.diff(20),
    'rate_of_change_10': (close_prices - close_prices.shift(10)) / close_prices.shift(10),
}

# Volatility features
volatility_features = {
    'volatility_20': close_prices.pct_change().rolling(20).std(),
    'bollinger_upper': sma_20 + (std_20 * 2),
    'bollinger_lower': sma_20 - (std_20 * 2),
    'bollinger_width': (bollinger_upper - bollinger_lower) / sma_20,
}

# MACD (trend following)
macd_line = ema_12 - ema_26
macd_signal = macd_line.ewm(span=9).mean()
macd_features = {
    'macd': macd_line,
    'macd_signal': macd_signal,
    'macd_histogram': macd_line - macd_signal,
}
```

### Cross-Asset Features

Capture relationships between cryptocurrencies:

```python
# Correlation features
btc_eth_correlation = btc_returns.rolling(20).corr(eth_returns)
dominance_ratio = btc_market_cap / total_market_cap
btc_eth_spread = (eth_returns - btc_returns).rolling(20).mean()

# Relative strength
eth_relative_strength = eth_price / btc_price
altcoin_momentum = altcoin_index.pct_change() - btc_returns

# Sentiment divergence
eth_btc_sentiment_divergence = eth_sentiment - btc_sentiment
```

### The 207-Feature Factory

The `feature_207.py` module systematically generates features:

```python
from feature_207 import FeatureFactory207

factory = FeatureFactory207()

# Generate all 207 features
features = factory.generate_features(
    price_data=price_data,
    volume_data=volume_data,
    metrics_data=metrics_data,
    sentiment_data=sentiment_data,
    lookback_periods=[5, 10, 20, 60]  # Multiple timeframes
)

print(f"Generated {features.shape[1]} features")
print(features.head())

# Features include:
# - 40+ technical indicators across multiple timeframes
# - 30+ volatility and correlation measures
# - 25+ on-chain and market microstructure features
# - 20+ cross-asset relationship features
# - 20+ sentiment and regime features
# - 40+ derived and composite features
# Total: 207 features
```

### Feature Selection: IC Analysis

Information Coefficient (IC) measures feature predictive power:

```python
from feature_selection import compute_ic, compute_icir

# Compute IC for each feature
ic_results = compute_ic(
    features=features,
    forward_returns=forward_returns,
    periods=[1, 5, 20]  # 1-period, 5-period, 20-period ahead
)

# Rank features by predictive power
ic_ranked = ic_results.sort_values('ic_mean', ascending=False)

# Select top features
top_features = ic_ranked.head(50)
print("Top 10 features by IC:")
print(top_features[['ic_mean', 'ic_std', 'icir']])

# Filter by significance
significant_features = ic_ranked[ic_ranked['p_value'] < 0.05]['feature'].tolist()
print(f"Significant features at 5% level: {len(significant_features)}")
```

---

## Section 5: Return Prediction Models

### Random Forest: The Interpretable Ensemble

**How it works:** Creates many decision trees using random subsets of data and features. Each tree votes on the prediction; the majority wins.

**When to use:** Baseline model, need feature importance, limited computing resources, non-linear patterns.

**Pros:** Fast training, robust to outliers, feature importance built-in, handles missing values naturally.

**Cons:** Can overfit with many trees, less good at extrapolation, black-box predictions.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit

# Train Random Forest
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

# Time-series cross-validation (walk-forward)
tscv = TimeSeriesSplit(n_splits=5)
cv_scores = []

for train_idx, val_idx in tscv.split(features):
    X_train, X_val = features[train_idx], features[val_idx]
    y_train, y_val = returns[train_idx], returns[val_idx]

    rf_model.fit(X_train, y_train)
    score = rf_model.score(X_val, y_val)
    cv_scores.append(score)

print(f"Cross-validation R² scores: {cv_scores}")
print(f"Mean R²: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)
```

### XGBoost: The Performance Winner

**How it works:** Sequentially builds decision trees, each one correcting errors of previous trees using gradient boosting. Highly optimized implementation.

**When to use:** Production models, kaggle competitions, need speed + accuracy, best empirical performance.

**Pros:** Fastest training, best out-of-the-box performance, handles categorical features, regularization built-in.

**Cons:** Hyperparameters require tuning, can overfit if not careful, slower prediction than RF.

```python
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Train XGBoost
xgb_model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    lambda=1.0,  # L2 regularization
    alpha=0.5,   # L1 regularization
    random_state=42,
    n_jobs=-1
)

# Walk-forward training
predictions = []
actuals = []

for train_idx, test_idx in tscv.split(features):
    X_train, X_test = features[train_idx], features[test_idx]
    y_train, y_test = returns[train_idx], returns[test_idx]

    xgb_model.fit(X_train, y_train)
    y_pred = xgb_model.predict(X_test)

    predictions.extend(y_pred)
    actuals.extend(y_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Test MSE: {mse:.6f}, MAE: {mae:.6f}")

# Model evaluation
rmse = np.sqrt(np.mean((np.array(predictions) - np.array(actuals))**2))
print(f"Out-of-sample RMSE: {rmse:.6f}")
```

### LSTM: Capturing Temporal Patterns

**How it works:** Recurrent neural network with memory cells. Each step processes price, volume, and features while remembering patterns from history. Great for sequential data.

**When to use:** High-frequency trading, intraday signals, longer lookback periods, GPU available.

**Pros:** Captures temporal dependencies, long-range memory, flexible architecture.

**Cons:** Slow training, needs lots of data, prone to overfitting, hard to interpret.

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Prepare sequences
lookback = 20
X_sequences = []
y_sequences = []

for i in range(len(features) - lookback):
    X_sequences.append(features[i:i+lookback])
    y_sequences.append(returns[i+lookback])

X_train = np.array(X_sequences[:train_split])
y_train = np.array(y_sequences[:train_split])

# Build LSTM model
lstm_model = Sequential([
    LSTM(64, activation='relu', return_sequences=True,
         input_shape=(lookback, features.shape[1])),
    Dropout(0.2),
    LSTM(32, activation='relu', return_sequences=False),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)  # Return prediction
])

lstm_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

# Train with early stopping
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = lstm_model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)
```

### Multi-Stage Model: CNN + BiLSTM + Attention + Multi-Task Learning

**How it works:** CNN extracts local patterns, BiLSTM captures bidirectional temporal dependencies, Attention weights important time steps, multi-task learning predicts returns and volatility simultaneously.

**When to use:** When you want maximum predictive power and have sufficient data, advanced production systems.

**Pros:** State-of-the-art performance, learns multiple related tasks, attention provides interpretability.

**Cons:** Most complex, longest training time, requires GPU, needs 2-4 weeks data minimum.

```python
from tensorflow.keras.layers import (
    Conv1D, Bidirectional, Attention, Input, Concatenate
)

def build_multitask_model(lookback, n_features):
    # Input
    input_layer = Input(shape=(lookback, n_features))

    # CNN branch: extract local patterns
    cnn = Conv1D(32, 3, activation='relu')(input_layer)
    cnn = Conv1D(16, 3, activation='relu')(cnn)

    # BiLSTM branch: temporal patterns
    lstm = Bidirectional(LSTM(64, return_sequences=True))(cnn)

    # Attention: weight important time steps
    attention = Attention()([lstm, lstm])
    lstm_out = LSTM(32)(attention)

    # Task 1: Return prediction
    dense1 = Dense(16, activation='relu')(lstm_out)
    return_pred = Dense(1, name='return_output')(dense1)

    # Task 2: Volatility prediction
    dense2 = Dense(16, activation='relu')(lstm_out)
    volatility_pred = Dense(1, activation='softplus',
                            name='volatility_output')(dense2)

    model = Model(inputs=input_layer,
                  outputs=[return_pred, volatility_pred])
    return model

model = build_multitask_model(lookback=20, n_features=207)

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss={'return_output': 'mse', 'volatility_output': 'mse'},
    loss_weights={'return_output': 1.0, 'volatility_output': 0.5},
    metrics=['mae']
)

# Train multi-task
history = model.fit(
    X_train, [y_train_returns, y_train_volatility],
    validation_split=0.2,
    epochs=50,
    batch_size=32
)
```

### Ensemble: Combining Models for Robustness

**How it works:** Average predictions from multiple models. Different models capture different patterns; ensemble reduces individual model errors.

**When to use:** Production systems, competitive trading, when you want maximum robustness.

```python
from sklearn.ensemble import VotingRegressor

# Create ensemble of three models
ensemble = VotingRegressor(
    estimators=[
        ('rf', rf_model),
        ('xgb', xgb_model),
        ('lstm', lstm_model)  # Requires custom wrapper for sklearn API
    ],
    weights=[0.3, 0.5, 0.2]  # XGBoost weighted most
)

# Make ensemble predictions
ensemble_predictions = ensemble.predict(X_test)

# Weight predictions by past performance on validation set
weights = np.array([0.25, 0.45, 0.30])  # Based on validation IC
weighted_pred = (
    weights[0] * rf_preds +
    weights[1] * xgb_preds +
    weights[2] * lstm_preds
)
```

### When to Use Which Model

| Model | Speed | Accuracy | Data Needed | Interpretability | Use Case |
|-------|-------|----------|-------------|------------------|----------|
| Random Forest | Fast | Good | Moderate | Good | Baseline, feature importance |
| XGBoost | Medium | Excellent | Moderate | Fair | Production, balanced |
| LSTM | Slow | Very Good | Lots | Poor | Complex temporal patterns |
| Multi-Stage | Very Slow | Excellent | Lots | Fair | Maximum performance |
| Ensemble | Slow | Excellent | Lots | Fair | Production, robustness |

---

## Section 6: Risk Models

### Why Covariance Estimation Matters

In portfolio optimization, the covariance matrix of asset returns is as important as return forecasts. It determines:
- Risk allocation across assets
- Portfolio volatility
- Diversification benefits
- Hedge effectiveness

Poor covariance estimates can kill a strategy. Crypto markets are especially tricky due to regime changes.

### Covariance Estimation Methods

**Historical Covariance:**
```python
import numpy as np

def historical_covariance(returns, window=60):
    """Simple rolling covariance"""
    return returns.rolling(window).cov()
```
**When:** Data-rich environments, stable regimes. **Cons:** Doesn't adapt to recent changes, assumes past is good predictor.

**EWMA (Exponentially Weighted Moving Average):**
```python
def ewma_covariance(returns, alpha=0.06):
    """Recent observations weighted more"""
    weights = np.array([alpha * (1 - alpha)**i
                       for i in range(len(returns))])
    weights /= weights.sum()
    return np.cov(returns.T, aweights=weights)
```
**When:** Fast-changing markets like crypto. **Cons:** Still ad-hoc, recent noise amplified.

**Ledoit-Wolf Shrinkage:**
```python
from sklearn.covariance import LedoitWolf

def ledoit_wolf_covariance(returns):
    """Shrinks toward structured target"""
    estimator = LedoitWolf()
    cov_matrix, _ = estimator.fit(returns).covariance_, estimator.shrinkage_
    return cov_matrix
```
**When:** Limited data or high dimensionality. **Pros:** Theoretically optimal, reduces estimation error.

**DCC-GARCH: Dynamic Conditional Correlation**
```python
# Volatility and correlation co-evolve
# Each asset has its own GARCH(1,1) for volatility
# Correlations update dynamically based on conditional covariances

# Pseudo-code:
# 1. Estimate univariate GARCH for each asset
# 2. Compute standardized residuals
# 3. Model correlation dynamics: Q_t = (1-a-b)*Q + a*z_{t-1}*z_{t-1}' + b*Q_{t-1}
# 4. Final correlation: R_t = D_t^{-1} * Q_t * D_t^{-1}
#    where D_t is diagonal matrix of GARCH volatilities

from arch import arch_model

# Fit GARCH for single asset
am = arch_model(returns, vol='GARCH', p=1, q=1)
res = am.fit(disp='off')
conditional_volatility = res.conditional_volatility
```

### Recommendations for Crypto Markets

1. **High-frequency (hourly):** Use EWMA with alpha=0.06 or Ledoit-Wolf shrinkage
2. **Medium-frequency (daily):** Start with EWMA, compare to historical
3. **Multi-asset:** Use DCC-GARCH for regime-aware dynamic correlations
4. **Stressed periods:** Increase shrinkage intensity, shorten lookback window
5. **Crypto-specific:** Correlations spike to 1.0 in bear markets; use regime filters

```python
class RiskModelSelector:
    @staticmethod
    def select_model(frequency, n_assets, data_length, stability_test):
        """Auto-select best risk model"""
        if frequency == 'intraday':
            return 'ewma_or_ledoit_wolf'
        elif n_assets > 20:
            return 'ledoit_wolf_shrinkage'
        elif stability_test < 0.7:  # Unstable market
            return 'ewma_short_window'
        else:
            return 'dcc_garch'
```

---

## Section 7: Portfolio Optimization

### Mean-Variance (Markowitz)

**Theory:** Find portfolio minimizing variance subject to expected return constraint, or maximize Sharpe ratio.

**Formula:** minimize w^T * Σ * w - λ * (w^T * μ) subject to Σ(w_i) = 1

**When:** Sufficient return forecast confidence, moderate number of assets.

**Limitations:** Extremely sensitive to return forecast errors, many short positions possible.

```python
import cvxpy as cp

def mean_variance_portfolio(mu, sigma, target_return):
    """Markowitz portfolio"""
    n = len(mu)
    w = cp.Variable(n)

    # Minimize variance
    objective = cp.Minimize(cp.quad_form(w, sigma))

    # Constraints
    constraints = [
        cp.sum(w) == 1,  # Fully invested
        w >= 0,          # Long-only
        w.T @ mu >= target_return  # Return constraint
    ]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    return w.value, problem.value  # weights, variance
```

### Risk Parity

**Idea:** Equal risk contribution from each asset. No return forecasts needed—only volatilities and correlations.

**When:** Don't trust return forecasts, want simplicity and robustness.

**Pros:** Stable, less sensitive to forecasting errors, market-neutral structure.

**Cons:** Lower returns than active, all assets weighted positive.

```python
def risk_parity_portfolio(sigma):
    """Equal risk contribution"""
    inv_vols = 1.0 / np.diag(sigma)
    weights = inv_vols / inv_vols.sum()
    return weights
```

### HRP (Hierarchical Risk Parity)

**Idea:** Use hierarchical clustering to group correlated assets. Allocate risk equally across clusters, then within clusters.

**When:** High-dimensional portfolios, complex correlation structures, robust to estimation error.

**Pros:** More stable than mean-variance, captures correlation structure, better portfolio properties.

```python
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist

def hierarchical_risk_parity(returns):
    """HRP algorithm"""
    # 1. Compute correlation-based distance
    corr_matrix = returns.corr()
    distance_matrix = np.sqrt(0.5 * (1 - corr_matrix))

    # 2. Hierarchical clustering
    linkage_matrix = linkage(pdist(distance_matrix), method='ward')

    # 3. Recursive equal-weight within clusters
    # (implementation involves tree traversal)

    return weights
```

### Black-Litterman

**Idea:** Combine market equilibrium (implied returns from MV) with your ML model's view on returns. Shrinks extreme positions.

**When:** Have confident ML return forecasts, want to use market prices as anchor.

**Pros:** Avoids extreme positions, incorporates market views, smoother weights.

```python
def black_litterman_portfolio(market_weights, market_cov, ml_views, view_confidence):
    """Combine market and ML views"""
    # Implied returns from market equilibrium
    risk_aversion = 3.0  # Market risk aversion parameter
    implied_returns = risk_aversion * market_cov @ market_weights

    # Posterior expected returns: blend of market and ML views
    tau = 0.05  # Uncertainty in prior
    P = np.eye(len(ml_views))  # View matrix (100% confident in each)
    Q = ml_views  # ML model's expected returns

    # Update covariance with view uncertainty
    omega = view_confidence * np.eye(len(P))

    # Blended expected returns
    posterior_returns = (
        implied_returns +
        market_cov @ P.T @
        np.linalg.inv(P @ market_cov @ P.T + omega) @
        (Q - P @ implied_returns)
    )

    # Optimize with posterior returns
    return optimize_mean_variance(posterior_returns, market_cov)
```

### Minimum Variance

**Idea:** Find portfolio with minimum variance. No return forecasts needed.

**When:** Don't trust ML forecasts, highly unstable markets, defensive positioning.

```python
def minimum_variance_portfolio(sigma):
    """Minimum variance: minimize w^T*Σ*w"""
    n = len(sigma)
    w = cp.Variable(n)

    objective = cp.Minimize(cp.quad_form(w, sigma))
    constraints = [cp.sum(w) == 1, w >= 0]

    problem = cp.Problem(objective, constraints)
    problem.solve()
    return w.value
```

### Which Optimizer for Which Scenario

| Scenario | Optimizer | Reasoning |
|----------|-----------|-----------|
| Strong ML signals | Mean-Variance | Leverage forecasts, monitor concentration |
| Weak ML signals, high Vol | Risk Parity or Min Var | Avoid forecasting errors |
| Many assets, complex correlations | HRP | Captures structure, robust |
| High conviction on some views | Black-Litterman | Use ML for best ideas, balance with market |
| Crypto bear market | Min Var + reduce leverage | Forecastability collapses |

---

## Section 8: Backtesting

### Walk-Forward Methodology: Why It Matters

**Never use random train-test splits for time-series data.** This causes look-ahead bias and overfitting.

```python
def walk_forward_backtest(features, returns, model,
                         train_window=252, test_window=21):
    """Simulate realistic trading"""
    predictions = []
    actuals = []

    for i in range(train_window, len(features) - test_window):
        # Train on past data
        X_train = features[i-train_window:i]
        y_train = returns[i-train_window:i]

        model.fit(X_train, y_train)

        # Predict next period
        X_test = features[i:i+test_window]
        y_test = returns[i:i+test_window]

        y_pred = model.predict(X_test)

        predictions.extend(y_pred)
        actuals.extend(y_test)

    return np.array(predictions), np.array(actuals)
```

This mimics real trading: train on past, trade forward, never look ahead.

### Transaction Costs

Critical in crypto where costs can be 0.05% - 0.50% per trade:

```python
def backtest_with_transaction_costs(weights_df, returns_df,
                                     rebalance_freq=20,
                                     trading_cost=0.0010):
    """Account for rebalancing costs"""
    portfolio_values = [1.0]
    actual_weights = weights_df.iloc[0].values

    for t in range(1, len(returns_df)):
        # Rebalance every N periods
        if t % rebalance_freq == 0:
            target_weights = weights_df.iloc[t].values

            # Cost to rebalance
            turnover = np.sum(np.abs(target_weights - actual_weights)) / 2
            rebalance_cost = turnover * trading_cost

            actual_weights = target_weights
        else:
            # Drift due to price changes
            actual_weights = (actual_weights * (1 + returns_df.iloc[t].values))
            actual_weights /= actual_weights.sum()

        # Portfolio return net of costs
        port_return = actual_weights @ returns_df.iloc[t].values
        if t % rebalance_freq == 0:
            port_return -= rebalance_cost

        portfolio_values.append(portfolio_values[-1] * (1 + port_return))

    return np.array(portfolio_values)
```

### Performance Metrics Explained

```python
def compute_metrics(returns_series):
    """Standard backtest metrics"""

    total_return = (1 + returns_series).prod() - 1
    annual_return = (1 + total_return)**(252/len(returns_series)) - 1

    volatility = returns_series.std() * np.sqrt(252)
    sharpe_ratio = annual_return / volatility

    # Sortino: only penalizes downside volatility
    downside_returns = returns_series[returns_series < 0]
    downside_vol = downside_returns.std() * np.sqrt(252)
    sortino_ratio = annual_return / downside_vol

    # Maximum Drawdown: peak-to-trough decline
    cumsum = (1 + returns_series).cumprod()
    running_max = cumsum.expanding().max()
    drawdowns = (cumsum - running_max) / running_max
    max_drawdown = drawdowns.min()

    # Calmar: Return per unit of drawdown
    calmar_ratio = annual_return / abs(max_drawdown)

    # Value at Risk: 95% confidence worst daily loss
    var_95 = np.percentile(returns_series, 5)

    # Conditional Value at Risk: expected loss beyond VaR
    cvar_95 = returns_series[returns_series <= var_95].mean()

    return {
        'total_return': total_return,
        'annual_return': annual_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'sortino_ratio': sortino_ratio,
        'max_drawdown': max_drawdown,
        'calmar_ratio': calmar_ratio,
        'var_95': var_95,
        'cvar_95': cvar_95
    }
```

### Benchmarking Against 1/N

Always compare against equal-weight (1/N) portfolio:

```python
# Equal weight benchmark
benchmark_weights = np.ones(n_assets) / n_assets
benchmark_returns = (returns * benchmark_weights).sum(axis=1)

# Compare metrics
strategy_metrics = compute_metrics(strategy_returns)
benchmark_metrics = compute_metrics(benchmark_returns)

print(f"Strategy Sharpe: {strategy_metrics['sharpe_ratio']:.3f}")
print(f"Benchmark Sharpe: {benchmark_metrics['sharpe_ratio']:.3f}")
print(f"Excess return: {(strategy_metrics['sharpe_ratio'] - benchmark_metrics['sharpe_ratio']):.3f}")
```

---

## Section 9: Hyperparameter Tuning

### Why Tuning Matters

Default hyperparameters rarely optimal. Good tuning can improve Sharpe ratio by 20-30%.

### Search Strategies

**Grid Search:** Try all combinations in predefined grid.
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15],
    'min_samples_split': [5, 10, 20]
}

grid_search = GridSearchCV(
    RandomForestRegressor(),
    param_grid,
    cv=TimeSeriesSplit(n_splits=3),
    scoring='neg_mean_squared_error',
    n_jobs=-1
)

grid_search.fit(features, returns)
print(f"Best params: {grid_search.best_params_}")
```

**Random Search:** Randomly sample hyperparameter space (more efficient).
```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_dist = {
    'n_estimators': randint(50, 300),
    'max_depth': randint(5, 20),
    'learning_rate': uniform(0.01, 0.1)
}

random_search = RandomizedSearchCV(
    xgb.XGBRegressor(),
    param_dist,
    n_iter=20,
    cv=TimeSeriesSplit(n_splits=3),
    random_state=42
)

random_search.fit(features, returns)
```

**Bayesian Optimization:** Use probabilistic model to choose next hyperparameters intelligently (fastest).
```python
from hyperopt import hp, fmin, tpe, STATUS_OK

def objective(params):
    model = xgb.XGBRegressor(**params)

    scores = []
    for train_idx, val_idx in tscv.split(features):
        model.fit(features[train_idx], returns[train_idx])
        score = model.score(features[val_idx], returns[val_idx])
        scores.append(score)

    return {'loss': -np.mean(scores), 'status': STATUS_OK}

best = fmin(
    fn=objective,
    space={
        'n_estimators': hp.randint('n_estimators', 50, 300),
        'max_depth': hp.randint('max_depth', 5, 20),
        'learning_rate': hp.loguniform('lr', -5, 0)
    },
    algo=tpe.suggest,
    max_evals=50
)
```

### Time-Series Cross-Validation (Walk-Forward)

Use TimeSeriesSplit, never random K-Fold:

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)

for fold, (train_idx, val_idx) in enumerate(tscv.split(features)):
    print(f"Fold {fold}:")
    print(f"  Train: {len(train_idx)} samples")
    print(f"  Validation: {len(val_idx)} samples")
    print(f"  No lookahead: validation is always after training")
```

### Default Search Spaces

**Random Forest:**
```python
rf_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20],
    'min_samples_split': [5, 10, 20],
    'min_samples_leaf': [2, 5, 10],
    'max_features': ['sqrt', 'log2']
}
```

**XGBoost:**
```python
xgb_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'lambda': [0.1, 1.0, 10.0],
    'alpha': [0.0, 0.5, 1.0]
}
```

**LSTM:**
```python
lstm_params = {
    'units_1': [32, 64, 128],
    'units_2': [16, 32, 64],
    'dropout': [0.1, 0.2, 0.3],
    'learning_rate': [0.0001, 0.001, 0.01],
    'batch_size': [16, 32, 64]
}
```

### Overfitting Warnings

- High training score but low validation score → overfitting
- Sharpe ratio on training > 2.0 before transaction costs → suspicious
- Model fits news/sentiment perfectly → likely overfitting to noise
- Drawdown analysis shows concentrated losses → model not diversifying

---

## Section 10: Validation & Statistical Testing

### Walk-Forward Validation

Gold standard for time-series ML:

```python
def validate_strategy(features, returns, model_class,
                     train_window=252, test_window=21):
    """Complete validation framework"""

    backtest_results = []

    for start in range(0, len(features) - train_window - test_window, test_window):
        train_end = start + train_window
        test_end = train_end + test_window

        # Train
        model = model_class()
        model.fit(features[start:train_end], returns[start:train_end])

        # Validate
        pred = model.predict(features[train_end:test_end])
        actual = returns[train_end:test_end]
        ic = np.corrcoef(pred, actual)[0, 1]

        backtest_results.append({
            'period': start,
            'ic': ic,
            'predictions': pred,
            'actuals': actual
        })

    return backtest_results
```

### Purged K-Fold for Financial Data

Prevents look-ahead bias in cross-validation:

```python
def purged_k_fold(n_samples, n_splits=5, embargo=0.1):
    """K-fold CV that accounts for overlapping predictions"""
    indices = np.arange(n_samples)
    test_size = n_samples // n_splits
    embargo_size = int(n_samples * embargo)

    for i in range(n_splits):
        test_start = i * test_size
        test_end = test_start + test_size

        test_indices = indices[test_start:test_end]

        # Remove embargo window around test set
        embargo_start = max(0, test_start - embargo_size)
        embargo_end = min(n_samples, test_end + embargo_size)

        train_indices = np.concatenate([
            indices[:embargo_start],
            indices[embargo_end:]
        ])

        yield train_indices, test_indices
```

### Statistical Tests

**Sharpe Ratio Significance (Jenson-Alpha test):**

```python
def sharpe_ratio_significance(returns, risk_free_rate=0.0):
    """Is Sharpe ratio statistically significant?"""

    excess_returns = returns - risk_free_rate / 252
    sharpe = excess_returns.mean() / excess_returns.std() * np.sqrt(252)

    # Test statistic
    n = len(returns)
    t_stat = sharpe * np.sqrt(n) / np.sqrt(1 + sharpe**2 / 2)

    # P-value (two-tailed)
    from scipy import stats
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n - 1))

    return sharpe, t_stat, p_value
```

**Diebold-Mariano Test (Compare models):**

```python
def diebold_mariano_test(errors1, errors2):
    """Do two models differ significantly?"""

    d = errors1**2 - errors2**2
    mean_d = d.mean()
    var_d = np.var(d, ddof=1)

    n = len(d)
    dm_stat = mean_d / np.sqrt(var_d / n)

    from scipy import stats
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return dm_stat, p_value
```

### Bootstrap Confidence Intervals

```python
def bootstrap_confidence_interval(returns, metric_func, n_bootstrap=1000, ci=0.95):
    """Confidence interval on any metric"""

    bootstrap_metrics = []

    for _ in range(n_bootstrap):
        # Resample with replacement
        sample = np.random.choice(returns, len(returns), replace=True)
        metric = metric_func(sample)
        bootstrap_metrics.append(metric)

    bootstrap_metrics = np.array(bootstrap_metrics)

    lower = np.percentile(bootstrap_metrics, (1 - ci) / 2 * 100)
    upper = np.percentile(bootstrap_metrics, (1 + ci) / 2 * 100)

    return lower, upper
```

### Model Comparison Framework

```python
def compare_models(predictions_dict, actuals):
    """Comprehensive model comparison"""

    results = {}

    for model_name, predictions in predictions_dict.items():
        ic = np.corrcoef(predictions, actuals)[0, 1]
        mae = np.mean(np.abs(predictions - actuals))
        rmse = np.sqrt(np.mean((predictions - actuals)**2))

        results[model_name] = {
            'ic': ic,
            'mae': mae,
            'rmse': rmse
        }

    # Rank models
    ranking = sorted(results.items(),
                    key=lambda x: x[1]['ic'],
                    reverse=True)

    print("\nModel Rankings by IC:")
    for rank, (name, metrics) in enumerate(ranking, 1):
        print(f"{rank}. {name}: IC={metrics['ic']:.4f}, RMSE={metrics['rmse']:.6f}")
```

---

## Section 11: Full Pipeline Walkthrough

### Step-by-Step Execution

```bash
# 1. Collect data for BTC, ETH, SOL (30 days)
python -m scripts.collect_data \
    --symbols BTC ETH SOL \
    --days 30 \
    --db crypto_data.db

# 2. Generate features
python -m scripts.generate_features \
    --symbols BTC ETH SOL \
    --db crypto_data.db

# 3. Tune and train model
python -m scripts.train_models \
    --model xgboost \
    --symbols BTC ETH SOL \
    --tune_hyperparams \
    --cv_folds 5

# 4. Backtest strategy
python -m scripts.backtest \
    --model xgboost \
    --optimizer hrp \
    --symbols BTC ETH SOL \
    --transaction_cost 0.001 \
    --rebalance_freq 20

# 5. Analyze results
python -m scripts.analyze_results \
    --output_dir ./results \
    --plot_tearsheet
```

### CLI Usage

```bash
# See all available commands
python -m scripts.main --help

# Train custom model with specific parameters
python -m scripts.train_models \
    --model multi_stage \
    --batch_size 32 \
    --epochs 100 \
    --gpu_id 0

# Run backtest with custom parameters
python -m scripts.backtest \
    --lookback 20 \
    --initial_capital 100000 \
    --slippage 0.0005
```

### Interpreting Results

**Backtest CSV output:**
```
timestamp, port_value, daily_return, weights_BTC, weights_ETH, weights_SOL, ...
2024-02-01, 100000.0, 0.0, 0.3, 0.4, 0.3
2024-02-02, 101500.0, 0.015, 0.32, 0.38, 0.30
...
```

**Performance Summary:**
```
Annual Return: 45.2%
Volatility: 18.5%
Sharpe Ratio: 2.44
Sortino Ratio: 3.12
Max Drawdown: -22.3%
Win Rate: 58.2%
Profit Factor: 1.85
```

**Feature Importance (XGBoost):**
Top 10 most predictive features for returns.

### Saving and Loading Models

```python
# Save trained model
import pickle

with open('xgboost_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)

# Load for inference
with open('xgboost_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

# Save entire pipeline
pipeline = {
    'model': xgb_model,
    'feature_names': feature_names,
    'feature_scaler': scaler,
    'training_date': pd.Timestamp.now(),
    'hyperparameters': best_params
}

with open('pipeline.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
```

---

## Section 12: Tips & Best Practices

### Data Collection Best Practices

1. **Minimum 2-4 weeks data** before training. Machine learning needs patterns; one week provides insufficient signal.

2. **11 metric categories** collected systematically:
   - Technical indicators
   - On-chain metrics
   - Sentiment signals
   - Market microstructure
   - Funding rates

3. **Verify data quality** before training:
   ```python
   # Check for missing values
   missing_pct = features.isnull().sum() / len(features) * 100
   print(f"Missing data: {missing_pct[missing_pct > 0]}")

   # Check for outliers
   z_scores = np.abs((features - features.mean()) / features.std())
   outliers = (z_scores > 3).sum()
   ```

### Cross-Validation

**NEVER use random splits.** Time series have temporal dependencies:
- Random split = look-ahead bias
- Result: Overly optimistic backtests

**ALWAYS use walk-forward validation:**
- Train on past
- Validate on future
- Move window forward
- Realistic simulation

```python
# WRONG: Random split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(features, returns)

# RIGHT: Walk-forward
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(features):
    ...
```

### Model Selection Strategy

1. **Start simple:** Random Forest for baseline
2. **Add complexity:** XGBoost for better performance
3. **Add depth:** LSTM if sequence patterns evident
4. **Use ensemble:** Combine multiple models for robustness
5. **Monitor IC:** If top models have IC < 0.02, data might be too noisy

### Feature Quality Monitoring

**Information Coefficient (IC)** is your friend:

```python
# Compute and rank features by IC
ic_results = compute_ic(features, forward_returns, periods=1)
ic_ranked = ic_results.sort_values('ic_mean', ascending=False)

# Red flag: Average IC < 0.01
if ic_ranked['ic_mean'].mean() < 0.01:
    print("WARNING: Low average IC. Consider:")
    print("  1. More data")
    print("  2. Different feature engineering")
    print("  3. Simpler model (overfitting?)")

# Monitor IC over time (non-stationarity)
ic_by_period = compute_ic_rolling(features, returns, window=50)
if ic_by_period.std() / ic_by_period.mean() > 0.5:
    print("WARNING: IC highly variable. Market regimes changing.")
```

### Transaction Costs Are Critical

Crypto trading costs 0.05% - 0.50% per round-trip. Without accounting:
- Paper returns: +20% annually
- Actual returns: +5% annually (with costs)

```python
# Always include transaction costs
backtest_results = backtest_with_costs(
    weights=optimal_weights,
    returns=returns,
    trading_cost=0.001,  # 0.1% per side
    rebalance_frequency=20  # Every 20 days
)

# Sensitivity analysis
costs = [0.0005, 0.001, 0.002, 0.005]
for cost in costs:
    results = backtest_with_costs(..., trading_cost=cost)
    print(f"Cost {cost*100:.2f}%: Sharpe={results['sharpe']:.2f}")
```

### Benchmarking Matters

Always compare against naive strategies:

```python
# 1/N equal-weight portfolio
benchmark_weights = np.ones(n_assets) / n_assets
benchmark_returns = (returns * benchmark_weights).sum(axis=1)

# Buy-and-hold BTC
btc_only = returns['BTC']

# Compare
print(f"Strategy Sharpe: {strategy_sharpe:.2f}")
print(f"1/N Benchmark Sharpe: {benchmark_sharpe:.2f}")
print(f"BTC Sharpe: {btc_sharpe:.2f}")

# If strategy not beating both: needs work
```

### Regime Awareness: Crypto is Non-Stationary

Crypto markets change dramatically:
- Bull markets (2021): Corr ~0.6, Sharpe > 1
- Bear markets (2022): Corr ~0.95, Sharpe < 0
- Recoveries (2023-2024): Corr ~0.7, mixed

```python
# Detect market regimes
def detect_regime(returns, window=60):
    """Hidden Markov Model for regimes"""
    from hmmlearn import hmm

    # Fit 2-state HMM
    model = hmm.GaussianHMM(n_components=2)
    X = returns.reshape(-1, 1)
    model.fit(X)

    # State 0: low volatility, State 1: high volatility
    regimes = model.predict(X)
    return regimes

# Adapt model parameters by regime
for regime in [0, 1]:
    mask = regimes == regime
    regime_returns = returns[mask]

    if regime == 0:  # Low vol
        leverage = 2.0
    else:  # High vol
        leverage = 0.5

    portfolio_weights *= leverage
```

---

## Quick Reference: Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| Negative IC | Poor features or noise | More data, better feature engineering, simplify model |
| Sharpe > 3.0 in backtest | Overfitting | Increase CV folds, reduce model complexity, check for look-ahead bias |
| Huge drawdowns | Ignored transaction costs | Add realistic slippage (0.05-0.5%), reduce rebalancing |
| Non-stationary results | Market regime changes | Use shorter training windows, add regime detection, ensemble models |
| Model predicts all zeros | Return distribution highly skewed | Use robust loss functions, scale targets, check data quality |
| Extreme portfolio weights | Estimation errors in covariance | Increase shrinkage, use HRP instead of MV, add constraints |

---

## Conclusion

This pipeline combines:
- **Comprehensive data collection** (207 features across 11 categories)
- **Rigorous ML modeling** (Random Forest to Multi-Stage networks)
- **Sophisticated risk management** (EWMA, DCC-GARCH, HRP)
- **Careful backtesting** (walk-forward with transaction costs)
- **Statistical validation** (IC analysis, bootstrap testing)

Success requires disciplined execution across all stages. Start simple, validate rigorously, scale gradually, and always remember: in crypto, the best strategy is one that works both in backtests and forward-looking tests under real market conditions.

Good luck! Questions? Check the main README or open an issue on GitHub.
