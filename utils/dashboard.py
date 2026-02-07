"""
Interactive Dashboard for Crypto ML Trading Data
Visualizes all 8 categories of data
"""

import pandas as pd
import sqlite3
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from pathlib import Path
from datetime import datetime, timedelta


class CryptoDashboard:
    """Interactive dashboard for visualizing crypto trading data"""

    def __init__(self, db_path: str = "crypto_data/crypto_data.db"):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")

        self.conn = sqlite3.connect(self.db_path)

    def load_data(self, table: str, limit: int = 1000) -> pd.DataFrame:
        """Load data from a specific table"""
        query = f"SELECT * FROM {table} ORDER BY timestamp DESC LIMIT {limit}"
        df = pd.read_sql_query(query, self.conn)

        if not df.empty and 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = df.sort_values('timestamp')

        return df

    def create_price_chart(self) -> go.Figure:
        """Create OHLCV candlestick chart"""
        df = self.load_data('price_ohlcv')

        if df.empty:
            return go.Figure().add_annotation(
                text="No price data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )

        # Create subplots
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.7, 0.3],
            subplot_titles=('Price (OHLC)', 'Volume'),
            vertical_spacing=0.1
        )

        # Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=df['timestamp'],
                open=df['open'],
                high=df['high'],
                low=df['low'],
                close=df['close'],
                name='Price'
            ),
            row=1, col=1
        )

        # Volume bar chart
        colors = ['red' if close < open else 'green'
                  for close, open in zip(df['close'], df['open'])]

        fig.add_trace(
            go.Bar(
                x=df['timestamp'],
                y=df['volume'],
                name='Volume',
                marker_color=colors
            ),
            row=2, col=1
        )

        fig.update_layout(
            title=f"Category 1: Price & OHLCV - {df['symbol'].iloc[0] if 'symbol' in df else 'BTC'}",
            xaxis_rangeslider_visible=False,
            height=700
        )

        return fig

    def create_derivatives_chart(self) -> go.Figure:
        """Create derivatives data visualization"""
        df = self.load_data('derivatives')

        if df.empty:
            return go.Figure().add_annotation(
                text="No derivatives data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )

        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(
                'Funding Rate',
                'Open Interest',
                'Long/Short Ratio'
            ),
            vertical_spacing=0.1
        )

        # Funding Rate
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df['funding_rate'] * 100,  # Convert to percentage
                mode='lines',
                name='Funding Rate (%)',
                line=dict(color='blue')
            ),
            row=1, col=1
        )

        # Open Interest
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df['open_interest'],
                mode='lines',
                name='Open Interest',
                line=dict(color='orange'),
                fill='tozeroy'
            ),
            row=2, col=1
        )

        # Long/Short Ratio
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df['long_short_ratio'],
                mode='lines',
                name='Long/Short Ratio',
                line=dict(color='purple')
            ),
            row=3, col=1
        )

        # Add horizontal line at 1.0 for L/S ratio
        fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=3, col=1)

        fig.update_layout(
            title="Category 3: Derivatives Data",
            height=800,
            showlegend=False
        )

        return fig

    def create_sentiment_chart(self) -> go.Figure:
        """Create sentiment visualization"""
        df = self.load_data('sentiment')

        if df.empty:
            return go.Figure().add_annotation(
                text="No sentiment data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )

        fig = go.Figure()

        # Fear & Greed Index
        colors = []
        for value in df['fear_greed_index']:
            if value <= 25:
                colors.append('darkred')  # Extreme Fear
            elif value <= 45:
                colors.append('orange')   # Fear
            elif value <= 55:
                colors.append('yellow')   # Neutral
            elif value <= 75:
                colors.append('lightgreen')  # Greed
            else:
                colors.append('green')    # Extreme Greed

        fig.add_trace(
            go.Bar(
                x=df['timestamp'],
                y=df['fear_greed_index'],
                name='Fear & Greed Index',
                marker_color=colors,
                text=df['fear_greed_classification'],
                textposition='outside'
            )
        )

        # Add zones
        fig.add_hrect(y0=0, y1=25, fillcolor="red", opacity=0.1, line_width=0)
        fig.add_hrect(y0=25, y1=45, fillcolor="orange", opacity=0.1, line_width=0)
        fig.add_hrect(y0=45, y1=55, fillcolor="yellow", opacity=0.1, line_width=0)
        fig.add_hrect(y0=55, y1=75, fillcolor="lightgreen", opacity=0.1, line_width=0)
        fig.add_hrect(y0=75, y1=100, fillcolor="green", opacity=0.1, line_width=0)

        fig.update_layout(
            title="Category 5: Sentiment - Fear & Greed Index",
            yaxis_title="Index Value (0-100)",
            height=500
        )

        return fig

    def create_macro_chart(self) -> go.Figure:
        """Create macro data visualization"""
        df = self.load_data('macro')

        if df.empty:
            return go.Figure().add_annotation(
                text="No macro data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )

        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'S&P 500', 'NASDAQ 100',
                'VIX (Fear Index)', 'DXY (Dollar Index)',
                'Gold', 'Correlation Matrix'
            ),
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )

        # SPY
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['spy_close'],
                      mode='lines', name='SPY', line=dict(color='blue')),
            row=1, col=1
        )

        # QQQ
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['qqq_close'],
                      mode='lines', name='QQQ', line=dict(color='purple')),
            row=1, col=2
        )

        # VIX
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['vix_close'],
                      mode='lines', name='VIX', line=dict(color='red')),
            row=2, col=1
        )

        # DXY
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['dxy_close'],
                      mode='lines', name='DXY', line=dict(color='green')),
            row=2, col=2
        )

        # Gold
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['gold_close'],
                      mode='lines', name='Gold', line=dict(color='gold')),
            row=3, col=1
        )

        fig.update_layout(
            title="Category 6: Cross-Asset & Macro Data",
            height=900,
            showlegend=False
        )

        return fig

    def create_alternative_chart(self) -> go.Figure:
        """Create alternative data visualization"""
        df = self.load_data('alternative')

        if df.empty:
            return go.Figure().add_annotation(
                text="No alternative data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )

        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(
                'BTC Dominance (%)',
                'Total Crypto Market Cap',
                'DeFi TVL'
            ),
            vertical_spacing=0.1
        )

        # BTC Dominance
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df['btc_dominance'],
                mode='lines',
                name='BTC Dominance',
                line=dict(color='orange'),
                fill='tozeroy'
            ),
            row=1, col=1
        )

        # Total Market Cap
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df['total_crypto_mcap'] / 1e9,  # Convert to billions
                mode='lines',
                name='Total Mcap (B)',
                line=dict(color='blue'),
                fill='tozeroy'
            ),
            row=2, col=1
        )

        # DeFi TVL
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df['defi_tvl'] / 1e9,  # Convert to billions
                mode='lines',
                name='DeFi TVL (B)',
                line=dict(color='purple'),
                fill='tozeroy'
            ),
            row=3, col=1
        )

        fig.update_layout(
            title="Category 7: Alternative Data",
            height=800,
            showlegend=False
        )

        fig.update_yaxes(title_text="Dominance (%)", row=1, col=1)
        fig.update_yaxes(title_text="Market Cap ($B)", row=2, col=1)
        fig.update_yaxes(title_text="TVL ($B)", row=3, col=1)

        return fig

    def create_combined_chart(self) -> go.Figure:
        """Create combined view of all data"""
        price_df = self.load_data('price_ohlcv', limit=100)
        deriv_df = self.load_data('derivatives', limit=100)
        sent_df = self.load_data('sentiment', limit=100)

        if price_df.empty:
            return go.Figure().add_annotation(
                text="No data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )

        fig = make_subplots(
            rows=4, cols=1,
            row_heights=[0.4, 0.2, 0.2, 0.2],
            subplot_titles=(
                'Price',
                'Funding Rate',
                'Fear & Greed Index',
                'Volume'
            ),
            vertical_spacing=0.08
        )

        # Price
        fig.add_trace(
            go.Scatter(
                x=price_df['timestamp'],
                y=price_df['close'],
                mode='lines',
                name='Price',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )

        # Funding Rate
        if not deriv_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=deriv_df['timestamp'],
                    y=deriv_df['funding_rate'] * 100,
                    mode='lines',
                    name='Funding Rate',
                    line=dict(color='red')
                ),
                row=2, col=1
            )

        # Fear & Greed
        if not sent_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=sent_df['timestamp'],
                    y=sent_df['fear_greed_index'],
                    mode='lines+markers',
                    name='Fear & Greed',
                    line=dict(color='orange')
                ),
                row=3, col=1
            )

        # Volume
        fig.add_trace(
            go.Bar(
                x=price_df['timestamp'],
                y=price_df['volume'],
                name='Volume',
                marker_color='lightblue'
            ),
            row=4, col=1
        )

        fig.update_layout(
            title="Combined Data View - All Categories",
            height=1000,
            showlegend=False
        )

        return fig

    def generate_html_report(self, output_file: str = "crypto_dashboard.html"):
        """Generate a complete HTML report with all charts"""
        print("Generating dashboard report...")

        # Create all charts
        charts = [
            ("Combined View", self.create_combined_chart()),
            ("Price & OHLCV", self.create_price_chart()),
            ("Derivatives", self.create_derivatives_chart()),
            ("Sentiment", self.create_sentiment_chart()),
            ("Macro Data", self.create_macro_chart()),
            ("Alternative Data", self.create_alternative_chart()),
        ]

        # Create HTML
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Crypto ML Trading Dashboard</title>
    <meta charset="utf-8">
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #333;
            text-align: center;
            padding: 20px;
            background-color: white;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .chart-container {{
            background-color: white;
            margin: 20px 0;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .timestamp {{
            text-align: center;
            color: #666;
            padding: 10px;
        }}
    </style>
</head>
<body>
    <h1>🚀 Crypto ML Trading Dashboard</h1>
    <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
"""

        for title, fig in charts:
            html_content += f"""
    <div class="chart-container">
        <h2>{title}</h2>
        {fig.to_html(include_plotlyjs='cdn', full_html=False)}
    </div>
"""

        html_content += """
</body>
</html>
"""

        # Save file
        with open(output_file, 'w') as f:
            f.write(html_content)

        print(f"Dashboard saved to: {output_file}")
        print(f"Open the file in your browser to view the interactive dashboard.")

    def close(self):
        """Close database connection"""
        self.conn.close()


if __name__ == "__main__":
    import sys

    dashboard = CryptoDashboard()

    if len(sys.argv) > 1 and sys.argv[1] == '--html':
        output_file = sys.argv[2] if len(sys.argv) > 2 else "crypto_dashboard.html"
        dashboard.generate_html_report(output_file)
    else:
        # Show individual charts
        print("Generating interactive charts...")
        dashboard.create_combined_chart().show()

    dashboard.close()
