"""
Crypto Data Reader
Easy script to read and view your collected crypto data
"""

import sqlite3
import pandas as pd
from datetime import datetime
from pathlib import Path
import sys


class CryptoDataReader:
    """Read and display crypto trading data from the database"""

    def __init__(self, db_path="crypto_data/crypto_data.db"):
        self.db_path = Path(db_path)

        if not self.db_path.exists():
            print(f"❌ Database not found at: {self.db_path}")
            print(f"Run 'python run_collector.py --mode once' first to collect data")
            sys.exit(1)

        self.conn = sqlite3.connect(self.db_path)
        print(f"✅ Connected to database: {self.db_path}\n")

    def show_summary(self):
        """Show a summary of all collected data"""
        print("="*70)
        print(" DATA SUMMARY")
        print("="*70 + "\n")

        tables = {
            'price_ohlcv': 'Price & OHLCV Data',
            'derivatives': 'Derivatives Data (Funding, OI)',
            'sentiment': 'Sentiment Data (Fear & Greed)',
            'macro': 'Macro Data (SPY, VIX, etc)',
            'alternative': 'Alternative Data (BTC Dom, TVL)'
        }

        for table, description in tables.items():
            try:
                count = pd.read_sql_query(f"SELECT COUNT(*) as count FROM {table}", self.conn)
                records = count['count'][0]
                status = "✅" if records > 0 else "⚠️ "
                print(f"{status} {description:40} : {records:,} records")
            except Exception as e:
                print(f"❌ {description:40} : Error ({e})")

        print()

    def get_price_data(self, limit=10):
        """Get latest price data"""
        query = """
            SELECT
                timestamp,
                symbol,
                open,
                high,
                low,
                close,
                volume,
                quote_volume,
                num_trades
            FROM price_ohlcv
            ORDER BY timestamp DESC
            LIMIT ?
        """

        df = pd.read_sql_query(query, self.conn, params=(limit,))

        if not df.empty:
            # Convert timestamp to readable datetime
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
            # Reorder columns
            cols = ['datetime', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'quote_volume', 'num_trades']
            df = df[cols]

        return df

    def get_derivatives_data(self, limit=10):
        """Get latest derivatives data"""
        query = """
            SELECT
                timestamp,
                symbol,
                funding_rate,
                open_interest,
                long_short_ratio,
                long_liquidations,
                short_liquidations
            FROM derivatives
            ORDER BY timestamp DESC
            LIMIT ?
        """

        df = pd.read_sql_query(query, self.conn, params=(limit,))

        if not df.empty:
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
            # Convert funding rate to percentage
            df['funding_rate_pct'] = df['funding_rate'] * 100
            # Reorder columns
            cols = ['datetime', 'symbol', 'funding_rate_pct', 'open_interest', 'long_short_ratio']
            df = df[cols]

        return df

    def get_sentiment_data(self, limit=10):
        """Get latest sentiment data"""
        query = """
            SELECT
                timestamp,
                fear_greed_index,
                fear_greed_classification
            FROM sentiment
            ORDER BY timestamp DESC
            LIMIT ?
        """

        df = pd.read_sql_query(query, self.conn, params=(limit,))

        if not df.empty:
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
            cols = ['datetime', 'fear_greed_index', 'fear_greed_classification']
            df = df[cols]

        return df

    def get_macro_data(self, limit=10):
        """Get latest macro data"""
        query = """
            SELECT
                timestamp,
                spy_close,
                qqq_close,
                vix_close,
                dxy_close,
                gold_close
            FROM macro
            ORDER BY timestamp DESC
            LIMIT ?
        """

        df = pd.read_sql_query(query, self.conn, params=(limit,))

        if not df.empty:
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
            cols = ['datetime', 'spy_close', 'vix_close', 'dxy_close', 'gold_close']
            df = df[cols]

        return df

    def get_alternative_data(self, limit=10):
        """Get latest alternative data"""
        query = """
            SELECT
                timestamp,
                btc_dominance,
                total_crypto_mcap,
                stablecoin_mcap,
                defi_tvl
            FROM alternative
            ORDER BY timestamp DESC
            LIMIT ?
        """

        df = pd.read_sql_query(query, self.conn, params=(limit,))

        if not df.empty:
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
            # Convert to billions for readability
            df['total_mcap_B'] = df['total_crypto_mcap'] / 1e9
            df['defi_tvl_B'] = df['defi_tvl'] / 1e9
            cols = ['datetime', 'btc_dominance', 'total_mcap_B', 'defi_tvl_B']
            df = df[cols]

        return df

    def get_combined_data(self, limit=10):
        """Get combined data from all tables"""
        query = """
            SELECT
                p.timestamp,
                p.symbol,
                p.close as price,
                p.volume,
                d.funding_rate,
                d.open_interest,
                d.long_short_ratio,
                s.fear_greed_index,
                m.spy_close,
                m.vix_close,
                a.btc_dominance,
                a.total_crypto_mcap
            FROM price_ohlcv p
            LEFT JOIN derivatives d ON p.timestamp = d.timestamp AND p.symbol = d.symbol
            LEFT JOIN sentiment s ON p.timestamp = s.timestamp
            LEFT JOIN macro m ON p.timestamp = m.timestamp
            LEFT JOIN alternative a ON p.timestamp = a.timestamp
            ORDER BY p.timestamp DESC
            LIMIT ?
        """

        df = pd.read_sql_query(query, self.conn, params=(limit,))

        if not df.empty:
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
            # Move datetime to first column
            cols = ['datetime'] + [col for col in df.columns if col != 'datetime' and col != 'timestamp']
            df = df[cols]

        return df

    def export_to_excel(self, filename="crypto_data_export.xlsx"):
        """Export all data to Excel with multiple sheets"""
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Price data
            df_price = self.get_price_data(limit=1000)
            if not df_price.empty:
                df_price.to_excel(writer, sheet_name='Price', index=False)

            # Derivatives
            df_deriv = self.get_derivatives_data(limit=1000)
            if not df_deriv.empty:
                df_deriv.to_excel(writer, sheet_name='Derivatives', index=False)

            # Sentiment
            df_sent = self.get_sentiment_data(limit=1000)
            if not df_sent.empty:
                df_sent.to_excel(writer, sheet_name='Sentiment', index=False)

            # Macro
            df_macro = self.get_macro_data(limit=1000)
            if not df_macro.empty:
                df_macro.to_excel(writer, sheet_name='Macro', index=False)

            # Alternative
            df_alt = self.get_alternative_data(limit=1000)
            if not df_alt.empty:
                df_alt.to_excel(writer, sheet_name='Alternative', index=False)

            # Combined
            df_combined = self.get_combined_data(limit=1000)
            if not df_combined.empty:
                df_combined.to_excel(writer, sheet_name='Combined', index=False)

        print(f"✅ Data exported to: {filename}")

    def export_to_csv(self, output_dir="data_exports"):
        """Export all data to CSV files"""
        import os
        os.makedirs(output_dir, exist_ok=True)

        exports = {
            'price_data.csv': self.get_price_data(limit=10000),
            'derivatives_data.csv': self.get_derivatives_data(limit=10000),
            'sentiment_data.csv': self.get_sentiment_data(limit=10000),
            'macro_data.csv': self.get_macro_data(limit=10000),
            'alternative_data.csv': self.get_alternative_data(limit=10000),
            'combined_data.csv': self.get_combined_data(limit=10000),
        }

        for filename, df in exports.items():
            if not df.empty:
                filepath = f"{output_dir}/{filename}"
                df.to_csv(filepath, index=False)
                print(f"✅ Exported: {filepath}")

        print(f"\n✅ All data exported to: {output_dir}/")

    def close(self):
        """Close database connection"""
        self.conn.close()


def main():
    """Main function with interactive menu"""
    reader = CryptoDataReader()

    while True:
        print("\n" + "="*70)
        print(" CRYPTO DATA READER - MENU")
        print("="*70)
        print("\n1. Show Data Summary")
        print("2. View Price Data")
        print("3. View Derivatives Data")
        print("4. View Sentiment Data")
        print("5. View Macro Data")
        print("6. View Alternative Data")
        print("7. View Combined Data (All)")
        print("8. Export to Excel")
        print("9. Export to CSV")
        print("0. Exit")

        choice = input("\nEnter your choice (0-9): ").strip()

        if choice == '1':
            reader.show_summary()

        elif choice == '2':
            print("\n" + "="*70)
            print(" PRICE DATA (Latest 10)")
            print("="*70 + "\n")
            df = reader.get_price_data()
            if not df.empty:
                print(df.to_string(index=False))
            else:
                print("No price data available")

        elif choice == '3':
            print("\n" + "="*70)
            print(" DERIVATIVES DATA (Latest 10)")
            print("="*70 + "\n")
            df = reader.get_derivatives_data()
            if not df.empty:
                print(df.to_string(index=False))
            else:
                print("No derivatives data available")

        elif choice == '4':
            print("\n" + "="*70)
            print(" SENTIMENT DATA (Latest 10)")
            print("="*70 + "\n")
            df = reader.get_sentiment_data()
            if not df.empty:
                print(df.to_string(index=False))
            else:
                print("No sentiment data available")

        elif choice == '5':
            print("\n" + "="*70)
            print(" MACRO DATA (Latest 10)")
            print("="*70 + "\n")
            df = reader.get_macro_data()
            if not df.empty:
                print(df.to_string(index=False))
            else:
                print("No macro data available")

        elif choice == '6':
            print("\n" + "="*70)
            print(" ALTERNATIVE DATA (Latest 10)")
            print("="*70 + "\n")
            df = reader.get_alternative_data()
            if not df.empty:
                print(df.to_string(index=False))
            else:
                print("No alternative data available")

        elif choice == '7':
            print("\n" + "="*70)
            print(" COMBINED DATA (Latest 10)")
            print("="*70 + "\n")
            df = reader.get_combined_data()
            if not df.empty:
                print(df.to_string(index=False))
            else:
                print("No combined data available")

        elif choice == '8':
            filename = input("Enter filename (default: crypto_data_export.xlsx): ").strip()
            if not filename:
                filename = "crypto_data_export.xlsx"
            if not filename.endswith('.xlsx'):
                filename += '.xlsx'
            reader.export_to_excel(filename)

        elif choice == '9':
            output_dir = input("Enter output directory (default: data_exports): ").strip()
            if not output_dir:
                output_dir = "data_exports"
            reader.export_to_csv(output_dir)

        elif choice == '0':
            print("\n👋 Goodbye!")
            reader.close()
            break

        else:
            print("\n❌ Invalid choice. Please enter 0-9.")

        input("\nPress Enter to continue...")


# Quick access functions for direct use
def quick_view():
    """Quick view of all data"""
    reader = CryptoDataReader()
    reader.show_summary()

    print("\n" + "="*70)
    print(" LATEST COMBINED DATA")
    print("="*70 + "\n")

    df = reader.get_combined_data(limit=5)
    if not df.empty:
        print(df.to_string(index=False))
    else:
        print("No data available yet. Run data collection first.")

    reader.close()


if __name__ == "__main__":
    import sys

    # If run with --quick flag, show quick view
    if len(sys.argv) > 1 and sys.argv[1] == '--quick':
        quick_view()
    else:
        # Run interactive menu
        main()
