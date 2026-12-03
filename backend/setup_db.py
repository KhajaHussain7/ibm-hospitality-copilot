import sqlite3
import pandas as pd
import os

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "hospitality_operations_03.csv")
DB_PATH = os.path.join(os.path.dirname(__file__), "hospitality.db")

def build_database():
    print("Loading hospitality_operations_03.csv...")
    df = pd.read_csv(CSV_PATH)

    # Derived operational & ancillary revenue columns based strictly on dataset fields
    df["total_ancillary_spend_usd"] = (
        df["restaurant_spend_usd"]
        + df["room_service_spend_usd"]
        + df["minibar_charges_usd"]
        + df["spa_spend_usd"]
        + df["activity_spend_usd"]
        + df["gift_shop_spend_usd"]
    ).round(2)

    df["total_fb_spend_usd"] = (
        df["restaurant_spend_usd"]
        + df["room_service_spend_usd"]
        + df["minibar_charges_usd"]
    ).round(2)

    df["checkin_year"] = pd.to_datetime(df["checkin_date"]).dt.year

    conn = sqlite3.connect(DB_PATH)
    df.to_sql("stays", conn, if_exists="replace", index=False)

    # Create indexes for sub-second analytical queries
    cur = conn.cursor()
    cur.execute("CREATE INDEX idx_property ON stays(property_id, property_tier, property_region);")
    cur.execute("CREATE INDEX idx_loyalty ON stays(loyalty_tier, booking_channel);")
    cur.execute("CREATE INDEX idx_time ON stays(season, checkin_year);")
    cur.execute("CREATE INDEX idx_region ON stays(nationality_region);")
    conn.commit()
    conn.close()
    print(f"Database created successfully at {DB_PATH} with {len(df):,} records.")

if __name__ == "__main__":
    build_database()