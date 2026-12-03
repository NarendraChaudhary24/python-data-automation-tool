"""Reproducible sample e-commerce dataset generator (CSV, Excel, and JSON)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def generate_ecommerce_datasets(
    output_dir: str | Path = "data/raw",
    rows: int = 500,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate realistic messy e-commerce datasets in CSV, XLSX, and JSON formats."""
    rng = np.random.default_rng(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. E-commerce Sales CSV
    categories = {
        "Electronics": (45.0, 650.0, ["Headphones", "Smartwatch", "Webcam", "SSD Drive"]),
        "Apparel": (18.0, 140.0, ["Jacket", "Sneakers", "T-Shirt", "Backpack"]),
        "Home & Kitchen": (22.0, 280.0, ["Espresso Maker", "Air Fryer", "Desk Lamp", "Blender"]),
        "Books & Media": (10.0, 65.0, ["Data Engineering", "Python Cookbook", "Design Patterns"]),
        "Fitness": (15.0, 220.0, ["Yoga Mat", "Dumbbell Set", "Resistance Bands"]),
    }
    regions = ["North America", "Europe", "Asia Pacific", "Latin America"]
    payments = ["Credit Card", "PayPal", "Apple Pay", "Bank Transfer", "Debit Card"]
    coupons = ["SAVE10", "WELCOME15", "VIP20", None, None, None]

    start_date = datetime(2026, 1, 1)
    cat_list = list(categories.keys())

    sales_records: list[dict[str, object]] = []
    for i in range(rows):
        cat = str(rng.choice(cat_list, p=[0.28, 0.24, 0.22, 0.14, 0.12]))
        low_p, high_p, subs = categories[cat]
        sub_cat = str(rng.choice(subs))
        region = str(rng.choice(regions, p=[0.40, 0.28, 0.22, 0.10]))
        payment = str(rng.choice(payments, p=[0.42, 0.24, 0.15, 0.09, 0.10]))

        qty = int(rng.integers(1, 6))
        unit_price = round(float(rng.uniform(low_p, high_p)), 2)
        discount_pct = float(rng.choice([0.0, 5.0, 10.0, 15.0, 20.0], p=[0.45, 0.15, 0.20, 0.12, 0.08]))
        shipping = round(float(rng.uniform(0.0, 18.0)), 2)
        total = round(qty * unit_price * (1.0 - discount_pct / 100.0) + shipping, 2)
        order_dt = start_date + timedelta(days=int(rng.integers(0, 180)), hours=int(rng.integers(0, 24)))
        rating = round(float(np.clip(rng.normal(4.2, 0.7), 1.0, 5.0)), 1)
        coupon = rng.choice(coupons)

        # Inject subtle whitespace noise for cleaning pipeline demo
        if i % 17 == 0:
            region = f"  {region} "
        if i % 23 == 0:
            cat = f"{cat}  "

        sales_records.append(
            {
                "order_id": f"ORD-{10000 + i}",
                "order_date": order_dt.strftime("%Y-%m-%d"),
                "customer_id": f"CUST-{int(rng.integers(1000, 1350))}",
                "category": cat,
                "sub_category": sub_cat,
                "region": region,
                "payment_method": payment,
                "quantity": qty,
                "unit_price": unit_price,
                "discount_pct": discount_pct,
                "shipping_cost": shipping,
                "total_amount": total,
                "coupon_code": coupon,
                "customer_rating": rating,
            }
        )

    sales_df = pd.DataFrame(sales_records)

    # Inject intentional missing values
    for col, rate in [
        ("unit_price", 0.04),
        ("discount_pct", 0.06),
        ("shipping_cost", 0.03),
        ("customer_rating", 0.08),
        ("region", 0.03),
        ("payment_method", 0.02),
    ]:
        mask = rng.random(len(sales_df)) < rate
        sales_df.loc[mask, col] = np.nan

    # Inject intentional numeric outliers
    outlier_indices = rng.choice(len(sales_df), size=max(4, rows // 80), replace=False)
    for idx in outlier_indices[: len(outlier_indices) // 2 + 1]:
        sales_df.loc[idx, "unit_price"] = round(float(rng.uniform(3500.0, 8500.0)), 2)
        sales_df.loc[idx, "total_amount"] = round(float(sales_df.loc[idx, "unit_price"]) * 2, 2)
    for idx in outlier_indices[len(outlier_indices) // 2 + 1 :]:
        sales_df.loc[idx, "quantity"] = int(rng.integers(40, 95))

    # Inject duplicate rows
    dup_sample = sales_df.sample(n=max(3, rows // 50), random_state=seed)
    sales_df = pd.concat([sales_df, dup_sample], ignore_index=True)

    csv_path = out_dir / "ecommerce_sales_2026.csv"
    sales_df.to_csv(csv_path, index=False, encoding="utf-8")

    # 2. E-commerce Returns XLSX
    n_returns = max(60, rows // 3)
    return_reasons = ["Defective Item", "Wrong Size", "Changed Mind", "Late Delivery", "Not as Described"]
    conditions = ["Unopened", "Opened - Good", "Damaged", "Missing Parts"]

    ret_rows: list[dict[str, object]] = []
    for i in range(n_returns):
        ret_dt = start_date + timedelta(days=int(rng.integers(5, 190)))
        refund = round(float(rng.uniform(15.0, 420.0)), 2)
        fee = round(float(rng.choice([0.0, 4.99, 9.99], p=[0.6, 0.25, 0.15])), 2)
        proc_days = int(rng.integers(1, 10))
        ret_rows.append(
            {
                "return_id": f"RET-{5000 + i}",
                "order_id": f"ORD-{int(rng.integers(10000, 10000 + rows))}",
                "return_date": ret_dt.strftime("%Y-%m-%d"),
                "category": str(rng.choice(cat_list)),
                "region": str(rng.choice(regions)),
                "return_reason": str(rng.choice(return_reasons)),
                "refund_amount": refund,
                "restocking_fee": fee,
                "processing_days": proc_days,
                "condition": str(rng.choice(conditions)),
            }
        )

    returns_df = pd.DataFrame(ret_rows)
    returns_df.loc[rng.random(len(returns_df)) < 0.07, "refund_amount"] = np.nan
    returns_df.loc[rng.random(len(returns_df)) < 0.05, "return_reason"] = np.nan
    # Add outliers in processing_days & refund_amount
    returns_df.loc[0, "processing_days"] = 65
    returns_df.loc[1, "refund_amount"] = 4800.0
    returns_df = pd.concat([returns_df, returns_df.iloc[:3]], ignore_index=True)

    xlsx_path = out_dir / "ecommerce_returns.xlsx"
    returns_df.to_excel(xlsx_path, index=False, engine="openpyxl")

    # 3. E-commerce Events JSON
    n_events = max(120, (rows * 3) // 5)
    event_types = ["page_view", "add_to_cart", "checkout_start", "purchase"]
    devices = ["Desktop", "Mobile", "Tablet"]
    channels = ["Organic Search", "Paid Ads", "Email", "Social", "Direct"]

    events: list[dict[str, object]] = []
    for i in range(n_events):
        ev_dt = start_date + timedelta(days=int(rng.integers(0, 180)), minutes=int(rng.integers(0, 1440)))
        ev_type = str(rng.choice(event_types, p=[0.45, 0.25, 0.16, 0.14]))
        cart_val: float | None = round(float(rng.uniform(12.0, 520.0)), 2) if ev_type != "page_view" else 0.0
        if i % 19 == 0:
            cart_val = None
        session_sec = int(rng.integers(20, 900))
        if i in {5, 42}:
            session_sec = 14500  # Outlier idle session

        events.append(
            {
                "event_id": f"EVT-{70000 + i}",
                "event_timestamp": ev_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "customer_id": f"CUST-{int(rng.integers(1000, 1350))}",
                "event_type": ev_type,
                "device": str(rng.choice(devices, p=[0.46, 0.44, 0.10])),
                "channel": None if i % 21 == 0 else str(rng.choice(channels)),
                "session_duration_sec": session_sec,
                "cart_value": cart_val,
                "pages_viewed": int(rng.integers(1, 18)),
            }
        )

    json_path = out_dir / "ecommerce_events.json"
    json_path.write_text(json.dumps({"events": events}, indent=2), encoding="utf-8")

    return {
        "csv": csv_path,
        "xlsx": xlsx_path,
        "json": json_path,
    }
