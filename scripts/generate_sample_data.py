"""Standalone convenience script to generate sample messy e-commerce datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_automation.sample_data import generate_ecommerce_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample e-commerce datasets.")
    parser.add_argument("--output-dir", default="data/raw")
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = generate_ecommerce_datasets(
        output_dir=Path(args.output_dir),
        rows=args.rows,
        seed=args.seed,
    )
    for fmt, p in paths.items():
        print(f"Generated {fmt.upper()}: {p}")


if __name__ == "__main__":
    main()
