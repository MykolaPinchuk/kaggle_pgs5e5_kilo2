#!/usr/bin/env python3
import pandas as pd
import os
import sys

def main():
    train_path = 'data/train.csv'
    sample_path = 'data/train_sample.csv'

    # Load train into memory
    df = pd.read_csv(train_path)

    # Basic reports
    out_lines = []
    out_lines.append(f"train_shape: {df.shape}")
    out_lines.append("") 

    out_lines.append("columns_and_dtypes:")
    for col, dt in df.dtypes.items():
        out_lines.append(f"{col}: {dt}")

    out_lines.append("")
    out_lines.append("missing_value_counts:")
    miss = df.isna().sum()
    for col, c in miss.items():
        out_lines.append(f"{col}: {c}")

    out_lines.append("")
    target = 'Calories'
    if target in df.columns:
        desc = df[target].describe()
        out_lines.append("target_stats_Calories:")
        out_lines.append(f"count: {int(desc['count'])}")
        out_lines.append(f"mean: {desc['mean']}")
        out_lines.append(f"std: {desc['std']}")
        out_lines.append(f"min: {desc['min']}")
        out_lines.append(f"25%: {desc['25%']}")
        out_lines.append(f"50%: {desc['50%']}")
        out_lines.append(f"75%: {desc['75%']}")
        out_lines.append(f"max: {desc['max']}")
    else:
        out_lines.append("target_stats_Calories: NOT FOUND")

    out_lines.append("")
    out_lines.append("first_5_rows:")
    out_lines.append(df.head(5).to_string(index=False))

    # Create reproducible 10% sample
    sample = df.sample(frac=0.10, random_state=42)
    os.makedirs(os.path.dirname(sample_path), exist_ok=True)
    sample.to_csv(sample_path, index=False)

    out_lines.append("")
    out_lines.append(f"sample_saved: {sample_path}")
    out_lines.append(f"sample_shape: {sample.shape}")

    # Print the report to stdout
    print("\\n".join(out_lines))
 
if __name__ == '__main__':
    main()