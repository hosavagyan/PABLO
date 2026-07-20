"""Compare v2_full_benchmark_fixed vs v3_optimized scientific outputs.

Row order differs (v2 ran parallel -> nondeterministic append order; v3 sequential),
and runtime columns must differ, so we sort by a method-identifying key and drop
the time_* columns before comparing.
"""
import pandas as pd
import numpy as np

BASE = "/vol/fob-vol6/nebenf25/avagyanh/thesis/PABLO/runs_archive"
V2 = f"{BASE}/v2_full_benchmark_fixed"
V3 = f"{BASE}/v3_optimized"

def load_sorted(path, key_cols, drop_cols):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    key_cols = [c for c in key_cols if c in df.columns]
    df = df.sort_values(key_cols).reset_index(drop=True)
    return df

def compare(name, f2, f3, key_cols, drop_cols):
    print(f"\n{'='*70}\n{name}\n{'='*70}")
    a = load_sorted(f2, key_cols, drop_cols)
    b = load_sorted(f3, key_cols, drop_cols)
    print(f"v2 shape={a.shape}  v3 shape={b.shape}")
    if list(a.columns) != list(b.columns):
        print("!! COLUMN SETS DIFFER")
        print("  v2 only:", set(a.columns) - set(b.columns))
        print("  v3 only:", set(b.columns) - set(a.columns))
        common = [c for c in a.columns if c in b.columns]
        a, b = a[common], b[common]
    if a.shape != b.shape:
        print("!! SHAPES DIFFER after alignment -> not row-comparable")
        return
    # numeric vs non-numeric
    num = a.select_dtypes(include=[np.number]).columns
    obj = [c for c in a.columns if c not in num]
    # exact match on non-numeric
    obj_mismatch = 0
    for c in obj:
        m = (a[c].astype(str).values != b[c].astype(str).values).sum()
        if m:
            print(f"  [obj] '{c}': {m} differing cells")
            obj_mismatch += m
    if not obj_mismatch:
        print(f"  non-numeric columns ({len(obj)}): all identical")
    # numeric: exact + tolerant
    print(f"  numeric columns ({len(num)}):")
    for c in num:
        av, bv = a[c].values.astype(float), b[c].values.astype(float)
        exact = np.array_equal(av, bv, equal_nan=True)
        if exact:
            print(f"    '{c}': IDENTICAL")
        else:
            diff = np.abs(av - bv)
            with np.errstate(invalid='ignore'):
                n_diff = int(np.nansum(diff > 1e-9))
            print(f"    '{c}': {n_diff}/{len(av)} rows differ | max|Δ|={np.nanmax(diff):.6g} "
                  f"mean|Δ|={np.nanmean(diff):.6g}")

# --- results_impressed.csv ---
key = ['case_id','prefix_length','data_dependency','pattern_extension_strategy',
       'aggregation_style','frequency_type','distance_style','extension_style','extension_step']
compare("results_impressed.csv",
        f"{V2}/results_mix/sepsis_cases_1_results_impressed.csv",
        f"{V3}/results_mix/sepsis_cases_1_results_impressed.csv",
        key_cols=key,
        drop_cols=['time_discovery','time_cf','time_alignment'])

# --- cf_eval.csv (sort by all columns since no obvious key) ---
c2 = pd.read_csv(f"{V2}/results_mix/cf_eval_sepsis_cases_1_impressed_True.csv")
print(f"\ncf_eval columns ({len(c2.columns)}): {list(c2.columns)[:12]} ...")
compare("cf_eval.csv (sorted by all cols)",
        f"{V2}/results_mix/cf_eval_sepsis_cases_1_impressed_True.csv",
        f"{V3}/results_mix/cf_eval_sepsis_cases_1_impressed_True.csv",
        key_cols=list(c2.columns),
        drop_cols=[])
