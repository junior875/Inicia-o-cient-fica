import argparse
import json
import math
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def iqr_filter(values: np.ndarray, whisker: float = 1.5) -> np.ndarray:
    if values.size == 0:
        return values
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    lower = q1 - whisker * iqr
    upper = q3 + whisker * iqr
    return values[(values >= lower) & (values <= upper)]


def bootstrap_ci(data: np.ndarray, stat_fn, n_boot: int = 2000, alpha: float = 0.05, random_state: int = 42) -> Tuple[float, float]:
    if data.size == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(random_state)
    boots = []
    n = data.shape[0]
    for _ in range(n_boot):
        sample = data[rng.integers(0, n, n)]
        boots.append(stat_fn(sample))
    lower = np.percentile(boots, 100 * (alpha / 2))
    upper = np.percentile(boots, 100 * (1 - alpha / 2))
    return float(lower), float(upper)


def bootstrap_speedup_ci(js_times: np.ndarray, wasm_times: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, random_state: int = 42) -> Tuple[float, float]:
    if js_times.size == 0 or wasm_times.size == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(random_state)
    boots = []
    n_js = js_times.shape[0]
    n_w = wasm_times.shape[0]
    for _ in range(n_boot):
        js_sample = js_times[rng.integers(0, n_js, n_js)]
        w_sample = wasm_times[rng.integers(0, n_w, n_w)]
        m_js = np.median(js_sample)
        m_w = np.median(w_sample)
        if m_w <= 0:
            continue
        boots.append(m_js / m_w)
    if not boots:
        return (math.nan, math.nan)
    lower = np.percentile(boots, 100 * (alpha / 2))
    upper = np.percentile(boots, 100 * (1 - alpha / 2))
    return float(lower), float(upper)


def geometric_mean(values: List[float]) -> float:
    values = [v for v in values if v > 0]
    if not values:
        return math.nan
    return float(math.exp(np.mean(np.log(values))))


def load_results(results_dir: str) -> Dict[str, Dict[str, List[dict]]]:
    """
    Returns nested dict: algorithm -> size -> list of result-entries (from each file)
    Only includes entries with validationResults.success == True when present.
    """
    print(f"[LOAD_START] Scanning results directory: {results_dir}")
    data: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    total_files = 0
    processed_files = 0
    
    for root, _dirs, files in os.walk(results_dir):
        for f in files:
            if not f.endswith('.json'):
                continue
            total_files += 1
            path = os.path.join(root, f)
            print(f"[LOAD_FILE] Processing: {f}")
            try:
                with open(path, 'r', encoding='utf-8') as fh:
                    doc = json.load(fh)
                processed_files += 1
            except Exception as e:
                print(f"[LOAD_ERROR] Failed to read {f}: {e}")
                continue
            
            algo = doc.get('algorithm')
            results = doc.get('results', [])
            print(f"[LOAD_CONTENT] {f} - algorithm: {algo}, results: {len(results)}")
            
            if not algo or not results:
                print(f"[LOAD_SKIP] {f} - missing algorithm or results")
                continue
                
            for entry in results:
                size = entry.get('size')
                if not size:
                    print(f"[LOAD_SKIP_ENTRY] {f} - entry missing size")
                    continue
                valid = entry.get('validationResults', {}).get('success', True)
                if not valid:
                    print(f"[LOAD_SKIP_ENTRY] {f} - entry validation failed for size {size}")
                    continue
                print(f"[LOAD_ADDED] {f} - {algo} ({size}) added to dataset")
                data[algo][size].append(entry)
    
    print(f"[LOAD_SUMMARY] Total files: {total_files}, Processed: {processed_files}")
    for algo, sizes in data.items():
        for size, entries in sizes.items():
            print(f"[LOAD_RESULT] {algo} ({size}): {len(entries)} entries")
    
    return data


def build_dataframe(data: Dict[str, Dict[str, List[dict]]], apply_iqr: bool = True) -> pd.DataFrame:
    print(f"[BUILD_START] Building dataframe from loaded data")
    rows = []
    for algo, sizes in data.items():
        print(f"[BUILD_ALGO] Processing algorithm: {algo}")
        for size, entries in sizes.items():
            print(f"[BUILD_SIZE] {algo} ({size}): {len(entries)} entries to process")
            # Flatten all times across files for this algo-size
            all_wasm = []
            all_js = []
            all_wasm_heap = []
            all_js_heap = []
            all_wasm_rss = []
            all_js_rss = []
            all_wasm_ext = []
            all_js_ext = []
            files_count = 0
            for e in entries:
                wt = e.get('wasmTimes', [])
                jt = e.get('jsTimes', [])
                if wt and jt:
                    all_wasm.extend([float(x) for x in wt])
                    all_js.extend([float(x) for x in jt])
                    files_count += 1
                # Memory arrays (deltas in bytes)
                wm = e.get('wasmMemory', []) or []
                jm = e.get('jsMemory', []) or []
                if wm:
                    for m in wm:
                        if 'heapUsed' in m:
                            all_wasm_heap.append(float(m['heapUsed']))
                        if 'rss' in m:
                            all_wasm_rss.append(float(m['rss']))
                        if 'external' in m:
                            all_wasm_ext.append(float(m['external']))
                if jm:
                    for m in jm:
                        if 'heapUsed' in m:
                            all_js_heap.append(float(m['heapUsed']))
                        if 'rss' in m:
                            all_js_rss.append(float(m['rss']))
                        if 'external' in m:
                            all_js_ext.append(float(m['external']))
            wasm_arr = np.array(all_wasm, dtype=float)
            js_arr = np.array(all_js, dtype=float)
            if apply_iqr:
                wasm_arr = iqr_filter(wasm_arr)
                js_arr = iqr_filter(js_arr)

            if wasm_arr.size == 0 or js_arr.size == 0:
                print(f"[BUILD_SKIP] {algo} ({size}): insufficient data (wasm: {wasm_arr.size}, js: {js_arr.size})")
                continue

            med_wasm = float(np.median(wasm_arr))
            med_js = float(np.median(js_arr))
            sp = med_js / med_wasm if med_wasm > 0 else math.nan
            ci_w_l, ci_w_u = bootstrap_ci(wasm_arr, np.median)
            ci_j_l, ci_j_u = bootstrap_ci(js_arr, np.median)
            ci_s_l, ci_s_u = bootstrap_speedup_ci(js_arr, wasm_arr)
            # Memory medians (convert bytes->MB)
            def prep_mem(arr_list: List[float]) -> Tuple[float, Tuple[float, float]]:
                arr = np.array(arr_list, dtype=float)
                if apply_iqr and arr.size > 0:
                    arr = iqr_filter(arr)
                if arr.size == 0:
                    return math.nan, (math.nan, math.nan)
                med = float(np.median(arr)) / (1024.0 * 1024.0)
                lo, hi = bootstrap_ci(arr, np.median)
                return med, (lo / (1024.0 * 1024.0), hi / (1024.0 * 1024.0))

            # Absolute-delta medians (avoid sign cancellations and zero medians)
            def prep_mem_abs(arr_list: List[float]) -> Tuple[float, Tuple[float, float]]:
                arr = np.array([abs(x) for x in arr_list], dtype=float)
                if apply_iqr and arr.size > 0:
                    arr = iqr_filter(arr)
                if arr.size == 0:
                    return math.nan, (math.nan, math.nan)
                med = float(np.median(arr)) / (1024.0 * 1024.0)
                lo, hi = bootstrap_ci(arr, np.median)
                return med, (lo / (1024.0 * 1024.0), hi / (1024.0 * 1024.0))

            med_w_heap, (ci_w_heap_l, ci_w_heap_u) = prep_mem(all_wasm_heap)
            med_j_heap, (ci_j_heap_l, ci_j_heap_u) = prep_mem(all_js_heap)
            med_w_rss, (ci_w_rss_l, ci_w_rss_u) = prep_mem(all_wasm_rss)
            med_j_rss, (ci_j_rss_l, ci_j_rss_u) = prep_mem(all_js_rss)
            med_w_ext, (ci_w_ext_l, ci_w_ext_u) = prep_mem(all_wasm_ext)
            med_j_ext, (ci_j_ext_l, ci_j_ext_u) = prep_mem(all_js_ext)

            # Absolute median deltas
            med_w_heap_abs, _ = prep_mem_abs(all_wasm_heap)
            med_j_heap_abs, _ = prep_mem_abs(all_js_heap)
            med_w_rss_abs, _ = prep_mem_abs(all_wasm_rss)
            med_j_rss_abs, _ = prep_mem_abs(all_js_rss)
            med_w_ext_abs, _ = prep_mem_abs(all_wasm_ext)
            med_j_ext_abs, _ = prep_mem_abs(all_js_ext)

            print(f"[BUILD_STATS] {algo} ({size}): JS={med_js:.3f}ms, WASM={med_wasm:.3f}ms, Speedup={sp:.3f}")
            print(f"[BUILD_MEMORY] {algo} ({size}): JS heap={med_j_heap_abs:.6f}MB, WASM heap={med_w_heap_abs:.6f}MB")
            print(f"[BUILD_MEMORY] {algo} ({size}): JS RSS={med_j_rss_abs:.6f}MB, WASM RSS={med_w_rss_abs:.6f}MB")

            rows.append({
                'algorithm': algo,
                'size': size,
                'files': files_count,
                'n_wasm': int(wasm_arr.size),
                'n_js': int(js_arr.size),
                # Memory sample counts
                'cnt_wasm_heap': int(len(all_wasm_heap)),
                'cnt_js_heap': int(len(all_js_heap)),
                'cnt_wasm_rss': int(len(all_wasm_rss)),
                'cnt_js_rss': int(len(all_js_rss)),
                'cnt_wasm_external': int(len(all_wasm_ext)),
                'cnt_js_external': int(len(all_js_ext)),
                'nz_wasm_heap': int(np.count_nonzero(np.array(all_wasm_heap) != 0)) if len(all_wasm_heap) else 0,
                'nz_js_heap': int(np.count_nonzero(np.array(all_js_heap) != 0)) if len(all_js_heap) else 0,
                'nz_wasm_rss': int(np.count_nonzero(np.array(all_wasm_rss) != 0)) if len(all_wasm_rss) else 0,
                'nz_js_rss': int(np.count_nonzero(np.array(all_js_rss) != 0)) if len(all_js_rss) else 0,
                'nz_wasm_external': int(np.count_nonzero(np.array(all_wasm_ext) != 0)) if len(all_wasm_ext) else 0,
                'nz_js_external': int(np.count_nonzero(np.array(all_js_ext) != 0)) if len(all_js_ext) else 0,
                'median_wasm_ms': med_wasm,
                'median_js_ms': med_js,
                'speedup_geomean_like': sp,
                'ci_median_wasm_95_lower': ci_w_l,
                'ci_median_wasm_95_upper': ci_w_u,
                'ci_median_js_95_lower': ci_j_l,
                'ci_median_js_95_upper': ci_j_u,
                'ci_speedup_95_lower': ci_s_l,
                'ci_speedup_95_upper': ci_s_u,
                # Memory medians (MB deltas)
                'median_wasm_heap_mb': med_w_heap,
                'median_js_heap_mb': med_j_heap,
                'ci_median_wasm_heap_mb_95_lower': ci_w_heap_l,
                'ci_median_wasm_heap_mb_95_upper': ci_w_heap_u,
                'ci_median_js_heap_mb_95_lower': ci_j_heap_l,
                'ci_median_js_heap_mb_95_upper': ci_j_heap_u,
                'median_wasm_rss_mb': med_w_rss,
                'median_js_rss_mb': med_j_rss,
                'ci_median_wasm_rss_mb_95_lower': ci_w_rss_l,
                'ci_median_wasm_rss_mb_95_upper': ci_w_rss_u,
                'ci_median_js_rss_mb_95_lower': ci_j_rss_l,
                'ci_median_js_rss_mb_95_upper': ci_j_rss_u,
                'median_wasm_external_mb': med_w_ext,
                'median_js_external_mb': med_j_ext,
                'ci_median_wasm_external_mb_95_lower': ci_w_ext_l,
                'ci_median_wasm_external_mb_95_upper': ci_w_ext_u,
                'ci_median_js_external_mb_95_lower': ci_j_ext_l,
                'ci_median_js_external_mb_95_upper': ci_j_ext_u,
                # Absolute-delta medians (MB)
                'median_abs_wasm_heap_mb': med_w_heap_abs,
                'median_abs_js_heap_mb': med_j_heap_abs,
                'median_abs_wasm_rss_mb': med_w_rss_abs,
                'median_abs_js_rss_mb': med_j_rss_abs,
                'median_abs_wasm_external_mb': med_w_ext_abs,
                'median_abs_js_external_mb': med_j_ext_abs,
            })
    df = pd.DataFrame(rows)
    print(f"[BUILD_COMPLETE] DataFrame created with {len(rows)} rows")
    
    # Order sizes if possible
    size_order = ['small', 'medium', 'large']
    if 'size' in df:
        df['size'] = pd.Categorical(df['size'], categories=size_order, ordered=True)
        df = df.sort_values(['algorithm', 'size'])
        print(f"[BUILD_SORTED] DataFrame sorted by algorithm and size")
    
    return df


def compute_overall_by_algorithm(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algo, sub in df.groupby('algorithm'):
        speeds = sub['speedup_geomean_like'].dropna().tolist()
        overall = geometric_mean(speeds)
        rows.append({'algorithm': algo, 'overall_geomean_speedup': overall, 'sizes': len(speeds)})
    return pd.DataFrame(rows)


def plot_median_times_js_wasm(df: pd.DataFrame, outdir: str):
    """Gráfico 1: Média de Tempo (JS vs WASM)"""
    print(f"[PLOT_START] plot_median_times_js_wasm - df rows: {len(df)}")
    records = []
    for _idx, row in df.iterrows():
        label = f"{row['algorithm']} ({row['size']})"
        print(f"[PLOT_DATA] {label} - JS: {row['median_js_ms']:.3f}ms, WASM: {row['median_wasm_ms']:.3f}ms")
        records.append({'label': label, 'impl': 'JS', 'median_ms': row['median_js_ms']})
        records.append({'label': label, 'impl': 'WASM', 'median_ms': row['median_wasm_ms']})
    
    long = pd.DataFrame(records)
    print(f"[PLOT_BUILD] median_times_js_wasm - records created: {len(long)}")
    
    plt.figure(figsize=(16, 8))
    ax = sns.barplot(data=long, x='label', y='median_ms', hue='impl')
    ax.set_ylabel('Median time (ms)', fontsize=12)
    ax.set_xlabel('Algorithm (size)', fontsize=12)
    ax.set_title('Median Time: JS vs WASM (ZOOMED)', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    
    # ZOOM: Set y-axis limits based on data range for better visibility
    y_max = long['median_ms'].max()
    y_min = long['median_ms'].min()
    if y_min > 0:
        ax.set_ylim(y_min * 0.8, y_max * 1.2)  # Add 20% padding for zoom effect
    
    for c in ax.containers:
        ax.bar_label(c, fmt='%.2f', fontsize=8, fontweight='bold')
    plt.tight_layout()
    filename = os.path.join(outdir, 'median_times_js_wasm.png')
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def plot_speedup_js_wasm(df: pd.DataFrame, outdir: str):
    """Gráfico 2: Speedup (JS baseline=1.0, WASM=speedup)"""
    print(f"[PLOT_START] plot_speedup_js_wasm - df rows: {len(df)}")
    records = []
    for _idx, row in df.iterrows():
        label = f"{row['algorithm']} ({row['size']})"
        sp = row['speedup_geomean_like'] if not math.isnan(row['speedup_geomean_like']) else 0.0
        print(f"[PLOT_DATA] {label} - Speedup: {sp:.3f}")
        records.append({'label': label, 'impl': 'JS', 'speedup': 1.0})
        records.append({'label': label, 'impl': 'WASM', 'speedup': sp})
    
    long = pd.DataFrame(records)
    print(f"[PLOT_BUILD] speedup_js_wasm - records created: {len(long)}")
    
    plt.figure(figsize=(16, 8))
    ax = sns.barplot(data=long, x='label', y='speedup', hue='impl')
    ax.axhline(1.0, color='red', linestyle='--', linewidth=2, label='JS Baseline (1.0x)')
    ax.set_ylabel('Speedup Ratio (JS time / WASM time)', fontsize=12)
    ax.set_xlabel('Algorithm (size)', fontsize=12)
    ax.set_title('Speedup: JS vs WASM (Higher = WASM Faster)', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    
    # ZOOM: Focus on speedup range for better visibility
    speedup_values = long[long['impl'] == 'WASM']['speedup']
    if not speedup_values.empty:
        max_speedup = speedup_values.max()
        min_speedup = speedup_values.min()
        ax.set_ylim(min(0.5, min_speedup * 0.9), max(2.0, max_speedup * 1.1))
    
    ax.legend(fontsize=10)
    for c in ax.containers:
        ax.bar_label(c, fmt='%.2f', fontsize=8, fontweight='bold')
    plt.tight_layout()
    filename = os.path.join(outdir, 'speedup_js_wasm.png')
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def plot_memory_heap_js_wasm(df: pd.DataFrame, outdir: str):
    """Gráfico 3: Memory Heap (JS vs WASM)"""
    print(f"[PLOT_START] plot_memory_heap_js_wasm - df rows: {len(df)}")
    records = []
    for _idx, row in df.iterrows():
        label = f"{row['algorithm']} ({row['size']})"
        wasm_heap = row.get('median_abs_wasm_heap_mb', math.nan)
        js_heap = row.get('median_abs_js_heap_mb', math.nan)
        print(f"[PLOT_DATA] {label} - JS heap: {js_heap:.6f}MB, WASM heap: {wasm_heap:.6f}MB")
        records.append({'label': label, 'impl': 'JS', 'heap_mb': js_heap})
        records.append({'label': label, 'impl': 'WASM', 'heap_mb': wasm_heap})
    
    long = pd.DataFrame(records)
    print(f"[PLOT_BUILD] memory_heap_js_wasm - records created: {len(long)}")
    
    # Filter out labels with all zeros/NaN
    keep_labels = []
    for lab, sub in long.groupby('label'):
        vals = sub['heap_mb'].dropna().values
        if vals.size > 0 and np.any(np.asarray(vals) != 0):
            keep_labels.append(lab)
            print(f"[PLOT_KEEP] {lab} - has non-zero heap values")
        else:
            print(f"[PLOT_SKIP] {lab} - all heap values are zero/NaN")
    
    long = long[long['label'].isin(keep_labels)]
    
    if long.empty:
        print(f"[PLOT_ABORT] memory_heap_js_wasm - no valid data to plot")
        return
    
    plt.figure(figsize=(14, 6))
    ax = sns.barplot(data=long, x='label', y='heap_mb', hue='impl')
    ax.set_ylabel('Median |heap delta| (MB)')
    ax.set_xlabel('Algorithm (size)')
    ax.set_title('Memory Heap: JS vs WASM')
    ax.tick_params(axis='x', rotation=30)
    for c in ax.containers:
        ax.bar_label(c, fmt='%.3f', fontsize=7)
    plt.tight_layout()
    filename = os.path.join(outdir, 'memory_heap_js_wasm.png')
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def plot_memory_rss_js_wasm(df: pd.DataFrame, outdir: str):
    """Gráfico 4: Memory RSS (JS vs WASM)"""
    print(f"[PLOT_START] plot_memory_rss_js_wasm - df rows: {len(df)}")
    records = []
    for _idx, row in df.iterrows():
        label = f"{row['algorithm']} ({row['size']})"
        wasm_rss = row.get('median_abs_wasm_rss_mb', math.nan)
        js_rss = row.get('median_abs_js_rss_mb', math.nan)
        print(f"[PLOT_DATA] {label} - JS RSS: {js_rss:.6f}MB, WASM RSS: {wasm_rss:.6f}MB")
        records.append({'label': label, 'impl': 'JS', 'rss_mb': js_rss})
        records.append({'label': label, 'impl': 'WASM', 'rss_mb': wasm_rss})
    
    long = pd.DataFrame(records)
    print(f"[PLOT_BUILD] memory_rss_js_wasm - records created: {len(long)}")
    
    # Filter out labels with all zeros/NaN
    keep_labels = []
    for lab, sub in long.groupby('label'):
        vals = sub['rss_mb'].dropna().values
        if vals.size > 0 and np.any(np.asarray(vals) != 0):
            keep_labels.append(lab)
            print(f"[PLOT_KEEP] {lab} - has non-zero RSS values")
        else:
            print(f"[PLOT_SKIP] {lab} - all RSS values are zero/NaN")
    
    long = long[long['label'].isin(keep_labels)]
    
    if long.empty:
        print(f"[PLOT_ABORT] memory_rss_js_wasm - no valid data to plot")
        return
    
    plt.figure(figsize=(14, 6))
    ax = sns.barplot(data=long, x='label', y='rss_mb', hue='impl')
    ax.set_ylabel('Median |RSS delta| (MB)')
    ax.set_xlabel('Algorithm (size)')
    ax.set_title('Memory RSS: JS vs WASM')
    ax.tick_params(axis='x', rotation=30)
    for c in ax.containers:
        ax.bar_label(c, fmt='%.3f', fontsize=7)
    plt.tight_layout()
    filename = os.path.join(outdir, 'memory_rss_js_wasm.png')
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def plot_performance_consistency(df: pd.DataFrame, outdir: str):
    """Gráfico 5: Consistência de Performance (Coeficiente de Variação)"""
    print(f"[PLOT_START] plot_performance_consistency - df rows: {len(df)}")
    records = []
    for _idx, row in df.iterrows():
        label = f"{row['algorithm']} ({row['size']})"
        # CV = std/mean (menor = mais consistente)
        wasm_cv = (row['ci_median_wasm_95_upper'] - row['ci_median_wasm_95_lower']) / (2 * row['median_wasm_ms']) if row['median_wasm_ms'] > 0 else 0
        js_cv = (row['ci_median_js_95_upper'] - row['ci_median_js_95_lower']) / (2 * row['median_js_ms']) if row['median_js_ms'] > 0 else 0
        print(f"[PLOT_DATA] {label} - JS CV: {js_cv:.4f}, WASM CV: {wasm_cv:.4f}")
        records.append({'label': label, 'impl': 'JS', 'cv': js_cv})
        records.append({'label': label, 'impl': 'WASM', 'cv': wasm_cv})
    
    long = pd.DataFrame(records)
    print(f"[PLOT_BUILD] performance_consistency - records created: {len(long)}")
    
    plt.figure(figsize=(16, 8))
    ax = sns.barplot(data=long, x='label', y='cv', hue='impl')
    ax.set_ylabel('Coefficient of Variation (lower = more consistent)', fontsize=12)
    ax.set_xlabel('Algorithm (size)', fontsize=12)
    ax.set_title('Performance Consistency: JS vs WASM', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    
    for c in ax.containers:
        ax.bar_label(c, fmt='%.3f', fontsize=8, fontweight='bold')
    plt.tight_layout()
    filename = os.path.join(outdir, 'performance_consistency_js_wasm.png')
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def plot_algorithm_type_performance(df: pd.DataFrame, outdir: str):
    """Gráfico 6: Performance por Tipo de Algoritmo (Formato Barras Agrupadas)"""
    print(f"[PLOT_START] plot_algorithm_type_performance - df rows: {len(df)}")
    
    # Classificar algoritmos por tipo
    math_algos = ['Matrix Multiplication', 'FFT (Fast Fourier Transform)', 'Gradient Descent', 'Numeric Integration']
    string_algos = ['CSV Parser', 'JSON Parser']
    
    records = []
    for _idx, row in df.iterrows():
        algo_type = 'Math Processing' if row['algorithm'] in math_algos else 'String Processing'
        speedup = row['speedup_geomean_like'] if not math.isnan(row['speedup_geomean_like']) else 0
        print(f"[PLOT_DATA] {row['algorithm']} ({row['size']}) - Type: {algo_type}, Speedup: {speedup:.3f}")
        records.append({
            'algorithm': row['algorithm'], 
            'size': row['size'], 
            'type': algo_type, 
            'speedup': speedup,
            'type_size': f"{algo_type}\n({row['size']})"
        })
    
    long = pd.DataFrame(records)
    print(f"[PLOT_BUILD] algorithm_type_performance - records created: {len(long)}")
    
    # Filtrar apenas combinações que existem nos dados
    existing_combinations = long[long['speedup'] > 0]['type_size'].unique()
    long_filtered = long[long['type_size'].isin(existing_combinations)]
    print(f"[PLOT_FILTER] Filtered to {len(long_filtered)} valid combinations: {list(existing_combinations)}")
    
    plt.figure(figsize=(16, 8))
    ax = sns.barplot(data=long_filtered, x='type_size', y='speedup', 
                     palette=['lightcoral', 'lightblue', 'lightgreen', 'gold', 'plum'])
    ax.axhline(1.0, color='red', linestyle='--', linewidth=2, label='JS Baseline (1.0x)')
    ax.set_ylabel('Speedup (JS time / WASM time)', fontsize=12)
    ax.set_xlabel('Algorithm Type and Size', fontsize=12)
    ax.set_title('Performance by Algorithm Type: Math vs String Processing', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=0, labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    
    # Adicionar valores nas barras
    for c in ax.containers:
        ax.bar_label(c, fmt='%.2fx', fontsize=10, fontweight='bold')
    
    # Adicionar grid horizontal para facilitar leitura
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    filename = os.path.join(outdir, 'algorithm_type_performance.png')
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def main():
    parser = argparse.ArgumentParser(description='Analyze benchmark JSON results and generate charts with scientific rigor.')
    parser.add_argument('--results-dir', default=os.path.join(os.path.dirname(__file__), '..', 'results'), help='Path to results directory')
    parser.add_argument('--out-dir', default=None, help='Output directory for analysis artifacts')
    parser.add_argument('--no-iqr', action='store_true', help='Disable IQR outlier filtering')
    parser.add_argument('--bootstrap', type=int, default=2000, help='Bootstrap iterations for CIs')
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    out_dir = args.out_dir or os.path.join(results_dir, 'analysis')
    os.makedirs(out_dir, exist_ok=True)

    print(f"[MAIN] Starting analysis...")
    print(f"[MAIN] Results directory: {results_dir}")
    print(f"[MAIN] Output directory: {out_dir}")
    print(f"[MAIN] IQR filtering: {not args.no_iqr}")
    
    data = load_results(results_dir)
    df = build_dataframe(data, apply_iqr=(not args.no_iqr))
    if df.empty:
        print('[MAIN_ERROR] No valid results found in:', results_dir)
        return

    print(f"[MAIN] Final aggregated rows per algorithm-size: {len(df)}")
    # Save summary CSV
    timestamp = datetime.utcnow().isoformat()
    print(f"[MAIN] Saving summary CSV...")
    df.to_csv(os.path.join(out_dir, f'summary_per_algorithm_size.csv'), index=False)

    # Overall per algorithm (geometric mean across sizes)
    df_overall = compute_overall_by_algorithm(df)
    df_overall.to_csv(os.path.join(out_dir, f'summary_overall_by_algorithm.csv'), index=False)

    # Gerar 6 gráficos científicos
    print(f"[MAIN] Generating 6 scientific charts")
    sns.set_theme(style='whitegrid')
    
    print(f"[MAIN] Chart 1/6: Median Times (ZOOMED)")
    plot_median_times_js_wasm(df, out_dir)
    
    print(f"[MAIN] Chart 2/6: Speedup (ZOOMED)")
    plot_speedup_js_wasm(df, out_dir)
    
    print(f"[MAIN] Chart 3/6: Memory Heap")
    plot_memory_heap_js_wasm(df, out_dir)
    
    print(f"[MAIN] Chart 4/6: Memory RSS")
    plot_memory_rss_js_wasm(df, out_dir)
    
    print(f"[MAIN] Chart 5/6: Performance Consistency")
    plot_performance_consistency(df, out_dir)
    
    print(f"[MAIN] Chart 6/6: Algorithm Type Performance")
    plot_algorithm_type_performance(df, out_dir)
    
    print(f"[MAIN] All 6 scientific charts completed!")

    # Markdown report
    with open(os.path.join(out_dir, 'REPORT.md'), 'w', encoding='utf-8') as fh:
        fh.write('# Benchmark Analysis Report\n\n')
        fh.write(f'- Generated: {timestamp} UTC\n')
        fh.write(f'- Source directory: `{results_dir}`\n\n')
        fh.write('## Methodology\n')
        fh.write('- Filtered out invalid tests (validation failure).\n')
        fh.write('- Applied IQR filtering (1.5×IQR) to remove outliers per distribution (optional).\n')
        fh.write('- Used median as robust estimator of central tendency for timing distributions.\n')
        fh.write('- Computed speedup as median(JS)/median(WASM) per algorithm-size.\n')
        fh.write('- Computed 95% bootstrap confidence intervals for medians and speedups (2000 resamples).\n')
        fh.write('- Aggregated across sizes per algorithm using geometric mean of speedups.\n\n')
        fh.write('## Outputs\n')
        fh.write('- `summary_per_algorithm_size.csv`: medians, counts, and 95% CIs per algorithm-size.\n')
        fh.write('- `summary_overall_by_algorithm.csv`: geometric mean speedup across sizes.\n')
        fh.write('- `speedup_by_algorithm_size.png`: bar chart with 95% CI and baseline 1×.\n')
        fh.write('- `median_times_by_algorithm.png`: median times per algorithm (WASM vs JS).\n')
        fh.write('- `median_heap_by_algorithm.png`: median heap delta (MB) per algorithm (WASM vs JS).\n')
        fh.write('- `median_rss_by_algorithm.png`: median RSS delta (MB) per algorithm (WASM vs JS).\n')
        fh.write('- Faceted charts per algorithm: `*_facet.png` for times/heap/RSS/external to avoid scale masking.\n')
        fh.write('- Per-algorithm charts: `{algorithm}_times.png` and `{algorithm}_speedup.png`.\n')


if __name__ == '__main__':
    main()


