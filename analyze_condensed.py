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
    np.random.seed(random_state)
    n = len(data)
    boot_stats = []
    for _ in range(n_boot):
        sample = np.random.choice(data, size=n, replace=True)
        boot_stats.append(stat_fn(sample))
    boot_stats = np.array(boot_stats)
    lower = np.percentile(boot_stats, 100 * alpha / 2)
    upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))
    return lower, upper


def geometric_mean(values: List[float]) -> float:
    if not values or any(v <= 0 for v in values):
        return float('nan')
    return math.exp(sum(math.log(v) for v in values) / len(values))


def load_results(results_dir: str) -> Dict[str, Dict[str, List[dict]]]:
    data = defaultdict(lambda: defaultdict(list))
    
    for root, dirs, files in os.walk(results_dir):
        for file in files:
            if file.endswith('.json'):
                full_path = os.path.join(root, file)
                try:
                    with open(full_path, 'r') as f:
                        result = json.load(f)
                    
                    # New format: each JSON has "results" array with test results
                    test_results = result.get('results', [])
                    for test_result in test_results:
                        algo = test_result.get('algorithm', 'unknown')  # Changed from 'name' to 'algorithm'
                        size = test_result.get('size', 'unknown')
                        
                        # Check if we have valid timing data
                        wasm_times = test_result.get('wasmTimes', [])
                        js_times = test_result.get('jsTimes', [])
                        
                        if wasm_times and js_times and len(wasm_times) > 0 and len(js_times) > 0:
                            data[algo][size].append(test_result)
                            print(f"[LOAD_SUCCESS] {algo} ({size}) - WASM: {len(wasm_times)} times, JS: {len(js_times)} times")
                            
                except Exception as e:
                    print(f"[LOAD_ERROR] {full_path}: {e}")
                    continue
    
    return data


def build_condensed_dataframe(data: Dict[str, Dict[str, List[dict]]], apply_iqr: bool = True) -> pd.DataFrame:
    """Build condensed dataframe with aggregated results per algorithm (average across sizes)"""
    rows = []
    
    for algo, sizes_data in data.items():
        all_speedups = []
        all_wasm_times = []
        all_js_times = []
        all_wasm_cvs = []
        all_js_cvs = []
        
        for size, tests in sizes_data.items():
            if not tests:
                continue
                
            # Extract timing data - new format has arrays of times
            wasm_times = []
            js_times = []
            
            for test in tests:
                wasm_times_array = test.get('wasmTimes', [])
                js_times_array = test.get('jsTimes', [])
                
                # Extend our lists with all timing data
                wasm_times.extend([t for t in wasm_times_array if t > 0])
                js_times.extend([t for t in js_times_array if t > 0])
            
            if len(wasm_times) >= 3 and len(js_times) >= 3:
                # Apply IQR filtering
                if apply_iqr:
                    wasm_times = iqr_filter(np.array(wasm_times))
                    js_times = iqr_filter(np.array(js_times))
                
                if len(wasm_times) > 0 and len(js_times) > 0:
                    med_wasm = np.median(wasm_times)
                    med_js = np.median(js_times)
                    speedup = med_js / med_wasm if med_wasm > 0 else float('nan')
                    
                    # Calculate CVs
                    cv_wasm = np.std(wasm_times) / np.mean(wasm_times) if np.mean(wasm_times) > 0 else 0
                    cv_js = np.std(js_times) / np.mean(js_times) if np.mean(js_times) > 0 else 0
                    
                    all_speedups.append(speedup)
                    all_wasm_times.extend(wasm_times)
                    all_js_times.extend(js_times)
                    all_wasm_cvs.append(cv_wasm)
                    all_js_cvs.append(cv_js)
        
        if all_speedups:
            # Aggregate across all sizes for this algorithm
            overall_speedup = geometric_mean([s for s in all_speedups if not math.isnan(s)])
            avg_wasm_time = np.median(all_wasm_times) if all_wasm_times else 0
            avg_js_time = np.median(all_js_times) if all_js_times else 0
            avg_cv_wasm = np.mean(all_wasm_cvs) if all_wasm_cvs else 0
            avg_cv_js = np.mean(all_js_cvs) if all_js_cvs else 0
            
            rows.append({
                'algorithm': algo,
                'overall_speedup': overall_speedup,
                'median_wasm_ms': avg_wasm_time,
                'median_js_ms': avg_js_time,
                'cv_wasm': avg_cv_wasm,
                'cv_js': avg_cv_js,
                'num_sizes': len(all_speedups)
            })
    
    return pd.DataFrame(rows)


def plot_condensed_speedup(df: pd.DataFrame, outdir: str):
    """Gráfico condensado: Barras lado a lado JS vs WASM para cada algoritmo"""
    print(f"[PLOT_START] plot_condensed_speedup - df rows: {len(df)}")
    
    # Prepare data for grouped bar chart
    algorithms = df['algorithm'].tolist()
    x_pos = np.arange(len(algorithms))
    width = 0.35
    
    # JavaScript sempre baseline = 1.0
    js_times = [1.0] * len(algorithms)
    
    # WASM times baseado no speedup (se speedup > 1, WASM é menor; se < 1, WASM é maior)
    wasm_relative_times = []
    for speedup in df['overall_speedup']:
        wasm_relative_time = 1.0 / speedup  # Se speedup=2, WASM leva 0.5 do tempo do JS
        wasm_relative_times.append(wasm_relative_time)
    
    plt.figure(figsize=(14, 8))
    
    # Create grouped bars
    bars1 = plt.bar(x_pos - width/2, js_times, width, 
                   label='JavaScript (Baseline)', color='#4472C4', alpha=0.8, edgecolor='black')
    bars2 = plt.bar(x_pos + width/2, wasm_relative_times, width, 
                   label='WebAssembly', color='#E46C0A', alpha=0.8, edgecolor='black')
    
    # Add horizontal line at 1.0
    plt.axhline(1.0, color='red', linestyle='--', linewidth=2, label='Tempo de Referência')
    
    # Customize plot
    plt.ylabel('Tempo Relativo de Execução\n(menor = mais rápido)', fontsize=14, fontweight='bold')
    plt.xlabel('Algoritmos', fontsize=14, fontweight='bold')
    plt.title('Comparação de Tempo: JavaScript vs WebAssembly\n(Barras Menores = Mais Rápido)', fontsize=16, fontweight='bold')
    
    plt.xticks(x_pos, algorithms, rotation=45, ha='right', fontsize=12)
    plt.yticks(fontsize=12)
    
    # Add value labels on bars
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        speedup = df.iloc[i]['overall_speedup']
        if speedup > 1.0:
            label_text = f'{height:.2f}\n({speedup:.1f}× mais rápido)'
        else:
            label_text = f'{height:.2f}\n({1/speedup:.1f}× mais lento)'
        
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                label_text, ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Add category annotations
    math_algos = ['Matrix Multiplication', 'FFT (Fast Fourier Transform)', 'Gradient Descent', 'Numeric Integration']
    for i, algo in enumerate(algorithms):
        if algo in math_algos:
            plt.text(i, -0.15, 'MATEMÁTICO', ha='center', va='top', fontsize=10, 
                    fontweight='bold', color='green', transform=plt.gca().get_xaxis_transform())
        else:
            plt.text(i, -0.15, 'STRING', ha='center', va='top', fontsize=10, 
                    fontweight='bold', color='red', transform=plt.gca().get_xaxis_transform())
    
    plt.legend(fontsize=12, loc='upper right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    filename = os.path.join(outdir, 'speedup_js_wasm.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def plot_condensed_consistency(df: pd.DataFrame, outdir: str):
    """Gráfico condensado: Consistência temporal por algoritmo"""
    print(f"[PLOT_START] plot_condensed_consistency - df rows: {len(df)}")
    
    # Prepare data for grouped bar chart
    algorithms = df['algorithm'].tolist()
    x_pos = np.arange(len(algorithms))
    width = 0.35
    
    plt.figure(figsize=(12, 8))
    
    # Create grouped bars
    bars1 = plt.bar(x_pos - width/2, df['cv_js'], width, label='JavaScript', color='#4472C4', alpha=0.8, edgecolor='black')
    bars2 = plt.bar(x_pos + width/2, df['cv_wasm'], width, label='WebAssembly', color='#E46C0A', alpha=0.8, edgecolor='black')
    
    # Customize plot
    plt.ylabel('Coeficiente de Variação\n(menor = mais consistente)', fontsize=14, fontweight='bold')
    plt.xlabel('Algoritmos', fontsize=14, fontweight='bold')
    plt.title('Consistência de Performance: JavaScript vs WebAssembly\n(Menor Variabilidade = Melhor)', fontsize=16, fontweight='bold')
    
    plt.xticks(x_pos, algorithms, rotation=45, ha='right', fontsize=12)
    plt.yticks(fontsize=12)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    for bar in bars2:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.legend(fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    filename = os.path.join(outdir, 'performance_consistency_js_wasm.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def plot_condensed_category_comparison(df: pd.DataFrame, outdir: str):
    """Gráfico condensado: Comparação por categoria (Math vs String Processing)"""
    print(f"[PLOT_START] plot_condensed_category_comparison - df rows: {len(df)}")
    
    # Classify algorithms
    math_algos = ['Matrix Multiplication', 'FFT (Fast Fourier Transform)', 'Gradient Descent', 'Numeric Integration']
    
    math_speedups = []
    string_speedups = []
    
    for _, row in df.iterrows():
        if row['algorithm'] in math_algos:
            math_speedups.append(row['overall_speedup'])
        else:
            string_speedups.append(row['overall_speedup'])
    
    # Calculate geometric means for each category
    math_geomean = geometric_mean(math_speedups) if math_speedups else 0
    string_geomean = geometric_mean(string_speedups) if string_speedups else 0
    
    categories = ['Processamento\nMatemático', 'Processamento\nde Strings']
    speedups = [math_geomean, string_geomean]
    colors = ['#2E8B57', '#CD5C5C']
    
    plt.figure(figsize=(10, 8))
    
    bars = plt.bar(categories, speedups, color=colors, alpha=0.8, edgecolor='black', linewidth=2, width=0.6)
    
    # Add horizontal line at 1.0
    plt.axhline(1.0, color='red', linestyle='--', linewidth=3, label='JavaScript Baseline (1.0×)')
    
    # Customize plot
    plt.ylabel('Speedup Médio (JS time / WASM time)', fontsize=16, fontweight='bold')
    plt.xlabel('Categoria de Algoritmo', fontsize=16, fontweight='bold')
    plt.title('Performance por Categoria: WebAssembly vs JavaScript\n(Média Geométrica)', fontsize=18, fontweight='bold')
    
    plt.xticks(fontsize=14, fontweight='bold')
    plt.yticks(fontsize=14)
    
    # Add value labels on bars
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{speedup:.2f}×', ha='center', va='bottom', fontsize=16, fontweight='bold')
    
    # Add interpretation text
    interpretation = f"Matemático: WebAssembly {math_geomean:.1f}× mais rápido\nStrings: JavaScript {1/string_geomean:.1f}× mais rápido"
    plt.text(0.02, 0.98, interpretation, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.legend(fontsize=14)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    filename = os.path.join(outdir, 'algorithm_type_performance.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[PLOT_SAVED] {filename}")


def main():
    parser = argparse.ArgumentParser(description='Generate condensed benchmark analysis charts.')
    parser.add_argument('--results-dir', default=os.path.join(os.path.dirname(__file__), '..', 'results2'), help='Path to results directory')
    parser.add_argument('--out-dir', default=None, help='Output directory for analysis artifacts')
    parser.add_argument('--no-iqr', action='store_true', help='Disable IQR outlier filtering')
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    out_dir = args.out_dir or os.path.join(results_dir, 'analysis')  # Salvar em results2/analysis/
    os.makedirs(out_dir, exist_ok=True)

    print(f"[MAIN] Starting condensed analysis...")
    print(f"[MAIN] Results directory: {results_dir}")
    print(f"[MAIN] Output directory: {out_dir}")
    
    data = load_results(results_dir)
    df = build_condensed_dataframe(data, apply_iqr=(not args.no_iqr))
    
    if df.empty:
        print('[MAIN_ERROR] No valid results found in:', results_dir)
        return

    print(f"[MAIN] Final condensed rows: {len(df)} algorithms")
    
    # Save condensed summary
    df.to_csv(os.path.join(out_dir, 'summary_condensed.csv'), index=False)
    
    # Generate 3 condensed charts (same names as original but cleaner)
    print(f"[MAIN] Generating 3 condensed charts")
    sns.set_theme(style='whitegrid')
    
    print(f"[MAIN] Chart 1/3: Speedup JS vs WASM (6 barras limpo)")
    plot_condensed_speedup(df, out_dir)
    
    print(f"[MAIN] Chart 2/3: Performance Consistency")
    plot_condensed_consistency(df, out_dir)
    
    print(f"[MAIN] Chart 3/3: Algorithm Type Performance (2 barras)")
    plot_condensed_category_comparison(df, out_dir)
    
    print(f"[MAIN] CONDENSED ANALYSIS COMPLETE!")
    print(f"[MAIN] Charts saved in: {out_dir}")


if __name__ == '__main__':
    main()
