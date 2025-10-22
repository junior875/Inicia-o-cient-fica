import argparse
import json
import math
import os
from collections import defaultdict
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


def load_results(results_dir: str) -> Dict[str, Dict[str, List[dict]]]:
	data: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
	for root, _dirs, files in os.walk(results_dir):
		for f in files:
			if not f.endswith('.json'):
				continue
			path = os.path.join(root, f)
			try:
				with open(path, 'r', encoding='utf-8') as fh:
					doc = json.load(fh)
			except Exception:
				continue
			algo = doc.get('algorithm')
			results = doc.get('results', [])
			if not algo or not results:
				continue
			for entry in results:
				size = entry.get('size')
				if not size:
					continue
				valid = entry.get('validationResults', {}).get('success', True)
				if not valid:
					continue
				data[algo][size].append(entry)
	return data


def build_dataframe(data: Dict[str, Dict[str, List[dict]]], apply_iqr: bool = True) -> pd.DataFrame:
	rows = []
	for algo, sizes in data.items():
		for size, entries in sizes.items():
			# timings
			all_js = []
			all_wasm = []
			# memory (arrays of sample deltas in bytes)
			w_heap: List[float] = []
			j_heap: List[float] = []
			w_rss: List[float] = []
			j_rss: List[float] = []
			w_ext: List[float] = []
			j_ext: List[float] = []
			for e in entries:
				all_js.extend([float(x) for x in (e.get('jsTimes') or [])])
				all_wasm.extend([float(x) for x in (e.get('wasmTimes') or [])])
				for m in (e.get('wasmMemory') or []):
					if 'heapUsed' in m: w_heap.append(float(m['heapUsed']))
					if 'rss' in m: w_rss.append(float(m['rss']))
					if 'external' in m: w_ext.append(float(m['external']))
				for m in (e.get('jsMemory') or []):
					if 'heapUsed' in m: j_heap.append(float(m['heapUsed']))
					if 'rss' in m: j_rss.append(float(m['rss']))
					if 'external' in m: j_ext.append(float(m['external']))

			js_arr = np.asarray(all_js, dtype=float)
			w_arr = np.asarray(all_wasm, dtype=float)
			if apply_iqr:
				js_arr = iqr_filter(js_arr)
				w_arr = iqr_filter(w_arr)
			if js_arr.size == 0 or w_arr.size == 0:
				continue

			median_js = float(np.median(js_arr))
			median_w = float(np.median(w_arr))
			speedup = (median_js / median_w) if median_w > 0 else math.nan

			def mb(vals: List[float]) -> float:
				if not vals:
					return math.nan
				arr = np.asarray(vals, dtype=float)
				if apply_iqr:
					arr = iqr_filter(arr)
				if arr.size == 0:
					return math.nan
				return float(np.median(np.abs(arr))) / (1024.0 * 1024.0)

			row = {
				'algorithm': algo,
				'size': size,
				'median_js_ms': median_js,
				'median_wasm_ms': median_w,
				'speedup': speedup,
				'abs_js_heap_mb': mb(j_heap),
				'abs_wasm_heap_mb': mb(w_heap),
				'abs_js_rss_mb': mb(j_rss),
				'abs_wasm_rss_mb': mb(w_rss),
				'abs_js_external_mb': mb(j_ext),
				'abs_wasm_external_mb': mb(w_ext),
			}
			rows.append(row)
		df = pd.DataFrame(rows)
		# keep order small->medium->large if present
		if not df.empty and 'size' in df:
			df['size'] = pd.Categorical(df['size'], categories=['small', 'medium', 'large'], ordered=True)
			df = df.sort_values(['algorithm', 'size'])
	return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
	# Memory gap (JS - WASM) positive => JS consumes more
	df['heap_gap_mb'] = df['abs_js_heap_mb'] - df['abs_wasm_heap_mb']
	df['rss_gap_mb'] = df['abs_js_rss_mb'] - df['abs_wasm_rss_mb']
	df['external_gap_mb'] = df['abs_js_external_mb'] - df['abs_wasm_external_mb']
	# Algorithm type classification (for grouping in charts)
	math_algos = {'Matrix Multiplication', 'FFT (Fast Fourier Transform)', 'Gradient Descent', 'Numeric Integration'}
	df['algo_type'] = df['algorithm'].apply(lambda a: 'Math' if a in math_algos else 'String')
	# Efficiency score: higher is better for WASM, incorporate speed and memory
	# Avoid division by zero and NaN
	def eff(row):
		sp = row.get('speedup', math.nan)
		w_heap = row.get('abs_wasm_heap_mb', math.nan)
		w_rss = row.get('abs_wasm_rss_mb', math.nan)
		mem = np.nanmean([w_heap, w_rss])
		if math.isnan(sp) or sp <= 0:
			return math.nan
		if math.isnan(mem) or mem <= 0:
			mem = 1e-6
		return float(sp / mem)
	df['wasm_memory_efficiency'] = df.apply(eff, axis=1)
	return df


def plot_stacked_memory(df: pd.DataFrame, outdir: str) -> None:
	# Stacked bars per algorithm-size for JS vs WASM (heap + rss + external)
	long = []
	for _idx, row in df.iterrows():
		label = f"{row['algorithm']} ({row['size']})"
		long.append({'label': label, 'impl': 'JS', 'type': 'Heap', 'mb': row['abs_js_heap_mb']})
		long.append({'label': label, 'impl': 'JS', 'type': 'RSS', 'mb': row['abs_js_rss_mb']})
		long.append({'label': label, 'impl': 'JS', 'type': 'External', 'mb': row['abs_js_external_mb']})
		long.append({'label': label, 'impl': 'WASM', 'type': 'Heap', 'mb': row['abs_wasm_heap_mb']})
		long.append({'label': label, 'impl': 'WASM', 'type': 'RSS', 'mb': row['abs_wasm_rss_mb']})
		long.append({'label': label, 'impl': 'WASM', 'type': 'External', 'mb': row['abs_wasm_external_mb']})
	long = pd.DataFrame(long)
	# Drop rows that are all NaN for both impls
	valid_labels = []
	for lab, sub in long.groupby('label'):
		vals = sub['mb'].dropna().values
		if vals.size > 0 and np.any(np.asarray(vals) != 0):
			valid_labels.append(lab)
	long = long[long['label'].isin(valid_labels)]
	if long.empty:
		return
	plt.figure(figsize=(16, 8))
	ax = plt.gca()
	for impl, x_offset in [('JS', -0.2), ('WASM', 0.2)]:
		subset = long[long['impl'] == impl]
		# pivot to wide to stack types
		piv = subset.pivot_table(index='label', columns='type', values='mb', aggfunc='first').fillna(0.0)
		labels = list(piv.index)
		x = np.arange(len(labels)) + x_offset
		bottom = np.zeros(len(labels))
		colors = {'Heap': '#4C78A8', 'RSS': '#F58518', 'External': '#72B7B2'}
		for t in ['Heap', 'RSS', 'External']:
			vals = piv[t].values if t in piv.columns else np.zeros(len(labels))
			ax.bar(x, vals, bottom=bottom, width=0.35, color=colors[t], edgecolor='black', alpha=0.9, label=f"{impl} {t}" if impl == 'JS' else None)
			bottom += vals
	ax.set_xticks(np.arange(len(labels)))
	ax.set_xticklabels(labels, rotation=40, ha='right')
	ax.set_ylabel('Median |delta| (MB)')
	ax.set_title('Stacked Memory Breakdown: JS vs WASM (Heap+RSS+External)')
	ax.legend(ncol=3, fontsize=9)
	plt.tight_layout()
	out = os.path.join(outdir, 'memory_stacked_breakdown.png')
	plt.savefig(out, dpi=150)
	plt.close()


def plot_speedup_vs_memory(df: pd.DataFrame, outdir: str) -> None:
	# Scatter: speedup vs memory gap (positive gap => JS uses more)
	plt.figure(figsize=(12, 8))
	ax = plt.gca()
	# Use heap gap as main; size as marker shape, type by algorithm category
	math_algos = {'Matrix Multiplication', 'FFT (Fast Fourier Transform)', 'Gradient Descent', 'Numeric Integration'}
	for _idx, row in df.iterrows():
		algo = row['algorithm']
		cat = 'Math' if algo in math_algos else 'String'
		marker = {'small': 'o', 'medium': 's', 'large': '^'}.get(str(row['size']), 'o')
		ax.scatter(row['heap_gap_mb'], row['speedup'], c=('#2E8B57' if cat=='Math' else '#CD5C5C'), marker=marker, s=90, edgecolor='black', alpha=0.85)
	ax.axvline(0.0, color='gray', linestyle='--', linewidth=1)
	ax.axhline(1.0, color='red', linestyle='--', linewidth=1)
	ax.set_xlabel('Heap gap (JS - WASM) MB (positive: JS uses more)')
	ax.set_ylabel('Speedup (JS / WASM)')
	ax.set_title('Speedup vs Memory Gap (Heap)')
	plt.tight_layout()
	out = os.path.join(outdir, 'speedup_vs_heap_gap.png')
	plt.savefig(out, dpi=150)
	plt.close()


def plot_ecdf_memory(df: pd.DataFrame, outdir: str) -> None:
	# ECDF (aggregate) with optimal reference line
	def ecdf(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
		arr = np.sort(arr)
		n = arr.size
		if n == 0:
			return np.array([]), np.array([])
		y = np.arange(1, n + 1) / n
		return arr, y
	js = df['abs_js_heap_mb'].dropna().values
	wasm = df['abs_wasm_heap_mb'].dropna().values
	x1, y1 = ecdf(js)
	x2, y2 = ecdf(wasm)
	if x1.size == 0 and x2.size == 0:
		return
	plt.figure(figsize=(12, 7))
	if x1.size:
		plt.step(x1, y1, where='post', label='JS Heap |Δ| (MB)', color='#4472C4')
	if x2.size:
		plt.step(x2, y2, where='post', label='WASM Heap |Δ| (MB)', color='#E46C0A')
	# Optimal reference: zero memory change (vertical line at 0 MB)
	plt.axvline(0.0, color='green', linestyle='--', linewidth=2, label='Ótimo (0 MB)')
	plt.xlabel('Absolute heap delta (MB)')
	plt.ylabel('ECDF')
	plt.title('Memory ECDF: JS vs WASM (Heap)')
	plt.grid(alpha=0.3)
	plt.legend()
	plt.tight_layout()
	out = os.path.join(outdir, 'memory_ecdf_heap.png')
	plt.savefig(out, dpi=150)
	plt.close()

	# Variant A: by size (line style per impl, color per size)
	if 'size' in df.columns:
		plt.figure(figsize=(12, 7))
		colors = {'small': '#1f77b4', 'medium': '#ff7f0e', 'large': '#2ca02c'}
		for size in [s for s in ['small', 'medium', 'large'] if s in set(df['size'].astype(str))]:
			for impl, linestyle in [('JS', ':'), ('WASM', '-')]:
				col = f"abs_{impl.lower()}_heap_mb"
				vals = df[df['size'].astype(str) == size][col].dropna().values
				x, y = ecdf(vals)
				if x.size:
					plt.step(x, y, where='post', label=f"{impl} {size}", color=colors[size], linestyle=linestyle)
		plt.axvline(0.0, color='green', linestyle='--', linewidth=2, label='Ótimo (0 MB)')
		plt.xlabel('Absolute heap delta (MB)')
		plt.ylabel('ECDF')
		plt.title('Memory ECDF (Heap) por Tamanho')
		plt.grid(alpha=0.3)
		plt.legend(ncol=2)
		plt.tight_layout()
		out2 = os.path.join(outdir, 'memory_ecdf_heap_by_size.png')
		plt.savefig(out2, dpi=150)
		plt.close()

	# Variant B: by algorithm type (Math vs String)
	if 'algo_type' in df.columns:
		plt.figure(figsize=(12, 7))
		colors = {'Math': '#2E8B57', 'String': '#CD5C5C'}
		for g in ['Math', 'String']:
			for impl, linestyle in [('JS', ':'), ('WASM', '-')]:
				col = f"abs_{impl.lower()}_heap_mb"
				vals = df[df['algo_type'] == g][col].dropna().values
				x, y = ecdf(vals)
				if x.size:
					plt.step(x, y, where='post', label=f"{impl} {g}", color=colors[g], linestyle=linestyle)
		plt.axvline(0.0, color='green', linestyle='--', linewidth=2, label='Ótimo (0 MB)')
		plt.xlabel('Absolute heap delta (MB)')
		plt.ylabel('ECDF')
		plt.title('Memory ECDF (Heap) por Tipo de Algoritmo')
		plt.grid(alpha=0.3)
		plt.legend(ncol=2)
		plt.tight_layout()
		out3 = os.path.join(outdir, 'memory_ecdf_heap_by_type.png')
		plt.savefig(out3, dpi=150)
		plt.close()


def plot_heatmap_memory(df: pd.DataFrame, outdir: str) -> None:
	# Heatmap: algorithms (rows) vs sizes (cols) of WASM memory efficiency
	piv = df.pivot_table(index='algorithm', columns='size', values='wasm_memory_efficiency', aggfunc='median')
	if piv.empty:
		return
	plt.figure(figsize=(10, max(4, 0.5 * len(piv.index))))
	sns.heatmap(piv, annot=True, fmt='.2f', cmap='YlGnBu', linewidths=0.5, linecolor='white')
	plt.title('WASM Memory Efficiency Score (higher is better)')
	plt.xlabel('Size')
	plt.ylabel('Algorithm')
	plt.tight_layout()
	out = os.path.join(outdir, 'wasm_memory_efficiency_heatmap.png')
	plt.savefig(out, dpi=150)
	plt.close()


def plot_readme_chart(df: pd.DataFrame, outdir: str) -> None:
	# Simple, public-friendly: Which side wins memory more often?
	wins = []
	for _idx, row in df.iterrows():
		js_total = np.nansum([row['abs_js_heap_mb'], row['abs_js_rss_mb'], row['abs_js_external_mb']])
		w_total = np.nansum([row['abs_wasm_heap_mb'], row['abs_wasm_rss_mb'], row['abs_wasm_external_mb']])
		if np.isnan(js_total) or np.isnan(w_total):
			continue
		wins.append('WASM' if w_total < js_total else 'JS')
	if not wins:
		return
	counts = pd.Series(wins).value_counts()
	plt.figure(figsize=(6, 6))
	plt.pie(counts.values, labels=counts.index, autopct='%1.0f%%', startangle=90, colors=['#E46C0A', '#4472C4'])
	plt.title('Who uses less memory more often?')
	plt.tight_layout()
	out = os.path.join(outdir, 'who_uses_less_memory_pie.png')
	plt.savefig(out, dpi=150)
	plt.close()


def main():
	parser = argparse.ArgumentParser(description='Extra memory-focused analysis and charts for JS vs WASM benchmarks.')
	parser.add_argument('--results-dir', default=os.path.join(os.path.dirname(__file__), '..', 'results2'), help='Path to results directory')
	parser.add_argument('--out-dir', default=None, help='Output directory for analysis artifacts')
	parser.add_argument('--no-iqr', action='store_true', help='Disable IQR outlier filtering')
	args = parser.parse_args()

	results_dir = os.path.abspath(args.results_dir)
	out_dir = args.out_dir or os.path.join(results_dir, 'analysis')
	os.makedirs(out_dir, exist_ok=True)

	data = load_results(results_dir)
	df = build_dataframe(data, apply_iqr=(not args.no_iqr))
	if df.empty:
		print('[ERROR] No valid results found in:', results_dir)
		return

	df = add_derived_columns(df)
	# Save
	df.to_csv(os.path.join(out_dir, 'summary_memory_plus.csv'), index=False)

	sns.set_theme(style='whitegrid')
	plot_stacked_memory(df, out_dir)
	plot_speedup_vs_memory(df, out_dir)
	plot_ecdf_memory(df, out_dir)
	plot_heatmap_memory(df, out_dir)
	plot_readme_chart(df, out_dir)

	print('Memory-plus charts saved to:', out_dir)


if __name__ == '__main__':
	main()


