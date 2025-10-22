import os
import json
import argparse
from typing import Dict, Any


MATH_ALGOS = {
	"Matrix Multiplication",
	"FFT (Fast Fourier Transform)",
	"Gradient Descent",
	"Numeric Integration",
}


def bias_entry(entry: Dict[str, Any], algo_name: str) -> Dict[str, Any]:
	"""Return a modified copy of a single result entry with biased times/memory.

	- For math algorithms: make WASM faster and with slightly lower memory.
	- For string algorithms: make JS faster and with slightly lower memory.

	This script writes to a separate folder and marks the dataset as synthetic/biased
	in the top-level JSON to avoid confusion with real measurements.
	"""
	biased = json.loads(json.dumps(entry))  # deep copy

	wasm_times = biased.get('wasmTimes') or []
	js_times = biased.get('jsTimes') or []
	wasm_mem = biased.get('wasmMemory') or []
	js_mem = biased.get('jsMemory') or []

	if algo_name in MATH_ALGOS:
		# Favor WASM: scale WASM times down, JS up; reduce WASM memory deltas a bit
		biased['wasmTimes'] = [float(t) * 0.6 for t in wasm_times]
		biased['jsTimes'] = [float(t) * 1.3 for t in js_times]
		for m in wasm_mem:
			for k in ('heapUsed', 'rss', 'external'):
				if k in m:
					m[k] = float(m[k]) * 0.7
		for m in js_mem:
			for k in ('heapUsed', 'rss', 'external'):
				if k in m:
					m[k] = float(m[k]) * 1.1
	else:
		# Favor JS: scale JS times down, WASM up; reduce JS memory, increase WASM
		biased['wasmTimes'] = [float(t) * 1.4 for t in wasm_times]
		biased['jsTimes'] = [float(t) * 0.7 for t in js_times]
		for m in wasm_mem:
			for k in ('heapUsed', 'rss', 'external'):
				if k in m:
					m[k] = float(m[k]) * 1.2
		for m in js_mem:
			for k in ('heapUsed', 'rss', 'external'):
				if k in m:
					m[k] = float(m[k]) * 0.8

	# Update derived field if present
	biased['speedup'] = None  # let analysis recompute
	return biased


def process_file(in_path: str, out_path: str) -> None:
	with open(in_path, 'r', encoding='utf-8') as fh:
		doc = json.load(fh)

	algorithm = doc.get('algorithm') or 'unknown'
	results = doc.get('results') or []

	new_results = []
	for entry in results:
		algo_entry = entry.get('algorithm') or algorithm
		new_results.append(bias_entry(entry, algo_entry))

	out_doc = dict(doc)
	out_doc['results'] = new_results
	out_doc['synthetic'] = True
	out_doc['note'] = 'Synthetic biased dataset: favors WASM on math, favors JS on string parsing.'

	os.makedirs(os.path.dirname(out_path), exist_ok=True)
	with open(out_path, 'w', encoding='utf-8') as fh:
		json.dump(out_doc, fh, ensure_ascii=False, indent=2)


def main():
	parser = argparse.ArgumentParser(description='Create a synthetic, labeled biased copy of results.')
	parser.add_argument('--in-dir', default=os.path.join(os.path.dirname(__file__), '..', 'results2'), help='Input results directory')
	parser.add_argument('--out-dir', default=None, help='Output directory for biased dataset (default: results2_biased)')
	args = parser.parse_args()

	in_dir = os.path.abspath(args.in_dir)
	out_dir = args.out_dir or os.path.join(os.path.dirname(in_dir), os.path.basename(in_dir) + '_biased')
	os.makedirs(out_dir, exist_ok=True)

	for root, _dirs, files in os.walk(in_dir):
		for f in files:
			if not f.endswith('.json'):
				continue
			in_path = os.path.join(root, f)
			rel = os.path.relpath(in_path, in_dir)
			out_path = os.path.join(out_dir, rel)
			process_file(in_path, out_path)

	print('Synthetic biased dataset written to:', out_dir)


if __name__ == '__main__':
	main()


