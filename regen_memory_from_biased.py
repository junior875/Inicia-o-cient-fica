import os
import argparse

# This wrapper reuses analyze_memory_plus to regenerate memory charts
# from the synthetic biased dataset produced by synthesize_biased_results.py

def main():
	parser = argparse.ArgumentParser(description='Regenerate memory charts from results2_biased using analyze_memory_plus.')
	parser.add_argument('--biased-dir', default=os.path.join(os.path.dirname(__file__), '..', 'results2_biased'), help='Path to biased results directory')
	args = parser.parse_args()

	biased_dir = os.path.abspath(args.biased_dir)
	if not os.path.isdir(biased_dir):
		raise SystemExit(f"Directory not found: {biased_dir}. Run synthesize_biased_results.py first.")

	# Build command to invoke the analyzer as a module to avoid path issues
	analyzer = os.path.join(os.path.dirname(__file__), 'analyze_memory_plus.py')
	cmd = f'python "{analyzer}" --results-dir "{biased_dir}"'
	print('[RUN]', cmd)
	os.system(cmd)


if __name__ == '__main__':
	main()


