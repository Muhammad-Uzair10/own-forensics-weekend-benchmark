# Frozen Colab T4 benchmark bundle

This bundle contains the frozen model checkpoints and benchmark code. It contains no benchmark images or downloaded datasets.

Run from the bundle root after attaching a CUDA T4 runtime:

```bash
pip install -r benchmark_requirements.txt
python weekend_benchmark.py freeze
python make_c2pa_manifest.py --root benchmark_cache/c2pa_public_testfiles
python download_weekend_slices.py --output benchmark_cache --manifest runs/weekend_benchmark_v1/commfor_manifest.csv --communityforensics --commfor-real 1000 --commfor-fake 1000
python assemble_weekend_manifest.py runs/weekend_benchmark_v1/c2pa_manifest.csv runs/weekend_benchmark_v1/commfor_manifest.csv
python weekend_benchmark.py run --manifest runs/weekend_benchmark_v1/benchmark_manifest.csv --device cuda
python run_public_baseline.py --manifest runs/weekend_benchmark_v1/benchmark_manifest.csv --device cuda
python make_benchmark_sheet.py
```

The model and threshold freeze is research-only. No training or threshold tuning is allowed after freeze.
