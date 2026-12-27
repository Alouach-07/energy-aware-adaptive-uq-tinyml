$ErrorActionPreference = 'Stop'
python serial_benchmark.py --port COM6 --inputs host_inputs_V8_FULL.csv --cap 64 --limit 0 --repeats 3 --output arduino_V8_FULL_B64.csv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python serial_benchmark.py --port COM6 --inputs host_inputs_V8_FULL.csv --cap 128 --limit 0 --repeats 3 --output arduino_V8_FULL_B128.csv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python serial_benchmark.py --port COM6 --inputs host_inputs_V8_FULL.csv --cap 256 --limit 0 --repeats 3 --output arduino_V8_FULL_B256.csv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
