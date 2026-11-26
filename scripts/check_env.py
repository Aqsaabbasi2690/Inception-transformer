"""Check that the environment matches the paper's setup."""
import sys
import torch
import transformers
import numpy, scipy, pandas, sklearn

print(f"Python        : {sys.version.split()[0]}")
print(f"torch         : {torch.__version__}")
print(f"transformers  : {transformers.__version__}")
print(f"numpy/scipy   : {numpy.__version__} / {scipy.__version__}")
print(f"pandas/sklearn: {pandas.__version__} / {sklearn.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

problems = []
if "PyPy" in sys.version:
    problems.append("Running on PyPy; use CPython 3.11.")
if transformers.__version__ != "4.48.3":
    problems.append(f"transformers is {transformers.__version__}, paper uses 4.48.3.")
if not torch.cuda.is_available():
    problems.append("No CUDA GPU visible to PyTorch.")
else:
    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / 1024**3
    print(f"GPU           : {props.name} ({gb:.1f} GB)")
    if gb < 15:
        problems.append("GPU has less than 16 GB; the paper needs at least 16 GB.")

if problems:
    print("\nPROBLEMS:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print("\nEnvironment OK.")
