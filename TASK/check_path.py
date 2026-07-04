import os
import sys
import importlib

# ensure the 'code' folder is on the path so that we can import modules inside it
code_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code')
if code_dir not in sys.path:
    sys.path.insert(0, code_dir)

module_name = 'dashboard'
try:
    dashboard = importlib.import_module(module_name)
except ModuleNotFoundError as exc:
    raise ImportError(f"failed to import '{module_name}' from {code_dir}: {exc}")

print('located', dashboard._find_data_file())
