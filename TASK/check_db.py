import os, sys
# mimic check_path logic
code_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code')
if code_dir not in sys.path:
    sys.path.insert(0, code_dir)

import dashboard as db
print('_find_data_file returns', db._find_data_file())
print('rows', len(db.load_data()))
