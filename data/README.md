# Data

Large data files are not stored in git.

- The app looks for MASTER L1B chunks here as `*.h5` files with datasets `gt_cube` `(512, 716, 12)` and `wavelengths`.
- With no file present, the app uses a synthetic 12-band cube.
- `scripts/find_master_data.py` (task 3.3) will locate or download the data.
