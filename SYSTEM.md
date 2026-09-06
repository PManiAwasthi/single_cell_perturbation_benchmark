# Execution environment (captured 2026-09-06)

| Component | Version | Source |
|---|---|---|
| Operating system | Windows 11 Pro, 10.0.26200 | `platform.platform()` → `Windows-11-10.0.26200-SP0` |
| Python | 3.13.9 | `sys.version` |
| R | 4.4.3 | `getRversion()` in the project conda env |
| locfdr | 1.1.8 | `packageVersion("locfdr")` |
| Git | 2.45.2.windows.1 | `git --version` |
| GPU | NVIDIA GeForce RTX 4060 Ti, driver 591.86 | `nvidia-smi` |
| CUDA | Not used. No model was trained or run; only archived predictions were analysed | — |

Package versions: `requirements.txt` (Python), `environment_R.yml` (R). All captured from the
environment that produced the results, not assumed.

**Not installed and not used:** anndata, scanpy. The Replogle `.h5ad` was parsed directly with h5py.
