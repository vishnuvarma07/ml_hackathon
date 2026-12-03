# Windows verification, December 2, 2026

- C: had 54.8 GiB free and D: had 352.2 GiB free at inspection.
- NVIDIA RTX 3060 Ti, 8192 MiB VRAM, driver 610.88. NVIDIA-SMI reported CUDA UMD 13.3. The PyTorch wheel bundles CUDA 12.6.
- Python 3.12.10 x64 in D:\LungTwin\.venv, Git 2.56.1.windows.1, GitHub CLI 2.106.0.
- pip check passed. CUDA tensor operation returned 14. Two deterministic mixed-precision optimizer steps with the pilot patch and width peaked at 105.3 MiB of PyTorch-allocated VRAM. That excludes memory reserved by the allocator and other processes.
- The smoke test exercises synthetic DICOM-to-HU conversion, earlier-only geometry, rigid registration, full-volume inference, the copy baseline, masked MAE, matched slices and the mock contract.
- TCIA guest metadata access and exact Zenodo joins worked for six T0/T1 patients. The 12-series catalog total is 852,990,694 bytes (0.79 GiB). Real DICOM QC and forecasting measurements are pending.
- GitHub CLI needs interactive authentication. From PowerShell, run:

~~~powershell
& 'C:\Program Files\GitHub CLI\gh.exe' auth login --hostname github.com --git-protocol https --web
Set-Location D:\LungTwin
& 'C:\Program Files\GitHub CLI\gh.exe' repo create LungTwin --private --source . --remote origin --push
~~~

## Exact environment

Output of python -m pip freeze --all:

~~~text
certifi==2026.11.20
charset-normalizer==3.5.3
contourpy==1.4.0
cycler==0.12.1
filelock==4.2.4
fonttools==4.69.1
fsspec==2026.9.0
idna==3.20
Jinja2==3.1.6
kiwisolver==1.5.1
MarkupSafe==3.0.3
matplotlib==3.10.3
mpmath==1.3.0
networkx==3.7
numpy==2.2.6
packaging==26.4
pillow==13.0.0
pip==25.0.1
pydicom==3.0.1
pyparsing==3.3.3
python-dateutil==4.0.0
requests==2.32.5
scipy==1.15.3
setuptools==78.1.0
simpleitk==2.5.2
sympy==1.14.0
torch==2.12.1+cu126
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
~~~
