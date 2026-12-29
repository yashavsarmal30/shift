# Local development environment

P00-T01 baseline, captured on 2026-12-29 at approximately 23:30 +05:30. Commands ran in PowerShell at the repository root. Available memory, storage and endpoint responses describe this observation only.

## Host

| PowerShell command | Observation |
| --- | --- |
| `Get-CimInstance Win32_OperatingSystem` | Windows 11 Home Single Language, x64, 10.0.26200. Total visible RAM 16,505,636 KiB, free RAM 1,884,884 KiB. |
| `Get-CimInstance Win32_Processor` | Intel Core i5-1135G7, 4 cores, 8 logical processors. |
| `Get-PSDrive -Name C` | Workspace drive had 17,341,476,864 bytes free, 473,565,102,080 bytes used. |
| `Get-CimInstance Win32_VideoController` | Intel Iris Xe and NVIDIA GeForce MX350. |
| `nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv` | MX350, driver 582.78, 2048 MiB total, 1965 MiB free. Exit 0. |

Inventory queried devices without starting training. CUDA framework support, GPU training, and upstream experiment feasibility remain untested.

## Workspace and toolchain

| Command | Observation |
| --- | --- |
| `git status --short --branch` | No commits yet on main. Initial untracked entries were .gitignore, LICENSE, README.md, few-shot/, general-knowledge/, instructions/ and requirements.txt. |
| `git ls-files` and `git remote` | Both empty. |
| `$PSVersionTable.PSVersion.ToString()`, `git --version`, `uv --version`, `docker --version` | PowerShell 7.7.0, Git 2.49.0.windows.1, uv 0.11.14, Docker CLI 29.7.2. Docker engine availability untested. |
| `py -0p`, `py --version`, `py -3.11 --version` | Default Python 3.14.8. Launcher also listed Astral CPython 3.12.14. The 3.11 lookup exited 1. |
| `Get-Command py,python,uv,pip,git,ruff,pytest,nvidia-smi,cmake,nvcc,docker -ErrorAction SilentlyContinue` | PATH mixed WindowsApps python, Python310 pip and Python38 pytest/uv. No PATH entry returned for ruff or nvcc. |

The independent Python runtime probe ran offline and exited 0.

```powershell
uv run --no-project --offline --python 3.12 python -c "import sys, sysconfig, importlib.util as u; print(sys.version, sysconfig.get_platform()); print({p: bool(u.find_spec(p)) for p in ['pip', 'setuptools','wheel','pytest','ruff','torch','transformers','peft']})"
```

It reported CPython 3.12.14, win-amd64. pip was importable. setuptools, wheel, pytest, ruff, torch, transformers and peft were absent from that interpreter. The upstream requirements.txt pins a separate research stack.

## Baseline discovery

```powershell
rg --files --hidden -g "!.git/**" -g "test_*.py" -g "*_test.py" -g "conftest.py" -g "pyproject.toml" -g "AGENTS.md"
uv run --no-project --offline --python 3.12 python -m unittest discover -v
```

The file search returned only instructions/AGENTS.md (exit 0). Unittest recursively imported few-shot.utils and failed to load few-shot/utils/np_cache.py because numpy was absent (exit 1, one loader error). No Shift tests existed at baseline. Future package checks can target their own tests directory and report upstream research checks separately.

## Public-network probes

Each of the following public GETs completed with HTTP 200 on this host. These checks transferred no workspace data and exercised only the listed endpoints, without credentials.

```powershell
curl.exe -sS -L --max-time 12 -o NUL -w "%{http_code}" https://pypi.org/simple/pytest/
curl.exe -sS -L --max-time 12 -o NUL -w "%{http_code}" https://huggingface.co/api/models/sshleifer/tiny-gpt2
curl.exe -sS -L --max-time 12 -o NUL -w "%{http_code}" https://arxiv.org/abs/2506.10943
curl.exe -sS -L --max-time 12 -o NUL -w "%{http_code}" https://github.com/Continual-Intelligence/SEAL
```
