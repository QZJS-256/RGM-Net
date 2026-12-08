#!/usr/bin/env bash
set -Eeuo pipefail

ABLATION_ROOT="${ABLATION_ROOT:-/data/user/SefMIC_Public2/Ablation_Scripts}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/miniconda3/envs/user/bin/python}"
MAIN_SCRIPT="${ABLATION_ROOT}/python/SefMIC_main_for_DHMC_Kidney_GMVAE_ablation.py"

CONFIG_FILES=(
  "${ABLATION_ROOT}/wo_soft_assignment/00_config.sh"
  "${ABLATION_ROOT}/wo_psl/00_config.sh"
)

STAMP="$(date +%Y%m%d_%H%M%S)"

echo "============================================================"
echo "Fix SefMIC ablation GPU IDs"
echo "Root: ${ABLATION_ROOT}"
echo "============================================================"

for cfg in "${CONFIG_FILES[@]}"; do
    if [[ ! -f "${cfg}" ]]; then
        echo "[ERROR] Missing config: ${cfg}" >&2
        exit 1
    fi

    cp "${cfg}" "${cfg}.bak_${STAMP}"

    "${PYTHON_BIN}" - "${cfg}" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")

text, n1 = re.subn(
    r'export\s+CUDA_VISIBLE_DEVICES="\$\{CUDA_VISIBLE_DEVICES:-[^"]*\}"',
    'export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"',
    text,
    count=1,
)
text, n2 = re.subn(
    r'GPU_IDS_STRING="\$\{GPU_IDS_STRING:-[^"]*\}"',
    'GPU_IDS_STRING="${GPU_IDS_STRING:-0 1 2}"',
    text,
    count=1,
)

if n1 == 0:
    raise SystemExit(f"[ERROR] CUDA_VISIBLE_DEVICES line not found in {path}")
if n2 == 0:
    raise SystemExit(f"[ERROR] GPU_IDS_STRING line not found in {path}")

path.write_text(text, encoding="utf-8")
print(f"[OK] Updated GPU config: {path}")
PY
done

if [[ ! -f "${MAIN_SCRIPT}" ]]; then
    echo "[ERROR] Missing Python main script: ${MAIN_SCRIPT}" >&2
    exit 1
fi

cp "${MAIN_SCRIPT}" "${MAIN_SCRIPT}.bak_${STAMP}"

"${PYTHON_BIN}" - "${MAIN_SCRIPT}" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")

# Ensure argparse accepts multiple integer IDs and uses a valid three-GPU default.
patterns = [
    (
        r"paras\.add_argument\(\s*['\"]--parallel_gpu_ids['\"]\s*,\s*type=list\s*,\s*default=\[[^\]]*\]\s*\)",
        "paras.add_argument('--parallel_gpu_ids', nargs='+', type=int, default=[0, 1, 2])",
    ),
    (
        r"paras\.add_argument\(\s*['\"]--parallel_gpu_ids['\"]\s*,\s*nargs=['\"]\+['\"]\s*,\s*type=int\s*,\s*default=\[[^\]]*\]\s*\)",
        "paras.add_argument('--parallel_gpu_ids', nargs='+', type=int, default=[0, 1, 2])",
    ),
]
for pattern, repl in patterns:
    new_text, count = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE)
    if count:
        text = new_text
        break

marker = "# === AUTO GPU-ID VALIDATION (ablation scripts) ==="
if marker not in text:
    match = re.search(r"(?m)^(\s*)args\s*=\s*paras\.parse_args\(\)\s*$", text)
    if not match:
        raise SystemExit("[ERROR] Could not find: args = paras.parse_args()")

    indent = match.group(1)
    lines = [
        "",
        f"{indent}{marker}",
        f"{indent}visible_gpu_count = torch.cuda.device_count()",
        f"{indent}requested_gpu_ids = [int(gid) for gid in args.parallel_gpu_ids]",
        "",
        f"{indent}if visible_gpu_count < 1:",
        f"{indent}    raise RuntimeError(",
        f'{indent}        "No CUDA GPU is visible. Check CUDA_VISIBLE_DEVICES and server allocation."',
        f"{indent}    )",
        "",
        f"{indent}valid_gpu_ids = [",
        f"{indent}    gid for gid in requested_gpu_ids",
        f"{indent}    if 0 <= gid < visible_gpu_count",
        f"{indent}]",
        f"{indent}invalid_gpu_ids = [",
        f"{indent}    gid for gid in requested_gpu_ids",
        f"{indent}    if gid < 0 or gid >= visible_gpu_count",
        f"{indent}]",
        "",
        f"{indent}if not valid_gpu_ids:",
        f"{indent}    raise RuntimeError(",
        f'{indent}        "None of the requested logical GPU IDs are valid. "',
        f'{indent}        f"requested={{requested_gpu_ids}}, visible_count={{visible_gpu_count}}"',
        f"{indent}    )",
        "",
        f"{indent}if invalid_gpu_ids:",
        f"{indent}    print(",
        f'{indent}        "[GPU Warning] Ignoring invalid logical GPU IDs: "',
        f'{indent}        f"{{invalid_gpu_ids}}; visible logical IDs are 0..{{visible_gpu_count - 1}}"',
        f"{indent}    )",
        "",
        f"{indent}args.parallel_gpu_ids = valid_gpu_ids",
        f"{indent}args.gpu_device = valid_gpu_ids[0]",
        f"{indent}print(",
        f'{indent}    "[GPU] CUDA_VISIBLE_DEVICES="',
        f"{indent}    f\"{{os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>')}}, \"",
        f'{indent}    f"visible_count={{visible_gpu_count}}, "',
        f'{indent}    f"DataParallel device_ids={{args.parallel_gpu_ids}}"',
        f"{indent})",
        "",
    ]
    block = "\n".join(lines)
    text = text[:match.end()] + block + text[match.end():]

path.write_text(text, encoding="utf-8")
print(f"[OK] Added defensive GPU-ID validation: {path}")
PY

echo
echo "Checking shell syntax..."
for cfg in "${CONFIG_FILES[@]}"; do
    bash -n "${cfg}"
done

echo "Checking Python syntax..."
"${PYTHON_BIN}" -m py_compile "${MAIN_SCRIPT}"

echo
echo "Current GPU settings:"
for cfg in "${CONFIG_FILES[@]}"; do
    echo "--- ${cfg}"
    grep -nE 'CUDA_VISIBLE_DEVICES|GPU_IDS_STRING' "${cfg}"
done

echo
echo "[OK] GPU-ID fix completed."
echo "Backups use suffix: .bak_${STAMP}"
echo
echo "Next:"
echo "  cd ${ABLATION_ROOT}/wo_soft_assignment"
echo "  bash 05_check_environment.sh"
echo "  bash 06_run_all_nohup.sh"
