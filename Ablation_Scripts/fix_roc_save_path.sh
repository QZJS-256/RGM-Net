#!/usr/bin/env bash
set -Eeuo pipefail

# 修复：
#   SefMIC_main_for_DHMC_Kidney_GMVAE_ablation.py:
#       error: unrecognized arguments: --roc_save_path ...
#
# 默认工程结构：
#   /data/user/SefMIC_Public2/Ablation_Scripts/
#       python/SefMIC_main_for_DHMC_Kidney_GMVAE_ablation.py
#       python/training_testing_for_SefMIC_GMVAE.py
#       wo_soft_assignment/02_test.sh
#       wo_psl/02_test.sh

ABLATION_ROOT="${ABLATION_ROOT:-/data/user/SefMIC_Public2/Ablation_Scripts}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/miniconda3/envs/user/bin/python}"

MAIN_SCRIPT="${ABLATION_ROOT}/python/SefMIC_main_for_DHMC_Kidney_GMVAE_ablation.py"
TRAIN_TEST_MODULE="${ABLATION_ROOT}/python/training_testing_for_SefMIC_GMVAE.py"
TEST_SCRIPTS=(
  "${ABLATION_ROOT}/wo_soft_assignment/02_test.sh"
  "${ABLATION_ROOT}/wo_psl/02_test.sh"
)

STAMP="$(date +%Y%m%d_%H%M%S)"

for file in "${MAIN_SCRIPT}" "${TRAIN_TEST_MODULE}" "${TEST_SCRIPTS[@]}"; do
    if [[ ! -f "${file}" ]]; then
        echo "[ERROR] File not found: ${file}" >&2
        exit 1
    fi
done

echo "============================================================"
echo "Fix ROC argument and output path"
echo "Root: ${ABLATION_ROOT}"
echo "============================================================"

cp "${MAIN_SCRIPT}" "${MAIN_SCRIPT}.bak_${STAMP}"
cp "${TRAIN_TEST_MODULE}" "${TRAIN_TEST_MODULE}.bak_${STAMP}"
for file in "${TEST_SCRIPTS[@]}"; do
    cp "${file}" "${file}.bak_${STAMP}"
done

"${PYTHON_BIN}" - "${MAIN_SCRIPT}" "${TRAIN_TEST_MODULE}" "${TEST_SCRIPTS[@]}" <<'PY'
from pathlib import Path
import re
import sys

main_path = Path(sys.argv[1])
module_path = Path(sys.argv[2])
test_paths = [Path(x) for x in sys.argv[3:]]

# ------------------------------------------------------------------
# 1. Main program: define --roc_save_path and pass it to test function
# ------------------------------------------------------------------
text = main_path.read_text(encoding="utf-8")

if "--roc_save_path" not in text:
    # This branch is unlikely because references may already exist later.
    pass

# Check specifically whether argparse defines it.
arg_defined = re.search(
    r"add_argument\(\s*['\"]--roc_save_path['\"]",
    text
)

if not arg_defined:
    anchor_patterns = [
        r"(?m)^(\s*paras\.add_argument\(\s*['\"]--results_root['\"].*?\)\s*)$",
        r"(?m)^(\s*paras\.add_argument\(\s*['\"]--dataset_name['\"].*?\)\s*)$",
        r"(?m)^(\s*paras\.add_argument\(\s*['\"]--model_name['\"].*?\)\s*)$",
    ]

    inserted = False
    for pattern in anchor_patterns:
        match = re.search(pattern, text)
        if match:
            indent = re.match(r"\s*", match.group(1)).group(0)
            addition = (
                "\n"
                f"{indent}paras.add_argument(\n"
                f"{indent}    '--roc_save_path', type=str, default=None,\n"
                f"{indent}    help='CSV path used to save ROC curve points during test.'\n"
                f"{indent})"
            )
            text = text[:match.end()] + addition + text[match.end():]
            inserted = True
            break

    if not inserted:
        raise SystemExit(
            "[ERROR] Could not find a suitable argparse insertion point "
            "in the main program."
        )

# Add roc_save_path to the DataParallel testing call.
# The non-parallel branch may already contain the same text, so inspect the
# specific call that contains save_visual_results instead of checking globally.
pattern = (
    r"(?m)^(\s*)(save_visual_results\s*=\s*args\.save_visual_results\s*,)"
)
match = re.search(pattern, text)
if not match:
    raise SystemExit(
        "[ERROR] Could not find the parallel testing call's "
        "save_visual_results argument."
    )

context_start = max(0, match.start() - 500)
context = text[context_start:match.start()]
if "roc_save_path=args.roc_save_path" not in context:
    indent = match.group(1)
    replacement = (
        f"{indent}roc_save_path=args.roc_save_path,\n"
        f"{indent}{match.group(2)}"
    )
    text = text[:match.start()] + replacement + text[match.end():]

main_path.write_text(text, encoding="utf-8")
print(f"[OK] Patched main program: {main_path}")

# ------------------------------------------------------------------
# 2. Testing module: create ROC parent directory before to_csv
# ------------------------------------------------------------------
module_text = module_path.read_text(encoding="utf-8")

old_block_pattern = re.compile(
    r"(?m)^(\s*)if roc_save_path is not None:\s*\n"
    r"\1\s+roc_pd\.to_csv\(roc_save_path,\s*index=False\)"
)

match = old_block_pattern.search(module_text)
if match and "os.makedirs(roc_dir, exist_ok=True)" not in module_text:
    indent = match.group(1)
    new_block = (
        f"{indent}if roc_save_path is not None:\n"
        f"{indent}    roc_dir = os.path.dirname(os.path.abspath(roc_save_path))\n"
        f"{indent}    os.makedirs(roc_dir, exist_ok=True)\n"
        f"{indent}    roc_pd.to_csv(roc_save_path, index=False)\n"
        f"{indent}    print('[ROC] Saved ROC curve to: {{}}'.format(roc_save_path))"
    )
    module_text = (
        module_text[:match.start()] + new_block + module_text[match.end():]
    )
elif "os.makedirs(roc_dir, exist_ok=True)" in module_text:
    print("[SKIP] ROC parent-directory creation already exists.")
else:
    raise SystemExit(
        "[ERROR] Could not find the active ROC CSV-saving block "
        "in training_testing_for_SefMIC_GMVAE.py."
    )

module_path.write_text(module_text, encoding="utf-8")
print(f"[OK] Patched testing module: {module_path}")

# ------------------------------------------------------------------
# 3. Shell test scripts: ensure Predictions directory exists
# ------------------------------------------------------------------
for path in test_paths:
    shell_text = path.read_text(encoding="utf-8")

    if 'mkdir -p "$(dirname "${ROC_FILE}")"' not in shell_text:
        marker = 'ROC_FILE="${RESULT_ROOT}/Predictions/roc_${RUN_ID}.csv"'
        if marker not in shell_text:
            raise SystemExit(f"[ERROR] ROC_FILE line not found in {path}")
        shell_text = shell_text.replace(
            marker,
            marker + '\nmkdir -p "$(dirname "${ROC_FILE}")"',
            1
        )

    path.write_text(shell_text, encoding="utf-8")
    print(f"[OK] Patched test script: {path}")
PY

echo
echo "Running syntax checks..."
"${PYTHON_BIN}" -m py_compile "${MAIN_SCRIPT}" "${TRAIN_TEST_MODULE}"
for file in "${TEST_SCRIPTS[@]}"; do
    bash -n "${file}"
done

echo
echo "Verifying the patch..."
grep -n -- "--roc_save_path" "${MAIN_SCRIPT}"
grep -n -- "roc_save_path=args.roc_save_path" "${MAIN_SCRIPT}"
grep -n -- "Saved ROC curve" "${TRAIN_TEST_MODULE}"
for file in "${TEST_SCRIPTS[@]}"; do
    grep -n -- 'mkdir -p "$(dirname "${ROC_FILE}")"' "${file}"
done

echo
echo "[OK] ROC argument fix completed."
echo "Backups use suffix: .bak_${STAMP}"
echo
echo "Training weights are already available. Do not retrain."
echo "Run only the failed test stage:"
echo
echo "  cd ${ABLATION_ROOT}/wo_soft_assignment"
echo "  bash 02_test.sh"
