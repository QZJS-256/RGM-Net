#!/usr/bin/env python3
from pathlib import Path
import ast
import py_compile
import sys

root = Path(__file__).resolve().parent
files = {
    "main": root / "SefMIC_main_for_DHMC_Kidney_GMVAE_ablation.py",
    "model": root / "SefMIC_model_modules_GMVAE2_ablation.py",
    "training": root / "training_testing_for_SefMIC_GMVAE.py",
}

for name, path in files.items():
    py_compile.compile(str(path), doraise=True)
    print("[OK] syntax:", path.name)

main_text = files["main"].read_text(encoding="utf-8")
if "import SefMIC_model_modules_GMVAE2_ablation as _ablation_model_module" not in main_text:
    raise SystemExit("[FAIL] main program does not import the local ablation model")
if "from Models.SefMIC_model_modules_GMVAE2 import" in main_text:
    raise SystemExit("[FAIL] main program still imports the original non-ablation model")

tree = ast.parse(files["model"].read_text(encoding="utf-8"))
head = None
for node in tree.body:
    if isinstance(node, ast.ClassDef) and node.name == "SefMIC_Head_Parallel_GMVAE":
        head = node
if head is None:
    raise SystemExit("[FAIL] SefMIC_Head_Parallel_GMVAE not found")

init = next(
    (n for n in head.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"),
    None,
)
if init is None:
    raise SystemExit("[FAIL] Head __init__ not found")

args = {arg.arg for arg in init.args.args}
required = {"use_soft_assignment", "use_psl"}
missing = required - args
if missing:
    raise SystemExit("[FAIL] missing Head arguments: {}".format(sorted(missing)))

model_text = files["model"].read_text(encoding="utf-8")
checks = {
    "PSL switch": "if self.use_psl:",
    "soft-assignment switch": "if self.use_soft_assignment:",
    "hard assignment": "hard_idx = torch.argmax(prob, dim=1)",
}
for label, token in checks.items():
    if token not in model_text:
        raise SystemExit("[FAIL] missing {} implementation".format(label))
    print("[OK]", label)

print("[OK] Ablation file interfaces are consistent.")
