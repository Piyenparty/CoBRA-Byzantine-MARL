"""Read-only dependency and source checks. Does not start training or nodes."""
import ast
import hashlib
import importlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
results = {"python": sys.version, "imports": {}, "syntax_errors": [],
           "source_sha256": {}}
for name in ("torch", "numpy", "scipy", "sacred", "yaml", "pygame",
             "sklearn.cluster", "smac.env", "pandas", "matplotlib"):
    try:
        module = importlib.import_module(name)
        results["imports"][name] = {"ok": True, "version": getattr(module, "__version__", None)}
        if name == "sklearn.cluster":
            results["imports"][name]["HDBSCAN"] = hasattr(module, "HDBSCAN")
    except Exception as exc:
        results["imports"][name] = {"ok": False, "error": str(exc)}

for directory in ("pymarl2_BC", "biscotti"):
    for path in sorted((ROOT / directory).rglob("*")):
        if path.is_file() and path.suffix in (".py", ".go", ".yaml", ".sh"):
            relative = str(path.relative_to(ROOT))
            results["source_sha256"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.suffix == ".py":
                try:
                    ast.parse(path.read_text(encoding="utf-8-sig"), filename=relative)
                except (SyntaxError, UnicodeError) as exc:
                    results["syntax_errors"].append({"file": relative, "error": str(exc)})
print(json.dumps(results, ensure_ascii=False, indent=2))
