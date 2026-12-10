"""Create a local Git commit of project sources only. No remote or global config."""
from pathlib import Path
from dulwich import porcelain

root = Path(__file__).resolve().parents[1]
if not (root / ".git").exists():
    porcelain.init(str(root))
paths = [p for d in ["opd", "scripts", "tests", "configs"] for p in (root / d).rglob("*")
         if p.is_file() and "__pycache__" not in p.parts]
paths += [root / n for n in [".gitignore", "AGENTS.md", "README.md", "requirements.txt"] if (root / n).exists()]
porcelain.add(str(root), paths=[str(p.relative_to(root)) for p in paths])
print(porcelain.commit(str(root), message=b"Record reproducible Phase 1 source snapshot",
                       author=b"OPD experiments <opd@localhost>", committer=b"OPD experiments <opd@localhost>").decode())
