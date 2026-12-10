from pathlib import Path
from dulwich import porcelain
from dulwich.repo import Repo

root=Path(__file__).resolve().parent
if not (root/".git").exists():
    porcelain.init(str(root))
files=[p.name for p in root.iterdir() if p.is_file() and (p.suffix in {".py",".yaml",".md"} or p.name==".gitignore")]
porcelain.add(str(root),paths=[str(root/n) for n in files])
status=porcelain.status(str(root),untracked_files="no")
if any(status.staged.values()):
    print(porcelain.commit(str(root),message=b"Record Phase 2 sources and protocol",author=b"OPD research <opd@localhost>",committer=b"OPD research <opd@localhost>").decode())
else:
    print(Repo(str(root)).head().decode())
