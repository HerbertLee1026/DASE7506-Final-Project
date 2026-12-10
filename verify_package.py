"""Check archive checksums and optionally compare the independent replay."""
import argparse,csv,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def equal(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=0)
    except (ValueError,TypeError):return False
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--compare',type=Path)
    args=parser.parse_args()
    entries=(ROOT/'SHA256SUMS').read_text().splitlines()
    for line in entries:
        h,n=line.split('  ',1);p=ROOT/n
        if not p.is_file() or sha(p)!=h:raise ValueError('SHA-256 mismatch: '+n)
    print(f'Verified {len(entries)} member SHA-256 digests.')
    if not args.compare:return
    for filename in ['main_table.csv','absolute_scores.csv']:
        with (ROOT/'tables'/filename).open(newline='') as a,(args.compare/filename).open(newline='') as b:
            aa=csv.DictReader(a);bb=csv.DictReader(b); assert aa.fieldnames==bb.fieldnames
            for j,(u,v) in enumerate(zip(aa,bb,strict=True),2):
                assert all(equal(u[k],v[k]) for k in u),(filename,j)
    assert json.loads((ROOT/'tables/replay_receipt.json').read_bytes())==json.loads((args.compare/'replay_receipt.json').read_bytes())
    print('Recomputed tables and receipt match the delivery.')
if __name__=='__main__':main()

