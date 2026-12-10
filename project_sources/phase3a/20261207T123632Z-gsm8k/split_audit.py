from io3 import *
from itertools import combinations
from collections import Counter
import unicodedata,pyarrow as pa
s=read(D/'splits.json');q={}
for part in ['train','test']:
 d=Path(CFG['dataset'])/part;seq=[]
 for f in read(d/'state.json')['_data_files']:
  with pa.memory_map(str(d/f['filename']),'r') as stream:seq+=pa.ipc.open_stream(stream).read_all()['question'].to_pylist()
 q[part]=[digest(' '.join(unicodedata.normalize('NFKC',text).lower().split())) for text in seq]
groups={'phase2_train':('train',s['train_excluded']),'validation':('train',s['validation']),'development':('train',s['development']),'sealed':('train',s['sealed']),'official_fingerprints_only':('test',list(range(len(q['test']))))}
result=[]
for (a,(sa,aa)),(b,(sb,bb)) in combinations(groups.items(),2):
 aset=set(q[sa][i] for i in aa);bset=set(q[sb][i] for i in bb)
 common=aset&bset;overlap=len(set(aa)&set(bb)) if sa==sb else None
 result.append(dict(first=a,second=b,first_n=len(aa),second_n=len(bb),shared_ids_same_arrow_split=overlap,shared_normalized_question_hash=len(common)))
 assert not common and not overlap
table(D/'cross_split_counts.csv',result)
