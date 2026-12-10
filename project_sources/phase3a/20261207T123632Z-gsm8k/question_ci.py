"""Resample the 200 unique validation IDs together across the 17 instances."""
import numpy as np
from io3 import *
def main():
 rs=rows(D/'rescores.jsonl');ids=read(D/'splits.json')['validation'];roster=read(D/'roster.json');rows_by={(x['instance'],x['row']):x['scores'] for x in rs}
 b=np.random.default_rng(731908).integers(len(ids),size=(4000,len(ids)));out=[]
 for column in next(iter(rows_by.values())):
  d=np.array([[int(rows_by[k,i][column]['correct'])-int(rows_by[k,i]['historical']['correct']) for i in ids] for k in roster])
  q=d.mean(axis=0);low,high=np.quantile(q[b].mean(axis=1)*100,[.025,.975])
  out.append(dict(column=column,n_instances=len(d),n_unique_ids=len(q),responses=d.size,wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),unique_ids_changed=int((d!=0).any(axis=0).sum()),delta_pp=100*q.mean(),lower95_pp=low,upper95_pp=high,seed=731908,reps=4000))
 table(D/'question_cluster_bootstrap.csv',out)
if __name__=='__main__':main()
