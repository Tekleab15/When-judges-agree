"""Recount the RLAIF-V slice of the pinned When Judges Agree experiment.

Run after 'python -m when_judges_agree reproduce'. Example from the repository:
python audit_rlaif.py --work work --rows 3 44 59 123
This is a local diagnostic only. No network requests or changes to study outputs.
"""
import argparse, csv, hashlib, json, zipfile
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from decimal import Decimal
import pyarrow.parquet as pq

def require(condition, detail):
    if not condition:
        raise ValueError(detail)

def readcsv(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def gather(inputs, data):
    pinned={
        'test-00000-of-00001.parquet':'500a33ecbeb6ddd4cbbb6de24b325815330c75c1f7b14e3043c1418fd285fb59',
        'results.json':'e6e1f293e2a61028d9614186a421ac376c0a94ff5971884442ac89b6339525bf',
        'inference_results.zip':'ebdc96f7de11eedf932f1e70f9a5ddfd823f30af7e6a4f21a9f04e150840f087'
    }
    for file,want in pinned.items():
        with (inputs/file).open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==want,'Wrong input: '+file)
    refs = pq.read_table(inputs/'test-00000-of-00001.parquet').to_pylist()
    scores = json.loads((inputs/'results.json').read_bytes(),parse_float=Decimal)['rows']
    cohort = {int(r['test_row']):r for r in readcsv(data/'panel_cohort.csv') if r['source']=='rlaif-v'}
    saved = {int(r['test_row']):r for r in readcsv(data/'vl.csv')}
    require(len(refs)==len(scores)==1247,'Unexpected release')
    for ref, sc in zip(refs,scores):
        require(ref['id']==sc['id'] and sc['first_is_better']==(ref['human_ranking'][0]==0),'Wrong JEV order')
    byid={refs[k]['id']:k for k in cohort}
    require(len(byid)==len(cohort)==233,'Nonunique or unexpected RLAIF-V rows')
    runs=defaultdict(list)
    with zipfile.ZipFile(inputs/'inference_results.zip') as z:
        for name,stem in [('GPT4o','gpt-4o-1023'),('Claude35','claude-3-5-sonnet-20240620-1023_full')]:
            with z.open('infer_results/'+stem+'.jsonl') as f:
                for no,line in enumerate(f,1):
                    if not line.strip():continue
                    r=json.loads(line)
                    if r and set(r)=={'0'}:r=r['0']
                    if not r or '/rlaif-v/' not in r['image_path'].lower():continue
                    i=byid[r['id']]
                    ref=refs[i]
                    require(r['query'].removeprefix('<image>\n')==ref['query'].removeprefix('<image>\n')
                        and r['response']==ref['response'] and r['ranking']==ref['human_ranking'],f'Join {i}')
                    m=r['meta']
                    a,b=r['response']
                    prompt=m['filter_prompt']
                    ab=('Answer 1: '+a+'\n\nAnswer 2: '+b) in prompt
                    ba=('Answer 1: '+b+'\n\nAnswer 2: '+a) in prompt
                    require(ab!=ba and int(ba)==m['random_number'], f'Order {i}/{no}')
                    order='AB' if ab else 'BA'
                    choice=m['filter_number']
                    require(choice in (1,2,-1),'Unknown choice')
                    vote='x' if choice==-1 else order[choice-1]
                    flag='doesntMatch' if vote=='x' else ('agree' if vote=='AB'[ref['human_ranking'][0]] else 'reject')
                    require(flag==m['flag_status'],f'Agreement flag {i}/{no}')
                    runs[i,name].append(dict(line=no,order=order,choice=choice,vote=vote,explanation=m['filter_choice']))
    items=[]
    for i,r in sorted(cohort.items()):
        ref=refs[i]
        sc=scores[i]
        require(r['item_id']==ref['id'] and r['category']=='Hallucination' and sc['domain']=='hallucination','Item mismatch')
        image=ref['image']['bytes']
        require(hashlib.sha256(image).hexdigest()==r['image_group'],'Image mismatch')
        require(r['reference']=='AB'[ref['human_ranking'][0]],'Label mismatch')
        v=''
        for name in ('GPT4o','Claude35'):
            seq=''.join(a['vote'] for a in runs[i,name])
            require(seq==r[name],f'Vote sequence {i}')
            diff=seq.count('A')-seq.count('B')
            v+='A' if diff>0 else ('B' if diff<0 else '-')
        p=sc['p_first_better']
        require(Decimal(r['p_first'])==p and bool(int(r['order_agree']))==sc['order_agree'],'JEV mismatch')
        v+='A' if p>Decimal('0.5') else ('B' if p<Decimal('0.5') else '-')
        require(v==saved[i]['votes'],'Trio mismatch')
        majority='-' if '-' in v else ('A' if v.count('A')>=2 else 'B')
        state=('unresolved' if majority=='-' else 'split' if len(set(v))>1 else 'match' if majority==r['reference'] else 'error')
        item=dict(row=i,id=r['item_id'],query_source=ref['query_source'],question=ref['query'],
                  A=ref['response'][0],B=ref['response'][1],reference=r['reference'],votes=v,majority=majority,state=state,
                  gpt=r['GPT4o'],claude=r['Claude35'],jev=r['p_first'],order_agree=int(r['order_agree']),
                  group=r['image_group'],raw_gold=ref['ground_truth'],rationale=ref['rationale'],
                  models=ref['models'],jpeg=image,runs=[runs[i,'GPT4o'],runs[i,'Claude35']])
        items.append(item)
    return items

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--inputs',type=Path)
    p.add_argument('--rows',type=int,nargs='*',default=[3,44,59,123])
    args=p.parse_args()
    rows=gather(args.inputs or args.work/'inputs',args.work/'data')
    groups=Counter(r['state'] for r in rows)
    print('Records:',len(rows),groups)
    print('Vote patterns:',Counter(r['votes'] for r in rows))
    for label,states in [('Majority',{'split','match','error'}),('Unanimity',{'match','error'}),('Splits',{'split'})]:
        z=[r for r in rows if r['state'] in states]
        n=sum(r['majority']!=r['reference'] for r in z)
        print(f'{label} disagreements: {n}/{len(z)} = {100*n/len(z):.2f}%')
    # Resample whole images, pairing the same draw for majority and unanimity.
    clusters=defaultdict(lambda:np.zeros(4,dtype=int))
    for r in rows:
        if r['state']=='unresolved':continue
        kept=r['state']!='split'
        clusters[r['group']]+=[1,int(r['majority']!=r['reference']),int(kept),int(r['state']=='error')]
    matrix=np.asarray(list(clusters.values()))
    rng=np.random.default_rng(20261223)
    batches=[]
    for batch in range(100):
        n,e,u,w=matrix[rng.integers(0,len(matrix),(200,len(matrix)))].sum(axis=1).T
        batches.append(100*(e/n-w/u))
    lo,hi=np.quantile(np.concatenate(batches),[0.025,0.975])
    print(f'95% paired percentile interval for gain ({len(matrix)} image groups): [{lo:.2f}, {hi:.2f}] pp')
    errors=[r for r in rows if r['state']=='error']
    print('Disagreements where both repeated judges picked B in all nine runs:',sum(r['gpt']==r['claude']=='B'*9 for r in errors))
    print('Disagreements where GPT-4o and Claude each saw both orders:',sum(all({a['order'] for a in seq}=={'AB','BA'} for seq in r['runs']) for r in errors))
    print('Disagreements with JEV order agreement:',sum(r['order_agree'] for r in errors))
    out=args.work/'rlaif_check'
    out.mkdir(parents=True,exist_ok=True)
    fields=[k for k in rows[0] if k not in ('jpeg','runs','models')]
    with (out/'rlaif_votes.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    index={r['row']:r for r in rows}
    for i in args.rows:
        r=index.get(i)
        if not r:
            print('Outside the aligned subset:',i)
            continue
        print('\nRow',i,r['id'],r['question'],'\nA:',r['A'],'\nB:',r['B'])
        print('GPT-4o:',r['gpt'],'Claude:',r['claude'],'JEV:',r['jev'],'votes:',r['votes'],'ref:',r['reference'],r['state'])
        (out/f'row_{i}.jpg').write_bytes(r['jpeg'])
        (out/f'row_{i}.json').write_text(json.dumps({k:v for k,v in r.items() if k!='jpeg'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nSaved to',out)
if __name__=='__main__':main()
