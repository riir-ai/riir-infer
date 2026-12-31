"""Fresh decision-parity corpus (Issue 1396): splice and mutate the raw text of
events.jsonl, reshuffle entities and gaps. usage: mutate_corpus.py <in> <out> <seed>"""
import json,random,sys
src,out,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
r=random.Random(seed)
ev=[json.loads(l) for l in open(src,encoding='utf-8')]
raws=[e['raw'] for e in ev if e['op']=='score' and len(e['raw'])<6000]
bits=["'","\"","%27","%20or%20","../","..%2f","<",">","{{","}}","${","`","--","/*","*/",";","|","&&","\r\n","\n","\\","%00","é","🙂","\u200b","select ","union ","?","&","=","#","@","0x41","+","{\"a\":1}","==","A"*40,"4111 1111 1111 1111","Bearer abcdef0123456789"]
def mut(s):
    for _ in range(r.randint(1,4)):
        k=r.randrange(7); i=r.randint(0,len(s)); j=min(len(s),i+r.randint(0,12))
        if k==0: s=s[:i]+r.choice(bits)+s[i:]
        elif k==1: s=s[:i]+s[j:]
        elif k==2: s=s[:i]+s[i:j].swapcase()+s[j:]
        elif k==3: o=r.choice(raws); a=r.randint(0,len(o)); s=s[:i]+o[a:a+r.randint(1,120)]+s[i:]
        elif k==4: s=s[:i]+''.join('%%%02x'%b for b in s[i:j].encode())+s[j:]
        elif k==5: s=s.replace('\r\n','\n') if r.random()<.5 else s.replace(' ','+',2)
        else: s=s[:i]+s[i:j]*2+s[j:]
    return s
ents=[f"m{i}" for i in range(400)]; ts=1.7985e9; n=0
with open(out,'w',encoding='utf-8') as f:
    for e in r.sample(ev,len(ev)):
        e=dict(e); ts+=r.choice([.01,.3,1.5,20,45,400,2000])
        if e['op']=='score':
            e['raw']=mut(e['raw'][:20000]); e['ts']=ts
            if r.random()<.6: e['entity_id']=r.choice(ents)
            if r.random()<.2: e['surface']='auto'
            if r.random()<.2: e['http_status']=r.choice([200,302,401,403,404,500,None])
        elif e.get('entity_id') and r.random()<.9: e['is_false_positive']=False
        f.write(json.dumps(e)+"\n"); n+=1
print(n)
