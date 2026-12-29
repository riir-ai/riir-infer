import json,os,datetime as D,collections
S="/tmp/kr61t4a/t4b_cells"
d=json.load(open(os.path.expanduser('~/.agent-mail/jobs/done/01a2beb3-5c14-7890-9147-d3d4ded529e2.json')))
P=[(D.datetime.fromisoformat(x['at'].replace('Z','+00:00')).timestamp(),x['name'],x['pid'],x['command']) for x in d['poisoned']]
r=json.load(open(S+"/readings.json"))
for x in r['rows']:
    f=S+"/"+x['tag']+(".log" if x['arm']=="V" else "_head.log")
    st=os.stat(f);end=st.st_mtime;beg=getattr(st,'st_birthtime',end-x['wall']-10)
    hit=collections.Counter(n for t,n,p,c in P if beg-15<=t<=end)
    print(x['tag'],x['wall'],round(end-beg),D.datetime.fromtimestamp(beg).strftime('%H:%M:%S'),dict(hit))
print()
for n in('dist_stage','bench_809'):
    for t,m,p,c in P:
        if m==n: print(D.datetime.fromtimestamp(t).strftime('%H:%M:%S'),m,p,c[:150])
