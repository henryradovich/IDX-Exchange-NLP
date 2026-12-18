#!/usr/bin/env python3
"""Run against a live Week 10 API; report measured timings, not fixture scores."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'demo'))
from api_client import APIClient, APIError
from workflow import compare, load_summary, load_detail, overlap, metrics, ENGINES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--query',action='append',help='Repeat for multiple queries')
    p.add_argument('--top-k',type=int,default=3,choices=range(1,11))
    p.add_argument('--report',default='reports/week11_live_smoke.json')
    args=p.parse_args()
    c=APIClient(os.environ.get('NLP_API_URL','http://127.0.0.1:8000'),os.environ.get('NLP_API_KEY',''))
    try:
        health=c.get('/health').data
        ready=c.get('/ready').data
    except APIError as exc:
        print('Preflight failed:',exc,file=sys.stderr);return 1
    print('Health:',health.get('status'));print('Assets:',ready.get('assets'))
    queries=args.query or ['3-bedroom homes in Irvine under 900k with pool','homes in San Diego with natural light','what is the weather tomorrow?']
    checks=[];events=[];failure=False
    for i,q in enumerate(queries):
        s=compare(c,q,args.top_k,keyword_first=bool(i%2));events.append(s['event'])
        check={'query_number':i+1,'blocked':s['event']['blocked'],'overlap':overlap(s),'errors':s['errors'],'summary_checked':False,'detail_checked':False}
        for e in ENGINES:
            items=s['engines'].get(e,{}).get('results',[])
            if items:
                try:
                    load_summary(c,s,items[0]);check['summary_checked']=True
                    load_detail(c,s,items[0]['listing_id']);check['detail_checked']=True
                except APIError as exc:check['errors']['listing_'+e]=str(exc)
        failure |= bool(check['errors'])
        checks.append(check);print(json.dumps(check))
    report={'source':'live Week 10 HTTP API','checks':checks,'aggregate':metrics(events),'events':events}
    dest=Path(args.report);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(report,indent=2)+'\n')
    print('Wrote',dest)
    return int(failure)
if __name__=='__main__':raise SystemExit(main())
