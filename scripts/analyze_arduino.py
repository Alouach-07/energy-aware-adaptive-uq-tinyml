"""Compare actual device results against identical host C results; no energy is inferred."""
import argparse,csv
from collections import defaultdict
from statistics import mean
p=argparse.ArgumentParser()
p.add_argument('--device',default='arduino_measurements.csv')
p.add_argument('--host',default='host_predictions.csv')
a=p.parse_args()
with open(a.host,newline='') as f:
    host={(int(r['id']),r['method'],int(r['cap'])):r for r in csv.DictReader(f)}
with open(a.device,newline='') as f:
    device=list(csv.DictReader(f))
assert device
results=defaultdict(list)
for r in device:
    k=(int(r['id']),r['method'],int(r['cap']))
    if k not in host:raise ValueError(f'No host result for {k}')
    ref=host[k]
    for c in ['passes','disagreements','certified','prediction']:
        if int(r[c])!=int(ref[c]):raise ValueError(f'Host/device mismatch {k}: {c}')
    results[k].append(float(r['latency_us']))
print('All recorded device outputs match the host C reference.')
g=defaultdict(list)
for (i,m,cap),lat in results.items():
    r=host[i,m,cap];g[r['domain'],cap,m].append((mean(lat),float(r['passes']),int(r['prediction'])==int(r['label'])))
for k,v in sorted(g.items()):
    print(k,'unique inputs',len(v),'mean latency us',round(mean(x[0] for x in v),2),'mean passes',round(mean(x[1] for x in v),2),'accuracy',round(mean(x[2] for x in v),4))
for domain,cap in sorted({(d,c) for d,c,m in g}):
    # Paired by example; timing repeats averaged before comparison.
    ids={i for i,m,c in results if c==cap and host[i,m,c]['domain']==domain}
    paired=[(mean(results[i,'fixed',cap]),mean(results[i,'adaptive',cap])) for i in ids if (i,'fixed',cap) in results and (i,'adaptive',cap) in results]
    if paired:print(domain,cap,'paired inputs',len(paired),'latency saving %',round(100*(1-mean(y for x,y in paired)/mean(x for x,y in paired)),2))
