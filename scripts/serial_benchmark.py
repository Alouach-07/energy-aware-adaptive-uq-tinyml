"""Run on the PC connected to the flashed Uno R3. pip install pyserial."""
import argparse, csv, struct, binascii, time
from pathlib import Path
import serial

p=argparse.ArgumentParser()
p.add_argument('--port',required=True,help='e.g. COM3 or /dev/ttyACM0')
p.add_argument('--inputs',default='host_inputs.csv')
p.add_argument('--output',default='arduino_measurements.csv')
p.add_argument('--limit',type=int,default=100,help='Maximum inputs per domain; 0 = all')
p.add_argument('--cap',type=int,default=256)
p.add_argument('--repeats',type=int,default=3)
a=p.parse_args()
assert 8<=a.cap<=256 and a.cap%8==0 and a.repeats>0
rows=list(csv.DictReader(open(a.inputs,newline='')))
assert rows
if a.limit:
    selected=[];counts={}
    for r in rows:
        d=r['domain'];counts[d]=counts.get(d,0)+1
        if counts[d]<=a.limit:selected.append(r)
    rows=selected
fields=['id','domain','label','repeat','cap','method','passes','disagreements','certified','prediction','latency_us']
with serial.Serial(a.port,115200,timeout=90,write_timeout=10) as ser, open(a.output,'w',newline='') as out:
    time.sleep(2.5);ser.reset_input_buffer()
    writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
    for r in rows:
        ident,seed=int(r['id']),int(r['rng_seed'])
        features=bytes(int(r[f'f{i}'])&255 for i in range(144))
        payload=struct.pack('<HIH',ident,seed,a.cap)+features
        packet=b'UQ'+payload+struct.pack('<H',binascii.crc_hqx(payload,0xffff))
        for rep in range(a.repeats):
            ser.write(packet);ser.flush()
            got=set()
            while len(got)<2:
                line=ser.readline().decode('ascii',errors='replace').strip()
                if not line:raise TimeoutError(f'No result for input {ident}')
                if line.startswith('ERR'):raise RuntimeError(line)
                if not line.startswith('RESULT,'):continue
                _,i,method,passes,dis,cert,pred,us=line.split(',')
                if int(i)!=ident or method not in {'fixed','adaptive'} or method in got:raise RuntimeError(line)
                got.add(method)
                writer.writerow(dict(id=i,domain=r['domain'],label=r['label'],repeat=rep,cap=a.cap,method=method,
                   passes=passes,disagreements=dis,certified=cert,prediction=pred,latency_us=us))
                out.flush()
        print(f'Completed {ident}: {r["domain"]}',flush=True)
print('Saved',a.output)
