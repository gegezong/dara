"""Record successful and failed Python stages with actual CUDA peaks."""
import argparse,json,os,runpy,sys,time,subprocess
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('command',nargs=argparse.REMAINDER)
a=p.parse_args();cmd=a.command
if cmd[0]=='--':cmd=cmd[1:]
out=Path(a.out)
if out.exists():raise FileExistsError(out)
start=time.perf_counter();status='failed'
meta=dict(command=cmd,git_head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),
          visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
try:
    sys.argv=cmd
    try:runpy.run_path(cmd[0],run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (None,0):raise
    status='complete'
finally:
    meta.update(status=status,wall_seconds=time.perf_counter()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0)
    out.write_text(json.dumps(meta,indent=2)+'\n')
