"""Neutral CSV geometry inputs to recreate the benchmark in third-party software.
Plain CSV definitions of nodes and segments."""
from pathlib import Path
import csv
from run_benchmarks import build,E,rho,b
base=Path(__file__).resolve().parents[1]/'benchmark_inputs'
base.mkdir(exist_ok=True)
def write(path,head,rows):
 with path.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(head);w.writerows(rows)
for case in ['cantilever','portal9','multistory']:
 pts,edges,fixed,loads,probe=build(case)
 write(base/f'{case}_nodes.csv',['node','x_m','y_m','fixed_x','fixed_y','fixed_rz','Fx_N','Fy_N','Mz_Nm'],[(i+1,x,y,int(i in fixed),int(i in fixed),int(i in fixed),*loads.get(i,(0,0,0))) for i,(x,y) in enumerate(pts)])
 write(base/f'{case}_segments.csv',['segment','start_node','end_node','width_m','start_depth_m','end_depth_m','E_Pa','rho_kg_m3'],[(k+1,i+1,j+1,b,h0,h1,E,rho) for k,(i,j,h0,h1) in enumerate(edges)])
print('Exported neutral inputs; bending-only eigenproblem for cantilever; planar frames otherwise.')
