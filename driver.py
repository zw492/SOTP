#!/usr/bin/env python3
"""
Dakota analysis driver, constrained optimisation
Objective:   maximise beta_tot
Constraints: g1 = 1 - q_axis <= 0  (KS stability)
             g2 = beta_N - 2.5 <= 0 (Troyon limit)
"""
import sys, os, re, subprocess, math

params_file  = sys.argv[1]
results_file = sys.argv[2]

with open(params_file) as f:
    lines = f.readlines()

vals = {}
for line in lines:
    parts = line.split()
    if len(parts) == 2:
        try:
            vals[parts[1]] = float(parts[0])
        except ValueError:
            pass

F0s = vals.get('F0_scale', 1.0)
p0s = vals.get('p0_scale', 1.0)
dFs = vals.get('dF_scale', 1.0)

binary = os.path.expanduser('~/SOTP4192/SOTP4192/tokamak_main')
env = os.environ.copy()
env['SOTP_F0_SCALE'] = str(F0s)
env['SOTP_P0_SCALE'] = str(p0s)
env['SOTP_DF_SCALE']  = str(dFs)

result = subprocess.run(
    [binary, 'ITER', '1', '1', '0', '32', '0'],
    capture_output=True, text=True, timeout=60, env=env)

mq = re.search(r'q_axis\s*=\s*([\d.e+\-]+)', result.stdout)
mb = re.search(r'beta_tot\s*=\s*([\d.e+\-]+)', result.stdout)

q    = float(mq.group(1)) if mq else 0.5
beta = float(mb.group(1)) if mb else 0.0

# Physical parameters for beta_N
R0   = 6.2    
a    = 2.0    
B0   = 5.3    
F0_base = R0 * B0
B0_actual = F0_base * F0s / R0
Ip   = 15e6   
beta_N = beta * 100 * a * B0_actual / (Ip/1e6)

# Objective: maximise beta_tot (Dakota minimises, so return -beta)
obj = -beta

# Constraints (Dakota requires <= 0 form)
g1 = 1.0 - q       
g2 = beta_N - 2.5   

with open(results_file, 'w') as f:
    f.write(f'{obj:.10e} obj_fn\n')
    f.write(f'{g1:.10e} g1_ks\n')
    f.write(f'{g2:.10e} g2_troyon\n')
