# Colab cell for the high-dose d1 test (PLAN.md). GPU runtime with >= 80 GB (A100 80GB / H100): Gemma 4 31B judge.
# Add HF_TOKEN (write access to mild-rgb/lora-factory-private) as a Colab secret first.
# Set SMOKE = True for a 5-minute end-to-end check (2 adapters, no push).
import os, subprocess, time
from google.colab import userdata, runtime

SMOKE = False
BRANCH = 'further-experiments'
DEADLINE_H = 6.0
env = dict(os.environ, HF_TOKEN=userdata.get('HF_TOKEN'), HF_HUB_DISABLE_PROGRESS_BARS='1', SMOKE='1' if SMOKE else '0')
if not os.path.exists('/content/lora-factory'):
    subprocess.run(['git', 'clone', '-q', '-b', BRANCH, 'https://github.com/astrosnat/lora-factory.git',
                    '/content/lora-factory'], check=True)
t0, ok = time.time(), False
p = subprocess.Popen(['bash', 'experiment_1/factory_r8x/dose_hi/run.sh'], env=env, cwd='/content/lora-factory',
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='', flush=True)
    ok = ok or 'ALL_DONE' in line
    if time.time() - t0 > DEADLINE_H * 3600:
        print('DEADLINE reached, killing job'); p.kill(); break
p.wait()
print(f'exit {p.returncode}, ALL_DONE={ok}, wall {time.time() - t0:.0f} s')
if ok and not SMOKE:
    runtime.unassign()
