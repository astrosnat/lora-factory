# Colab cell for the autonomous run (README.md). GPU runtime with 80 GB or more; HF_TOKEN in Colab Secrets.
# The cell keeps the kernel busy (so the VM is not recycled), enforces a hard deadline, pushes the log, and then
# releases the runtime. It needs the browser only at the start (to read the secret).
# SMOKE = True: tiny end-to-end check in /content/run_smoke; the runtime is NOT released afterwards.
import os, subprocess, sys, threading, time
from google.colab import userdata, runtime

SMOKE = False
DEADLINE_H = 11.0
REPO_DIR = '/content/lora-factory'
tok = globals().get('tok')   # a token an earlier cell of this kernel already read (no second secret prompt)
for attempt in range(3):    # the notebook needs access to the secret (key icon on the left, or the "Grant access" dialog)
    if tok:
        break
    try:
        tok = userdata.get('HF_TOKEN')
        break
    except Exception as e:
        print('could not read the HF_TOKEN secret:', type(e).__name__, flush=True)
        time.sleep(20)
assert tok, 'no HF_TOKEN: grant this notebook access to the secret, then run the cell again'
env = dict(os.environ, HF_TOKEN=tok, HF_HUB_DISABLE_PROGRESS_BARS='1', SMOKE='1' if SMOKE else '0')
W = '/content/run_smoke' if SMOKE else '/content/run'
os.makedirs(W, exist_ok=True)
t0 = time.time()
p = subprocess.Popen(['bash', f'{REPO_DIR}/further-experiments/auto_run/auto_run.sh'], env=env, cwd=REPO_DIR,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)


def killer():
    while p.poll() is None:
        if time.time() - t0 > DEADLINE_H * 3600:
            print('DEADLINE reached, killing the job', flush=True)
            try:
                os.killpg(p.pid, 9)     # the chain and everything it started (own session)
            except Exception as e:
                print('kill failed', e, flush=True)
            return
        time.sleep(30)


threading.Thread(target=killer, daemon=True).start()
ok = False
with open(f'{W}/cell.log', 'w') as lf:
    for line in p.stdout:
        print(line, end='', flush=True)
        lf.write(line); lf.flush()
        ok = ok or 'ALL_DONE' in line
code = p.wait()
with open(f'{W}/cell.log', 'a') as lf:
    lf.write(f'\nexit code {code}, ALL_DONE={ok}, wall {time.time() - t0:.0f} s\n')
print(f'exit code {code}, ALL_DONE={ok}, wall {time.time() - t0:.0f} s', flush=True)
dest = 'experiment_4/auto_run' + ('/smoke' if SMOKE else '')
# Push the cell log from a fresh Python process: the chain's pip install replaces huggingface_hub on disk, and the
# copy already loaded in this kernel then fails on import (seen in the smoke run of 2026-11-28).
try:    # one call, bounded (tools.py tries 5 times); whatever happens here, the release below still runs
    r = subprocess.run([sys.executable, f'{REPO_DIR}/further-experiments/auto_run/tools.py', 'push', W, dest, 'cell.log',
                        'auto_run: cell log'], env=env, capture_output=True, text=True, timeout=900)
    print('log push:', (r.stdout or r.stderr).strip()[-200:], flush=True)
except Exception as e:
    print('log push did not work:', type(e).__name__, flush=True)
if not SMOKE:
    # Release the runtime. If unassign() cannot finish without a browser, the cell still ends after 3 minutes, and
    # Colab then reclaims the idle runtime on its own.
    th = threading.Thread(target=runtime.unassign, daemon=True)
    th.start()
    th.join(180)
    print('unassign returned' if not th.is_alive() else 'unassign did not return; leaving the kernel idle', flush=True)
