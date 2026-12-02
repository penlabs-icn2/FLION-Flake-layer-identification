#!/usr/bin/env python3
"""
Training queue that runs ON THE GPU MACHINE (the "remote").

Your PC only pushes jobs (scripts/run_queue.py push); this runner then does,
for every job, without any help from the PC:

    for each stage:  generate the dataset HERE  ->  split  ->  train
    then delete the generated datasets (checkpoints, logs, val predictions stay)

So the PC can sleep / be switched off for the whole weekend, no images are
written on the PC and nothing is copied over the network except a small bundle
(code snapshot + resolved configs + training script).

Folder layout on the remote (ROOT = experiment.remote_root, e.g. Desktop\\queue):
    ROOT\\_queue\\remote_queue.py     this file
    ROOT\\_queue\\inbox\\              bundles uploaded by the PC
    ROOT\\_queue\\pending|running|done|failed\\<stamp>_<exp>.json   job manifests
    ROOT\\_queue\\runner.log, state.json, runner.lock, STOP
    ROOT\\<exp>\\                      experiment folder (same as before):
          code\\ (snapshot used to generate), config\\, train script,
          synthetic_data_<exp>_<stage>\\ (deleted after the job),
          checkpoints, training_<exp>.log, status_<exp>.txt

Commands (all run on the remote; run_queue.py calls them through ssh):
    python remote_queue.py --root ROOT              run the queue until it is empty
    python remote_queue.py --root ROOT --start      start the runner detached (if not running)
    python remote_queue.py --root ROOT --status
    python remote_queue.py --root ROOT --enqueue BUNDLE.zip
    python remote_queue.py --root ROOT --cancel EXP
    python remote_queue.py --root ROOT --stop | --resume
    python remote_queue.py --root ROOT --kill       stop the running job now
    python remote_queue.py --root ROOT --check      packages, GPU, disk

Output is ASCII only (it travels through ssh and Windows consoles).
"""
import os
import sys
import json
import time
import glob
import shutil
import zipfile
import argparse
import datetime
import subprocess

WIN = os.name == 'nt'
GB_PER_PATCH = 0.00035          # image + masks + overlap mask, with margin
MIN_FREE_GB = 10                # always keep this much free
IDLE_EXIT_MIN = 3               # wait this long for new jobs before exiting


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


class Q:
    """Paths of the queue folder."""
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.dir = os.path.join(self.root, '_queue')
        for d in ('inbox', 'pending', 'running', 'done', 'failed'):
            setattr(self, d, os.path.join(self.dir, d))
            os.makedirs(getattr(self, d), exist_ok=True)
        self.lock = os.path.join(self.dir, 'runner.lock')
        self.state = os.path.join(self.dir, 'state.json')
        self.stop = os.path.join(self.dir, 'STOP')
        self.log = os.path.join(self.dir, 'runner.log')

    def jobs(self, which):
        return sorted(glob.glob(os.path.join(getattr(self, which), '*.json')))


def rlog(msg):
    print(f"[{now()}] {msg}", flush=True)


def read_json(path, default=None):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def pid_alive(pid, image=None):
    """image: required process name prefix (Windows reuses PIDs after a reboot)."""
    if not pid:
        return False
    if WIN:
        r = subprocess.run(['tasklist', '/FI', f'PID eq {int(pid)}', '/NH', '/FO', 'CSV'],
                           capture_output=True, text=True)
        out = r.stdout or ''
        return f'"{int(pid)}"' in out and (image is None or out.lower().lstrip('"').startswith(image))
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_tree(pid):
    if not pid:
        return
    if WIN:
        subprocess.run(['taskkill', '/PID', str(int(pid)), '/T', '/F'], capture_output=True)
    else:
        import signal
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
        except OSError:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except OSError:
                pass


def child_env():
    env = dict(os.environ)
    env['PYTHONUTF8'] = '1'             # '→', emojis ... must not crash when stdout is a file
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUNBUFFERED'] = '1'       # the log is readable while training runs
    env.setdefault('TQDM_MININTERVAL', '5')    # progress bar update every 5 s in the log (watch)
    return env


def tail(path, n=8):
    """Last n non-empty lines (tqdm '\\r' updates count as lines)."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            txt = f.read().decode('utf-8', 'replace')
    except OSError:
        return ''
    lines = [l.rstrip() for l in txt.replace('\r', '\n').split('\n') if l.strip()]
    return ascii_text('\n'.join(lines[-n:]))


def ascii_text(t):
    import unicodedata
    return unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode('ascii')


def free_gb(path):
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return float('nan')


def runner_pid(q):
    info = read_json(q.lock, {}) or {}
    pid = info.get('pid')
    return pid if pid_alive(pid, image='python') else None


def move(src, dst_dir, note=None):
    dst = os.path.join(dst_dir, os.path.basename(src))
    if os.path.exists(dst):
        stem, ext = os.path.splitext(dst)
        dst = f"{stem}_{datetime.datetime.now():%Y%m%d%H%M%S}{ext}"
    shutil.move(src, dst)
    if note:
        with open(os.path.splitext(dst)[0] + '.txt', 'w', encoding='utf-8') as f:
            f.write(note)
    return dst


# ----------------------------------------------------------------------
# enqueue: unpack a bundle uploaded by run_queue.py push
# ----------------------------------------------------------------------
def enqueue(q, bundle):
    tmp = os.path.join(q.inbox, '_unpack_' + os.path.splitext(os.path.basename(bundle))[0])
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(bundle) as z:
        z.extractall(tmp)
    job = read_json(os.path.join(tmp, 'manifest.json'))
    if not job:
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit("ERROR: bundle has no manifest.json")
    name = str(job['name'])
    exp = os.path.join(q.root, name)
    ev = job.get('evaluation')
    if ev and ev.get('set'):
        ev['images_dir'] = os.path.join(q.root, '_eval', ev['set'], 'images')
        ev['gt_dir'] = os.path.join(q.root, '_eval', ev['set'], 'gt')

    busy = [p for w in ('pending', 'running') for p in q.jobs(w) if read_json(p, {}).get('name') == name]
    if busy:
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(f"ERROR: experiment {name} is already queued/running ({os.path.basename(busy[0])})")
    if job.get('eval_only'):               # re-evaluate a finished experiment with the current code
        if not os.path.isdir(exp):
            shutil.rmtree(tmp, ignore_errors=True)
            sys.exit(f"ERROR: {exp} does not exist on the remote")
        shutil.rmtree(os.path.join(exp, 'code'), ignore_errors=True)
        shutil.copytree(os.path.join(tmp, 'code'), os.path.join(exp, 'code'))
        shutil.rmtree(tmp, ignore_errors=True)
        os.remove(bundle)
        job.update(exp_dir=exp, python=sys.executable, queued=now(), stages=[])
        path = os.path.join(q.pending, f"{datetime.datetime.now():%Y%m%d%H%M%S}_{name}_eval.json")
        write_json(path, job)
        print(f"OK queued {name} (evaluation only) -> {os.path.basename(path)}")
        return
    st_file = os.path.join(exp, f'status_{name}.txt')
    if os.path.exists(st_file) and not job.get('force'):
        with open(st_file, encoding='utf-8', errors='replace') as f:
            old = f.read().strip()
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(f"ERROR: {exp} already holds experiment {name} (status: {old}). "
                 f"Use a new experiment.name, or push --force to overwrite it.")

    os.makedirs(os.path.join(exp, 'config'), exist_ok=True)
    shutil.rmtree(os.path.join(exp, 'code'), ignore_errors=True)
    for item in os.listdir(tmp):
        src = os.path.join(tmp, item)
        if item == 'manifest.json':
            continue
        if item == 'config':
            for f in os.listdir(src):
                shutil.copy2(os.path.join(src, f), os.path.join(exp, 'config', f))
        elif os.path.isdir(src):
            shutil.rmtree(os.path.join(exp, item), ignore_errors=True)
            shutil.copytree(src, os.path.join(exp, item))
        else:
            shutil.copy2(src, os.path.join(exp, item))
    shutil.rmtree(tmp, ignore_errors=True)
    os.remove(bundle)
    if os.path.exists(st_file):
        os.remove(st_file)
    rv = job.get('real_val')
    if rv:                      # enabled on the PC: the tiles MUST be here, or no best_real
        d = os.path.join(exp, rv['dir'])
        n = {k: len(glob.glob(os.path.join(d, k, '*.png'))) for k in ('images', 'masks')}
        if n['images'] != rv['n_tiles'] or n['masks'] != rv['n_tiles']:
            sys.exit(f"ERROR: real_val enabled but {d} has {n} tiles, expected {rv['n_tiles']}: "
                     f"best_real would not be produced. Job NOT queued.")
        print(f"OK real_val: {rv['n_tiles']} tiles in {d} -> best_{rv['name']} checkpoint per stage")

    job['exp_dir'] = exp
    job['python'] = sys.executable
    job['queued'] = now()
    path = os.path.join(q.pending, f"{datetime.datetime.now():%Y%m%d%H%M%S}_{name}.json")
    write_json(path, job)
    print(f"OK queued {name} -> {os.path.basename(path)} | data ~{job.get('disk_gb', 0):.1f} GB, "
          f"disk free {free_gb(exp):.0f} GB")


# ----------------------------------------------------------------------
# the runner
# ----------------------------------------------------------------------
def set_state(q, **kw):
    st = read_json(q.state, {}) or {}
    st.update(kw)
    write_json(q.state, st)


def run_child(q, cmd, cwd, logf, shell=False):
    with open(logf, 'ab') as lf:
        lf.write(f"\n===== [{now()}] {cmd if isinstance(cmd, str) else ' '.join(cmd)}\n".encode())
        lf.flush()
        kw = {} if WIN else {'start_new_session': True}
        p = subprocess.Popen(cmd, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, env=child_env(),
                             shell=shell, **kw)
        set_state(q, child_pid=p.pid)
        rc = p.wait()
        set_state(q, child_pid=None)
    return rc


def dataset_complete(ds, n_patches):
    if not os.path.exists(os.path.join(ds, 'dataset_meta.json')):
        return False
    n = sum(len(glob.glob(os.path.join(ds, d, '*.png'))) for d in ('images', os.path.join('val', 'images')))
    return n >= int(n_patches)


def run_job(q, mpath):
    job = read_json(mpath)
    name, exp = str(job['name']), job['exp_dir']
    logf = os.path.join(exp, f'training_{name}.log')
    stf = os.path.join(exp, f'status_{name}.txt')
    code = os.path.join(exp, 'code')

    def status(s):
        with open(stf, 'w', encoding='utf-8') as f:
            f.write(s + '\n')
        set_state(q, phase=s, since=now())
        rlog(f"{name}: {s}")

    need = float(job.get('disk_gb', 0))
    have = free_gb(exp)
    if have < need + MIN_FREE_GB:
        status('FAILED disk')
        return False, f"not enough disk: {have:.1f} GB free, need ~{need:.1f} GB + {MIN_FREE_GB} GB margin"

    for st in job['stages']:
        stage, ds = st['stage'], os.path.join(exp, st['dataset'])
        if st.get('generate', True):
            if dataset_complete(ds, st['n_patches']):
                rlog(f"{name}: [{stage}] dataset already complete, reusing it")
            else:
                shutil.rmtree(ds, ignore_errors=True)
                status(f'GENERATING {stage}')
                rc = run_child(q, [job['python'], os.path.join(code, 'scripts', 'generate_dataset.py'),
                                   os.path.join(exp, 'config', st['config_file']), '--out', ds, '--split',
                                   '--no-upload', '--workers', str(job.get('workers', 1))],
                               cwd=code, logf=logf)
                if rc != 0:
                    status(f'FAILED {stage} (generation)')
                    return False, f"generation of {stage} failed (exit {rc})\n{tail(logf, 30)}"
        if stage in job.get('completed', []):       # retry after an interruption
            rlog(f"{name}: [{stage}] already trained in a previous attempt, skipping")
            continue
        status(f'RUNNING {stage}')
        rc = run_child(q, st['train_cmd'], cwd=exp, logf=logf, shell=True)
        if rc != 0:
            status(f'FAILED {stage}')
            return False, f"training of {stage} failed (exit {rc})\n{tail(logf, 30)}"
        job.setdefault('completed', []).append(stage)
        write_json(mpath, job)
    final = 'DONE'
    if job.get('evaluation'):
        status('EVALUATING')
        rc = run_child(q, [job['python'], os.path.join(code, 'scripts', 'evaluate_experiment.py'),
                           '--exp-dir', exp, '--name', name, '--manifest', mpath], cwd=code, logf=logf)
        if rc != 0 or os.path.exists(os.path.join(exp, 'results', 'eval_errors.txt')):
            final = 'DONE (evaluation problems: results/eval_errors.txt)'
    status(final)
    return True, ''


def cleanup(job):
    if job.get('keep_data') or not job.get('stages'):
        return
    for st in job['stages']:
        if st.get('generate', True):
            shutil.rmtree(os.path.join(job['exp_dir'], st['dataset']), ignore_errors=True)
    rlog(f"{job['name']}: generated datasets deleted")


def recover(q):
    """Jobs left in running/ belong to a runner that died (reboot, power cut, kill):
    re-queue them first (generated data is reused), at most job['retries'] times."""
    for p in q.jobs('running'):
        job = read_json(p, {}) or {}
        job['attempts'] = int(job.get('attempts', 0)) + 1
        if job['attempts'] <= int(job.get('retries', 1)):
            write_json(p, job)
            dst = os.path.join(q.pending, '0_retry_' + os.path.basename(p))
            shutil.move(p, dst)
            rlog(f"{job.get('name')}: interrupted, re-queued (attempt {job['attempts'] + 1})")
        else:
            move(p, q.failed, "interrupted (runner stopped: reboot / power loss / kill?) and no retries left")
            rlog(f"{job.get('name')}: interrupted, moved to failed")


def runner(q):
    other = runner_pid(q)
    if other and other != os.getpid():
        print(f"runner already running (PID {other})")
        return
    write_json(q.lock, {'pid': os.getpid(), 'started': now()})
    write_json(q.state, {'runner_pid': os.getpid()})
    rlog(f"runner started (PID {os.getpid()}, python {sys.executable})")
    try:
        recover(q)
        idle_since = None
        while True:
            if os.path.exists(q.stop):
                rlog("STOP file present: runner exits (no new job started)")
                return
            pending = q.jobs('pending')
            if not pending:
                idle_since = idle_since or time.time()
                if time.time() - idle_since > IDLE_EXIT_MIN * 60:
                    rlog("queue empty: runner exits")
                    return
                time.sleep(20)
                continue
            idle_since = None
            mpath = shutil.move(pending[0], os.path.join(q.running, os.path.basename(pending[0])))
            job = read_json(mpath)
            set_state(q, job=os.path.basename(mpath), name=job['name'], started=now())
            rlog(f"=== {job['name']}: start " + ("(evaluation only)" if job.get('eval_only')
                                                  else f"({len(job['stages'])} stage(s))"))
            try:
                ok, why = run_job(q, mpath)
            except Exception as e:                      # never let one job kill the runner
                ok, why = False, f"runner error: {e!r}"
            if not os.path.exists(mpath):               # --kill already moved it
                continue
            cleanup(job)
            if ok:
                move(mpath, q.done)
                rlog(f"=== {job['name']}: DONE")
            else:
                move(mpath, q.failed, why)
                rlog(f"=== {job['name']}: FAILED - {why.splitlines()[0] if why else ''}")
            set_state(q, job=None, name=None, phase=None, child_pid=None)
    finally:
        info = read_json(q.lock, {}) or {}
        if info.get('pid') == os.getpid():
            os.remove(q.lock)


TASK_NAME = 'FlakeQueueRunner'


def write_bat(q):
    bat = os.path.join(q.dir, 'start_runner.bat')
    me = os.path.abspath(__file__)
    with open(bat, 'w', newline='\r\n') as f:
        f.write('@echo off\n'
                'cd /d "%~dp0"\n'
                'set PYTHONUTF8=1\n'
                'set PYTHONIOENCODING=utf-8\n'
                'set PYTHONUNBUFFERED=1\n'
                f'"{sys.executable}" "{me}" --root "{q.root}" >> "{q.log}" 2>&1\n')
    return bat


def diagnose(q):
    print("--- last lines of _queue/runner.log:")
    print(tail(q.log, 15) or '(empty / missing: the runner never started)')
    if WIN:
        r = subprocess.run(['schtasks', '/Query', '/TN', TASK_NAME, '/V', '/FO', 'LIST'],
                           capture_output=True, text=True)
        keep = ('Status', 'Logon Mode', 'Last Run Time', 'Last Result', 'Run As User', 'Task To Run')
        lines = [l for l in (r.stdout or '').splitlines() if l.split(':')[0].strip() in keep]
        print("--- scheduled task " + TASK_NAME + ":")
        print(ascii_text('\n'.join(lines)) if lines else '(no such task)')
    flags = [f for f in ('USE_TASK', 'USE_SCHTASKS') if os.path.exists(os.path.join(q.dir, f))]
    print(f"--- start method flags: {flags or 'none (breakaway)'}")


def start_windows(q, bat):
    """Start start_runner.bat outside the ssh session. No admin rights needed.
    1) breakaway: a detached process that leaves the ssh session's job object
       (allowed by Win32-OpenSSH unless the admin forbids it);
    2) schtasks: a one-shot task in YOUR task scheduler, started immediately.
    WMI (Win32_Process.Create) is not used: it needs admin rights on most PCs.
    run_queue.py checks from a NEW ssh session that the runner survived."""
    DETACHED, NEW_GROUP, BREAKAWAY, NO_WINDOW = 0x8, 0x200, 0x01000000, 0x08000000
    name = TASK_NAME
    if os.path.exists(os.path.join(q.dir, 'USE_TASK')):
        # Task created once by `run_queue.py setup-runner` with YOUR stored password
        # ("run whether user is logged on or not"): only start it, never recreate it.
        r = subprocess.run(['schtasks', '/Run', '/TN', name], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"ERROR: schtasks /Run failed: {(r.stdout or '') + (r.stderr or '')}")
        return 'task (stored password)'
    if not os.path.exists(os.path.join(q.dir, 'USE_SCHTASKS')):
        try:
            subprocess.Popen(['cmd', '/c', bat], cwd=q.dir, close_fds=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=DETACHED | NEW_GROUP | BREAKAWAY | NO_WINDOW)
            return 'breakaway'
        except OSError as e:
            print(f"breakaway not allowed ({e}); trying the task scheduler")
    name = TASK_NAME + 'Interactive'       # never overwrite the stored-password task
    r = subprocess.run(['schtasks', '/Create', '/F', '/TN', name, '/TR', f'"{bat}"', '/SC', 'ONCE',
                        '/ST', '23:59'], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ERROR: schtasks /Create failed: {(r.stdout or '') + (r.stderr or '')}")
    r = subprocess.run(['schtasks', '/Run', '/TN', name], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ERROR: schtasks /Run failed: {(r.stdout or '') + (r.stderr or '')}")
    return 'schtasks'


def start_detached(q):
    """Start the runner so that it is NOT part of the ssh session (survives logout).
    Starting means 'run the queue': a STOP left from earlier is removed."""
    if os.path.exists(q.stop):
        os.remove(q.stop)
        print("STOP file removed")
    pid = runner_pid(q)
    if pid:
        print(f"runner already running (PID {pid})")
        return
    me = os.path.abspath(__file__)
    if WIN:
        bat = write_bat(q)
        method = start_windows(q, bat)
        print(f"start method: {method}")
    else:
        with open(q.log, 'ab') as lf:
            subprocess.Popen([sys.executable, me, '--root', q.root], stdout=lf, stderr=subprocess.STDOUT,
                             env=child_env(), start_new_session=True)
    for _ in range(20):                                  # wait for the lock to appear
        time.sleep(0.5)
        pid = runner_pid(q)
        if pid:
            print(f"runner started (PID {pid})")
            return
    print("runner launched (no lock yet; see _queue/runner.log)")


def current_log(q):
    run = q.jobs('running')
    if not run:
        return None, None
    job = read_json(run[0], {}) or {}
    return job.get('name'), os.path.join(job.get('exp_dir', ''), f"training_{job.get('name')}.log")


def follow(q, back=4000):
    """Live view (like the old interactive terminal): streams the running job's
    log, progress bars included, plus the runner's events. Ctrl+C only stops
    watching; the training keeps running."""
    out = sys.stdout.buffer
    def say(msg):
        out.write(f"\n>>> {msg}\n".encode()); out.flush()

    rlog_pos = os.path.getsize(q.log) if os.path.exists(q.log) else 0
    name, path, pos = None, None, 0
    last_note = 0
    say("watching (Ctrl+C to stop watching; training is not affected)")
    try:
        while True:
            # runner events (stage changes, DONE, FAILED ...)
            if os.path.exists(q.log) and os.path.getsize(q.log) > rlog_pos:
                with open(q.log, 'rb') as f:
                    f.seek(rlog_pos); chunk = f.read(); rlog_pos = f.tell()
                for line in chunk.decode('utf-8', 'replace').splitlines():
                    if line.strip():
                        say(ascii_text(line.strip()))
            # current job log
            n, p = current_log(q)
            if p != path:
                name, path = n, p
                if path:
                    size = os.path.getsize(path) if os.path.exists(path) else 0
                    pos = max(0, size - back)
                    say(f"job {name}: {path}")
            if path and os.path.exists(path):
                size = os.path.getsize(path)
                if size < pos:
                    pos = 0
                if size > pos:
                    with open(path, 'rb') as f:
                        f.seek(pos); out.write(f.read()); pos = f.tell()
                    out.flush()
            if time.time() - last_note > 120:
                last_note = time.time()
                if not runner_pid(q):
                    say("runner is NOT running" + (" (STOP present)" if os.path.exists(q.stop) else
                        " - run: run_queue.py resume" if q.jobs('pending') or q.jobs('running') else
                        " (queue empty)"))
                elif not path:
                    say("runner alive, no job running (waiting for jobs)")
            time.sleep(1)
    except KeyboardInterrupt:
        say("stopped watching")


# ----------------------------------------------------------------------
# status / control
# ----------------------------------------------------------------------
def eval_listing(q, name):
    p = os.path.join(q.root, '_eval', name, 'listing.json')
    print(json.dumps(read_json(p, {}) or {}))


def eval_install(q, bundle, name):
    d = os.path.join(q.root, '_eval', name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with zipfile.ZipFile(bundle) as z:
        z.extractall(d)
    os.remove(bundle)
    n = {k: len(os.listdir(os.path.join(d, k))) for k in ('images', 'gt') if os.path.isdir(os.path.join(d, k))}
    print(f"OK evaluation set {name}: {n}")


def results_index(q):
    out = []
    for z in glob.glob(os.path.join(q.root, '*', 'results_*.zip')):
        st = os.stat(z)
        out.append({'name': os.path.basename(os.path.dirname(z)), 'path': z,
                    'size': st.st_size, 'mtime': int(st.st_mtime)})
    print(json.dumps(sorted(out, key=lambda r: r['mtime'])))


def show_status(q, lines):
    pid = runner_pid(q)
    st = read_json(q.state, {}) or {}
    print(f"Runner : {'running (PID %s)' % pid if pid else 'not running'}"
          f" | STOP {'present' if os.path.exists(q.stop) else 'no'} | disk free {free_gb(q.root):.0f} GB")
    run = q.jobs('running')
    if run:
        job = read_json(run[0], {}) or {}
        name = job.get('name')
        alive = pid_alive(st.get('child_pid')) if st.get('child_pid') else None
        print(f"Running: {name} | {st.get('phase')} since {st.get('since')}"
              + ('' if alive is None else f" | process {'alive' if alive else 'NOT alive'}")
              + ('' if pid else '  <- runner is not running: this job was interrupted'))
        t = tail(os.path.join(job.get('exp_dir', ''), f'training_{name}.log'), lines)
        if t:
            print('  ' + t.replace('\n', '\n  '))
    else:
        print("Running: -")
    pend = [read_json(p, {}).get('name') for p in q.jobs('pending')]
    print(f"Pending: {', '.join(map(str, pend)) if pend else '-'}")
    for which in ('done', 'failed'):
        items = sorted(q.jobs(which), key=os.path.getmtime)[-5:]
        if items:
            print(f"{which.capitalize():7s}:")
            for p in items:
                note = os.path.splitext(p)[0] + '.txt'
                why = ''
                if which == 'failed' and os.path.exists(note):
                    with open(note, encoding='utf-8', errors='replace') as f:
                        why = ' - ' + ascii_text(f.readline().strip())
                t = datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime('%a %d %H:%M')
                print(f"  {t}  {read_json(p, {}).get('name')}{why}")


def cancel(q, name):
    hits = [p for p in q.jobs('pending') if str(read_json(p, {}).get('name')) == str(name)]
    if not hits:
        sys.exit(f"ERROR: {name} is not pending (running jobs: use --kill)")
    for p in hits:
        move(p, q.failed, "cancelled by user")
    print(f"OK cancelled {name}")


def kill(q):
    st = read_json(q.state, {}) or {}
    rp = runner_pid(q)
    if rp:
        kill_tree(rp) if not WIN else subprocess.run(['taskkill', '/PID', str(rp), '/F'], capture_output=True)
    kill_tree(st.get('child_pid'))
    for p in q.jobs('running'):
        job = read_json(p, {}) or {}
        move(p, q.failed, "killed by user")
        stf = os.path.join(job.get('exp_dir', ''), f"status_{job.get('name')}.txt")
        if os.path.isdir(job.get('exp_dir', '')):
            with open(stf, 'w') as f:
                f.write('KILLED\n')
        print(f"OK killed {job.get('name')} (its generated data is kept; push it again to retry)")
    if os.path.exists(q.lock):
        os.remove(q.lock)
    write_json(q.state, {})
    print("runner stopped. Pending jobs stay pending: run_queue.py resume to continue.")


def check(q):
    print(f"python  : {sys.executable} ({sys.version.split()[0]})")
    for mod in ('numpy', 'scipy', 'PIL', 'yaml', 'tqdm', 'torch', 'segmentation_models_pytorch',
                'wandb', 'torchmetrics'):
        try:
            m = __import__(mod)
            print(f"  ok   {mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            print(f"  MISSING {mod}: {e.__class__.__name__}")
    try:
        import torch
        print(f"cuda    : {torch.cuda.is_available()} "
              f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")
    except Exception:
        pass
    print(f"cpus    : {os.cpu_count()}  (generator.workers should be <= cpus - 1)")
    print(f"disk    : {free_gb(q.root):.0f} GB free in {q.root}")
    print(f"runner  : {'running (PID %s)' % runner_pid(q) if runner_pid(q) else 'not running'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--start', action='store_true')
    g.add_argument('--status', action='store_true')
    g.add_argument('--enqueue', metavar='BUNDLE')
    g.add_argument('--cancel', metavar='EXP')
    g.add_argument('--stop', action='store_true')
    g.add_argument('--resume', action='store_true')
    g.add_argument('--kill', action='store_true')
    g.add_argument('--check', action='store_true')
    g.add_argument('--alive', action='store_true', help='print RUNNER_ALIVE / RUNNER_DEAD')
    g.add_argument('--write-bat', action='store_true', help='write start_runner.bat, print its path')
    g.add_argument('--diagnose', action='store_true', help='runner.log tail + scheduled task state')
    g.add_argument('--follow', action='store_true', help='live log of the running job')
    g.add_argument('--eval-listing', metavar='SET')
    g.add_argument('--eval-install', nargs=2, metavar=('ZIP', 'SET'))
    g.add_argument('--results-index', action='store_true')
    g.add_argument('--method', choices=['breakaway', 'schtasks', 'task'], help='how --start launches the runner')
    ap.add_argument('--lines', type=int, default=6)
    ap.add_argument('--wake', action='store_true', help='with --status: restart a dead runner if jobs wait')
    a = ap.parse_args()
    q = Q(a.root)
    if a.start:
        start_detached(q)
    elif a.status:
        if a.wake and not runner_pid(q) and not os.path.exists(q.stop) and (q.jobs('pending') or q.jobs('running')):
            print("runner was not running (reboot?) -> restarting it")
            start_detached(q)
        show_status(q, a.lines)
    elif a.enqueue:
        enqueue(q, a.enqueue)
    elif a.cancel:
        cancel(q, a.cancel)
    elif a.stop:
        open(q.stop, 'w').close()
        print("OK STOP set: the running job finishes, then the runner exits")
    elif a.resume:
        if os.path.exists(q.stop):
            os.remove(q.stop)
        start_detached(q)
    elif a.kill:
        kill(q)
    elif a.check:
        check(q)
    elif a.eval_listing:
        eval_listing(q, a.eval_listing)
    elif a.eval_install:
        eval_install(q, *a.eval_install)
    elif a.results_index:
        results_index(q)
    elif a.follow:
        follow(q)
    elif a.write_bat:
        print(write_bat(q))
    elif a.diagnose:
        diagnose(q)
    elif a.alive:
        print('RUNNER_ALIVE' if runner_pid(q) else 'RUNNER_DEAD')
        print('last runner.log line: ' + (tail(q.log, 1) or '-'))
    elif a.method:
        for f in ('USE_SCHTASKS', 'USE_TASK'):
            if os.path.exists(os.path.join(q.dir, f)):
                os.remove(os.path.join(q.dir, f))
        if a.method == 'schtasks':
            open(os.path.join(q.dir, 'USE_SCHTASKS'), 'w').close()
        elif a.method == 'task':
            open(os.path.join(q.dir, 'USE_TASK'), 'w').close()
        print(f"OK start method: {a.method}")
    else:
        runner(q)


if __name__ == '__main__':
    main()
