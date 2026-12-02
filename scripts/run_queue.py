#!/usr/bin/env python3
"""
Training queue for the remote GPU machine - PC side.

The queue itself runs ON THE REMOTE (scripts/remote_queue.py): it generates
each stage's dataset there, trains, deletes the data and starts the next job.
This script only sends jobs and asks for status, so your PC can be switched
off for the weekend once the jobs are pushed.

A job is a SMALL file in queue/ with only what differs from config/default.yaml
(short form, see scripts/job_spec.py; the full experiment:/stages: form also works):

    name: my_2stage_bs16          # required, new for every job
    run: pretrain+finetune        # or: single
    batch_size: 16
    pretrain: {patches: 16000, lr: 1.2e-4, epochs: 60}
    finetune: {patches: 8000, lr: 3.0e-5, epochs: 30}

Optional: keep_data: true (keep generated images), retries: 1 (re-runs after a reboot).
Unknown keys are rejected with a "did you mean" hint.

Usage (repo root):
  python scripts/run_queue.py push            send every queue/*.yaml (name order), start the runner
  python scripts/run_queue.py push queue/02_x.yaml [--force]   one file; --force overwrites an old experiment
  python scripts/run_queue.py watch           LIVE log of the running job (progress bars, errors); Ctrl+C = stop watching
  python scripts/run_queue.py status          what runs / waits / finished (+ log tail); restarts the
                                              runner if it died (e.g. Windows Update reboot)
  python scripts/run_queue.py dry-run         merged plan of every queue/*.yaml, nothing sent
  python scripts/run_queue.py check           remote python packages, GPU, CPUs, free disk
  python scripts/run_queue.py stop            finish the running job, then stop
  python scripts/run_queue.py resume          remove the stop and continue with pending jobs
  python scripts/run_queue.py cancel NAME     remove a pending job
  python scripts/run_queue.py kill            stop the running job NOW (pending jobs stay)
  python scripts/run_queue.py pull            download new results (also done by status/watch/push/resume)
  python scripts/run_queue.py evaluate NAME   re-run the evaluation of a finished experiment
  python scripts/run_queue.py autopull on|off hourly download of new results on this PC (Windows task)
  python scripts/run_queue.py compare [PREFIX] table of all downloaded results (e.g. compare s1_)

After the last stage of every job the remote runs scripts/evaluate_experiment.py
(evaluation: block of default.yaml): inference on the real images with the best and
best-loss checkpoints, confusion matrices, confusion animations, summary.csv.
Results: <remote_root>\\<exp>\\results\\ on the remote and <evaluation.local_results>\\<exp>\\ here.

Pushed files move to queue/pushed/. Results stay on the remote in
<remote_root>\\<experiment>\\ (checkpoints, logs, val predictions) and in W&B.
"""
import os
import sys
import glob
import shlex
import shutil
import zipfile
import argparse
import datetime
import subprocess
import tempfile
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.stages import deep_merge, is_staged, names_for, stage_order, resolve_stage, real_val_cfg, plan, \
    real_val_problems  # noqa: E402
from scripts.remote_utils import build_train_command  # noqa: E402

QUEUE = os.path.join(REPO, 'queue')
PUSHED = os.path.join(QUEUE, 'pushed')
GEN = os.path.join(REPO, 'config', 'generated')
# What the remote needs to GENERATE data (training needs only the train script)
CODE_DIRS = ('camera', 'physics', 'shapes', 'synthetic_gen', 'scripts', 'tools', os.path.join('config', 'materials'))
CODE_EXT = ('.py', '.csv', '.yaml', '.yml', '.txt')
GB_PER_PATCH = 0.00035


# ----------------------------------------------------------------------
# transport: ssh / scp to the Windows machine (default shell cmd.exe)
# ----------------------------------------------------------------------
class Remote:
    """Remote commands never START with a quote: Windows OpenSSH hands them to
    `cmd /c`, which strips the first and last quote of such a line."""
    def __init__(self, cfg):
        rem, exp = cfg['remote'], cfg['experiment']
        self.user, self.host = rem['user'], rem['host']
        self.target = f"{self.user}@{self.host}"
        self.home = self._home()
        self.root = self.expand(exp['remote_root'])
        self.qdir = self.join(self.root, '_queue')
        py = shlex.split(rem['train_command'].replace('\\', '/'))[0]
        self.python = self.expand(py).replace('/', '\\')

    # -- basics
    def ssh(self, command, check=False):
        r = subprocess.run(['ssh', '-o', 'ServerAliveInterval=30', self.target, command],
                           capture_output=True)
        out = (r.stdout + r.stderr).decode('utf-8', 'replace')
        if check and r.returncode != 0:
            sys.exit(f"ssh {self.target} failed ({r.returncode}): {command}\n{out}")
        return r.returncode, out

    def _home(self):
        rc, out = self.ssh('echo %USERPROFILE%', check=True)
        home = out.strip().splitlines()[-1].strip()
        if not home or '%' in home:
            sys.exit(f"could not read %USERPROFILE% on {self.host}: {out!r}")
        return home

    def expand(self, p):
        p = str(p).replace('/', '\\')
        for var in ('%USERPROFILE%', '%userprofile%', '%UserProfile%'):
            p = p.replace(var, self.home)
        return p

    @staticmethod
    def join(*parts):
        return '\\'.join(str(p).rstrip('\\/') for p in parts)

    def mkdirs(self, path):
        self.ssh(f'if not exist "{path}" mkdir "{path}"')

    def put(self, local, remote_path):
        r = subprocess.run(['scp', '-q', local, f'{self.target}:{remote_path}'])
        if r.returncode != 0:
            sys.exit(f"scp {local} -> {self.host}:{remote_path} failed")

    def get(self, remote_path, local):
        r = subprocess.run(['scp', '-q', f'{self.target}:{remote_path}', local])
        return r.returncode == 0

    def watch(self):
        """Live log in THIS terminal (progress bars included). Ctrl+C stops watching only."""
        py = f'"{self.python}"' if ' ' in self.python else self.python
        cmd = f'cd /d "{self.qdir}" && {py} -u remote_queue.py --root "{self.root}" --follow'
        try:
            subprocess.run(['ssh', '-t', '-o', 'ServerAliveInterval=30', self.target, cmd])
        except KeyboardInterrupt:
            pass

    def rq(self, *args):
        """Run remote_queue.py on the remote; returns (rc, output)."""
        a = ' '.join(f'"{x}"' if ' ' in str(x) else str(x) for x in args)
        py = f'"{self.python}"' if ' ' in self.python else self.python
        return self.ssh(f'cd /d "{self.qdir}" && {py} remote_queue.py --root "{self.root}" {a}')


class LocalRemote(Remote):
    """Test transport: the 'remote' is a local folder ($QUEUE_FAKE_REMOTE)."""
    def __init__(self, cfg):
        self.base = os.environ['QUEUE_FAKE_REMOTE']
        self.home = self.base
        self.root = os.path.join(self.base, 'queue')
        self.qdir = os.path.join(self.root, '_queue')
        self.python = sys.executable

    join = staticmethod(os.path.join)

    def mkdirs(self, path):
        os.makedirs(path, exist_ok=True)

    def put(self, local, remote_path):
        shutil.copy2(local, remote_path)

    def get(self, remote_path, local):
        shutil.copy2(remote_path, local)
        return True

    def watch(self):
        try:
            subprocess.run([self.python, os.path.join(self.qdir, 'remote_queue.py'), '--root', self.root, '--follow'])
        except KeyboardInterrupt:
            pass

    def rq(self, *args):
        r = subprocess.run([self.python, os.path.join(self.qdir, 'remote_queue.py'), '--root', self.root,
                            *map(str, args)], capture_output=True)
        return r.returncode, (r.stdout + r.stderr).decode('utf-8', 'replace')


def connect(cfg):
    return LocalRemote(cfg) if os.environ.get('QUEUE_FAKE_REMOTE') else Remote(cfg)


def bootstrap(R):
    R.mkdirs(R.join(R.qdir, 'inbox'))
    R.put(os.path.join(REPO, 'scripts', 'remote_queue.py'), R.join(R.qdir, 'remote_queue.py'))


# ----------------------------------------------------------------------
# jobs
# ----------------------------------------------------------------------
def pending_files():
    return sorted(glob.glob(os.path.join(QUEUE, '*.yaml')) + glob.glob(os.path.join(QUEUE, '*.yml')))


def load_base(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def merged_config(base_path, job_path):
    base = load_base(base_path)
    with open(job_path, encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}
    from scripts.job_spec import expand_job
    over, warnings = expand_job(raw, base)          # short keys -> full structure, typos -> error
    if warnings:
        raise ValueError("not found in default.yaml / the code (typo?): " + '; '.join(warnings))
    cfg = deep_merge(base, over)
    if not is_staged(cfg):
        raise ValueError("queue jobs need a staged config (experiment: + stages:)")
    os.makedirs(GEN, exist_ok=True)
    name = str(cfg['experiment']['name'])
    out = os.path.join(GEN, f"queue_{name}.yaml")
    with open(out, 'w', encoding='utf-8') as f:
        f.write(f"# AUTO-GENERATED by run_queue.py: {os.path.relpath(base_path, REPO)} + "
                f"{os.path.relpath(job_path, REPO)}\n")
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return cfg, out


def add_code(z):
    for d in CODE_DIRS:
        for dirpath, dirnames, files in os.walk(os.path.join(REPO, d)):
            dirnames[:] = [x for x in dirnames if x != '__pycache__']
            for f in files:
                if f.endswith(CODE_EXT):
                    full = os.path.join(dirpath, f)
                    z.write(full, os.path.join('code', os.path.relpath(full, REPO)))


def build_bundle(cfg, job_path, force, tmpdir):
    """Zip with code snapshot, resolved configs, train script, external checkpoints,
    real validation tiles and manifest.json. Returns (zip path, manifest)."""
    name = str(cfg['experiment']['name'])
    order = stage_order(cfg)
    exp = cfg['experiment']
    rem = cfg['remote']
    train_script = rem['train_script_local'].replace('\\', '/')
    gen_workers = int(cfg['generator'].get('workers', 1) or 1)

    stages, extra_files, resolved = [], {}, {}
    for s in order:
        sc = resolve_stage(cfg, s)
        resolved[s] = sc
        n = names_for(name, s)
        local_cfg = os.path.join(GEN, n['config_file'])
        with open(local_cfg, 'w', encoding='utf-8') as f:
            f.write(f"# AUTO-GENERATED by run_queue.py (experiment {name}, stage {s})\n")
            yaml.safe_dump(sc, f, sort_keys=False, allow_unicode=True)
        stages.append({'stage': s, 'config': os.path.join('config', n['config_file']),
                       'config_file': n['config_file'], 'dataset': n['dataset'],
                       'n_patches': int(sc['generator']['n_patches']),
                       'train_cmd': build_train_command(sc['remote']['train_command'],
                                                        f"config\\{n['config_file']}")})
        model = sc['training']['model']
        if model.get('pretrained') and not model.get('pretrained_on_remote'):
            p = os.path.expandvars(model['pretrained_path'])
            if not os.path.exists(p):
                raise FileNotFoundError(f"[{s}] init_from checkpoint not found on this PC: {p}")
            extra_files[os.path.basename(p.replace('\\', '/'))] = p
            if os.path.exists(p + '.meta.json'):
                extra_files[os.path.basename(p.replace('\\', '/')) + '.meta.json'] = p + '.meta.json'

    rv = real_val_cfg(cfg)
    rv_dir, rv_info = None, None
    if not rv:
        print("  [real_val] OFF (experiment.real_val.enabled: false) -> this job saves NO best_real checkpoint")
    else:       # real images live on the PC / network drive: tile them here, ship the tiles
        rv_info = real_val_preflight(rv, resolved, train_script)
        import numpy as np
        from physics.factory import create_pipeline
        from tools.make_real_val import build_real_val
        sc0 = resolved[order[0]]
        rv_dir = os.path.join(tmpdir, rv['remote_subdir'])
        target = np.array(create_pipeline(sc0)[0](0), dtype=np.float32)
        from scripts.stages import split_real_ids
        sel_ids, held_ids = split_real_ids(rv['images'], rv['gt'], rv)
        if not sel_ids:
            raise RuntimeError(f"experiment.real_val: no image with ground truth in {rv['images']} / {rv['gt']}")
        print(f"  [real_val] {len(sel_ids)} images pick best_real during training, "
              f"{len(held_ids)} held out for the honest score")
        n_tiles = build_real_val(rv['images'], rv['gt'], rv_dir, target, sc0['generator']['patch_size'],
                                 sel_ids, sc0['generator'].get('substrate_estimate', 'mode'), rv['ignore_boundary'])
        if n_tiles == 0:
            raise RuntimeError("experiment.real_val: no tiles written (check images / gt paths)")
        rv_info.update(n_tiles=n_tiles, select_ids=sel_ids, heldout_ids=held_ids)

    manifest = {
        'evaluation': eval_settings(cfg),
        'name': name, 'pushed': datetime.datetime.now().isoformat(timespec='seconds'),
        'job_file': os.path.basename(job_path), 'stages': stages, 'workers': gen_workers,
        'keep_data': bool(exp.get('keep_data', False)), 'retries': int(exp.get('retries', 1)),
        'force': bool(force),
        'disk_gb': round(sum(st['n_patches'] for st in stages) * GB_PER_PATCH, 1),
        'real_val': rv_info,           # None = disabled; remote_queue.py checks the tiles arrived
    }
    zpath = os.path.join(tmpdir, f'{name}.zip')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        add_code(z)
        z.write(os.path.join(REPO, train_script), os.path.basename(train_script))
        for st in stages:
            z.write(os.path.join(GEN, st['config_file']), os.path.join('config', st['config_file']))
        for arc, p in extra_files.items():
            z.write(p, arc)
        if rv_dir:
            n_zip = 0
            for dirpath, _, files in os.walk(rv_dir):
                for f in files:
                    full = os.path.join(dirpath, f)
                    z.write(full, os.path.join(rv['remote_subdir'], os.path.relpath(full, rv_dir)))
                    n_zip += os.path.basename(dirpath) == 'images'
            if n_zip != rv_info['n_tiles']:
                raise RuntimeError(f"experiment.real_val: {n_zip} tiles in the bundle, expected {rv_info['n_tiles']}")
            print(f"  [real_val] ON: {rv_info['n_tiles']} tiles -> <exp>\\{rv['remote_subdir']}\\ | best_real = "
                  f"mIoU {rv['select_classes']} with {rv['ignore_boundary']} px GT boundary ignored | "
                  f"checkpoints {', '.join(rv_info['checkpoints'].values())}")
        import json
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    return zpath, manifest


def real_val_preflight(rv, resolved, train_script):
    """real_val is enabled: everything that must be true for best_real to exist.
    Any problem stops the push (nothing is sent) instead of a run without best_real."""
    problems = []
    for k in ('images', 'gt'):
        if not os.path.isdir(rv[k]):
            problems.append(f"experiment.real_val.{k} not reachable from this PC: {rv[k]}")
    for s, sc in resolved.items():
        problems += [f"[{s}] {p}" for p in real_val_problems(sc, rv)]
    try:
        with open(os.path.join(REPO, train_script), encoding='utf-8', errors='replace') as f:
            if 'save_best' not in f.read():
                problems.append(f"{train_script} does not support extra_val save_best (old training script?)")
    except OSError as e:
        problems.append(f"train script not readable: {e}")
    if problems:
        raise RuntimeError("experiment.real_val is enabled but best_real would NOT be produced:\n    "
                           + "\n    ".join(problems))
    return {'name': rv['name'], 'dir': rv['remote_subdir'], 'select_classes': rv['select_classes'],
            'ignore_boundary': rv['ignore_boundary'],
            'checkpoints': {s: os.path.splitext(sc['training']['model']['save_path'])[0] + f"_best_{rv['name']}.pth"
                            for s, sc in resolved.items()}}


# ----------------------------------------------------------------------
# evaluation after training + results back to the PC
# ----------------------------------------------------------------------
def eval_cfg(cfg):
    """evaluation block with defaults (images / gt default to experiment.real_val)."""
    ev = dict(cfg.get('evaluation') or {})
    if not ev.get('enabled', True):
        return None
    rv = (cfg.get('experiment') or {}).get('real_val') or {}
    for k in ('images', 'gt'):
        if not ev.get(k):
            ev[k] = rv.get(k)
    if not ev.get('local_results'):
        ev['local_results'] = os.path.join(cfg['experiment']['local_root'], 'results')
    return ev


def eval_set_name(ev):
    import hashlib
    return 'set_' + hashlib.sha1(f"{ev.get('images')}|{ev.get('gt')}".encode()).hexdigest()[:8]


def eval_settings(cfg):
    ev = eval_cfg(cfg)
    if not ev:
        return None
    st = ev.get('stages', 'all')
    sel, held = None, None
    rv = real_val_cfg(cfg)
    if rv and ev.get('images') and os.path.isdir(ev['images']) and ev.get('gt') and os.path.isdir(ev['gt']):
        from scripts.stages import split_real_ids
        sel, held = split_real_ids(ev['images'], ev['gt'], rv)
    cks = list(ev.get('checkpoints') or ['best', 'best_loss', 'best_real'])
    if rv and f"best_{rv['name']}" not in cks:
        cks.append(f"best_{rv['name']}")
        print(f"  [evaluation] real_val is on: best_{rv['name']} added to evaluation.checkpoints {cks}")
    return {'set': eval_set_name(ev), 'select_ids': sel, 'heldout_ids': held,
            'checkpoints': cks,
            'ignore_boundary': ev.get('ignore_boundary', [0, 2]), 'animation': ev.get('animation', True),
            'stages': st if isinstance(st, list) else 'all', 'inference_args': ev.get('inference_args', ''),
            'pull_checkpoints': bool(ev.get('pull_checkpoints', False)),
            'augment_d4': bool(ev.get('augment_d4', True))}


_SYNCED = set()


def sync_eval_set(R, cfg, tmpdir):
    """Copy the real images + ground truth to <remote_root>\\_eval\\<set> once
    (again only when files change). The remote may not see S:, so it gets a copy."""
    ev = eval_cfg(cfg)
    if not ev:
        return
    name = eval_set_name(ev)
    if name in _SYNCED:
        return
    import json
    listing = {}
    for sub, d in (('images', ev.get('images')), ('gt', ev.get('gt'))):
        if not d or not os.path.isdir(d):
            print(f"  [evaluation] {sub} folder not reachable from this PC: {d} "
                  f"(the copy already on the remote, if any, is used)")
            return
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')):
                st = os.stat(os.path.join(d, f))
                listing[f"{sub}/{f}"] = [st.st_size, int(st.st_mtime)]
    check_eval_pairs(ev['images'], ev['gt'])
    rc, out = R.rq('--eval-listing', name)
    try:
        remote = json.loads(out.strip().splitlines()[-1])
    except Exception:
        remote = None
    if remote == listing:
        _SYNCED.add(name)
        return
    zpath = os.path.join(tmpdir, f'eval_{name}.zip')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for rel in listing:
            sub, f = rel.split('/', 1)
            z.write(os.path.join(ev['images'] if sub == 'images' else ev['gt'], f), rel)
        z.writestr('listing.json', json.dumps(listing))
    print(f"  [evaluation] uploading the real image set ({len(listing)} files, "
          f"{os.path.getsize(zpath) / 1e6:.1f} MB) ...")
    remote_zip = R.join(R.qdir, 'inbox', os.path.basename(zpath))
    R.put(zpath, remote_zip)
    print('  ' + R.rq('--eval-install', remote_zip, name)[1].strip())
    _SYNCED.add(name)


def check_eval_pairs(images, gt):
    """Every real image needs a ground-truth mask of the SAME size (NNNN_mask.png or
    NNNN.png). A full-size GT for a cropped image gives a meaningless confusion matrix."""
    from PIL import Image
    exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
    bad, missing, ok = [], [], 0
    for f in sorted(os.listdir(images)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in exts:
            continue
        g = next((os.path.join(gt, c) for c in (f"{stem}_mask.png", f"{stem}.png")
                  if os.path.exists(os.path.join(gt, c))), None)
        if g is None:
            missing.append(f)
            continue
        si, sg = Image.open(os.path.join(images, f)).size, Image.open(g).size
        if si != sg:
            bad.append(f"{f} {si[0]}x{si[1]} vs {os.path.basename(g)} {sg[0]}x{sg[1]}")
        else:
            ok += 1
    if bad:
        sys.exit("evaluation: image and ground-truth sizes differ (wrong gt folder in default.yaml?):\n  "
                 + "\n  ".join(bad[:10]))
    if not ok:
        sys.exit(f"evaluation: no image in {images} has a ground truth in {gt}")
    if missing:
        print(f"  [evaluation] {len(missing)} image(s) without ground truth (inferred, not scored): {missing[:5]}")


def pull(R, cfg, quiet=False):
    """Download results_<exp>.zip of every evaluated experiment that is new or
    changed since the last pull into <local_results>\\<exp>\\."""
    import json
    ev = eval_cfg(cfg) or {}
    root = ev.get('local_results') or os.path.join(cfg['experiment']['local_root'], 'results')
    rc, out = R.rq('--results-index')
    try:
        index = json.loads(out.strip().splitlines()[-1])
    except Exception:
        if not quiet:
            print(f"could not read the results index: {out.strip()[-300:]}")
        return []
    got = []
    for r in index:
        dst = os.path.join(root, r['name'])
        marker = os.path.join(dst, '.pulled.json')
        try:
            old = json.load(open(marker))
        except Exception:
            old = {}
        if old.get('mtime') == r['mtime'] and old.get('size') == r['size']:
            continue
        os.makedirs(dst, exist_ok=True)
        tmpzip = os.path.join(dst, '_download.zip')
        if not R.get(r['path'], tmpzip):
            print(f"  could not download {r['path']}")
            continue
        with zipfile.ZipFile(tmpzip) as z:
            for m in z.namelist():
                rel = m[len('results/'):] if m.startswith('results/') else m
                if not rel or rel.endswith('/'):
                    continue
                target = os.path.join(dst, *rel.split('/'))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with z.open(m) as src, open(target, 'wb') as f:
                    shutil.copyfileobj(src, f)
        os.remove(tmpzip)
        json.dump({'mtime': r['mtime'], 'size': r['size'], 'remote': r['path']}, open(marker, 'w'))
        got.append(dst)
        print(f"results of {r['name']} -> {dst}")
    if not got and not quiet:
        print(f"results: nothing new (local folder: {root})")
    return got


def compare(cfg, prefix='', boundary=2, checkpoint='best', eval_set='original'):
    """One table of every downloaded experiment (real images): mIoU 1-3, IoU 1L/2L/3L/bulk,
    best / run / planned epochs. Rows whose name contains 'base' give the noise floor."""
    import csv
    ev = eval_cfg(cfg) or {}
    root = ev.get('local_results') or os.path.join(cfg['experiment']['local_root'], 'results')
    rows = []
    for p in sorted(glob.glob(os.path.join(root, '*', 'summary.csv'))):
        name = os.path.basename(os.path.dirname(p))
        if prefix and not name.startswith(prefix):
            continue
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                if r.get('checkpoint') == checkpoint and str(r.get('ignore_boundary_px')) == str(boundary) \
                        and (r.get('eval_set') or 'original').startswith(eval_set):
                    rows.append({'experiment': name, **r})
    if not rows:
        sys.exit(f"no summary.csv in {root} matching '{prefix}' (run pull first)")

    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float('nan')
    rows.sort(key=lambda r: -f(r.get('mIoU_1-3')))
    base = [f(r['mIoU_1-3']) for r in rows if 'base' in r['experiment']]
    print(f"real images ({eval_set}) | checkpoint {checkpoint} | boundary {boundary} px ignored | "
          f"sorted by mIoU 1-3\n")
    print(f"{'experiment':28s} {'stage':9s} {'mIoU1-3':>8s} {'95% (images)':>13s} {'1L':>6s} {'2L':>6s} "
          f"{'3L':>6s} {'bulk':>6s} {'synth':>6s} {'best/run/plan ep':>17s}")
    for r in rows:
        ep = f"{r.get('best_epoch', '')}/{r.get('epochs_run', '')}/{r.get('epochs_planned', '')}"
        ci = f"{f(r.get('mIoU_1-3_ci95_low')):.3f}-{f(r.get('mIoU_1-3_ci95_high')):.3f}"
        print(f"{r['experiment'][:28]:28s} {r['stage'][:9]:9s} {f(r['mIoU_1-3']):8.3f} {ci:>13s} {f(r['IoU_1L']):6.3f} "
              f"{f(r['IoU_2L']):6.3f} {f(r['IoU_3L']):6.3f} {f(r['IoU_Bulk']):6.3f} "
              f"{f(r.get('val_synth_mIoU_1-3')):6.3f} {ep:>17s}")
    if len(base) >= 2:
        import statistics
        print(f"\nnoise floor from {len(base)} 'base' runs: mIoU 1-3 = {statistics.mean(base):.3f} "
              f"+- {statistics.pstdev(base):.3f} (range {min(base):.3f}-{max(base):.3f}). "
              f"Differences inside this range are not meaningful.")
    out = os.path.join(root, f"comparison{'_' + prefix if prefix else ''}.csv")
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\ntable saved: {out}")


def auto_pull(R, cfg):
    try:
        pull(R, cfg, quiet=True)
    except Exception as e:                       # never block status/push because of a download
        print(f"(results download skipped: {e})")


def evaluate_cmd(base_path, names):
    """Re-run the evaluation of finished experiments (e.g. older ones, or after
    changing the evaluation settings) on the remote, as a queue job."""
    if not names:
        sys.exit("evaluate needs one or more experiment names")
    cfg = load_base(base_path)
    ev = eval_settings(cfg)
    if not ev:
        sys.exit("evaluation.enabled is false in config/default.yaml")
    R = connect(cfg)
    bootstrap(R)
    import json
    with tempfile.TemporaryDirectory() as tmp:
        sync_eval_set(R, cfg, tmp)
        for name in names:
            zpath = os.path.join(tmp, f'{name}_eval.zip')
            with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
                add_code(z)
                z.writestr('manifest.json', json.dumps({'name': name, 'eval_only': True, 'evaluation': ev}))
            remote_zip = R.join(R.qdir, 'inbox', os.path.basename(zpath))
            R.put(zpath, remote_zip)
            print(R.rq('--enqueue', remote_zip)[1].strip())
    start_and_verify(R)


def autopull_task(on):
    """Windows scheduled task on THIS PC: download new results every hour while
    the PC is on (runs only when you are logged on, no password needed)."""
    name = 'FlakeResultsPull'
    if not on:
        r = subprocess.run(['schtasks', '/Delete', '/F', '/TN', name], capture_output=True, text=True)
        print((r.stdout or r.stderr).strip())
        return
    bat = os.path.join(QUEUE, 'pull_results.bat')
    with open(bat, 'w', newline='\r\n') as f:
        f.write(f'@echo off\ncd /d "{REPO}"\n"{sys.executable}" -m scripts.run_queue pull '
                f'>> "{os.path.join(QUEUE, "pull.log")}" 2>&1\n')
    r = subprocess.run(['schtasks', '/Create', '/F', '/TN', name, '/TR', f'"{bat}"', '/SC', 'HOURLY'],
                       capture_output=True, text=True)
    print((r.stdout or r.stderr).strip())
    if r.returncode == 0:
        print("Every hour this PC downloads new results (log: queue\\pull.log). Turn off: autopull off")


def push(base_path, files, force):
    files = files or pending_files()
    if not files:
        sys.exit("nothing to push: queue/ has no .yaml files")
    jobs = []
    for jp in files:                       # validate everything before sending anything
        try:
            cfg, _ = merged_config(base_path, jp)
            stage_order(cfg)
            jobs.append((jp, cfg))
        except Exception as e:
            sys.exit(f"{os.path.basename(jp)}: invalid - {e}")
    names = [str(c['experiment']['name']) for _, c in jobs]
    if len(set(names)) != len(names):
        sys.exit(f"duplicate experiment names in the queue: {names}")

    R = connect(jobs[0][1])
    bootstrap(R)
    auto_pull(R, jobs[0][1])
    os.makedirs(PUSHED, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for jp, cfg in jobs:
            sync_eval_set(R, cfg, tmp)
            name = str(cfg['experiment']['name'])
            print(f"> {os.path.basename(jp)} -> experiment {name}: stages {stage_order(cfg)}")
            try:
                zpath, man = build_bundle(cfg, jp, force, tmp)
            except RuntimeError as e:
                sys.exit(f"  {name} NOT queued (job file left in queue/):\n  ERROR {e}")
            remote_zip = R.join(R.qdir, 'inbox', os.path.basename(zpath))
            print(f"  uploading bundle ({os.path.getsize(zpath) / 1e6:.1f} MB) ...")
            R.put(zpath, remote_zip)
            rc, out = R.rq('--enqueue', remote_zip)
            print('  ' + out.strip().replace('\n', '\n  '))
            if rc != 0 or 'OK queued' not in out:
                sys.exit(f"  {name} NOT queued (job file left in queue/)")
            shutil.move(jp, os.path.join(PUSHED, os.path.basename(jp)))
    start_and_verify(R)
    print("\nAll jobs are on the remote. The PC can sleep now; check with: python scripts/run_queue.py status")


def start_and_verify(R):
    """Start the runner and check from a NEW ssh session that it survived the end
    of the first one (what matters for the weekend). Methods are tried in order
    until one works; the working one is remembered on the remote:
      breakaway  detached process (no password, no admin)
      task       scheduled task with your stored password (after setup-runner)
      schtasks   scheduled task 'interactive only': works while you have a
                 session open on the remote (e.g. an RDP session left
                 DISCONNECTED, not signed out)"""
    import time
    for method in ('breakaway', 'task', 'schtasks'):
        R.rq('--method', method)
        rc, start_out = R.rq('--start')
        print(start_out.strip())
        if rc != 0:
            print(f"  [{method}] could not start")
            continue
        if 'already running' in start_out:
            print("runner already running")
            return
        time.sleep(10)
        _, alive_out = R.rq('--alive')
        if 'RUNNER_ALIVE' in alive_out:
            print(f"runner verified alive from a new ssh session (method: {method})")
            return
        print(f"  [{method}] runner not alive after the ssh session ended | "
              + alive_out.strip().splitlines()[-1])
    print("\nNo start method kept the runner alive. Diagnosis:")
    print(R.rq('--diagnose')[1].strip())
    sys.exit("\nSee README (\"Starting the runner on Windows\") and the docstring of start_and_verify.")


def setup_runner(R):
    """Create the scheduled task FlakeQueueRunner on the remote with YOUR stored
    password, so it runs whether or not you are logged on there (the only way a
    non-admin can start a process that outlives ssh when breakaway/WMI are blocked).
    The password prompt comes from schtasks on the remote (ssh -t); this script never sees it."""
    rc, out = R.rq('--write-bat')
    bat = out.strip().splitlines()[-1].strip()
    print(f"Creating task FlakeQueueRunner -> {bat}")
    print("schtasks will ask for YOUR Windows password on the remote (typed characters are not shown):")
    cmd = (f'schtasks /Create /F /TN FlakeQueueRunner /TR "{bat}" /SC ONCE /ST 23:59 '
           f'/RU %USERDOMAIN%\\%USERNAME% /RP *')
    r = subprocess.run(['ssh', '-t', R.target, cmd])
    if r.returncode != 0:
        sys.exit("task NOT created (wrong password, or your account lacks 'Log on as a batch job': "
                 "ask the admin of the remote to create it, see the docstring)")
    R.rq('--method', 'task')
    print("OK. From now on the runner is started through this task. Run: python -m scripts.run_queue resume")


def dry_run(base_path):
    for jp in pending_files():
        try:
            cfg, path = merged_config(base_path, jp)
            print(f"=== {os.path.basename(jp)} -> {path}")
            print(plan(cfg, stage_order(cfg)) + "\n")
        except Exception as e:
            print(f"=== {os.path.basename(jp)}: INVALID - {e}\n")


def main():
    for s in (sys.stdout, sys.stderr):          # never crash on a non-cp1252 character again
        try:
            s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['push', 'status', 'watch', 'dry-run', 'check', 'stop', 'resume', 'cancel', 'kill',
                                       'setup-runner', 'diagnose', 'pull', 'evaluate', 'autopull', 'compare'])
    ap.add_argument('args', nargs='*', help='push: job files (default all queue/*.yaml); cancel: experiment name')
    ap.add_argument('--base', default=os.path.join(REPO, 'config', 'default.yaml'))
    ap.add_argument('--force', action='store_true', help='push: overwrite an existing experiment folder')
    ap.add_argument('--lines', type=int, default=6, help='status: log lines to show')
    ap.add_argument('--no-wake', action='store_true', help='status: do not restart a dead runner')
    ap.add_argument('--boundary', type=int, default=2, help='compare: ignore_boundary setting to show')
    ap.add_argument('--checkpoint', default='best', help='compare: best | best_loss')
    ap.add_argument('--eval-set', default='original', help='compare: original | d4 (8 orientations)')
    a = ap.parse_args()

    if a.command == 'push':
        return push(a.base, a.args, a.force)
    if a.command == 'dry-run':
        return dry_run(a.base)
    if a.command == 'evaluate':
        return evaluate_cmd(a.base, a.args)
    if a.command == 'compare':
        return compare(load_base(a.base), (a.args or [''])[0], a.boundary, a.checkpoint, a.eval_set)
    if a.command == 'autopull':
        return autopull_task((a.args or ['on'])[0].lower() != 'off')

    base_cfg = load_base(a.base)
    R = connect(base_cfg)
    bootstrap(R)                                  # keeps the remote runner code up to date
    if a.command == 'pull':
        pull(R, base_cfg)
        return
    if a.command in ('status', 'watch', 'resume'):
        auto_pull(R, base_cfg)                    # finished results land on this PC by themselves
    if a.command == 'setup-runner':
        return setup_runner(R)
    if a.command == 'diagnose':
        print(R.rq('--diagnose')[1].strip())
        return
    if a.command == 'watch':
        return R.watch()
    if a.command == 'status':
        rc, out = R.rq('--status', '--lines', a.lines, *([] if a.no_wake else ['--wake']))
    elif a.command == 'cancel':
        if not a.args:
            sys.exit("cancel needs the experiment name")
        rc, out = R.rq('--cancel', a.args[0])
    elif a.command == 'resume':
        R.rq('--resume')
        return start_and_verify(R)
    else:
        rc, out = R.rq(f'--{a.command}')
    print(out.strip())
    sys.exit(rc)


if __name__ == '__main__':
    main()
