# scripts/stages.py
"""Two-stage (or N-stage) experiments from ONE config file.

config/default.yaml keeps the shared settings (physics, generator, training
defaults, remote machine). Two extra blocks describe the experiment:

    experiment:
      name: "demo"                   # id for folders, checkpoints and the W&B group
      local_root:  "runs"            # this machine
      remote_root: "%USERPROFILE%\\Desktop\\queue"   # GPU machine (remote queue only)
      wandb_project: "flake-layer-identification"
      run: [pretrain, finetune]      # stages run by default, in this order

    stages:
      pretrain:  {generator: {...}, training: {...}}
      finetune:  {init_from: pretrain, extra_val: [pretrain], generator: {...}, training: {...}}

resolve_stage(config, stage) returns a complete, ordinary config (the shape
models/train_v6_deeplab.py reads) with:
  * the stage's overrides deep-merged onto the shared settings;
  * every path/name derived from experiment.name + stage name
    (dataset folders, checkpoint, val-prediction dir, CSV log, W&B run);
  * training.model.pretrained / pretrained_path set from init_from;
  * training.extra_val: other stages' validation sets to evaluate every epoch;
  * training.wandb: project / group / job_type / name / tags / parent;
  * experiment.real_val (optional): real Raman-labelled images, normalized and
    tiled once per experiment (tools/make_real_val.py), added to EVERY stage as
    extra_val 'real' with select: false (never steers the main 'best' checkpoint)
    and save_best: true (own checkpoint <ckpt stem>_best_real.pth, picked on
    mIoU over real_val.select_classes, default 1-3, with real_val.ignore_boundary
    px around GT edges ignored, default 2 = what `compare` ranks by default).

Physics blocks (wl, substrate, flake, camera, illuminant) can NOT be
overridden per stage: both stages must share the same colour model and hence
the same substrate-normalization target.
"""
import os
import copy

PHYSICS_KEYS = ('wl', 'substrate', 'flake', 'camera', 'illuminant')
STAGE_KEYS = ('generator', 'split', 'training', 'remote',
              'init_from', 'extra_val', 'description')


def deep_merge(base, override):
    """Recursive dict merge; values in `override` win. Inputs are not modified."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def win_join(*parts):
    """Join path pieces with '\\'. Used for paths that are read on the (Windows)
    GPU machine or relative to the training folder; the training script turns
    '\\' into '/' on Linux/macOS, so the same resolved config runs anywhere."""
    parts = [str(p).rstrip('\\/') for p in parts if p not in (None, '')]
    return '\\'.join(parts)


def is_staged(config):
    return bool(config.get('experiment')) and bool(config.get('stages'))


def stage_order(config, requested=None):
    """Stages to run, in order. `requested` (e.g. from --stages) wins over experiment.run."""
    defined = list((config.get('stages') or {}).keys())
    order = list(requested or (config.get('experiment') or {}).get('run') or defined)
    unknown = [s for s in order if s not in defined]
    if unknown:
        raise KeyError(f"Unknown stage(s) {unknown}; defined in config: {defined}")
    return order


def names_for(exp_name, stage):
    """Every derived name, in one place (also used to point one stage at another)."""
    tag = f"{exp_name}_{stage}"
    return {
        'tag': tag,
        'dataset': f"synthetic_data_{tag}",
        'ckpt': f"{tag}_deeplabv3_best.pth",
        'val_pred_dir': f"val_predictions_{tag}",
        'log_file': f"training_log_{tag}.csv",
        'run_name': f"{exp_name}-{stage}",          # W&B run name
        'artifact': f"{exp_name}-{stage}-best",     # W&B model artifact (best mIoU checkpoint)
        'config_file': f"{tag}.yaml",               # resolved config written by run_pipeline
    }


def real_val_cfg(config):
    """experiment.real_val with defaults, or None if absent/disabled."""
    exp = config.get('experiment') or {}
    rv = exp.get('real_val')
    if not rv or not rv.get('enabled', True):
        return None
    for k in ('images', 'gt'):
        if not rv.get(k):
            raise KeyError(f"experiment.real_val.{k} is required")
    name = rv.get('name', 'real')
    return {'name': name, 'images': rv['images'], 'gt': rv['gt'], 'ids': rv.get('ids'),
            'select_fraction': float(rv.get('select_fraction', 0.5)),
            'select_ids': rv.get('select_ids'),
            'heldout_ids': rv.get('heldout_ids'),
            'select_classes': [int(c) for c in rv.get('select_classes', [1, 2, 3])],
            'ignore_boundary': int(rv.get('ignore_boundary', 2)),
            'remote_subdir': rv.get('remote_subdir', f"{name}_val"),
            'local_dir': rv.get('local_dir') or os.path.join(exp['local_root'], f"{name}_val_{exp['name']}")}


def split_real_ids(images_dir, gt_dir, rv):
    """Real images with ground truth -> (select, heldout) lists of ids.
    select : used during training to pick the best_real checkpoint;
    heldout: NEVER used for any choice -> the honest real-image score.
    Fixed per image (hash of the name), so adding images never reshuffles the old ones.
    rv.heldout_ids (explicit list): held out, every other image selects;
    rv.select_ids (explicit list): selects, every other image held out;
    otherwise select_fraction (hash). rv.ids restricts the pool."""
    import hashlib
    exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
    ids = []
    for f in sorted(os.listdir(images_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() in exts and any(os.path.exists(os.path.join(gt_dir, c))
                                       for c in (f"{stem}_mask.png", f"{stem}.png")):
            ids.append(stem)
    if rv.get('ids'):
        ids = [i for i in ids if i in set(map(str, rv['ids']))]
    if rv.get('select_ids') and rv.get('heldout_ids'):
        raise ValueError("experiment.real_val: set select_ids OR heldout_ids, not both")
    for key in ('select_ids', 'heldout_ids'):
        missing = [str(i) for i in rv.get(key) or [] if str(i) not in ids]
        if missing:
            raise ValueError(f"experiment.real_val.{key}: {missing} not found among the images "
                             f"with ground truth in {images_dir}")
    if rv.get('heldout_ids'):
        sel = [i for i in ids if i not in set(map(str, rv['heldout_ids']))]
    elif rv.get('select_ids'):
        sel = [i for i in ids if i in set(map(str, rv['select_ids']))]
    else:
        frac = rv.get('select_fraction', 0.5)
        sel = [i for i in ids if int(hashlib.sha1(i.encode()).hexdigest(), 16) % 1000 < frac * 1000]
        if ids and frac > 0 and not sel:
            sel = ids[:1]
    held = [i for i in ids if i not in sel]
    return sel, held


def resolve_stage(config, stage):
    exp = config.get('experiment') or {}
    stages = config.get('stages') or {}
    if 'name' not in exp:
        raise KeyError("experiment.name is required")
    if stage not in stages:
        raise KeyError(f"Stage '{stage}' not defined; available: {list(stages)}")
    for key in ('local_root', 'remote_root'):
        if key not in exp:
            raise KeyError(f"experiment.{key} is required")

    exp_name = str(exp['name'])
    over = copy.deepcopy(stages[stage] or {})

    bad = [k for k in over if k in PHYSICS_KEYS]
    if bad:
        raise ValueError(
            f"Stage '{stage}' overrides {bad}. Physics settings must be shared by all "
            f"stages (they define the substrate-normalization target); change them at "
            f"the top level of the config instead.")
    unknown = [k for k in over if k not in STAGE_KEYS]
    if unknown:
        raise ValueError(f"Stage '{stage}': unknown keys {unknown}; allowed: {list(STAGE_KEYS)}")

    init_from = over.pop('init_from', None)
    extra_val = over.pop('extra_val', None) or []
    description = over.pop('description', None)

    base = {k: v for k, v in config.items() if k not in ('stages', 'experiment')}
    cfg = deep_merge(base, over)
    n = names_for(exp_name, stage)

    # ---- data / remote paths ----
    gen = cfg.setdefault('generator', {})
    gen['output_dir'] = os.path.join(exp['local_root'], n['dataset'])      # this machine
    rem = cfg.setdefault('remote', {})
    rem['remote_base'] = win_join(exp['remote_root'], exp_name)
    rem['dataset_subdir'] = n['dataset']

    tr = cfg.setdefault('training', {})
    tr['data'] = {
        'train_img':  win_join(n['dataset'], 'images'),
        'train_mask': win_join(n['dataset'], 'masks'),
        'val_img':    win_join(n['dataset'], 'val', 'images'),
        'val_mask':   win_join(n['dataset'], 'val', 'masks'),
    }
    model = tr.setdefault('model', {})
    model['save_path'] = n['ckpt']
    tr['output'] = {'val_pred_dir': n['val_pred_dir'], 'log_file': n['log_file']}

    # ---- W&B: one group per experiment, one job_type per stage ----
    wb = {
        'project': exp.get('wandb_project', tr.get('wandb_project', 'flake-layer-identification')),
        'group': exp_name,
        'job_type': stage,
        'name': n['run_name'],
        'tags': [exp_name, stage] + list(exp.get('wandb_tags') or []),
        'artifact': n['artifact'],
        'notes': description or exp.get('notes'),
        'epoch_offset': 0,
    }

    # ---- initialisation ----
    if init_from:
        if init_from in stages:                               # another stage of this experiment
            if init_from == stage:
                raise ValueError(f"Stage '{stage}' cannot init_from itself")
            parent = names_for(exp_name, init_from)
            parent_cfg_epochs = deep_merge(base, stages[init_from] or {}) \
                .get('training', {}).get('hyperparams', {}).get('epochs', 0)
            model['pretrained'] = True
            model['pretrained_path'] = parent['ckpt']         # saved in remote_base by that stage
            model['pretrained_on_remote'] = True              # nothing to upload
            wb['parent'] = {'stage': init_from, 'run_name': parent['run_name'],
                            'artifact': parent['artifact']}
            wb['epoch_offset'] = int(parent_cfg_epochs or 0)
        else:                                                 # path to an existing checkpoint
            model['pretrained'] = True
            model['pretrained_path'] = str(init_from)
            model['pretrained_on_remote'] = False             # uploaded by the launcher
            wb['parent'] = {'checkpoint': str(init_from)}
    else:
        model['pretrained'] = False
        model.pop('pretrained_on_remote', None)
    tr['wandb'] = wb

    # ---- extra validation sets (e.g. the no-overlap val set during the fine-tune) ----
    ev_list = []
    for ev in extra_val:
        if isinstance(ev, str):
            if ev not in stages:
                raise KeyError(f"extra_val '{ev}' is not a stage name")
            d = names_for(exp_name, ev)['dataset']
            ev_list.append({'name': ev,
                            'img': win_join(d, 'val', 'images'),
                            'mask': win_join(d, 'val', 'masks'),
                            'select': True})
        elif isinstance(ev, dict) and {'name', 'img', 'mask'} <= set(ev):
            ev_list.append({'select': True, **ev})
        else:
            raise ValueError(f"extra_val entries must be a stage name or {{name, img, mask}}: {ev}")
    rv = real_val_cfg(config)
    if rv:
        ev_list.append({'name': rv['name'],
                        'img': win_join(rv['remote_subdir'], 'images'),
                        'mask': win_join(rv['remote_subdir'], 'masks'),
                        'select': False,          # never steers the main 'best' checkpoint
                        'save_best': True,        # but gets its own _best_<name>.pth
                        'save_best_classes': rv['select_classes']})
    tr['extra_val'] = ev_list

    cfg['experiment'] = {**{k: v for k, v in exp.items() if k != 'run'},
                         'stage': stage, 'init_from': init_from}
    return cfg


def real_val_problems(stage_cfg, rv):
    """Empty list if a resolved stage config will produce <ckpt stem>_best_<name>.pth,
    else what is wrong. Used by run_queue push so best_real can never be lost silently."""
    if not rv:
        return []
    evs = [e for e in (stage_cfg.get('training') or {}).get('extra_val') or [] if e.get('name') == rv['name']]
    if not evs:
        return [f"training.extra_val has no '{rv['name']}' entry"]
    out = []
    if not evs[0].get('save_best'):
        out.append(f"extra_val '{rv['name']}' has save_best false")
    if not str(evs[0].get('img', '')).replace('/', '\\').startswith(rv['remote_subdir']):
        out.append(f"extra_val '{rv['name']}' points to {evs[0].get('img')}, not {rv['remote_subdir']}")
    return out


def plan(config, order):
    """Human-readable summary of what will run (printed by run_pipeline --dry-run)."""
    lines = []
    for s in order:
        c = resolve_stage(config, s)
        g, t = c['generator'], c['training']
        hp, m = t.get('hyperparams', {}), t['model']
        init = m.get('pretrained_path') if m.get('pretrained') else 'ImageNet'
        lines.append(
            f"[{s}] data {g['output_dir']} | {g.get('n_patches')} patches, "
            f"overlap_fraction {g.get('overlap_fraction', 1.0 if g.get('allow_overlap') else 0.0)}\n"
            f"        init {init} | lr {hp.get('lr')} warmup {hp.get('warmup_epochs')} "
            f"epochs {hp.get('epochs')} | select_on {hp.get('select_on', 'primary')}\n"
            f"        extra val {[e['name'] + ('' if e.get('select', True) else ' (-> best_' + e['name'] + ')' if e.get('save_best') else ' (log only)') for e in t['extra_val']] or '-'} | "
            f"checkpoint {m['save_path']} | W&B {t['wandb']['group']}/{t['wandb']['name']}")
    return "\n".join(lines)
