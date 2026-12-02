# scripts/job_spec.py
"""Short, checked queue job files.

A job file says only what differs from config/default.yaml. It can use the full
structure (experiment: / stages: / training: ...) or these short keys:

    name: 1006_2stage_bs16            -> experiment.name        (required)
    run: [pretrain, finetune]         -> experiment.run         ("single" or "pretrain+finetune" also ok)
    keep_data / retries / notes       -> experiment.*
    batch_size: 16                    -> training.hyperparams.batch_size   (any training hyperparameter)
    workers: 6                        -> generator.workers                 (any generator key)
    pretrain: {patches: 16000, lr: 1.2e-4, epochs: 60}    -> stages.pretrain...
    finetune: {patches: 8000, overlap: 0.5, lr: 3.0e-5, epochs: 30, init_from: pretrain}

Inside a stage block:
    patches -> generator.n_patches      overlap -> generator.overlap_fraction
    warmup  -> training.hyperparams.warmup_epochs
    any training hyperparameter (lr, epochs, select_on, ...) or generator key,
    and init_from / extra_val / description as in default.yaml.

Every key is looked up in default.yaml, the generator code and the training
script; an unknown key is an ERROR with a "did you mean" hint, so a typo can no
longer be silently ignored for a whole weekend.
"""
import os
import re
import copy
import difflib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SECTIONS = ('experiment', 'stages', 'generator', 'training', 'remote', 'split', 'evaluation',
            'wl', 'substrate', 'flake', 'camera', 'illuminant')
EXPERIMENT_SHORT = ('name', 'run', 'keep_data', 'retries', 'notes', 'wandb_tags')
STAGE_DIRECT = ('init_from', 'extra_val', 'description', 'generator', 'training', 'split', 'remote')
STAGE_ALIASES = {
    'patches': ('generator', 'n_patches'),
    'n_patches': ('generator', 'n_patches'),
    'overlap': ('generator', 'overlap_fraction'),
    'warmup': ('training', 'hyperparams', 'warmup_epochs'),
}


class JobError(ValueError):
    pass


def _grep(path, patterns):
    keys = set()
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            txt = f.read()
    except OSError:
        return keys
    for p in patterns:
        keys.update(re.findall(p, txt))
    return keys


def known_keys(base):
    """Generator and training-hyperparameter keys: default.yaml + what the code reads."""
    gen = set(base.get('generator') or {})
    gen |= _grep(os.path.join(REPO, 'synthetic_gen', 'generator.py'),
                 [r"gen_cfg\.get\('(\w+)'", r"gen_cfg\['(\w+)'\]", r"\['generator'\]\.get\('(\w+)'"])
    gen |= {'n_patches', 'output_dir', 'workers', 'overlap_fraction', 'overlap_pairs_per_patch',
            'overlap_isolate_rest', 'overlap_layer_distribution'}
    hp = set((base.get('training') or {}).get('hyperparams') or {})
    script = ((base.get('remote') or {}).get('train_script_local') or '').replace('\\', '/')
    hp |= _grep(os.path.join(REPO, script), [r"HP\.get\('(\w+)'", r"HP\['(\w+)'\]"])
    for st in (base.get('stages') or {}).values():
        hp |= set(((st or {}).get('training') or {}).get('hyperparams') or {})
        gen |= set((st or {}).get('generator') or {})
    hp |= {'lr', 'epochs', 'warmup_epochs', 'start_lr', 'batch_size', 'select_on'}
    return gen, hp


def _put(d, path, value):
    for k in path[:-1]:
        d = d.setdefault(k, {})
        if not isinstance(d, dict):
            raise JobError(f"{'.'.join(path)}: conflicts with a non-dict value")
    d[path[-1]] = value


def _hint(key, choices):
    m = difflib.get_close_matches(str(key), list(choices), n=3, cutoff=0.6)
    return f" (did you mean {', '.join(m)}?)" if m else ''


def _route(key, gen, hp, where):
    """Short key -> path below a stage (or the top level)."""
    if key in STAGE_ALIASES:
        return STAGE_ALIASES[key]
    in_hp, in_gen = key in hp, key in gen
    if in_hp and in_gen:
        raise JobError(f"{where}{key}: ambiguous (generator AND training key), use the full form")
    if in_hp:
        return ('training', 'hyperparams', key)
    if in_gen:
        return ('generator', key)
    raise JobError(f"{where}{key}: unknown key{_hint(key, list(STAGE_ALIASES) + list(hp) + list(gen))}")


def _norm_run(v):
    if isinstance(v, str):
        return [s.strip() for s in re.split(r'[+,\s]+', v) if s.strip()]
    return list(v)


def _check_full(section, d, base, gen, hp, path=''):
    """Warn-level check of a full-form section: returns a list of suspicious keys."""
    sus = []
    ref = base.get(section) if section in base else None
    if section == 'generator':
        sus += [f"generator.{k}{_hint(k, gen)}" for k in d if k not in gen]
    elif section == 'training':
        for k, v in d.items():
            if k == 'hyperparams' and isinstance(v, dict):
                sus += [f"training.hyperparams.{h}{_hint(h, hp)}" for h in v if h not in hp]
            elif ref is not None and k not in ref and k not in ('model', 'data', 'output', 'wandb', 'extra_val'):
                sus.append(f"training.{k}{_hint(k, ref)}")
    elif isinstance(ref, dict) and section not in ('stages',):
        sus += [f"{section}.{k}{_hint(k, ref)}" for k in d
                if k not in ref and not (section == 'experiment' and k in EXPERIMENT_SHORT + ('real_val', 'stage'))]
    return sus


def expand_job(over, base):
    """Job file (short or full form) -> override dict in the full structure.
    Raises JobError for unknown short keys; returns (override, warnings)."""
    gen, hp = known_keys(base)
    stage_names = set(base.get('stages') or {})
    out, warnings = {}, []
    for k, v in (over or {}).items():
        if k in SECTIONS:
            if not isinstance(v, dict):
                raise JobError(f"{k}: expected a block (key: value lines)")
            if k == 'stages':
                for s, sv in v.items():
                    if s not in stage_names:
                        raise JobError(f"stages.{s}: no such stage{_hint(s, stage_names)}")
                    for sk, ssv in (sv or {}).items():
                        if sk in ('generator', 'training'):
                            warnings += [w.replace(sk + '.', f'stages.{s}.{sk}.', 1)
                                         for w in _check_full(sk, ssv or {}, base, gen, hp)]
                        elif sk not in STAGE_DIRECT:
                            _route(sk, gen, hp, f"stages.{s}.")      # raises with a hint
            else:
                warnings += _check_full(k, v, base, gen, hp)
            from scripts.stages import deep_merge
            out = deep_merge(out, {k: copy.deepcopy(v)})
        elif k in EXPERIMENT_SHORT:
            _put(out, ('experiment', k), _norm_run(v) if k == 'run' else v)
        elif k in stage_names:
            for sk, sv in (v or {}).items():
                if sk in STAGE_DIRECT:
                    if isinstance(sv, dict) and sk in ('generator', 'training'):
                        from scripts.stages import deep_merge
                        st = out.setdefault('stages', {}).setdefault(k, {})
                        st[sk] = deep_merge(st.get(sk, {}), sv)
                    else:
                        _put(out, ('stages', k, sk), sv)
                else:
                    _put(out, ('stages', k) + _route(sk, gen, hp, f"{k}."), sv)
        else:
            path = _route(k, gen, hp, '') if k not in STAGE_ALIASES else None
            if path is None:
                raise JobError(f"{k}: stage-level key used at the top level; put it under a stage, "
                               f"e.g. {sorted(stage_names)[0]}: {{{k}: ...}}")
            _put(out, path, v)

    exp = out.get('experiment') or {}
    if 'name' not in exp:
        raise JobError("the job needs a name (name: 1006_xyz)")
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', str(exp['name'])):
        raise JobError(f"name '{exp['name']}': use only letters, digits, _ . - (it becomes folder names)")
    for s in exp.get('run') or []:
        if s not in stage_names:
            raise JobError(f"run: unknown stage '{s}'{_hint(s, stage_names)}")
    for s in (out.get('stages') or {}):
        if exp.get('run') and s not in exp['run']:
            warnings.append(f"stages.{s} is set but not in run: {exp['run']} (ignored)")
    return out, warnings
