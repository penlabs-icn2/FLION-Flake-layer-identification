# scripts/remote_utils.py
"""Upload datasets to, and launch training on, a remote Windows GPU machine over SSH.

Only needed for scripts/run_pipeline.py with remote.upload / remote.launch_training
enabled. Single-machine runs (scripts/run_local.py) do not use this module."""
import os
import subprocess
import shutil
from pathlib import Path


_REMOTE_HOME = {}


def _remote_home(user, host):
    """%USERPROFILE% of the REMOTE account (asked once over ssh)."""
    key = (user, host)
    if key not in _REMOTE_HOME:
        r = subprocess.run(['ssh', f'{user}@{host}', 'echo %USERPROFILE%'], capture_output=True)
        out = (r.stdout or b'').decode('utf-8', 'replace').strip().splitlines()
        _REMOTE_HOME[key] = out[-1].strip() if out and '%' not in out[-1] else None
    return _REMOTE_HOME[key]


def _expand_path(path_str, user=None, host=None):
    """Expand %USERPROFILE% in a REMOTE Windows path. With user/host the remote
    profile is used (os.path.expandvars used this PC's profile, which only
    worked because the user name happens to be the same on both machines)."""
    if user and host and '%userprofile%' in str(path_str).lower():
        home = _remote_home(user, host)
        if home:
            import re
            return re.sub('%userprofile%', home.replace('\\', '\\\\'), str(path_str), flags=re.I)
    return os.path.expandvars(path_str)


def upload_to_remote(config):
    """Upload the local dataset to the remote (Windows) machine."""
    rem = config.get('remote', {})
    if not rem.get('upload', False):
        return

    host = rem['host']
    user = rem['user']
    remote_base = _expand_path(rem['remote_base'], user, host)
    local_output = Path(config['generator']['output_dir'])

    dataset_subdir = rem.get('dataset_subdir', 'data\\synthetic\\hBN')
    remote_data_dir = remote_base + '\\' + dataset_subdir

    # 1. Create the remote folder with PowerShell
    print(f"Creating remote folder {remote_data_dir} ...")
    ps_cmd = f"New-Item -Force -ItemType Directory -Path '{remote_data_dir}'"
    ssh_mkdir = f'ssh {user}@{host} "powershell -Command \\"{ps_cmd}\\""'
    try:
        subprocess.run(ssh_mkdir, shell=True, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError:
        pass  # already exists

    # Optional remote clean-up
    if rem.get('clean_remote_before_upload', False):
        print(f"Deleting remote contents of {remote_data_dir} ...")
        ps_clean = f"Remove-Item -Path '{remote_data_dir}\\*' -Recurse -Force -ErrorAction SilentlyContinue"
        ssh_clean = f'ssh {user}@{host} "powershell -Command \\"{ps_clean}\\""'
        subprocess.run(ssh_clean, shell=True, check=True, capture_output=True, text=True)

    # 2. Upload the data with scp
    print(f"Uploading {local_output} to {remote_data_dir} ...")
    local_posix = local_output.as_posix()
    if ' ' in local_posix:
        scp_origin = f'"{local_posix}/."'
    else:
        scp_origin = f'{local_posix}/.'
    scp_dest = f'{user}@{host}:"{remote_data_dir}\\\\"'
    scp_cmd = f'scp -r {scp_origin} {scp_dest}'
    subprocess.run(scp_cmd, shell=True, check=True)

    # 3. Optional local clean-up
    if rem.get('clean_local_after_upload', False):
        print(f"Deleting local folder {local_output} ...")
        shutil.rmtree(local_output, ignore_errors=True)
        print("Clean-up done.")


def _upload_pretrained_checkpoint(config, remote_base, host, user):
    """
    If training.model.pretrained is true and pretrained_path is set, upload
    the checkpoint to `remote_base` under the same file name. The training
    script looks for it by base name in its working directory when the
    absolute path of the YAML does not exist on the remote machine.
    """
    model_cfg = config.get('training', {}).get('model', {})
    use_pretrained = model_cfg.get('pretrained', False)
    pretrained_path = model_cfg.get('pretrained_path', None)

    if not use_pretrained or not pretrained_path:
        return
    if model_cfg.get('pretrained_on_remote', False):
        # Checkpoint produced by an earlier stage of the same experiment: it is
        # already in remote_base, nothing to upload.
        return

    local_pt = _expand_path(pretrained_path)
    if not os.path.exists(local_pt):
        print(f"[warn] pretrained checkpoint not found locally: {local_pt}")
        print("       Remote training will fail unless it is already on the remote.")
        return

    basename = os.path.basename(local_pt.replace('\\', '/'))
    remote_pt = f'{remote_base}\\{basename}'
    print(f"Uploading pretrained checkpoint to {remote_pt} ...")
    subprocess.run(['scp', local_pt, f'{user}@{host}:{remote_pt}'], check=True)
    # Metadata (normalization target, parent W&B run) travels with the checkpoint
    if os.path.exists(local_pt + '.meta.json'):
        subprocess.run(['scp', local_pt + '.meta.json',
                        f'{user}@{host}:{remote_pt}.meta.json'], check=True)
    print(f"Checkpoint uploaded as {basename}.")


def launch_training(config, config_path_used):
    """Upload the training script and the config file, then launch training."""
    import shlex

    rem = config.get('remote', {})
    if not rem.get('launch_training', False):
        return

    host = rem['host']
    user = rem['user']
    remote_base = _expand_path(rem['remote_base'], user, host)

    # --- Create the remote base folder ---
    print(f"Creating remote base folder {remote_base} ...")
    ps_mkdir_base = f"New-Item -Force -ItemType Directory -Path '{remote_base}'"
    ssh_mkdir_base = f'ssh {user}@{host} "powershell -Command \\"{ps_mkdir_base}\\""'
    subprocess.run(ssh_mkdir_base, shell=True, capture_output=True)

    # --- Upload the training script ---
    if rem.get('upload_train_script', False):
        local_script = Path(rem['train_script_local'])
        remote_script_path = f'{remote_base}\\{local_script.name}'
        print(f"Uploading training script to {remote_script_path} ...")
        subprocess.run(['scp', str(local_script), f'{user}@{host}:{remote_script_path}'], check=True)

    # --- Upload the config file ---
    remote_config_dir = f'{remote_base}\\config'
    ps_mkdir_cfg = f"New-Item -Force -ItemType Directory -Path '{remote_config_dir}'"
    ssh_mkdir_cfg = f'ssh {user}@{host} "powershell -Command \\"{ps_mkdir_cfg}\\""'
    subprocess.run(ssh_mkdir_cfg, shell=True, capture_output=True)

    config_name = os.path.basename(config_path_used)
    remote_config_path = f'{remote_config_dir}\\{config_name}'
    print(f"Uploading config {config_path_used} to {remote_config_path} ...")
    subprocess.run(['scp', config_path_used, f'{user}@{host}:{remote_config_path}'], check=True)

    # --- Upload the pretrained checkpoint (if any) ---
    _upload_pretrained_checkpoint(config, remote_base, host, user)

    # --- Build the training command ---
    train_cmd = rem.get('train_command', '')
    if not train_cmd:
        train_cmd = 'python train_v6_deeplab.py'

    try:
        parts = shlex.split(train_cmd)
    except ValueError:
        parts = train_cmd.split()

    # Insert or replace --config
    new_config_arg = f'config\\{config_name}'
    if '--config' in parts:
        idx = parts.index('--config')
        if idx + 1 < len(parts):
            parts[idx + 1] = new_config_arg
        else:
            parts.append(new_config_arg)
    else:
        parts.extend(['--config', new_config_arg])

    train_cmd = ' '.join(parts)

    # --- Launch training ---
    background = rem.get('background', False)

    if background:
        print(f"Launching training in the background: {train_cmd}")
        full_remote_cmd = (
            f'cmd /c "cd /d {remote_base} && start /b "" cmd /c \\"{train_cmd} > training.log 2>&1\\""'
        )
        ssh_cmd = f'ssh {user}@{host} "{full_remote_cmd}"'
        subprocess.Popen(ssh_cmd, shell=True)
        print(f"Training launched in the background. Log: {remote_base}\\training.log")
    else:
        print(f"Launching training (interactive): {train_cmd}")
        remote_command = f'cd /d {remote_base} && {train_cmd}'
        ssh_cmd = [
            'ssh', '-t',
            '-o', 'ServerAliveInterval=60',
            '-o', 'ServerAliveCountMax=3',
            f'{user}@{host}',
            remote_command,
        ]
        print("Connected. Training output follows.\n")
        subprocess.run(ssh_cmd)
        print("\nTraining finished.")

# ----------------------------------------------------------------------
# Staged experiments (pretrain -> finetune) — see scripts/stages.py
# ----------------------------------------------------------------------
def _ssh_mkdir(user, host, path):
    ps = f"New-Item -Force -ItemType Directory -Path '{path}'"
    subprocess.run(f'ssh {user}@{host} "powershell -Command \\"{ps}\\""',
                   shell=True, capture_output=True)


def build_train_command(train_command, remote_config_rel):
    """train_command from the YAML with its --config replaced by remote_config_rel."""
    import shlex
    try:
        parts = shlex.split(train_command)
    except ValueError:
        parts = train_command.split()
    if '--config' in parts:
        i = parts.index('--config')
        del parts[i:i + 2]
    parts += ['--config', remote_config_rel]
    return ' '.join(f'"{p}"' if ' ' in p else p for p in parts)


def status_file_name(exp_name):
    return f'status_{exp_name}.txt'


def write_chain_script(path, commands, exp_name):
    """Windows batch file that runs the stages in order and stops at the first
    failure, so the fine-tune never starts from a missing/failed pretrain.
    It keeps status_<exp>.txt up to date: RUNNING <stage> / FAILED <stage> / DONE."""
    st = status_file_name(exp_name)
    # PYTHONUTF8: stdout goes to a log file -> cp1252 on Windows, and the training
    # script prints '\u2192' (crash before the first epoch otherwise).
    lines = ['@echo off', 'cd /d "%~dp0"', 'set PYTHONUTF8=1', 'set PYTHONIOENCODING=utf-8',
             'set PYTHONUNBUFFERED=1']
    for stage, cmd in commands:
        lines += [f'echo RUNNING {stage}> {st}',
                  f'echo ===== [{exp_name}] stage {stage} =====',
                  cmd,
                  'if errorlevel 1 (',
                  f'  echo FAILED {stage}> {st}',
                  f'  echo !!!!! stage {stage} failed, stopping the chain',
                  '  exit /b 1',
                  ')']
    lines += [f'echo DONE> {st}', f'echo ===== [{exp_name}] all stages finished =====']
    with open(path, 'w', newline='\r\n') as f:
        f.write('\n'.join(lines) + '\n')


def write_detach_script(path, bat_name, log_name):
    """PowerShell launcher: starts the .bat through WMI (Win32_Process.Create), so
    the training process is NOT a child of the ssh session and survives it."""
    lines = [
        '$dir = Split-Path -Parent $MyInvocation.MyCommand.Path',
        f'$cmd = "cmd /c {bat_name} > {log_name} 2>&1"',
        '$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create '
        '-Arguments @{CommandLine=$cmd; CurrentDirectory=$dir}',
        'Write-Output "ProcessId=$($r.ProcessId) ReturnValue=$($r.ReturnValue)"',
    ]
    with open(path, 'w', newline='\r\n') as f:
        f.write('\n'.join(lines) + '\n')


def _ssh_capture(user, host, command):
    r = subprocess.run(['ssh', f'{user}@{host}', command], capture_output=True, text=True)
    return r.returncode, (r.stdout or '') + (r.stderr or '')


def remote_status(rem, exp_name, pid=None, log_lines=3):
    """Status of a detached chain: {'status': 'RUNNING pretrain' | 'DONE' | 'FAILED x' | 'UNKNOWN',
    'alive': bool|None, 'log_tail': str}. alive=False with RUNNING means the process died."""
    host, user = rem['host'], rem['user']
    base = _expand_path(rem['remote_base'], user, host)
    _, out = _ssh_capture(user, host, f'type "{base}\\{status_file_name(exp_name)}"')
    status = out.strip().splitlines()[0].strip() if out.strip() and 'cannot find' not in out.lower() \
        else 'UNKNOWN'
    alive = None
    if pid:
        _, t = _ssh_capture(user, host, f'tasklist /FI "PID eq {pid}" /NH')
        alive = str(pid) in t
    _, tail = _ssh_capture(user, host, 'powershell -NoProfile -Command "Get-Content -Tail '
                           f'{log_lines} \'{base}\\training_{exp_name}.log\'"')
    return {'status': status, 'alive': alive, 'log_tail': tail.strip()}


def remote_kill(rem, pid):
    """Stop a detached chain (the .bat and the python training it started)."""
    _ssh_capture(rem['user'], rem['host'], f'taskkill /PID {pid} /T /F')


def launch_chain(stage_runs, exp_name, local_script_dir, detach=False):
    """
    stage_runs : list of (stage_name, resolved_config, local_config_path), in run order.
    Uploads the training script, each stage's resolved config and any external
    pretrained checkpoint, writes run_<exp>.bat and runs it on the remote
    machine (interactive or background, from remote.background).
    """
    rem = stage_runs[0][1].get('remote', {})
    if not rem.get('launch_training', False):
        print("remote.launch_training is false: nothing launched.")
        return

    host, user = rem['host'], rem['user']
    remote_base = _expand_path(rem['remote_base'], user, host)
    _ssh_mkdir(user, host, remote_base)
    _ssh_mkdir(user, host, f'{remote_base}\\config')

    if rem.get('upload_train_script', False):
        local_script = rem['train_script_local']
        script_name = os.path.basename(local_script.replace('\\', '/'))
        print(f"Uploading training script to {remote_base}\\{script_name} ...")
        subprocess.run(['scp', local_script,
                        f'{user}@{host}:{remote_base}\\{script_name}'], check=True)

    commands = []
    for stage, cfg, local_cfg in stage_runs:
        name = os.path.basename(local_cfg)
        print(f"Uploading config [{stage}] {local_cfg} ...")
        subprocess.run(['scp', local_cfg, f'{user}@{host}:{remote_base}\\config\\{name}'], check=True)
        _upload_pretrained_checkpoint(cfg, remote_base, host, user)
        train_cmd = cfg.get('remote', {}).get('train_command') or 'python -m train_v6_deeplab'
        commands.append((stage, build_train_command(train_cmd, f'config\\{name}')))

    bat_name = f'run_{exp_name}.bat'
    local_bat = os.path.join(local_script_dir, bat_name)
    write_chain_script(local_bat, commands, exp_name)
    subprocess.run(['scp', local_bat, f'{user}@{host}:{remote_base}\\{bat_name}'], check=True)

    if detach:
        ps_name = f'launch_{exp_name}.ps1'
        local_ps = os.path.join(local_script_dir, ps_name)
        write_detach_script(local_ps, bat_name, f'training_{exp_name}.log')
        subprocess.run(['scp', local_ps, f'{user}@{host}:{remote_base}\\{ps_name}'], check=True)
        _, out = _ssh_capture(user, host, f'cd /d {remote_base} && powershell -NoProfile '
                                          f'-ExecutionPolicy Bypass -File {ps_name}')
        pid = None
        for tok in out.replace('\r', ' ').split():
            if tok.startswith('ProcessId='):
                pid = int(tok.split('=')[1]) if tok.split('=')[1].isdigit() else None
        if not pid:
            raise RuntimeError(f"Detached launch failed on {host}: {out.strip()}")
        print(f"Cadena lanzada (desacoplada) PID {pid}. Logs: {remote_base}\\training_{exp_name}.log, "
              f"estado: {status_file_name(exp_name)}")
        return pid

    if rem.get('background', False):
        log = f'training_{exp_name}.log'
        full = f'cmd /c "cd /d {remote_base} && start /b "" cmd /c \\"{bat_name} > {log} 2>&1\\""'
        subprocess.Popen(f'ssh {user}@{host} "{full}"', shell=True)
        print(f"Training chain launched in the background. Log: {remote_base}\\{log}")
    else:
        print(f"Launching training chain (interactive): {bat_name}")
        subprocess.run(['ssh', '-t', '-o', 'ServerAliveInterval=60', '-o', 'ServerAliveCountMax=3',
                        f'{user}@{host}', f'cd /d {remote_base} && {bat_name}'])
        print("\nTraining chain finished.")
