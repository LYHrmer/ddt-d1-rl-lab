"""Execute each registered stage once under the shared single-CPU pressure supervisor."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from tools27.resource_guard27 import read_memory
from tools91.launch91 import PRESSURE, ROOT, THREADS, digest, read, require, write
from tools92.launch92 import scope_for
from tools109.run109 import GUARD_SHA
from tools111.remaining import wait_for_admission
from tools111.results import install


PLAN = ROOT / 'docs/experiments119/registration.json'
PLAN_SHA = '07d9bd6203b6787e2bf25f385a81e6fbfbef03b877508ed692b69a9c6b5aeb92'
BASE = ROOT / 'reports/compound119'
GUARDS = ROOT / 'evidence/compound119'
SEEDS = (111101, 111103, 111107)
NATIVE = tuple(f'shift_{seed}' for seed in SEEDS)
STAGES = ('paired_lidar', *NATIVE, 'video')


def protocol():
    require(digest(PLAN) == PLAN_SHA, 'registration changed')
    p = read(PLAN)
    require(tuple(p['moving_step']['seeds']) == SEEDS and p['supervisor_sha256'] == GUARD_SHA,
            'wrong parent protocol')
    for path, checksum in (p['sources_sha256'] | p['reference_sha256']).items():
        require(digest(ROOT/path) == checksum, f'changed frozen input {path}')
    parent = read(ROOT/'docs/experiments118/registration.json')
    for path, checksum in parent['sources_sha256'].items():
        require(digest(ROOT/path) == checksum, f'changed controller or scorer {path}')
    return p


def task_sources(stage):
    common = ['run.py']
    if stage == 'paired_lidar':
        common += ['paired_lidar.py']
    elif stage == 'video':
        common += ['video.py', 'course.py', 'compare.py']
    else:
        common += ['course.py', 'native.py']
    return {f'tools119/{name}': digest(ROOT/'tools119'/name) for name in common}


def unit_name(stage, attempt):
    return 'd1-compound119-' + stage.replace('_', '-') + f'-{attempt:02d}'


def worker(stage, attempt):
    unit = unit_name(stage, attempt)
    scope = scope_for(unit)
    require(Path('/proc/self/cgroup').read_text().strip() == '0::'+scope and len(os.sched_getaffinity(0)) == 1
            and os.getpriority(os.PRIO_PROCESS, 0) == 10 and all(os.environ.get(k) == '1' for k in THREADS)
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and read_memory(scope)['effective_available_bytes'] >= 4 << 30,
            'worker outside admitted single-CPU unit')
    protocol()
    out = BASE/stage
    out.mkdir(exist_ok=False)
    header = dict(stage=stage, attempt=attempt, unit=unit, registration_sha256=PLAN_SHA,
                  sources_sha256=task_sources(stage), reserved_at_unix_ns=time.time_ns())
    write(out/'reservation.json', header)

    def interrupted(signum, _frame):
        raise InterruptedError(f'worker interrupted by signal {signum}')

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        if stage == 'paired_lidar':
            from tools119.paired_lidar import run
            result = run(out)
        elif stage == 'video':
            from tools119.video import run
            result = run(out)
        else:
            from tools119.native import episode
            result = episode(out, int(stage.split('_')[1]))
        files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob('*'))
                 if p.is_file() and p != out/'reservation.json'}
        write(out/'report.json', dict(**header, status='COMPLETE', result=result, files=files,
                                      completed_at_unix_ns=time.time_ns()))
    except BaseException as error:
        write(out/'worker_partial.json', dict(**header, status='PARTIAL', error=repr(error)))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def command(stage, attempt, guard):
    unit = unit_name(stage, attempt)
    env = dict.fromkeys(THREADS, '1')
    env.update(PYTHONPATH=os.pathsep.join(map(str, (ROOT/'.python-deps', ROOT/'training', ROOT))),
               PYTHONDONTWRITEBYTECODE='1', MUJOCO_GL='disable', CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg')
    if stage == 'video':
        from tools102.mesa_video102 import GL_ENV
        env.update(GL_ENV)
    return ['systemd-run', '--user', '--wait', '--collect', '--pipe', '--slice=app.slice', '--unit='+unit,
            '-p', 'Nice=10', '-p', 'CPUWeight=25', '-p', 'OOMPolicy=kill', '-p', 'MemoryHigh=2G',
            '-p', 'MemoryMax=3G', '-p', 'MemorySwapMax=0', f'--working-directory={ROOT}',
            *(f'--setenv={k}={v}' for k,v in env.items()), sys.executable, '-B', str(PRESSURE),
            '--scope', scope_for(unit), '--output', str(guard), '--timeout', '600', '--',
            sys.executable, '-B', '-m', 'tools119.run', 'worker', stage, '--attempt', str(attempt)]


def launch(stage):
    protocol()
    require(digest(PRESSURE) == GUARD_SHA, 'wrong pressure supervisor')
    BASE.mkdir(parents=True, exist_ok=True)
    GUARDS.mkdir(parents=True, exist_ok=True)
    with (ROOT/'evidence/uphill89/serial.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        out = BASE/stage
        require(not out.exists(), f'preserving previous {stage} attempt')
        if stage in NATIVE:
            require((BASE/'paired_lidar/guard.json').is_file(), 'complete the fixed-pose stage first')
            from tools119.score import verify_reference
            require(verify_reference()['passed'], 'original route could not be rescored')
        if stage == 'video':
            require(read(BASE/NATIVE[0]/'guard.json')['status'] == 'COMPLETE', 'missing complete video source')
        for attempt in range(1, 100):
            unit = unit_name(stage, attempt)
            guard = GUARDS/unit
            if guard.exists():
                previous = read(guard/'report.json')
                require(not previous['child_started'], 'preserving a started attempt')
                continue
            print(f'Waiting for 4 GiB and low memory pressure for {unit}', flush=True)
            wait_for_admission()
            rc = subprocess.run(command(stage, attempt, guard)).returncode
            require((guard/'report.json').exists(), f'{unit} supervisor did not start (exit {rc})')
            status = read(guard/'report.json')
            target = out if out.exists() else BASE/'attempts'/unit
            for filename, dest in [('report.json','guard.json'), ('resources.jsonl','resources.jsonl')]:
                if (guard/filename).exists():
                    install(guard/filename, target/dest, digest(guard/filename))
            if rc == 0:
                require(status['status'] == 'COMPLETE' and status['child_started'] and
                        status['child_reaped'] and status['owned_cgroup_children_empty'] and
                        read(out/'report.json')['status'] == 'COMPLETE', 'unconfirmed completion')
                print(f'{stage} complete', flush=True)
                return
            if status['child_started'] or out.exists():
                raise RuntimeError(f'{stage} attempt retained: {status["error"]}')
            require(any(x in str(status['error']) for x in ('effective memory','admission not sustained','PSI')),
                    f'supervisor error: {status["error"]}')
        raise RuntimeError('no unstarted admission slot remains')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('launch','worker'))
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.mode == 'worker':
        worker(args.stage, args.attempt)
    else:
        launch(args.stage)
