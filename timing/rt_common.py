"""Shared helpers for the D26 FORCE re-timing harness: load sampling, stage timing."""
import json
import os
import subprocess
import threading
import time

import psutil


def read_loadavg():
    with open('/proc/loadavg') as fh:
        a = fh.read().split()
    return [float(a[0]), float(a[1]), float(a[2])]


def gpu_snapshot():
    """GPU utilisation/memory and compute processes (best effort)."""
    out = {}
    try:
        q = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10).stdout.strip()
        u, m, t = [float(x) for x in q.split(',')]
        out.update(util_pct=u, mem_used_mib=m, mem_total_mib=t)
        apps = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory,process_name',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10).stdout.strip()
        out['compute_apps'] = [l.strip() for l in apps.splitlines() if l.strip()]
    except Exception as exc:  # pragma: no cover - diagnostics only
        out['error'] = repr(exc)
    return out


class LoadSampler(threading.Thread):
    """Samples system CPU use and CPU use of processes outside our process tree.

    ``external_cores`` is the summed CPU use (in cores) of every process that is
    not this process or one of its descendants, so it flags other users' jobs.
    """

    def __init__(self, period=5.0):
        super().__init__(daemon=True)
        self.period = period
        self.samples = []
        self._halt = threading.Event()
        self._me = psutil.Process(os.getpid())

    def run(self):
        psutil.cpu_percent(None)
        procs = {}
        while not self._halt.is_set():
            t0 = time.time()
            try:
                mine = {self._me.pid}
                for c in self._me.children(recursive=True):
                    mine.add(c.pid)
            except psutil.Error:
                mine = {self._me.pid}
            ext = 0.0
            top = (0.0, None)
            for p in psutil.process_iter(['pid', 'name', 'username']):
                try:
                    pid = p.info['pid']
                    if pid in mine:
                        continue
                    if pid not in procs:
                        procs[pid] = p
                        p.cpu_percent(None)
                        continue
                    c = procs[pid].cpu_percent(None)
                    ext += c
                    if c > top[0]:
                        top = (c, f"{p.info['username']}:{p.info['name']}:{pid}")
                except (psutil.Error, KeyError):
                    continue
            self.samples.append({
                't': t0,
                'sys_cpu_pct': psutil.cpu_percent(None),
                'load1': read_loadavg()[0],
                'external_cores': ext / 100.0,
                'top_external': top[1],
                'top_external_cores': top[0] / 100.0,
            })
            self._halt.wait(self.period)

    def stop(self):
        self._halt.set()

    def summary(self, t_start, t_end):
        s = [x for x in self.samples if t_start <= x['t'] <= t_end]
        if not s:
            return {'n': 0}
        ext = [x['external_cores'] for x in s]
        worst = max(s, key=lambda x: x['external_cores'])
        return {
            'n': len(s),
            'sys_cpu_pct_mean': sum(x['sys_cpu_pct'] for x in s) / len(s),
            'external_cores_mean': sum(ext) / len(ext),
            'external_cores_max': max(ext),
            'worst_external_proc': worst['top_external'],
            'worst_external_proc_cores': worst['top_external_cores'],
        }


class Recorder:
    """Stage timer that stores wall time, load and external-use summaries."""

    def __init__(self, out_path, meta):
        self.out_path = out_path
        self.data = {'meta': meta, 'stages': {}}
        self.sampler = LoadSampler()
        self.sampler.start()

    def flush(self):
        tmp = self.out_path + '.tmp'
        with open(tmp, 'w') as fh:
            json.dump(self.data, fh, indent=2)
        os.replace(tmp, self.out_path)

    def stage(self, name, gpu=False):
        return _Stage(self, name, gpu)

    def wait_quiet(self, max_load=2.0, max_wait=900):
        """Block until the 1-min load is low; returns seconds waited."""
        t0 = time.time()
        while read_loadavg()[0] > max_load and time.time() - t0 < max_wait:
            time.sleep(10)
        return time.time() - t0


class _Stage:
    def __init__(self, rec, name, gpu):
        self.rec, self.name, self.gpu = rec, name, gpu
        self.extra = {}

    def __enter__(self):
        self.load_before = read_loadavg()
        self.gpu_before = gpu_snapshot() if self.gpu else None
        self.t_wall = time.time()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        t_end = time.time()
        entry = {
            'seconds': self.seconds,
            'load_before': self.load_before,
            'load_after': read_loadavg(),
            'load_summary': self.rec.sampler.summary(self.t_wall, t_end),
        }
        if self.gpu:
            entry['gpu_before'] = self.gpu_before
            entry['gpu_after'] = gpu_snapshot()
        entry.update(self.extra)
        self.rec.data['stages'][self.name] = entry
        self.rec.flush()
        print(f'[stage] {self.name}: {self.seconds:.2f} s  '
              f'(load1 {self.load_before[0]:.2f}->{entry["load_after"][0]:.2f}, '
              f'ext cores mean {entry["load_summary"].get("external_cores_mean", float("nan")):.2f} '
              f'max {entry["load_summary"].get("external_cores_max", float("nan")):.2f})',
              flush=True)
        return False
