"""Shared helpers: settings, the folder layout of a work root, running zlreg, small file utilities."""
import hashlib
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace(os.sep, '/')
PATIENTS = ['echoPt1', 'echoPt2', 'echoPt3', 'echoPt4']
# Frame groups that share one initial-pose template and one scale a_g: (name, patient, first frame, end frame).
GROUPS = [('Pt1', 'echoPt1', 0, 8), ('Pt2a', 'echoPt2', 0, 10), ('Pt2b', 'echoPt2', 10, 16), ('Pt2c', 'echoPt2', 16, 21),
          ('Pt3', 'echoPt3', 0, 9), ('Pt4', 'echoPt4', 0, 8)]


def frames(patients=None):
    return ['%s/%06d' % (pt, i) for _, pt, a, b in GROUPS for i in range(a, b) if not patients or pt in patients]


def load_settings(path=None):
    """configs/settings.json (or the given file); relative paths are relative to the repository."""
    path = path or os.environ.get('ZLREG_SETTINGS') or os.path.join(REPO, 'configs', 'settings.json')
    if not os.path.exists(path):
        sys.exit('settings file not found: %s (copy configs/settings.example.json to configs/settings.json)' % path)
    s = json.load(open(path, encoding='utf-8'))
    for k, v in list(s.items()):
        if isinstance(v, str) and v and k.endswith(('_dir', '_root', '_exe', '_file')) and not os.path.isabs(v):
            s[k] = os.path.normpath(os.path.join(REPO, v)).replace(os.sep, '/')
    return s


class Work:
    """Folder layout inside a work root (all configs hold paths relative to the work root)."""

    def __init__(self, root):
        self.root = os.path.abspath(root).replace(os.sep, '/')

    def abs(self, rel):
        return self.root + '/' + rel

    @staticmethod
    def ds(inp):           return 'inputs/%s/DatasetEchoLiver' % inp
    @staticmethod
    def lines(inp):        return 'inputs/%s/lines.json' % inp
    @staticmethod
    def dom(inp):          return 'rules/dom_%s.json' % inp
    @staticmethod
    def depth_export(tag): return 'depth/export/%s' % tag
    @staticmethod
    def depth(inp, tag):   return 'depth/%s/%s' % (inp, tag)
    @staticmethod
    def model(pt):         return 'init/model/model_%s.bin' % pt
    @staticmethod
    def tpl(pt):           return 'init/tpl/tpl_%s.bin' % pt
    @staticmethod
    def score(inp):        return 'init/score/%s' % inp
    @staticmethod
    def select(inp):       return 'init/select/%s' % inp
    @staticmethod
    def place(inp):        return 'init/place/%s' % inp
    @staticmethod
    def init_poses(inp):   return 'init/poses/%s' % inp
    @staticmethod
    def tumor(pt):         return 'tumor/%s/tumor.obj' % pt
    @staticmethod
    def stems(pt):         return 'stems/%s/frame_stems.txt' % pt
    @staticmethod
    def reg(row):          return 'reg/%s' % row
    @staticmethod
    def stl(row):          return 'stl/%s' % row
    @staticmethod
    def config():          return 'config/paths.json'


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Log:
    def __init__(self, path=None):
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = open(path, 'a', encoding='utf-8') if path else None

    def __call__(self, msg):
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
        print(line, flush=True)
        if self.fh:
            self.fh.write(line + '\n')
            self.fh.flush()


def run_zlreg(exe, args, cwd, env=None, timeout=None, log_file=None):
    """Run zlreg.exe in the work root; returns (returncode, seconds, last stdout line)."""
    e = dict(os.environ)
    e['ZLREG_WORK_ROOT'] = os.path.abspath(cwd)
    e.update(env or {})
    t0 = time.time()
    r = subprocess.run([exe] + [str(a) for a in args], cwd=cwd, env=e, capture_output=True, text=True, errors='replace', timeout=timeout)
    if log_file:
        with open(log_file, 'a', encoding='utf-8') as fh:
            fh.write('$ zlreg %s\n%s%s' % (' '.join(str(a) for a in args), r.stdout, r.stderr))
    tail = (r.stdout.strip().splitlines() or [''])[-1]
    return r.returncode, time.time() - t0, tail


def dump_json(obj, path, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(obj, fh, indent=indent)
        fh.write('\n')
