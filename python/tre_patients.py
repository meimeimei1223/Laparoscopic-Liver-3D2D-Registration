"""Per-patient TRE of rows with the official evaluation code of the dataset (Evaluation.m, unchanged) in GNU Octave.

For each row: <work>/tre/<tag>/<row>/ gets three junctions (Dataset -> the official Dataset folder, 'Registration Methods/Adagolodjo' ->
the row's STL folder, stlTools -> the official stlTools) and the five helper functions of Evaluation.m as separate files, each an exact
byte range of Evaluation.m (Octave defines the functions of a script only when execution reaches them). Octave then runs
octave/p2tre_patients.m once for all rows. Output: <work>/tre/<tag>/PATIENTS.txt (PATIENT lines: row, patient, TRE in mm, IC).
Needs: GNU Octave (the paper: 11.3.0 for Windows) with the statistics package, and the official dataset folder (Code_v1p0, Dataset_v1p0).
usage: python python/tre_patients.py --rows raw_init raw_Vdom_raw [--tag main]
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import REPO, Work, load_settings, md5

EVALUATION_MD5 = 'c41702a15500789155876fb8aec6c2cd'
FUNCTIONS = {'ICcalc': '07322a3e42986aaea6fe9c694151174b', 'TREcalc': '9159c0879360734c2f6eb06353fbbb65',
             'SampleProfile': '79e96ef576e8e9cb81482e0f844d40ed', 'ClosetPoint': '8a1349e512a144ab2b9fc24a62ea3b26',
             'vec_norm': '66eeb5be1ac330c04c6511bfce0b84ca'}
OPEN = {'for', 'parfor', 'while', 'if', 'switch', 'try', 'function'}


def cut_functions(evaluation, out):
    """Write each end-of-script function of Evaluation.m as <name>.m: the bytes from its 'function' line to its closing 'end' line."""
    b = open(evaluation, 'rb').read()
    if hashlib.md5(b).hexdigest() != EVALUATION_MD5:
        sys.exit('%s is not the expected Evaluation.m (md5 %s)' % (evaluation, EVALUATION_MD5))
    lines, off = [], 0
    for l in b.splitlines(keepends=True):
        lines.append((off, l))
        off += len(l)
    starts = [i for i, (_, l) in enumerate(lines) if l.startswith(b'function ')]
    code = lambda l: l.decode('utf-8').split('%')[0].strip()
    os.makedirs(out)
    for n, i in enumerate(starts):
        stop = starts[n + 1] if n + 1 < len(starts) else len(lines)
        j = max(k for k in range(i, stop) if code(lines[k][1]) == 'end')
        depth = 0
        for k in range(i, j + 1):
            m = re.match(r'[A-Za-z_]\w*', code(lines[k][1]))
            w = m.group(0) if m else ''
            depth += 1 if w in OPEN else (-1 if w == 'end' else 0)
            if depth == 0 and k != j:
                sys.exit('unexpected block structure in Evaluation.m')
        name = re.match(rb'function\s+(?:\[[^\]]*\]|\w+)\s*=\s*(\w+)\s*\(', lines[i][1]).group(1).decode()
        data = b[lines[i][0]:lines[j][0] + len(lines[j][1])]
        if FUNCTIONS.get(name) != hashlib.md5(data).hexdigest():
            sys.exit('function %s of Evaluation.m: unexpected bytes' % name)
        with open('%s/%s.m' % (out, name), 'wb') as fh:
            fh.write(data)
    if sorted(os.path.splitext(f)[0] for f in os.listdir(out)) != sorted(FUNCTIONS):
        sys.exit('expected the functions %s' % sorted(FUNCTIONS))


def junction(link, target):
    r = subprocess.run(['cmd', '/c', 'mklink', '/J', os.path.normpath(link), os.path.normpath(target)], capture_output=True)
    if r.returncode != 0:
        sys.exit('cannot create the junction %s -> %s' % (link, target))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rows', nargs='+', required=True)
    ap.add_argument('--tag', default='main', help='name of this TRE run (a new folder <work>/tre/<tag>)')
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W, ds = Work(S['work_root']), S['dataset_dir']
    T = W.abs('tre/' + a.tag)
    if os.path.exists(T):
        sys.exit('exists: ' + T)
    for row in a.rows:
        for N in (1, 2, 3, 4):
            mats = sorted(f[:-4] for f in os.listdir('%s/Dataset_v1p0/Dataset/Patient%d/LUS Calibration and Pose' % (ds, N)) if f.endswith('.mat'))
            have = sorted(f[:-4] for f in os.listdir('%s/Patient%d' % (W.abs(W.stl(row)), N)) if f.endswith('.stl'))
            if mats != have:
                sys.exit('%s Patient%d: the STL files do not match the frames of the dataset' % (row, N))
    cut_functions(ds + '/Code_v1p0/Evaluation.m', T + '/functions')
    lst = []
    for row in a.rows:
        w = '%s/%s' % (T, row)
        os.makedirs(w + '/Registration Methods')
        junction(w + '/Dataset', ds + '/Dataset_v1p0/Dataset')
        junction(w + '/Registration Methods/Adagolodjo', W.abs(W.stl(row)))
        junction(w + '/stlTools', ds + '/Code_v1p0/stlTools')
        for f in FUNCTIONS:
            shutil.copyfile('%s/functions/%s.m' % (T, f), '%s/%s.m' % (w, f))
        lst.append('%s\t%s' % (w, row))
    with open(T + '/rows.tsv', 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lst) + '\n')
    home = T + '/octave_home'
    os.makedirs(home)
    env = dict(os.environ, HOME=home, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    q = lambda p: p.replace(os.sep, '/')
    code = "pkg load statistics; addpath('%s'); addpath('%s'); p2tre_patients('%s', '%s')" % (
        q(ds + '/Code_v1p0'), q(os.path.join(REPO, 'octave')), q(T + '/rows.tsv'), q(T + '/patients_out.txt'))
    t0 = time.time()
    with open(T + '/octave_stdout.txt', 'w', encoding='utf-8') as fo, open(T + '/octave_stderr.txt', 'w', encoding='utf-8') as fe:
        rc = subprocess.run([S['octave_exe'], '--norc', '--no-history', '--quiet', '--no-window-system', '--eval', code], cwd=T, env=env,
                            stdout=fo, stderr=fe, creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)).returncode
    out = T + '/patients_out.txt'
    pat = [l for l in open(out, encoding='utf-8') if l.startswith('PATIENT\t')] if os.path.exists(out) else []
    with open(T + '/PATIENTS.txt', 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(''.join(pat))
    print('octave rc %d, %.0f s, %d PATIENT lines -> %s (md5 %s)' % (rc, time.time() - t0, len(pat), T + '/PATIENTS.txt', md5(T + '/PATIENTS.txt')))
    if rc != 0 or len(pat) != 4 * len(a.rows):
        sys.exit('the TRE run failed; see %s/octave_stderr.txt' % T)


if __name__ == '__main__':
    main()
