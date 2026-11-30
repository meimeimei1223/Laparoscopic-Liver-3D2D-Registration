"""Liver tetrahedral meshes for the FEM rows (optional module), <work>/fem/mesh/<patient>/liver_geo.vtu.

p2reg mesh build: the registration model is reduced to 6,000 triangles, then tetrahedralised with geogram / TetGen without
preprocessing (8 threads). For patient 3 the paper used the mesh of the data package (made earlier with geogram's random
preprocessing step); p2reg mesh fallback copies it after checking its md5.
usage: python python/fem_meshes.py --pt3-mesh <data package>/fem/echoPt3/liver_geo.vtu [--set frames]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # p2repro, also under python -I
from p2repro.common import PATIENTS, Work, load_settings, run_p2reg

PT3_MESH_MD5 = '6b9f0ed1bf5105be1bc2cce6e588d085'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pt3-mesh', required=True)
    ap.add_argument('--set', default='frames', help='input set that holds the registration models')
    ap.add_argument('--settings')
    a = ap.parse_args()
    S = load_settings(a.settings)
    W, exe = Work(S['work_root']), S['p2reg_exe']
    for pt in PATIENTS:
        out = 'fem/mesh/' + pt
        if os.path.exists(W.abs(out + '/liver_geo.vtu')):
            sys.exit('exists: ' + W.abs(out + '/liver_geo.vtu'))
        os.makedirs(W.abs(out), exist_ok=True)
        model = '%s/%s/model/liver.obj' % (W.ds(a.set), pt)
        if pt == 'echoPt3':
            steps = [['mesh', 'decimate', '--in', model, '--out', out + '/liver_dec6k.obj'],
                     ['mesh', 'fallback', '--r4-mesh', os.path.abspath(a.pt3_mesh), '--md5', PT3_MESH_MD5, '--out-dir', out]]
        else:
            steps = [['mesh', 'build', '--model', model, '--out-dir', out, '--threads', '8']]
        for s in steps:
            rc, sec, tail = run_p2reg(exe, s, W.root, log_file=W.abs(out + '/p2reg_output.txt'))
            if rc != 0:
                sys.exit('%s: p2reg %s failed (rc %s): %s' % (pt, ' '.join(s[:2]), rc, tail))
        print('%s: %s (%.0f s)' % (pt, W.abs(out + '/liver_geo.vtu'), sec), flush=True)


if __name__ == '__main__':
    main()
