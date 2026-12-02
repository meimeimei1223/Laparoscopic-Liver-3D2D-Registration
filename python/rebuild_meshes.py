"""Rebuilds the reduced liver meshes of the paper (patients 1, 3 and 4) from the official Liver.stl and the rebuild files of the data
package, byte for byte, without any coordinate in the package.

The paper's registration model of a patient is its liver reduced to 20,000 triangles by Open3D's quadric decimation, written by
Open3D as an OBJ file. Decimation gives other vertices on other platforms and the 3D annotation (labels.json) belongs to the paper's
vertices, so the data package holds, per patient, meshes/<patient>/rebuild.json instead of the mesh:
- stl_md5: md5 of the official Dataset_v1p0/Dataset/Patient<N>/Preoperative Model/Liver.stl. The rebuild stops if it differs.
- Base vertices: the corners of that binary STL in file order, merged when their coordinates are equal at 6 decimals ('%.6f'), in
  the order of first appearance (the vertex order of python/prepare_dataset.py's stl_to_obj). Base vertex i has the coordinates
  '%.6f' of its first corner (float32 of the STL), read as exact decimals.
- base: for every vertex of the reduced mesh, in order, the index of the nearest base vertex.
- offset: for every vertex, the integer offset (x, y, z) from that base vertex, in units of 1e-8 mm. Every coordinate of the paper's
  OBJ is a plain decimal with at most 8 decimals (no exponent, no trailing zero, no negative zero), so base + offset is exact.
- faces: the triangles (0-based vertex indices); header: the comment lines of the paper's OBJ.
- obj_md5: md5 of the paper's OBJ; the rebuild stops if the result differs.
The rebuild uses integers only: a coordinate is written as the shortest plain decimal of (base + offset) x 1e-8 ('-' sign, no
exponent, no trailing zero, '0' before the point). The file holds no absolute coordinate; the shape comes from the user's own STL.
usage: python python/rebuild_meshes.py --dataset <dataset_dir> --meshes data_package/meshes --out <folder>   (writes <out>/<patient>/liver.obj)
       python python/rebuild_meshes.py --make <paper liver.obj> --stl <Liver.stl> --patient echoPt1 --to <rebuild.json>   (how the files were made)
"""
import argparse
import hashlib
import json
import os
import struct
import sys

UNIT = 10 ** 8          # offsets and coordinates in units of 1e-8 mm
FORMAT = 'liver-mesh-rebuild'


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def stl_base(stl_bytes):
    """Base vertices of a binary STL: corners in file order, merged when equal at 6 decimals, order of first appearance.
    Returns the list of integer coordinates in units of 1e-8 mm ('%.6f' of the float32 value, exact)."""
    n = struct.unpack_from('<I', stl_bytes, 80)[0]
    if len(stl_bytes) != 84 + 50 * n:
        sys.exit('not a binary STL of %d triangles' % n)
    seen, base = {}, []
    for t in range(n):
        d = struct.unpack_from('<12f', stl_bytes, 84 + 50 * t)
        for c in (d[3:6], d[6:9], d[9:12]):
            key = tuple('%.6f' % x for x in c)
            if key not in seen:
                seen[key] = len(base)
                base.append(tuple(dec_to_int(s) for s in key))
    return base


def dec_to_int(s):
    """Plain decimal text with at most 8 decimals -> integer in units of 1e-8 (exact)."""
    neg = s.startswith('-')
    a, _, b = s.lstrip('-').partition('.')
    if len(b) > 8 or not (a + b).isdigit():
        sys.exit('not a plain decimal with at most 8 decimals: %r' % s)
    v = int(a or '0') * UNIT + int((b + '0' * 8)[:8])
    return -v if neg else v


def int_to_dec(v):
    """Integer in units of 1e-8 -> shortest plain decimal text."""
    s = '-' if v < 0 else ''
    q, r = divmod(abs(v), UNIT)
    f = ('%08d' % r).rstrip('0')
    return s + str(q) + ('.' + f if f else '')


def rebuild(stl_path, spec):
    b = open(stl_path, 'rb').read()
    if md5_bytes(b) != spec['stl_md5']:
        sys.exit('%s: md5 %s, expected %s (the official Liver.stl of %s). The mesh is not rebuilt.' % (
            stl_path, md5_bytes(b), spec['stl_md5'], spec['patient']))
    base = stl_base(b)
    lines = [h + '\n' for h in spec['header']]
    for i, (o, d) in enumerate(zip(spec['base'], spec['offset'])):
        lines.append('v %s %s %s\n' % tuple(int_to_dec(base[o][k] + d[k]) for k in range(3)))
    lines += ['f %d %d %d\n' % (a + 1, b_ + 1, c + 1) for a, b_, c in spec['faces']]
    out = ''.join(lines).encode('ascii')
    if md5_bytes(out) != spec['obj_md5']:
        sys.exit('%s: the rebuilt mesh has md5 %s, expected %s' % (spec['patient'], md5_bytes(out), spec['obj_md5']))
    return out


def make(obj_path, stl_path, patient):
    import numpy as np
    from scipy.spatial import cKDTree
    raw = open(obj_path, 'rb').read()
    text = raw.decode('ascii')
    header, verts, faces = [], [], []
    for line in text.split('\n')[:-1]:
        if line.startswith('#'):
            header.append(line)
        elif line.startswith('v '):
            verts.append(tuple(dec_to_int(t) for t in line.split()[1:4]))
        elif line.startswith('f '):
            faces.append([int(t) - 1 for t in line.split()[1:4]])
        else:
            sys.exit('unexpected line: %r' % line[:20])
    stl = open(stl_path, 'rb').read()
    base = stl_base(stl)
    tree = cKDTree(np.array(base, np.float64))
    _, idx = tree.query(np.array(verts, np.float64))
    spec = {'format': FORMAT, 'version': 1, 'patient': patient,
            'stl': 'Dataset_v1p0/Dataset/Patient%s/Preoperative Model/Liver.stl' % patient[-1], 'stl_md5': md5_bytes(stl),
            'base_rule': "corners of the binary STL in file order, merged when equal at '%.6f', order of first appearance; "
                         "coordinates '%.6f' of the first corner",
            'unit': '1e-8 mm (integers)', 'n_base': len(base), 'n_vertices': len(verts), 'n_faces': len(faces),
            'obj_md5': md5_bytes(raw), 'header': header,
            'base': [int(i) for i in idx], 'offset': [[v[k] - base[int(i)][k] for k in range(3)] for v, i in zip(verts, idx)],
            'faces': faces}
    return spec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', help='dataset_dir (the folder that holds Dataset_v1p0)')
    ap.add_argument('--meshes', help='data_package/meshes with <patient>/rebuild.json')
    ap.add_argument('--out')
    ap.add_argument('--make')
    ap.add_argument('--stl')
    ap.add_argument('--patient')
    ap.add_argument('--to')
    a = ap.parse_args()
    if a.make:
        spec = make(a.make, a.stl, a.patient)
        if os.path.exists(a.to):
            sys.exit('exists: ' + a.to)
        with open(a.to, 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(spec, fh, separators=(',', ':'))
        print('%s: %d vertices, %d faces, largest |offset| %.8f mm -> %s' % (
            a.patient, spec['n_vertices'], spec['n_faces'], max(abs(x) for d in spec['offset'] for x in d) / UNIT, a.to))
        return
    for pt in sorted(os.listdir(a.meshes)):
        p = '%s/%s/rebuild.json' % (a.meshes, pt)
        if not os.path.exists(p):
            continue
        spec = json.load(open(p, encoding='utf-8'))
        out = rebuild('%s/%s' % (a.dataset, spec['stl']), spec)
        os.makedirs('%s/%s' % (a.out, pt), exist_ok=True)
        with open('%s/%s/liver.obj' % (a.out, pt), 'wb') as fh:
            fh.write(out)
        print('%s: liver.obj md5 %s (as in the paper)' % (pt, md5_bytes(out)))


if __name__ == '__main__':
    main()
