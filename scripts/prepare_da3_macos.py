"""Make optional DA3 exports lazy on macOS; never alters model math/weights.

DA3 eagerly imports COLMAP and 3D exporters even for depth-only inference.
Their bundled OpenMP runtime conflicts with PyTorch on Apple Silicon.
This patch retains every exporter and imports each only when actually requested.
"""
import importlib.util
from pathlib import Path
import sys


def patch_source(source):
    marker = '# open-nano-banana: lazy optional export imports'
    if marker in source:
        return source
    imports = {
        'glb': 'from .glb import export_to_glb',
        'mini_npz': 'from .npz import export_to_mini_npz',
        'npz': 'from .npz import export_to_npz',
        'feat_vis': 'from .feat_vis import export_to_feat_vis',
        'depth_vis': 'from .depth_vis import export_to_depth_vis',
        'gs_ply': 'from depth_anything_3.utils.export.gs import export_to_gs_ply',
        'gs_video': 'from depth_anything_3.utils.export.gs import export_to_gs_video',
        'colmap': 'from .colmap import export_to_colmap',
    }
    remove = set(imports.values()) | {
        'from .npz import export_to_mini_npz, export_to_npz',
        'from depth_anything_3.utils.export.gs import export_to_gs_ply, export_to_gs_video',
    }
    lines = [line for line in source.splitlines() if line not in remove]
    for name, statement in imports.items():
        candidates = [i for i, line in enumerate(lines) if line.strip() in (f'if export_format == "{name}":', f'elif export_format == "{name}":')]
        if len(candidates) != 1:
            raise RuntimeError(f'Upstream DA3 dispatcher changed: cannot patch {name} safely')
        i = candidates[0]
        lines.insert(i+1, '        ' + statement)
    return marker + '\n' + '\n'.join(lines) + '\n'


def main():
    if sys.platform != 'darwin':
        return
    spec = importlib.util.find_spec('depth_anything_3')
    if not spec or not spec.submodule_search_locations:
        raise RuntimeError('Install depth-anything-3 before preparing it')
    target = Path(next(iter(spec.submodule_search_locations))) / 'utils/export/__init__.py'
    source = target.read_text()
    patched = patch_source(source)
    compile(patched,str(target),'exec')
    if patched != source:
        target.write_text(patched)
    print('DA3 optional exporters use lazy imports:',target)


if __name__ == '__main__':
    main()
