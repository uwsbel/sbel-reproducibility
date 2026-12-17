"""`./py "<expression>"`: one Python expression evaluated with PyChrono imported, to look up a
name, a signature or a docstring. The builder's workspace command; no GPU, a minute at most."""
import importlib
import pydoc
import sys

NAMES = {}
for alias, module in (('chrono', 'pychrono'), ('fea', 'pychrono.fea'), ('fsi', 'pychrono.fsi'),
                      ('vehicle', 'pychrono.vehicle'), ('sens', 'pychrono.sensor')):
    try:
        NAMES[alias] = importlib.import_module(module)
    except Exception:         # noqa: BLE001  a module that does not load here is simply absent
        pass
NAMES['help'] = lambda thing: print(pydoc.render_doc(thing, renderer=pydoc.plaintext))


def main(argv):
    if not argv:
        print('usage: ./py "<expression>", for example ./py "dir(chrono.ChBodyEasyBox)"')
        return 2
    expression = ' '.join(argv)
    try:
        value = eval(compile(expression, '<py>', 'eval'), NAMES)
    except SyntaxError:
        print('./py takes one expression (a name, dir(...), help(...)), not statements')
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f'{type(exc).__name__}: {exc}')
        return 1
    if value is not None:
        print(value if isinstance(value, str) else repr(value))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
