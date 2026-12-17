import json

import pytest

from infra import assets

trimesh = pytest.importorskip('trimesh')


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A cache holding one generated mesh: Y up, 2 units tall, base at y = 0."""
    root = tmp_path / 'cache'
    (root / 'generated/crate').mkdir(parents=True)
    box = trimesh.creation.box(extents=(1, 2, 4))
    box.apply_translation((0, 1, 0))
    box.export(root / 'generated/crate/crate.obj')
    (root / 'mesh_catalog.json').write_text(json.dumps({'a_crate': {'path': 'generated/crate/crate.obj'}}))
    monkeypatch.setattr(assets, 'CACHE', root)
    monkeypatch.setattr(assets, 'generate', lambda items: pytest.fail(f'generated a cached mesh: {items}'))
    return root


def test_cached_mesh_is_placed_at_real_size_z_up_on_its_base(cache, tmp_path, capsys):
    assets.main(tmp_path, 'crate', '0.5', 'A crate')
    mesh = trimesh.load(tmp_path / 'assets/crate/crate.obj', force='mesh')
    assert mesh.extents == pytest.approx([1.0, 0.25, 0.5])      # the longer side is turned onto X
    assert mesh.bounds[0][2] == pytest.approx(0)
    assert 'assets/crate/crate.obj: 1.000 x 0.250 x 0.500 m' in capsys.readouterr().out


def test_arguments_come_in_threes(cache, tmp_path):
    with pytest.raises(SystemExit):
        assets.main(tmp_path, 'crate', '0.5')


@pytest.fixture
def chrono_data(tmp_path, monkeypatch):
    """A Chrono data directory with one textured model, 2 m tall, and its collision twin."""
    folder = tmp_path / 'data/vehicle/cart'
    folder.mkdir(parents=True)
    corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (-1, 1)]
    obj = 'mtllib cart.mtl\n' + ''.join(f'v {x} {y} {z}\n' for x, y, z in corners) + 'f 1 2 3\n'
    (folder / 'cart_wheel.obj').write_text(obj)
    (folder / 'cart_wheel_col.obj').write_text(obj)
    (folder / 'cart.mtl').write_text('newmtl rubber\nmap_Kd rubber.png\n')
    (folder / 'rubber.png').write_bytes(b'png')
    monkeypatch.setattr(assets, 'chrono_data', lambda: tmp_path / 'data')
    return tmp_path / 'data'


def test_find_lists_display_models_with_their_extents(chrono_data, capsys):
    assets.main('unused', 'find', 'cart', 'WHEEL')
    assert capsys.readouterr().out.splitlines() == [
        'vehicle/cart/cart_wheel.obj: 1.000 x 1.000 x 2.000 m (x, y, z)', '1 model(s)']


def test_chrono_model_is_copied_at_the_wanted_height_with_its_textures(chrono_data, cache, tmp_path, capsys):
    assets.main(tmp_path, 'wheel', '0.5', 'vehicle/cart/cart_wheel.obj')
    placed = tmp_path / 'assets/wheel'
    assert 'assets/wheel/wheel.obj: 0.250 x 0.250 x 0.500 m' in capsys.readouterr().out
    assert sorted(p.name for p in placed.iterdir()) == ['cart.mtl', 'rubber.png', 'wheel.obj']
    assert 'v 0.250000 0.250000 -0.250000' in (placed / 'wheel.obj').read_text()   # its own origin is kept


def test_prepare_fetches_in_the_background_and_drops_what_this_machine_cannot_make(chrono_data, tmp_path,
                                                                                    monkeypatch):
    started = []
    monkeypatch.setattr(assets.subprocess, 'Popen', lambda command, **kwargs: started.append(command))
    monkeypatch.setattr(assets, 'generator', lambda: None)
    plan = [{'name': 'Wheel', 'height': 0.5, 'source': 'chrono', 'model': 'vehicle/cart/cart_wheel.obj'},
            {'name': 'ghost', 'height': 1, 'source': 'chrono', 'model': 'vehicle/none.obj'},
            {'name': 'bench', 'height': 0.9, 'source': 'generate', 'model': 'a wooden park bench'}]
    assert assets.prepare(tmp_path, plan) == './asset wheel 0.5 vehicle/cart/cart_wheel.obj'
    assert started[0][-3:] == ['wheel', '0.5', 'vehicle/cart/cart_wheel.obj']
    monkeypatch.setattr(assets, 'generator', lambda: {'ready': True})
    assert assets.prepare(tmp_path, plan).endswith('bench 0.9 "a wooden park bench"')
    assert assets.prepare(tmp_path, []) == '' and len(started) == 2
