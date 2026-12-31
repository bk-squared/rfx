"""C: a compensation term lost at setup, vector-pad or slab-wrap boundaries raises."""
import pytest

from tests.contracts.test_port_accumulator_distributed import check_distributed
from tests.contracts.test_port_accumulator_transport import check_route


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('kind', ['wire', 'lumped'])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_actual_setup_companion_deletion(monkeypatch, graded, kind, entry):
    from rfx.stepping import uniform_loop, graded_loop
    module, name = (graded_loop, '_build_nu_scan') if graded else (uniform_loop, '_build_step_setup')
    original = getattr(module, name)
    def setup(*args, **kwargs):
        product = original(*args, **kwargs)
        key = '_graded_sparam_comp' if graded else f'_{kind}_sparam_comp'
        assert key in product.carry_init
        del product.carry_init[key]
        return product
    monkeypatch.setattr(module, name, setup)
    with pytest.raises(KeyError):
        check_route(monkeypatch, (kind, graded, entry, 'fixed'))


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_actual_distributed_setup_deletion(monkeypatch, graded, kind):
    from rfx.stepping import slab_ports, slab_wrap_uniform
    if graded:
        original = slab_ports.setup_ports
        def setup(context, carry, *args, **kwargs):
            result = original(context, carry, *args, **kwargs)
            del carry['_graded_sparam_comp']
            return result
        monkeypatch.setattr(slab_ports, 'setup_ports', setup)
    else:
        original = slab_wrap_uniform.prepare_uniform
        def prepare(*args, **kwargs):
            result = original(*args, **kwargs)
            del result[0][f'_{kind}_sparam_comp']
            return result
        monkeypatch.setattr(slab_wrap_uniform, 'prepare_uniform', prepare)
    with pytest.raises(KeyError):
        check_distributed(monkeypatch, kind, graded, 'run')


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_actual_vector_pad_filter_deletion(monkeypatch, kind):
    from rfx.stepping import vector_pad
    key = f'_{kind}_sparam_comp'
    original = vector_pad.pad_carry
    def changed(carry, plan):
        result = original(carry, plan)
        del result[key]
        return result
    monkeypatch.setattr(vector_pad, 'pad_carry', changed)
    with pytest.raises(KeyError):
        check_route(monkeypatch, (kind, False, 'run', 'padded'))
