"""One physical coax layout, exact nodes, closed feeds and propagating waves."""
from collections import deque
from dataclasses import replace
from decimal import localcontext
import re
from types import SimpleNamespace
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation
from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.model.coax_line import coax_port_layout, coax_pin_cells, coax_shield_gap_cells, coax_source_node
from rfx.model.coax_port import _pin_tip_node
from rfx.measurement.coax_records import (
    STATUS_NOT_PROPAGATING, STATUS_OK, STATUS_NOT_APPLICABLE_LOSSY,
    coaxial_line_reflection_from_plane_voltages, solve_two_port_from_wave_amplitudes,
)
from tests.unit.model.test_coax_plane_rule import (
    test_default_band_rows, test_declared_band_rows, test_start_fallback_pin,
    test_clearance_fallback_row, test_cutoff_wavenumbers,
)

L_MIN_T1E3_1MM = 141
L_MIN_T1E3_025MM = 546


def scene(*, dz=1e-3, length=.32, face='top', tolerance=1e-2, radii=(1e-3,6e-3), freq_min=1.5e9):
    sim = Simulation(freq_max=4.5e9, domain=(.024,.024,length), dx=dz,
        boundary='cpml', cpml_layers=8, snap='declared')
    sim.add_coaxial_port((.012,.012,4*dz if face=='top' else length-4*dz),
        face=face, pin_length=0., pin_radius=radii[0], outer_radius=radii[1],
        freq_min=freq_min, layout_tolerance=tolerance)
    return sim


def layout(sim):
    grid = sim._build_grid()
    pads = tuple(getattr(grid,f'pad_{a}_{s}') for a in 'xyz' for s in ('lo','hi'))
    return grid, coax_port_layout(grid,sim._coaxial_ports[0],absorber_pads=pads,freq_max=sim._freq_max)


@pytest.mark.parametrize('face',['top','bottom'])
@pytest.mark.parametrize('tolerance,start,spacing,clearance,min_cells',[(1e-2,49,8,21,175),(1e-3,56,16,27,276)])
def test_realized_layout(face,tolerance,start,spacing,clearance,min_cells):
    sim = scene(dz=.5e-3,face=face,tolerance=tolerance)
    grid, result = layout(sim)
    direction = 1 if face == 'top' else -1
    ref = result.reference_index
    assert result.plane_indices == tuple(ref+direction*(start+k*spacing) for k in range(12))
    far = result.z_hi_index if direction==1 else result.z_lo_index+1
    n = far-3-grid.pad_z_lo if direction==1 else far+3-grid.pad_z_lo
    assert result.source_index == grid.pad_z_lo+n-direction*(n%2)-direction*13
    assert direction*(result.source_index-result.plane_indices[-1]) >= clearance
    short = scene(dz=.5e-3, length=(min_cells+4)*.5e-3,face=face,tolerance=tolerance)
    with pytest.raises(RfxUnsupported,match='lengthen the line by.*cells.*mm.*raise freq_min='):
        layout(short)


@pytest.mark.parametrize('face', ('bottom', 'top'))
@pytest.mark.parametrize('freq_max,freq_min,line,needed', (
    (6e9, 2.5e9, .0395, 32.), (20e9, 2.5e9, .033, 32.), (6e9, None, .041, 39.75)))
def test_short_line_is_accepted_at_the_freq_max_the_refusal_names(face, freq_max, freq_min, line, needed):
    def connector(high, low):
        sim = Simulation(freq_max=high, domain=(.016, .016, line + .001), dx=.25e-3,
                         boundary='cpml', cpml_layers=8, snap='declared')
        sim.add_coaxial_port((.008, .008, line if face == 'bottom' else .001), face=face, pin_length=0.,
                             pin_radius=.635e-3, outer_radius=2.125e-3, freq_min=low)
        return sim

    with pytest.raises(RfxUnsupported, match='twelve voltage planes') as refusal:
        layout(connector(freq_max, freq_min))
    named, low, length = map(float, re.search(
        r'Simulation\(freq_max=([^)]+)\) and freq_min=(\S+) it needs (\S+) mm', str(refusal.value)).groups())
    assert length == needed
    layout(connector(named, low))


def test_short_line_refusal_names_no_freq_max_when_none_shortens_it():
    sim = Simulation(freq_max=18.4e9, domain=(.016, .016, .025), dx=.25e-3, boundary='cpml', cpml_layers=8, snap='declared')
    sim.add_coaxial_port((.008, .008, .024), face='bottom', pin_length=0., pin_radius=.635e-3,
                         outer_radius=2.125e-3, freq_min=2.5e9)
    with pytest.raises(RfxUnsupported, match='twelve voltage planes') as refusal:
        layout(sim)
    assert 'Simulation(freq_max=' not in str(refusal.value)


def test_exact_fraction_ties():
    with localcontext() as context:
        context.prec=4
        assert coax_shield_gap_cells(1.5e-3,.3e-3)==5
        assert coax_pin_cells(.15e-3,.1e-3)==2
        assert coax_pin_cells(.75e-3,.3e-3)==2
        for face,sign in [('top',-1),('bottom',1)]:
            port = SimpleNamespace(face=face,pin_length=.15e-3)
            assert _pin_tip_node(SimpleNamespace(dx=.1e-3),port,SimpleNamespace(reference_index=10))==10+sign*2
            port.pin_length=.75e-3
            assert _pin_tip_node(SimpleNamespace(dx=.3e-3),port,SimpleNamespace(reference_index=10))==10+sign*2


@pytest.mark.parametrize('face',['top','bottom'])
def test_source_parity_and_dz_perturbations(face):
    for far in range(55,61):
        for pad in (0,4,7):
            n = far-3-pad if face=='top' else far+3-pad
            expected = pad+n-(n%2)-6 if face=='top' else pad+n+(n%2)+6
            with localcontext() as context:
                context.prec=4
                assert coax_source_node(far,face,pad,setback=6)==expected
    with pytest.raises(ValueError):
        coax_source_node(60,'left',4,setback=6)
    from rfx.sparams._coax_calculator_layout import calculator_end
    sim = scene(dz=.0003,radii=(.0003,.0014))
    grid = sim._build_grid()
    for dz in (np.nextafter(.0003,0),.0003,np.nextafter(.0003,1)):
        proxy = SimpleNamespace(**grid.__dict__)
        proxy.dx=dz
        proxy.is_constant=lambda axis:True
        proxy.cells=grid.cells
        end = calculator_end(proxy,sim._coaxial_ports[0],face=face,cap=1000,
            opposite=0 if face=='top' else 2000,freq_max=4.5e9,layout_tolerance=1e-2)
        n=1000-3-grid.pad_z_lo if face=='top' else 1000+3-grid.pad_z_lo
        assert end.source==grid.pad_z_lo+n-(n%2)-6 if face=='top' else end.source==grid.pad_z_lo+n+(n%2)+6


@pytest.mark.parametrize('entry',['reflection','two','transition'])
@pytest.mark.parametrize('keyword,value,message',[
    ('probe_count',11,'12.*omit probe_count'),('probe_count',True,'12.*omit probe_count'),
    ('probe_count',12.,'12.*omit probe_count'),('probe_start_cells',0,'probe_start_cells.*at least'),
    ('probe_spacing_cells',0,'probe_spacing_cells.*at least'),
])
def test_calculator_refuses_layout_keywords(entry,keyword,value,message):
    from rfx.sparams._coax_calculator_layout import calculator_end
    sim=scene()
    grid=sim._build_grid()
    with pytest.raises(RfxRefusal,match=message):
        if entry=='reflection':
            sim.compute_coaxial_line_reflection(n_steps=3,**{keyword:value})
        elif entry=='two':
            sim.compute_coaxial_two_port(n_steps=3,**{keyword:value})
        else:
            calculator_end(grid,sim._coaxial_ports[0],face='bottom',cap=grid.pad_z_lo+2,
                opposite=grid.shape[2]-grid.pad_z_hi-2,freq_max=4.5e9,layout_tolerance=1e-2,**{keyword:value})


def test_calculator_follows_port_layout_tolerance():
    sim=scene(tolerance=1e-3)
    with pytest.raises(RfxRefusal,match='differs from the port declaration'):
        sim.compute_coaxial_line_reflection(termination='short',n_steps=3,layout_tolerance=1e-2)


@pytest.mark.parametrize('value',[0.,.005,True])
def test_refuses_undeclared_layout_tolerance(value):
    with pytest.raises(RfxUnsupported,match='1e-2 or 1e-3'):
        scene(tolerance=value)


def _voltages():
    z=.001*(10+4*np.arange(12))
    clean=np.exp(120j*z)+.3*np.exp(.7j)*np.exp(-120j*z)
    evanescent=np.exp(250*z).astype(complex)
    return z,clean,evanescent


@pytest.mark.parametrize('prefer',[False,True])
def test_nonpropagating_masks_every_wave(prefer):
    z,clean,bad=_voltages()
    valid=coaxial_line_reflection_from_plane_voltages(z,clean,reference_plane_m=0.,_prefer_jnp=prefer)
    out=coaxial_line_reflection_from_plane_voltages(z,bad,reference_plane_m=0.,_prefer_jnp=prefer)
    assert bool(valid.propagating_ok)
    assert int(valid.status_code)==STATUS_OK
    assert not bool(out.propagating_ok)
    assert int(out.status_code)==STATUS_NOT_PROPAGATING
    for value in (out.gamma,out.reflection,out.forward_amp,out.backward_amp):
        assert np.isnan(np.real(value)) and np.isnan(np.imag(value))
    assert np.isnan(float(out.fit_residual))
    assert np.isfinite(complex(valid.gamma)) and np.isfinite(float(valid.fit_residual))
    lossy=coaxial_line_reflection_from_plane_voltages(z,bad,reference_plane_m=0.,lossy=True,_prefer_jnp=prefer)
    assert bool(lossy.propagating_ok)
    assert int(lossy.status_code)==STATUS_NOT_APPLICABLE_LOSSY


def test_jit_refused_neighbor_has_finite_zero_gradient():
    z,clean,bad=_voltages()
    def objective(x):
        v=jnp.stack((jnp.asarray(clean)*x,jnp.asarray(bad)*x))
        fits=jax.vmap(lambda row:coaxial_line_reflection_from_plane_voltages(z,row,reference_plane_m=0.))(v)
        return jnp.sum(jnp.where(fits.propagating_ok,jnp.real(fits.forward_amp),0.))
    derivative=jax.jit(jax.grad(objective))(1.)
    assert np.isfinite(derivative)
    assert abs(float(derivative)-1.)<1e-4


@pytest.mark.parametrize('prefer',[False,True])
def test_two_port_refused_slice_safe_solve(prefer):
    a=np.repeat(np.eye(2,dtype=complex)[:,:,None],2,axis=2)
    b=np.repeat(np.array([[.1,.5],[.5,.1]],complex)[:,:,None],2,axis=2)
    a[:,:,1]=np.nan+1j*np.nan
    out=solve_two_port_from_wave_amplitudes(a,b,_prefer_jnp=prefer)
    np.testing.assert_allclose(out.s_params[:,:,0],b[:,:,0],atol=1e-6)
    assert np.isnan(out.s_params[:,:,1]).all() and np.isnan(out.cond_a[1])
    if prefer:
        def objective(x):
            result=solve_two_port_from_wave_amplitudes(jnp.asarray(a),jnp.asarray(b)*x,_prefer_jnp=True)
            return jnp.real(result.s_params[0,0,0])
        assert float(jax.jit(jax.grad(objective))(1.))==pytest.approx(.1,abs=1e-6)


def _closure(grid,port,cells,entities,cap,source,face):
    direction=1 if face=='top' else -1
    x=(np.arange(grid.shape[0])-grid.pad_x_lo)*grid.dx-port.position[0]
    y=(np.arange(grid.shape[1])-grid.pad_y_lo)*grid.dx-port.position[1]
    radius=np.hypot(x[:,None],y[None,:])
    shell=next(e for e in entities if e.entity_id.endswith('/shell'))
    outer=shell.declared_radii_m[1]
    seeds=np.argwhere((radius>port.pin_radius)&(radius<=port.outer_radius)&~cells[:,:,source])
    assert seeds.size
    queue=deque((int(i),int(j),source) for i,j in seeds)
    seen=set(queue)
    axial=np.where(np.asarray(shell.cells))[2]
    lo,hi=(int(axial.min()),cap+1) if direction==1 else (cap-1,int(axial.max()))
    while queue:
        i,j,k=queue.popleft()
        assert direction*(k-cap)<=0,'flood escaped beyond cap'
        assert radius[i,j]<=outer,'flood escaped shell'
        for point in ((i-1,j,k),(i+1,j,k),(i,j-1,k),(i,j+1,k),(i,j,k-1),(i,j,k+1)):
            a,b,c=point
            if 0<=a<grid.shape[0] and 0<=b<grid.shape[1] and lo<=c<=hi and point not in seen and not cells[point]:
                seen.add(point)
                queue.append(point)


def _capture_build(monkeypatch,sim,entry,**kwargs):
    from rfx.model import conductors
    built=[]
    original=conductors.coax_kernel_conductors
    def capture(*args,**kw):
        built.append((args[1],np.asarray(args[3]),args[5]))
        return original(*args,**kw)
    class ReachedKernel(Exception):
        pass
    def kernel(*args,**kw):
        raise ReachedKernel
    monkeypatch.setattr(conductors,'coax_kernel_conductors',capture)
    monkeypatch.setattr('rfx.sparams.coax.coax_kernel_conductors',capture)
    monkeypatch.setattr('rfx.simulation.run',kernel)
    with pytest.raises(ReachedKernel):
        if entry in ('run','forward'):
            getattr(sim,entry)(n_steps=3,skip_preflight=True)
        else:
            getattr(sim,entry)(n_steps=3,**kwargs)
    assert built
    return built[-1]


@pytest.mark.parametrize('entry',['run','forward','compute_coaxial_line_reflection','compute_coaxial_two_port','compute_coax_msl_transition'])
def test_shielded_end_closure(monkeypatch,entry):
    sim=transition_scene() if entry=='compute_coax_msl_transition' else scene()
    kwargs=dict(junction_x=.001,eps_r_sub=3.66,skip_preflight=True,strict_passivity=False,msl_probe_count=9,msl_probe_start_cells=4,msl_probe_spacing_cells=10) if entry=='compute_coax_msl_transition' else {}
    grid,cells,entities=_capture_build(monkeypatch,sim,entry,**kwargs)
    port=sim._coaxial_ports[0]
    caps=[e for e in entities if '/cap/' in e.entity_id]
    assert len(caps)==(2 if entry=='compute_coaxial_two_port' else 1)
    for cap in caps:
        k=int(np.where(cap.cells)[2][0])
        face='top' if k>grid.shape[2]/2 else 'bottom'
        n=k-3-grid.pad_z_lo if face=='top' else k+3-grid.pad_z_lo
        gap=6
        source=grid.pad_z_lo+n-(n%2)-(gap+1) if face=='top' else grid.pad_z_lo+n+(n%2)+(gap+1)
        _closure(grid,port,cells,entities,k,source,face)


def _checked_short(dz, minimum):
    from rfx.model.coax_planes import coax_plane_rule
    assert coax_plane_rule(inner_radius=.001,outer_radius=.006,eps_r=2.1,dz=dz,
        freq_max=4.5e9,freq_min=1.5e9,kappa=1.09,tolerance=1e-3).min_line_cells==minimum
    sim = short_scene(dz, minimum)
    grid,realized=layout(sim)
    assert realized.z_hi_index-realized.reference_index==minimum+1
    if dz==.5e-3:
        assert realized.plane_indices[0]-realized.reference_index==56
        assert np.diff(realized.plane_indices).tolist()==[16]*11
    return sim


def test_shortest_line_layout_at_quarter_millimetre():
    _checked_short(.25e-3, L_MIN_T1E3_025MM)


@pytest.mark.parametrize("dz,minimum", [
    (1e-3, L_MIN_T1E3_1MM), pytest.param(.5e-3, 276, marks=pytest.mark.slow)])
def test_lossless_short_spectral_pin(dz, minimum):
    sim = _checked_short(dz, minimum)
    steps=100*int(np.ceil(.6*minimum))
    run = sim.run(n_steps=steps, s_param_freqs=np.linspace(1.5e9, 4.5e9, 11), skip_preflight=True)
    calculator = scene(dz=dz, length=(minimum+6)*dz, tolerance=1e-3).compute_coaxial_line_reflection(
        termination="short", n_steps=steps, freqs=np.linspace(1.5e9, 4.5e9, 11))
    _check_short_spectrum(dz, "run", run.s_params)
    _check_short_spectrum(dz, "calculator", calculator.s11)
    assert calculator.settling_db <= -40


def _check_short_spectrum(dz, name, s11):
    assert np.isfinite(s11).all()
    error = float(np.max(abs(abs(s11)-1)))
    print(f'lossless_short dz={dz} {name} max_error={error}', file=sys.stderr)
    assert error <= 1e-3


def short_scene(dz,minimum):
    sim=Simulation(freq_max=4.5e9,domain=(.024,.024,(minimum+6)*dz),dx=dz,
        boundary='cpml',cpml_layers=8,snap='declared')
    short=Box((0.,0.,3*dz),(.024,.024,4*dz))
    sim.add(short,material='pec')
    sim.add_coaxial_port((.012,.012,4*dz),face='top',pin_length=dz,
        pin_radius=1e-3,outer_radius=6e-3,freq_min=1.5e9,
        layout_tolerance=1e-3,terminates=short)
    return sim


@pytest.mark.slow
@pytest.mark.parametrize('dz,minimum',[(1e-3,L_MIN_T1E3_1MM),(.5e-3,276)])
def test_feed_end_isolation_pin(dz,minimum):
    """A full wall at the cap plane, realized on the grid, changes S11 of the shorted line by less than 1e-5."""
    frequencies=np.linspace(1.5e9,4.5e9,11)
    steps=100*int(np.ceil(.6*minimum))
    spectra=[]
    for walled in (False,True):
        sim=short_scene(dz,minimum)
        grid,realized=layout(sim)
        if walled:
            cap=(realized.z_hi_index-grid.pad_z_lo)*dz
            sim.add(Box((0.,0.,cap),(.024,.024,cap)),material='pec')
        record=sim.realized_geometry()
        nx,ny=grid.shape[0],grid.shape[1]
        xs=(grid.pad_x_lo+1,nx//2,nx-grid.pad_x_hi-2)
        ys=(grid.pad_y_lo+1,ny//2,ny-grid.pad_y_hi-2)
        columns=[(i,j) for i in xs for j in ys if (i,j)!=(nx//2,ny//2)]
        near=set(range(realized.z_hi_index-1,realized.z_hi_index+2))
        walls=[sorted(near.intersection(record.wall_planes(2,ij=column))) for column in columns]
        near_cap=[k for k in sorted(near) if all(k in w for w in walls)]
        assert all(bool(w)==walled for w in walls),walls
        print(f'feed_end_isolation dz={dz} walled={walled} full_pec_planes_near_cap={near_cap}',file=sys.stderr)
        assert bool(near_cap)==walled
        result=sim.run(n_steps=steps,s_param_freqs=frequencies,skip_preflight=True)
        spectra.append(np.asarray(result.s_params))
    assert np.isfinite(spectra).all()
    difference=float(np.max(abs(spectra[0]-spectra[1])))
    print(f'feed_end_isolation dz={dz} max_dS11={difference}',file=sys.stderr)
    assert difference<1e-5


def transition_scene(tolerance=1e-2):
    ground,height=.045,.0003
    sim=Simulation(snap='declared',freq_max=16e9,domain=(.0125,.0034,.05),dx=.0001,cpml_layers=8,boundary='cpml')
    sim.add_material('sub',eps_r=3.66)
    sim.add(Box((0,0,ground),(.0125,.0034,ground+height)),material='sub')
    for x0,x1,y0,y1 in ((0,.0006,0,.0034),(.0014,.0125,0,.0034),(.0006,.0014,0,.0013),(.0006,.0014,.0021,.0034)):
        sim.add(Box((x0,y0,ground),(x1,y1,ground)),material='pec')
    sim.add(Box((.001,.0014,ground+height),(.0125,.002,ground+height)),material='pec')
    sim.add(Cylinder(center=(.001,.0017,ground+height/2),radius=.0002,height=height,axis='z'),material='pec')
    sim.add_coaxial_port((.001,.0017,ground),face='bottom',pin_radius=.0002,outer_radius=.0006,layout_tolerance=tolerance)
    sim.add_msl_port((.011,.0017,ground),width=.0006,height=height,direction='-x',impedance=50.,eps_r_sub=3.66,mode='laplace')
    return sim


def test_transition_and_two_port_assemblers_mask_refused_bin():
    from rfx.measurement.sparam_assembly import _assemble_coaxial_two_port_from_voltages, _assemble_coax_msl_transition_from_voltages
    z,clean,bad=_voltages()
    v=np.stack((np.stack((clean,bad),axis=-1),np.stack((clean*.7,bad),axis=-1)))
    out=_assemble_coaxial_two_port_from_voltages(z_planes_bot_m=z,z_planes_top_m=z,v_bot_by_drive=v,v_top_by_drive=v,ref_top_m=.08,ref_bot_m=0.)
    assert np.isnan(out[0][:,:,1]).all()
    assert np.isnan(out[1][1])
    out=_assemble_coax_msl_transition_from_voltages(z_coax_planes_m=z,x_msl_planes_m=z,v_coax_by_drive=v,v_msl_by_drive=v,ref_coax_m=.08,ref_msl_m=0.,z0_coax=50.,z0_msl=50.)
    assert np.isnan(out[0][:,:,1]).all()
    assert np.isnan(out[1][1]) and np.isnan(out[2][1])


def test_concrete_and_jit_status_and_nan_positions():
    from rfx.measurement.coax_port import coax_port_s11
    from rfx.measurement.plan import Owner,ReferencePlane
    sim=scene()
    grid,realized=layout(sim)
    refs=tuple(ReferencePlane(f'probe:{i}',2,int(p),float(grid.node_of(2,int(p))))
        for i,p in enumerate(realized.plane_indices))
    refs+=(ReferencePlane('deembedding',2,realized.reference_index,
        float(grid.node_of(2,realized.reference_index))),)
    owner=Owner('coax_port:0:mode:0','coax',(),np.array([1.5e9,3e9]),refs)
    z=(np.asarray(realized.plane_indices)-realized.reference_index)*grid.dx
    v=np.stack((np.exp(120j*z)+.3*np.exp(-120j*z),np.exp(250*z)),axis=-1)
    def extract(value):
        s,metadata=coax_port_s11(value,owner=owner,z_tem_ohm=50.,impedance=50.,freq_min=1.5e9,freq_max=4.5e9)
        return s,metadata['propagating_ok'],metadata['status_codes']
    a=extract(jnp.asarray(v))
    b=jax.jit(extract)(jnp.asarray(v))
    for left,right in zip(a,b):
        np.testing.assert_array_equal(np.isnan(left),np.isnan(right))
    np.testing.assert_array_equal(a[1], [True,False])
    np.testing.assert_array_equal(a[2], [0,1])
    np.testing.assert_array_equal(a[1],b[1])
    np.testing.assert_array_equal(a[2],b[2])


def test_run_forward_same_status_and_mask():
    sim=scene(length=.10)
    bins=np.array([1.5e9,3e9],dtype=np.float32)
    run=sim.run(n_steps=3,s_param_freqs=bins,skip_preflight=True)
    forward=sim.forward(n_steps=3,port_s11_freqs=bins)
    np.testing.assert_array_equal(np.isnan(run.s_params),np.isnan(forward.s_params))
    left=next(iter(run.coax_port_metadata.values()))
    right=next(iter(forward.coax_port_metadata.values()))
    np.testing.assert_array_equal(left['propagating_ok'],right['propagating_ok'])
    np.testing.assert_array_equal(left['status_codes'],right['status_codes'])


@pytest.mark.parametrize('face',['top','bottom'])
def test_shield_stamp_fraction_gap(face):
    from rfx.model.coax_line import CoaxLineEnd,build_coax_line
    sim=scene(dz=.0003,length=.08,face=face,radii=(.0003,.0015))
    grid=sim._build_grid()
    materials=sim._build_materials(grid)[0]
    port=sim._coaxial_ports[0]
    lo,hi=grid.pad_z_lo+2,grid.shape[2]-grid.pad_z_hi-2
    cap=hi if face=='top' else lo
    direction=-1 if face=='top' else 1
    source=coax_source_node(cap,face,grid.pad_z_lo,setback=6)
    line=build_coax_line(grid,materials,center_xy=(.012,.012),pin_radius=.0003,outer_radius=.0015,
        z_lo_index=lo,z_hi_index=hi,ends=[CoaxLineEnd(cap+direction*7,source,(),50.,port)],n_steps=3,field_scale=1e4)
    pin=next(e for e in line.conductor_entities if e.entity_id.endswith('/pin'))
    end=np.where(pin.cells)[2].max() if face=='top' else np.where(pin.cells)[2].min()
    assert abs(cap-end)-1==5


def test_declared_t1e3_rule_receipts():
    from rfx.model.coax_planes import coax_plane_rule
    for dz in (1e-3,.5e-3,.25e-3):
        rule=coax_plane_rule(inner_radius=.001,outer_radius=.006,eps_r=2.1,dz=dz,
            freq_max=4.5e9,freq_min=1.5e9,kappa=1.09,tolerance=1e-3)
        print(f'C20_RULE dz={dz:.9g} row={"/".join(map(str,rule[:7]))} start_fallback={rule.start_fallback} clearance_fallback={rule.clearance_fallback}',file=sys.stderr)
        if dz==.5e-3:
            assert rule[:7]==(56,16,24,27,27,12,276)


@pytest.mark.parametrize('face',['top','bottom'])
def test_port_layout_fraction_gap(face):
    sim=scene(dz=.0003,face=face,radii=(.0003,.0015))
    grid=sim._build_grid()
    pads=tuple(getattr(grid,f'pad_{a}_{side}') for a in 'xyz' for side in ('lo','hi'))
    for dz,gap in ((np.nextafter(.0003,0),6),(.0003,5),(np.nextafter(.0003,1),5)):
        proxy=SimpleNamespace(**grid.__dict__)
        proxy.dx=dz
        proxy.shape=grid.shape
        proxy.position_to_index=grid.position_to_index
        proxy.is_constant=grid.is_constant
        proxy.cells=grid.cells
        proxy.node_of=grid.node_of
        realized=coax_port_layout(proxy,sim._coaxial_ports[0],absorber_pads=pads,freq_max=sim._freq_max)
        far=grid.shape[2]-grid.pad_z_hi-2 if face=='top' else grid.pad_z_lo+1
        direction=1 if face=='top' else -1
        assert realized.feed_index==far-direction*(gap+2)
        n=far-3-grid.pad_z_lo if face=='top' else far+3-grid.pad_z_lo
        assert realized.source_index==grid.pad_z_lo+n-direction*(n%2)-direction*(gap+1)


@pytest.mark.parametrize('entry',['compute_coaxial_line_reflection','compute_coaxial_two_port','compute_coax_msl_transition'])
def test_calculator_tolerance_reaches_realized_planes(monkeypatch,entry):
    import rfx.sparams.coax as calculators
    seen=[]
    original=calculators.build_coax_line
    def capture(*args,**kw):
        seen.extend(kw['ends'])
        return original(*args,**kw)
    monkeypatch.setattr(calculators,'build_coax_line',capture)
    sim=transition_scene(1e-3) if entry=='compute_coax_msl_transition' else scene(dz=.5e-3,tolerance=1e-3)
    kw={}
    if entry=='compute_coax_msl_transition':
        kw.update(junction_x=.001,eps_r_sub=3.66,skip_preflight=True,strict_passivity=False,
            msl_probe_count=9,msl_probe_start_cells=4,msl_probe_spacing_cells=10)
    _capture_build(monkeypatch,sim,entry,**kw)
    assert seen
    for end in seen:
        planes=np.asarray(end.plane_indices)
        beta_top=2*np.pi*sim._freq_max*np.sqrt(2.1)/299792458.
        spacing=int(np.ceil(1.09/beta_top/float(sim._build_grid().dx)-1e-9))
        assert np.diff(planes).tolist()==[spacing]*11
        if entry!='compute_coax_msl_transition':
            assert spacing==16


@pytest.mark.parametrize("entry", ["compute_coaxial_line_reflection", "compute_coaxial_two_port"])
@pytest.mark.parametrize("low, upper", [(1.5e9, 2.7e9), (2.7e9, 4.5e9), (3.15e9, 4.5e9)])
def test_line_default_band_at_probe(monkeypatch, entry, low, upper):
    class ProbeReached(Exception):
        pass

    def capture(*, freqs, **kwargs):
        raise ProbeReached(np.asarray(freqs))

    monkeypatch.setattr("rfx.probes.probes.init_dft_plane_probe", capture)
    calculate = getattr(scene(freq_min=low), entry)
    with pytest.raises(ProbeReached) as caught:
        calculate(n_steps=3)
    bins = caught.value.args[0]
    np.testing.assert_array_equal(bins[[0, -1]], np.asarray([low, upper], dtype=np.float32))
    assert bins.shape == (11,) and np.all(np.diff(bins) > 0)

    if low == 3.15e9:
        requested = np.array([3.2e9, 3.4e9, 4.1e9], dtype=np.float32)
        with pytest.raises(ProbeReached) as caught:
            calculate(n_steps=3, freqs=requested)
        np.testing.assert_array_equal(caught.value.args[0], requested)
        with pytest.raises(RfxRefusal, match="below freq_min"):
            calculate(n_steps=3, freqs=[2.7e9])
        with pytest.raises(RfxRefusal, match="above freq_max"):
            calculate(n_steps=3, freqs=[4.6e9])
