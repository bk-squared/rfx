"""Physical-clock measurement descriptions and shared DFT primitives."""

from rfx.measurement.decay import (
    AUTO_END,
    decay_stop_first,
    finish_decay,
    make_decay_stop,
    one_step_xs,
    warn_dc_floor,
)
from rfx.measurement.declared import (
    package_declared_measurements,
)
from rfx.measurement.energy_windows import (
    admit_energy_windows,
    declare_energy_windows,
)
from rfx.measurement.flux_weights import (
    grid_flux_monitor,
)
from rfx.measurement.graded_result import (
    assemble_graded_result,
)
from rfx.measurement.monitors import (
    default_frequency_grid,
)
from rfx.measurement.oblique import (
    reconstruct_oblique_physical,
)
from rfx.measurement.phasors import (
    exp_j,
)
from rfx.measurement.plan import (
    build_measurement_plan,
    measurement_plan,
)
from rfx.measurement.port_registration import (
    graded_acc_indices,
    graded_accumulators,
    graded_s_ports,
    graded_s_voltage,
    graded_specs,
    ordered_specs,
    register_lumped,
    register_wire,
)
from rfx.measurement.port_s import (
    observed_port_s,
    port_s_from_record,
)
from rfx.measurement.port_time import (
    PortTimeRecord,
)
from rfx.measurement.radiated_flux import (
    flux_box_bounds,
    radiated_power,
)
from rfx.measurement.settling import (
    attach_run_settling_witness,
    settling_db_from_named_records,
    settling_db_from_port_records,
    warn_postrun_energy_witness,
)
from rfx.measurement.setup import (
    register_plane,
)
from rfx.measurement.time_records import (
    init_graded_records,
    init_uniform_records,
    uniform_records,
    with_graded_records,
)
from rfx.measurement.waveguide_modal import (
    extract_waveguide_sparams_overlap,
    init_overlap_dft,
    modal_current,
    modal_voltage,
    mode_self_overlap,
    overlap_modal_amplitude,
    OverlapDFTAccumulators,
    update_overlap_dft,
    update_waveguide_port_probe,
)
from rfx.measurement.waveguide_planes import (
    admit_waveguide_entries,
    admit_waveguide_planes,
)
from rfx.measurement.waveguide_s import (
    extract_multimode_s_matrix,
    extract_multimode_s_matrix_flux,
    extract_waveguide_port_waves,
    extract_waveguide_s11,
    extract_waveguide_s21,
    extract_waveguide_s_matrix,
    extract_waveguide_s_matrix_flux,
    extract_waveguide_s_params_normalized,
    extract_waveguide_sparams,
    waveguide_plane_positions,
)

__all__ = [
    "admit_energy_windows",
    "admit_waveguide_entries",
    "admit_waveguide_planes",
    "assemble_graded_result",
    "attach_run_settling_witness",
    "AUTO_END",
    "build_measurement_plan",
    "decay_stop_first",
    "declare_energy_windows",
    "default_frequency_grid",
    "exp_j",
    "extract_multimode_s_matrix",
    "extract_multimode_s_matrix_flux",
    "extract_waveguide_port_waves",
    "extract_waveguide_s11",
    "extract_waveguide_s21",
    "extract_waveguide_s_matrix",
    "extract_waveguide_s_matrix_flux",
    "extract_waveguide_s_params_normalized",
    "extract_waveguide_sparams",
    "extract_waveguide_sparams_overlap",
    "finish_decay",
    "flux_box_bounds",
    "graded_acc_indices",
    "graded_accumulators",
    "graded_s_ports",
    "graded_s_voltage",
    "graded_specs",
    "grid_flux_monitor",
    "init_graded_records",
    "init_overlap_dft",
    "init_uniform_records",
    "make_decay_stop",
    "measurement_plan",
    "modal_current",
    "modal_voltage",
    "mode_self_overlap",
    "observed_port_s",
    "one_step_xs",
    "ordered_specs",
    "overlap_modal_amplitude",
    "OverlapDFTAccumulators",
    "package_declared_measurements",
    "port_s_from_record",
    "PortTimeRecord",
    "radiated_power",
    "reconstruct_oblique_physical",
    "register_lumped",
    "register_plane",
    "register_wire",
    "settling_db_from_named_records",
    "settling_db_from_port_records",
    "uniform_records",
    "update_overlap_dft",
    "update_waveguide_port_probe",
    "warn_dc_floor",
    "warn_postrun_energy_witness",
    "waveguide_plane_positions",
    "with_graded_records",
]
