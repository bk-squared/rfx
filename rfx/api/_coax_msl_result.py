"""The result of the two-drive solve of a coaxial and a microstrip port."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CoaxMSLTransitionResult:
    """EXPERIMENTAL two-drive coax<->microstrip transition S-parameters.

    STATUS: **EXPERIMENTAL — not in the validated set**
    (``docs/guides/sparameter_support_matrix.md`` / ``.json``). This is the
    coax<->planar generalization of the mixed-family lane
    (:class:`MixedSMatrixResult`) and reuses the stage-2 coax two-port
    machinery's per-port wave extraction
    (:func:`rfx.sources.coaxial_port.coaxial_line_reflection_from_plane_voltages`)
    for BOTH ports — including the MSL side, in place of the diagnostic-only,
    sign-unstable N-probe SVD fit (``extract_msl_nprobe``; see its own
    docstring and :meth:`_SparamMixin.compute_mixed_s_matrix`'s "N-probe line
    Zc: DIAGNOSTIC ONLY" comment for the documented branch-sign instability
    this sidesteps) — a deliberate deviation from imitating the lane's
    own MSL extractor choice, made because the coax matrix-pencil fit
    deterministically pins the propagation-constant branch
    (``beta = Im(gamma) > 0``) while the N-probe fit does not.

    REFUSES BY DEFAULT:
    :meth:`_SparamMixin.compute_coax_msl_transition` takes
    ``strict_passivity=True`` as its default, so a non-passive extracted S
    raises ``ValueError`` from the shared guard instead of being returned;
    pass ``strict_passivity=False`` to get the diagnostic matrix with a
    ``UserWarning``. The single-family coax two-port lane
    (:class:`CoaxialTwoPortResult`) keeps the ``False`` default.

    Like :class:`MixedSMatrixResult`, ``s_params`` is in the **Kurokawa
    power-wave convention**: each port's raw modal-voltage wave amplitude
    (``forward_amp``/``backward_amp``, both in **volts** — the matrix-pencil
    fit is Z0-free) is divided by ``sqrt(z0_ref)`` of that port's OWN
    reference impedance (real reference impedances only — no ``Re()`` is
    taken anywhere in this lane's assembly; see
    :func:`_assemble_coax_msl_transition_from_voltages`) BEFORE the
    two-drive solve
    (:func:`rfx.sources.coaxial_port.solve_two_port_from_wave_amplitudes`).
    This step is load-bearing here in a way it was not for the coax-coax
    two-port lane: solving directly on RAW (un-normalized) volt-wave
    amplitudes leaves S_ii (diagonal) exactly correct but scales each
    off-diagonal S_ij (i != j) by ``sqrt(Z0_i/Z0_j)`` relative to the true
    power-wave value — invisible on a coax-coax through line (equal Z0
    cancels) but NOT invisible here, since the coax port's built TEM Z0
    and the MSL port's Hammerstad-Jensen Zc are generally different. This is
    the pre-declared "impedance-convention mismatch" failure mode: getting
    this normalization wrong presents as spurious reflection/transmission
    error even on an ideal, lossless transition.

    Reference planes sit at the physical launch discontinuity on BOTH sides
    by construction (``junction_z`` on the coax's own z axis, ``junction_x``
    on the MSL's own x axis — see ``reference_planes``), specifically to
    minimize the OTHER pre-declared failure mode ("reference-plane
    mismatch": the coax's axial z-feed-plane convention has no direct
    analogue in the MSL's along-trace x reference plane — these are
    different geometric axes). Off-diagonal PHASE nonetheless mixes two
    different transverse-mode conventions (coax TEM radial E-integral vs MSL
    quasi-TEM z line-integral) so magnitude is
    the validated observable, phase is provisional.

    NOT_TRACEABLE: both this result's own
    assembly and the underlying two extractors it composes
    (:meth:`_SparamMixin.compute_coax_msl_transition`'s coax stub +
    :func:`rfx.sources.msl_port.make_msl_port_sources`) run a concrete NumPy
    path only. AD is explicitly out of scope for this leg (unlike stage-2
    coax-coax, which has an ``eps_scale`` channel — no
    equivalent channel exists here).

    On the one committed fixture: reciprocity and the two-drive solve's raw ``cond_a`` are badly
    degenerate. The ORIGINAL attribution written for this fixture —
    "near-degenerate two-drive amplification from strong junction
    reflection" — did not survive its own data and was retracted. Three
    independent checks on this fixture refute it: (i) ``cond_a`` is almost
    entirely a per-drive amplitude SCALE artifact, not geometric
    near-parallelism — after per-column equilibration (see
    ``cond_a_equilibrated`` below) the two drives' incident-wave columns
    are near-ORTHOGONAL, not nearly parallel; (ii) the "both ports strongly
    reflecting" premise fails on this fixture's own measured ``|S22|``
    (near 0 at two of three bins, not near 1); (iii) the signature that
    DOES match is a drive-amplitude mismatch between the two unrelated
    source constructions (coax TEM plane source vs MSL Ez injection) —
    5-9 orders of magnitude apart on this fixture, visible directly in
    ``a_inc`` (see below). The PREDECLARED alternative — an MSL wave-
    extraction instrument-scoping limit, not junction physics — is
    positively supported instead: the MSL probe ladder on this fixture
    spans only 0.34%-3.37% of the guided wavelength across the three
    measured frequencies, and the fitted ``gamma`` on the MSL array does
    not track the analytic Hammerstad-Jensen propagation constant at all
    (off by a factor of 4-32x, and the two drives' own independent fits of
    the SAME array disagree with each other by 1-2 orders of magnitude —
    see
    ``test_post_review_discriminant_msl_ladder_too_short_for_pencil_fit``
    for the pure-geometry version of the same check). Whether the
    junction's own physical reflection ALSO contributes is genuinely
    UNRESOLVED by this one fixture — a preflight advisory on the same
    fixture (MSL port too close to its own x-CPML face) names a third,
    also-unruled-out candidate mechanism — but the extraction-class
    explanation is the better-supported one and is what a future retry
    (a longer MSL probe ladder, not attempted in this PR) would target.
    Do not read the reciprocity/degeneracy numbers on this result as
    evidence about coax<->MSL launch physics in general.

    ATTEMPT 2 (R2's escape clause — attempt 1's own named
    defect authorized exactly one retry): lengthened the MSL probe ladder
    1.000mm -> 8.000mm and widened the MSL port's x-CPML clearance
    200um -> 1500um, keeping the junction geometry byte-identical to
    attempt 1 (asserted, see
    ``tests/unit/sparams/test_coax_msl_transition.py::
    test_attempt2_junction_geometry_is_byte_identical_to_attempt1``).

    Verdict, per the RUN-LENGTH INVARIANCE TEST across two settling
    checkpoints (20000 -> 45000 steps):
    the fitted ``gamma`` is the ONE quantity that is stable across both
    checkpoints and lands inside the predeclared [0.8, 1.3] band both
    times — CONFIRMED, but PROVISIONAL pending a fully settled run
    (neither checkpoint clears the -40 dB ring-down rule; see
    ``tests/unit/sparams/test_coax_msl_transition.py``'s ``SETTLED_RUN_RECORD``, a
    predeclared-UNRUN follow-up targeting VESSL). Reciprocity (0.824 ->
    0.938), ``|S22|`` (0.451 -> 1.104), and max ``|S|`` (0.993 -> 1.104,
    crossing the passivity-guard hard limit) all FAIL that same
    invariance test — still evolving between checkpoints, in the WRONG
    direction — so these are **UNMEASURED at this settling**, not
    "refuted with cause identified" (an earlier revision of this
    docstring made exactly that overclaim; see below).

    RETRACTED (do not repeat — the third retracted attribution on this
    lane, after attempt 1's own "near-degenerate two-drive amplification"):
    a prior revision attributed the reciprocity miss to a coax/MSL
    drive-amplitude gap (~1.8e7-3.3e7x). This is mathematically
    impossible — per-drive (column) rescaling of the two-drive solve
    leaves ``s_params`` EXACTLY invariant by construction (verified
    numerically at this attempt's own gap value: deviation ~3e-16) — and
    the "amplitude ratio" invoked turned out to equal raw ``cond_a`` to 8
    significant figures, the exact quantity this docstring's own
    ``cond_a`` / ``cond_a_equilibrated`` split already says not to read
    as a degeneracy witness on this lane. The productive, SCALING-
    INVARIANT open question in its place: the MSL-driven column's power
    (``sum_j |s_params[j, 1, :]|**2``) is mostly far below 1 at both
    checkpoints (0.0018-0.204, rising to 0.0104-1.218) on a nominally
    lossless structure — where does that power go? Not answered by
    attempt 2; the next step is the settled VESSL run, not a third
    ladder/clearance change.

    DISCLOSURE: the shared passivity
    guard both attempts rely on (``rfx/validation.py``'s ``check_passivity``
    block, ``strict_passivity=True`` path — see
    :func:`rfx.sparams._common._finalize_sparam_result`) checks only whether
    ``max column power`` EXCEEDS its upper limit; it has no lower-bound
    check at all, so a column power far BELOW 1 on a lossless structure —
    exactly the open question above — passes it silently. That one-sided
    guard is part of why the col_power finding went undetected across both
    attempts: nothing in the pipeline flags "too little" power, only "too
    much." This is a disclosure, not a fix — the guard is unchanged by
    this attempt.

    SETTLED RUN (VESSL 369367252283, ``n_steps=135000`` — see
    ``tests/unit/sparams/test_coax_msl_transition.py``'s ``SETTLED_RUN_RECORD``, status
    ``RUN``): both drives clear the -40 dB ring-down rule for the first
    time on this lane (settling_db -45.94 / -44.17 dB). gamma-vs-beta is
    now **CONFIRMED**, not provisional — a THIRD checkpoint (after 20000
    and 45000 steps) still lands inside [0.8, 1.3] (ratio 1.148 / 0.859 /
    1.051). Passivity is **ATTRIBUTED**: settled max ``|S|`` = 0.9933 and
    the strict passivity guard raises nothing — the earlier
    passivity-guard trip (max ``|S|`` 1.104, column power 1.218, both >1
    at the 45000-step checkpoint) is now understood as a TRUNCATION
    artifact of an unsettled run, not a real violation. Reciprocity is
    now **MEASURED**, not merely disclosed — worst deviation 91.4% (pair
    (0, 1)) AT FULL SETTLING, explained by NONE of this lane's three
    retracted attributions (near-degenerate drives; the drive-amplitude
    gap, proven impossible; the MSL-ladder instrument-scoping limit,
    resolved by the gamma-vs-beta pass above, not by this number). Per
    this lane's own retraction history, that 91.4% is reported as a
    measurement, not adjudicated between a genuine loss/coupling
    asymmetry and a surviving instrument limitation. THE OPEN QUESTION is
    correspondingly sharpened, not answered: at full settling the
    MSL-driven column power is 0.00653 / 0.01098 / 0.79865 at 6/8/10 GHz —
    ~99.3% / ~98.9% / ~20.1% of incident power unaccounted for, dropping
    sharply toward 10 GHz (derived ``|S12|**2`` stays ~1e-7 throughout —
    essentially nothing transmits to the coax side; the retained power is
    almost entirely ``|S22|**2``). Two named, NOT-adjudicated candidates:
    (a) physical — the unmatched vertical launch radiates the MSL drive's
    power into the CPML absorber at low frequency (consistent with the
    frequency trend); (b) instrument — the MSL-side outgoing-wave
    extraction misses non-quasi-TEM content near the junction. A named
    discriminating check (not run): a closed-box (PEC-wall, no absorber)
    variant of this fixture — power reappearing in the port accounting
    would support (a); power still missing would support (b). The chosen instrument is face-resolved flux accounting
    on the settled open fixture (see ``extra_flux_monitors=``
    and the ``flux_monitors`` attribute below), with the deviation's
    reasoning recorded there.

    Attributes
    ----------
    s_params : (2, 2, n_freqs) complex
        ``s_params[j, i, :]`` = response at port *j* driving port *i*.
        Port order is ALWAYS ``("coax", "msl")`` — port 0 = coax, port 1 =
        MSL (see ``port_names``).
    freqs : (n_freqs,) float
    port_names : tuple of str
        Always ``("coax", "msl")``.
    reference_planes : (2,) float
        ``[junction_z_m, junction_x_m]`` — the coax port's own z reference
        plane and the MSL port's own x reference plane. Both are placed AT
        the physical launch discontinuity (see class docstring); they are
        NOT on a shared axis and must not be subtracted from one another.
    z0_ref : (2,) float
        Power-wave reference impedance of ``s_params`` per port: the
        registered coax and MSL ``impedance=``.
    line_impedances : (2,) float
        ``[z0_coax_ohm, z0_msl_ohm]`` the waves (and ``a_inc``/``b_out``) are
        formed at: the solved coax line's TEM Z0, which is that of the drawn
        radii (:func:`rfx.model.coax_stamp.scale_coaxial_impedance`)
        and analytic Hammerstad-Jensen microstrip Zc
        (:func:`rfx.sources.msl_eigenmode.hammerstad_jensen_z0_eps_eff`).
    cond_a : (n_freqs,) float
        Per-frequency condition number of the two-drive incident-wave
        matrix, RAW (same contract as :class:`CoaxialTwoPortResult`'s own
        ``cond_a``). On a mixed-family lane this is dominated by the two
        drives' unrelated source-amplitude SCALES (see the finding above)
        and is NOT a reliable geometric-degeneracy discriminant here —
        use ``cond_a_equilibrated`` for that.
    cond_a_equilibrated : (n_freqs,) float
        Condition number of the SAME incident-wave matrix after dividing
        each drive's own column by its own norm — invariant to per-drive
        amplitude scale, so it isolates genuine geometric near-parallelism
        between the two drives' incident waves. Does not affect
        ``s_params`` (column equilibration leaves ``S = B @ inv(A)``
        unchanged).
    recurrence_residual, fit_residual, gamma : (2, 2, n_freqs)
        Per (port array, drive, freq), same convention and meaning as
        :class:`CoaxialTwoPortResult` (0 = clean single-mode field; the MSL
        array's own numbers are the SAME diagnostics applied to the MSL
        probe ladder rather than a coax probe ladder). On the one committed
        fixture the MSL array's ``fit_residual`` crosses the predeclared
        "large = unreliable" line at two of six (array, drive, freq)
        entries, and its ``gamma`` does not track the analytic beta (see
        the finding above) — inspect these before trusting any MSL-side
        number from a new fixture.
    a_inc, b_out : (2, 2, n_freqs) complex
        The POWER-wave incident/outgoing amplitudes actually fed to the
        two-drive solve (after the ``sqrt(Z0)`` division), exposed for
        audit — e.g. to check each drive's
        own excitation actually reached a comparable amplitude before
        trusting ``cond_a``/``cond_a_equilibrated``.
    ladder_split_gamma_dev, ladder_split_reflection_decades : (2, 2, n_freqs) float or None
        LADDER SELF-CONSISTENCY WITNESS. ``None`` unless the
        run was made with ``return_ladder_voltages=True``: the witness is a
        Python-loop refit (2 drives x n_freqs x 2 matrix pencils per
        ladder) over the same raw ladders that flag exposes, so it is
        opt-in with them and a default call never runs it. When present,
        same ``[port_array, drive, freq]`` indexing as ``fit_residual``/``gamma``
        so the rows line up with those diagnostics. Each port's ladder is
        refit on two DISJOINT CONTIGUOUS halves — ``idx[0:N//2]`` and
        ``idx[N-N//2:N]``, so for odd ``N`` the middle probe belongs to
        neither — with the SAME reference plane and the SAME extractor, and
        the two fits are compared:
        ``ladder_split_gamma_dev = |g_A - g_B| / (0.5*|g_A + g_B|)`` and
        ``ladder_split_reflection_decades = |log10(|Gamma_A|/|Gamma_B|)|``.
        ``NaN`` when a ladder has fewer than 6 probes (each half needs >= 3
        planes for the matrix pencil) or when a half's ``|Gamma|`` is zero /
        non-finite — NaN means "no witness", never "a small number".

        Why it is here: ``fit_residual`` is computed over the WHOLE ladder,
        and a residual computed over a window that includes garbage cannot
        detect that the window is the problem. On the settled attempt-3 run
        (VESSL 369367257533) the production 9-probe MSL ladder reports
        ``fit_residual`` 0.342/0.264/0.222 — attributed for three attempts to
        junction physics rather than to the ladder — while its two halves
        disagree about ``|Gamma|`` by 4.379/4.487/4.321 DECADES; the
        compliant 8-probe subset of the SAME dump disagrees by
        0.005/0.001/0.002. (The "six orders" figure for the narrower subsets is a
        different, narrower comparison — the W3 table's ``msl[0:3]`` vs
        ``msl[6:9]`` subsets, 6.386/6.856/7.170 decades. The witness's own
        halves are wider windows and read 4.32-4.49; both say the same thing
        and the committed number is the witness's.)

        REPORT-ONLY: no gate, no refusal, no tolerance attached. The coax
        stub's own ladder reads ``ladder_split_gamma_dev`` 0.11-0.34 on every
        run of this family — the known 1 mm-span alpha-identification limit — so a bar tight enough to catch the MSL
        ladder would refuse
        the coax ladder for a different defect.
    settling_db : (2,) float
        Per-drive pole-tail amplitude share in dB over recorded voltage
        ladders and witness probes at the extraction bins.
    status : str
        ``"experimental"`` always (this lane makes no pass/fail physics
        claim beyond what the calling test's own predeclared gate states;
        unlike :class:`CoaxialTwoPortResult` there is no committed accuracy
        battery to derive "passed"/"contaminated" from yet).
    flux_monitors : dict or None
        Present only when the caller opted in via
        :meth:`~rfx.api._sparams._SparamMixin.compute_coax_msl_transition`'s
        ``extra_flux_monitors=``; ``None`` otherwise. Per-drive Poynting-flux
        spectra, ``{"coax"|"msl": {monitor_name: (n_monitor_freqs,) float64}}``
        (net flux, positive = +axis). DIAGNOSTIC ONLY — read-only DFT
        accumulation that does not enter the S-parameter math.
    ladder_voltages : dict or None
        Present only when the caller opted in via
        ``compute_coax_msl_transition(..., return_ladder_voltages=True)``;
        ``None`` otherwise. The RAW per-probe modal voltages the assembler
        itself consumed, so a label-independent re-reading of the ladders
        (phase slope, SWR, subset fits) needs no second FDTD run
        . Keys:

        ``coax_ladder_v`` (2, n_coax, n_freqs) complex128, indexed
        ``[drive, probe, freq]`` (drive 0 = coax driven, 1 = MSL driven);
        ``coax_ladder_z_m`` (n_coax,) float64 probe-plane z in DOMAIN metres
        (CPML pad removed, the same array fed to the assembler);
        ``coax_ladder_k`` (n_coax,) int64 PADDED grid z-indices;
        ``msl_ladder_v`` (2, n_msl, n_freqs) complex128 ``[drive, probe,
        freq]``; ``msl_ladder_x_m`` (n_msl,) float64 probe-plane x in domain
        metres (strictly increasing); ``msl_ladder_i`` (n_msl,) int64 padded
        grid x-indices; ``drive_order`` ``("coax", "msl")``; ``ref_coax_m``
        / ``ref_msl_m`` float, each port's own reference plane (identical to
        ``reference_planes``); ``z0_ref`` (2,) float64 copy of ``line_impedances``.

        DIAGNOSTIC ONLY, and label-FREE: these are modal voltages, not
        wave amplitudes — no incident/outgoing role is assigned here (see
        ``tests/unit/sparams/test_coax_msl_transition_wave_roles.py``). Attaching them
        cannot change any number: they are copies taken AFTER the assembler
        has consumed the same arrays
        (``tests/unit/sparams/test_coax_msl_transition_ladder_dump.py::
        test_return_ladder_voltages_does_not_perturb_s``).
    """

    s_params: np.ndarray
    freqs: np.ndarray
    port_names: tuple[str, ...]
    reference_planes: np.ndarray
    z0_ref: np.ndarray
    cond_a: np.ndarray
    cond_a_equilibrated: np.ndarray
    recurrence_residual: np.ndarray
    fit_residual: np.ndarray
    gamma: np.ndarray
    a_inc: np.ndarray
    b_out: np.ndarray
    settling_db: np.ndarray
    ladder_split_gamma_dev: np.ndarray | None = None
    ladder_split_reflection_decades: np.ndarray | None = None
    status: str = "experimental"
    flux_monitors: dict | None = None
    ladder_voltages: dict | None = None
    settling_witness: tuple | None = None
    line_impedances: np.ndarray | None = None
