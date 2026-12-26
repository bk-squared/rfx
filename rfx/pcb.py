"""PCB stackup builder for multi-layer board simulation.

Constructs layer-by-layer PCB geometry as a sequence of :class:`Box` shapes
with associated material names, ready for ``Simulation.add()``.

Example
-------
>>> stackup = Stackup([
...     PCBLayer(thickness=0.035e-3, material="copper", name="top"),
...     PCBLayer(thickness=0.2e-3, material="prepreg"),
...     PCBLayer(thickness=0.035e-3, material="copper", name="inner1"),
...     PCBLayer(thickness=1.0e-3, material="fr4", name="core"),
...     PCBLayer(thickness=0.035e-3, material="copper", name="inner2"),
...     PCBLayer(thickness=0.2e-3, material="prepreg"),
...     PCBLayer(thickness=0.035e-3, material="copper", name="bottom"),
... ])
>>>
>>> shapes = stackup.to_shapes(center_xy=(0, 0), size_xy=(0.02, 0.02))
>>> for shape, material in shapes:
...     sim.add(shape, material=material)

``_PCB_PEC_SIGMA_THRESHOLD`` is a conductivity in S/m and must equal ``Simulation._PEC_SIGMA_THRESHOLD``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from rfx.geometry.csg import Box

_PCB_PEC_SIGMA_THRESHOLD = 1e6


def _is_conductor_layer(material_name: str) -> bool:
    """True when *material_name* resolves to a PEC-grade conductor."""
    from rfx.api._spec import MATERIAL_LIBRARY
    entry = MATERIAL_LIBRARY.get(material_name)
    if entry is None:
        return False
    return float(entry.get("sigma", 0.0)) >= _PCB_PEC_SIGMA_THRESHOLD


PCB_MATERIAL_ALIASES: dict[str, str] = {
    "prepreg": "fr4",
    "ro4003c": "rogers4003c",
    "ro4350b": "rogers4350b",
    "rt5880": "rt_duroid_5880",
    "duroid5880": "rt_duroid_5880",
}


def resolve_pcb_material(material: str) -> str:
    """Return the MATERIAL_LIBRARY-compatible name for a PCB material.

    If *material* is a known alias (e.g. ``"prepreg"``), the canonical
    library name is returned.  Otherwise *material* is returned as-is,
    assuming it is either a library material or will be registered by the
    user before simulation.
    """
    return PCB_MATERIAL_ALIASES.get(material, material)


@dataclass(frozen=True)
class PCBLayer:
    """Single PCB layer (copper or dielectric).

    Parameters
    ----------
    thickness : float
        Layer thickness in metres.
    material : str
        Material identifier — must be a key in ``MATERIAL_LIBRARY``
        (e.g. ``"copper"``, ``"fr4"``, ``"rogers4003c"``) or a known
        alias (``"prepreg"``).  Users may also register custom materials
        on the :class:`Simulation` object.
    name : str or None
        Optional human-readable label (e.g. ``"top"``, ``"core"``).
        Named layers can be looked up with :meth:`Stackup.get_layer_z`.
    """

    thickness: float
    material: str = "copper"
    name: str | None = None


@dataclass
class Stackup:
    """PCB stackup builder.

    Layers are specified bottom-to-top (index 0 is the lowest z layer).
    The manufactured stack and the sheet model are each centred at z = 0.
    The manufactured faces are at ±total_thickness / 2. For placements in
    the model use the boxes returned by ``to_shapes``, in layer order.

    Parameters
    ----------
    layers : sequence of :class:`PCBLayer`
        Ordered from bottom to top.
    """

    layers: list[PCBLayer] = field(default_factory=list)

    def __init__(self, layers: Sequence[PCBLayer]):
        self.layers = list(layers)

    @property
    def total_thickness(self) -> float:
        """Manufactured thickness in metres, including every foil."""
        return sum(layer.thickness for layer in self.layers)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def _layer_intervals(self, *, manufactured: bool = False):
        mats = [resolve_pcb_material(layer.material) for layer in self.layers]
        metal = [_is_conductor_layer(m) for m in mats]
        widths = [layer.thickness for layer in self.layers]
        if not manufactured:
            for i in range(1, len(widths) - 1):
                if metal[i] and not metal[i - 1] and not metal[i + 1]:
                    widths[i] = 0.0

        z = -sum(widths) / 2.0
        for i, (layer, mat, width) in enumerate(zip(self.layers, mats, widths)):
            hi = z + width
            plane = None
            if metal[i]:
                if i > 0 and not metal[i - 1]:
                    plane = z
                elif i + 1 < len(metal) and not metal[i + 1]:
                    plane = hi
                else:
                    plane = z + 0.5 * width
            yield layer, mat, z, hi, plane
            z = hi

    def get_layer_z(
        self, name: str, *, manufactured: bool = False,
    ) -> tuple[float, float]:
        """Return the named layer interval in metres, centred about the stack.

        By default the interval follows the model used by ``to_shapes``.
        Use dielectric intervals directly for ``Via.layers``. An inner foil
        between dielectrics has zero span. Outer foils retain their interval
        and the sheet is on the face touching the dielectric.

        Pass ``manufactured=True`` for the original build dimensions including
        the full thickness of every foil. Unknown names raise ``KeyError``.
        """
        for layer, _, lo, hi, _plane in self._layer_intervals(manufactured=manufactured):
            if layer.name == name:
                return lo, hi
        raise KeyError(f"No layer named {name!r} in stackup")

    def to_shapes(
        self,
        center_xy: tuple[float, float] = (0.0, 0.0),
        size_xy: tuple[float, float] = (0.02, 0.02),
    ) -> list[tuple[Box, str]]:
        """Generate :class:`Box` shapes for each layer.

        Parameters
        ----------
        center_xy : (cx, cy)
            Centre of the board in the xy-plane (metres).
        size_xy : (sx, sy)
            Full extent of the board in x and y (metres).

        Returns
        -------
        list of (Box, material_name) tuples
            Each tuple contains the layer geometry and the resolved
            material name suitable for ``sim.add(shape, material=...)``.

        Conductor layers are SHEETS.  A 35 µm copper foil is
        thinner than any cell a board simulation uses, and a PEC Box with
        ``0 < extent < one local cell`` is refused by the rasterizer — it
        is a volume declaration the lattice cannot honour.  So a conductor
        layer is emitted as a ZERO-THICKNESS Box, the canonical sheet
        declaration.

        A foil with dielectrics on both sides occupies one shared plane
        in the model. Omit that foil's thickness from the z advance and
        centre the resulting stack. Each dielectric keeps its full thickness.
        A foil with just one dielectric neighbour sits on that interface.
        A foil with neither uses its midpoint. Face placement and the
        centring of a two-layer board are unchanged.

        Use the returned box corners for model z positions. The manufactured
        dimensions from ``get_layer_z(name, manufactured=True)`` and ``total_thickness``
        include all foils. Use ``get_layer_z(name)`` for via spans.
        """
        cx, cy = center_xy
        sx, sy = size_xy
        x_lo = cx - sx / 2.0
        x_hi = cx + sx / 2.0
        y_lo = cy - sy / 2.0
        y_hi = cy + sy / 2.0

        shapes: list[tuple[Box, str]] = []
        for _, mat, lo, hi, plane in self._layer_intervals():
            if plane is not None:
                lo = hi = plane
            box = Box(corner_lo=(x_lo, y_lo, lo), corner_hi=(x_hi, y_hi, hi))
            shapes.append((box, mat))
        return shapes

    @classmethod
    def standard_2layer(
        cls,
        substrate_thickness: float = 1.6e-3,
        substrate_material: str = "fr4",
        copper_thickness: float = 0.035e-3,
    ) -> Stackup:
        """Standard 2-layer PCB (top copper / substrate / bottom copper).

        Parameters
        ----------
        substrate_thickness : float
            Dielectric core thickness (default 1.6 mm).
        substrate_material : str
            Dielectric material name (default ``"fr4"``).
        copper_thickness : float
            Copper foil thickness (default 35 um / 1 oz).
        """
        return cls([
            PCBLayer(thickness=copper_thickness, material="copper", name="bottom"),
            PCBLayer(thickness=substrate_thickness, material=substrate_material, name="substrate"),
            PCBLayer(thickness=copper_thickness, material="copper", name="top"),
        ])

    @classmethod
    def standard_4layer(
        cls,
        core_thickness: float = 1.0e-3,
        prepreg_thickness: float = 0.2e-3,
        copper_thickness: float = 0.035e-3,
    ) -> Stackup:
        """Standard 4-layer PCB stackup.

        Layer order (bottom to top)::

            bottom copper | prepreg | inner2 copper | core (FR-4) |
            inner1 copper | prepreg | top copper

        Parameters
        ----------
        core_thickness : float
            Central dielectric core thickness (default 1.0 mm).
        prepreg_thickness : float
            Pre-impregnated dielectric thickness (default 0.2 mm).
        copper_thickness : float
            Copper foil thickness for all layers (default 35 um / 1 oz).
        """
        return cls([
            PCBLayer(thickness=copper_thickness, material="copper", name="bottom"),
            PCBLayer(thickness=prepreg_thickness, material="prepreg", name="prepreg_bottom"),
            PCBLayer(thickness=copper_thickness, material="copper", name="inner2"),
            PCBLayer(thickness=core_thickness, material="fr4", name="core"),
            PCBLayer(thickness=copper_thickness, material="copper", name="inner1"),
            PCBLayer(thickness=prepreg_thickness, material="prepreg", name="prepreg_top"),
            PCBLayer(thickness=copper_thickness, material="copper", name="top"),
        ])

    def __repr__(self) -> str:
        lines = [f"Stackup({self.num_layers} layers, total={self.total_thickness*1e3:.3f} mm, manufactured heights)"]
        z = -self.total_thickness / 2.0
        for layer in self.layers:
            label = layer.name or layer.material
            lines.append(
                f"  z={z*1e3:+8.3f} mm | {label:12s} | "
                f"{layer.thickness*1e3:.3f} mm ({layer.material})"
            )
            z += layer.thickness
        return "\n".join(lines)
