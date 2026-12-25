"""Bind distributed feature admission in every user-facing carrier to ADMITS."""
from pathlib import Path
import re

import pytest

from rfx.runners._admission import ADMITS

pytestmark = pytest.mark.docs_consistency
ROOT = Path(__file__).resolve().parents[2]
PAGES = (
    'docs/public/support/index.mdx',
    'docs/public/run/multi-device.mdx',
    'docs/public/model/conductors.mdx',
    'docs/public/model/materials.mdx',
    'docs/public/validation/recommended-configuration.mdx',
    'docs/guides/support_matrix.md',
    'docs/agent/architecture.mdx',
)
TABLE_PAGES = ('docs/public/run/multi-device.mdx', 'docs/guides/support_matrix.md')
RUNNERS = {
    'run_distributed': '`run(devices=...)`, uniform mesh',
    'fwd_distributed': '`forward(distributed=True)`, uniform mesh',
    'run_distributed_nu': '`run(devices=...)`, graded mesh',
    'fwd_distributed_nu': '`forward(distributed=True)`, graded mesh',
}
FEATURES = {
    'surface_impedance_f0': (('_thin_conductors', 'surface_impedance'),),
    'add_msl_port': (('_msl_ports', 'msl_port'),),
    'add_lumped_rlc': (('_lumped_rlc', 'R'), ('_lumped_rlc', 'series_RL')),
}


@pytest.mark.parametrize('page', PAGES)
def test_distributed_feature_admission(page):
    """A page that carries the admission table matches ADMITS for every runner;
    no page refuses these features on several devices as a whole.

    Combination restrictions remain valid and belong in their specific rows.
    """
    text = (ROOT / page).read_text()
    header = '| Feature | ' + ' | '.join(RUNNERS.values()) + ' |'
    assert text.count(header) == (page in TABLE_PAGES), page
    for feature, rows in FEATURES.items():
        matches = re.findall(r'^\| `' + feature + r'`[^|]*\|(.+)\|$', text, re.M)
        if page not in TABLE_PAGES:
            continue
        assert len(matches) == 1, (page, feature, matches)
        cells = [cell.strip() for cell in matches[0].split('|')]
        expected = ['admitted' if all(row in ADMITS[runner] for row in rows)
                    else 'refused' for runner in RUNNERS]
        assert cells == expected, f'{page}: {feature}: page={cells}; code={expected}'
    prose = re.sub(r'\s+', ' ', text)
    stale = (
        r'surface_impedance_f0.{0,80}refused on multiple devices',
        r'never dropped: surface-impedance sheets',
        r'among them surface-impedance sheets',
        r'\| a Kerr material, a surface-impedance sheet',
        r'\| a surface-impedance sheet \(`surface_impedance_f0`\) \| multi-device',
        r'paths\. Distributed, subgridded',
        r'microstrip ports in `forward\(distributed=True\)`',
        r'\| a microstrip port \| `forward\(distributed=True\)`',
    )
    for pattern in stale:
        assert not re.search(pattern, prose, re.I), f'{page}: stale distributed refusal: {pattern}'
