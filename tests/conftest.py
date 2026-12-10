"""Where the product under test is installed."""
import importlib.metadata
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest


@pytest.fixture
def installed_product_root():
    """The installed glimmer_modern directory.

    A wheel install puts it in site-packages. An editable install (as on a dev
    checkout or in CI) records its checkout in direct_url.json; the package is
    then that checkout's src/glimmer_modern and nothing else.
    """
    dist = importlib.metadata.distribution('meta-glimmer-modern-response')
    origin = json.loads(dist.read_text('direct_url.json') or '{}')
    if origin.get('dir_info', {}).get('editable'):
        assert origin['url'].startswith('file://')
        return Path(unquote(urlparse(origin['url']).path)).resolve() / 'src' / 'glimmer_modern'
    root = Path(dist.locate_file('glimmer_modern')).resolve()
    assert 'site-packages' in str(root)
    return root
