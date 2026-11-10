"""Retrieve the exact reference arrays used by the original experiments."""
import hashlib
import urllib.request

from .archive import ROOT

SOURCES = {
    "burgers_shock.mat": ("https://raw.githubusercontent.com/maziarraissi/PINNs/master/appendix/Data/burgers_shock.mat",
                           "f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf"),
    "allen_cahn.mat": ("https://raw.githubusercontent.com/thuml/ProPINN/main/allen_cahn.mat",
                       "ce640f188e334520f636d3d650cae6056a92a486546d40889bff93610bdbfa71"),
}


def fetch():
    directory = ROOT / "data/reference"
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        path = directory / name
        content = path.read_bytes() if path.exists() else urllib.request.urlopen(url, timeout=60).read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Reference hash mismatch: {name}. Do not substitute a different dataset silently.")
        if not path.exists():
            path.write_bytes(content)
        print(f"Verified reference data: {name}")
