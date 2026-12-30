import sys
import tarfile
from pathlib import Path
import numpy as np
import types

sys.path.append(str(Path(__file__).resolve().parents[1]))
from eigenstrapping.datasets import get_surface_examples, load_memmap, txt2memmap
from eigenstrapping.datasets.utils import _match_files
from eigenstrapping.utils import get_schaefer


def test_get_surface_examples_download(tmp_path, monkeypatch):
    sample_data = "1 2 3\n4 5 6\n"
    calls = []

    def fake_download(url, output, quiet=True, fuzzy=False):
        assert fuzzy is True
        with open(output, "w") as f:
            f.write(sample_data)
        calls.append(url)
        return output

    monkeypatch.setattr("eigenstrapping.datasets.base.gdown", types.SimpleNamespace(download=fake_download))

    def fake_get_dataset_info(name):
        url = "https://drive.google.com/uc?id=dummy"
        if name == "surfaces":
            return [
                {"space": "fsaverage", "den": "10k", "hemi": "lh", "fname": "lh.surf.gii", "rel_path": "", "checksum": None, "url": url},
                {"space": "fsaverage", "den": "10k", "hemi": "rh", "fname": "rh.surf.gii", "rel_path": "", "checksum": None, "url": url},
            ]
        elif name == "eigenmodes":
            return [
                {"space": "fsaverage", "den": "10k", "hemi": "lh", "format": "emodes", "fname": "lh_emodes.txt", "rel_path": "", "checksum": None, "url": url},
                {"space": "fsaverage", "den": "10k", "hemi": "lh", "format": "evals", "fname": "lh_evals.txt", "rel_path": "", "checksum": None, "url": url},
                {"space": "fsaverage", "den": "10k", "hemi": "rh", "format": "emodes", "fname": "rh_emodes.txt", "rel_path": "", "checksum": None, "url": url},
                {"space": "fsaverage", "den": "10k", "hemi": "rh", "format": "evals", "fname": "rh_evals.txt", "rel_path": "", "checksum": None, "url": url},
            ]
        else:
            return []

    monkeypatch.setattr("eigenstrapping.datasets.base.get_dataset_info", fake_get_dataset_info)
    monkeypatch.setenv("EIGEN_DATA", str(tmp_path))

    def fake_nib_load(path, *_args, **_kwargs):
        if "mask" in str(path):
            data = np.array([True, False])
        else:
            data = np.array([1.0, 2.0])
        class FakeImg:
            def __init__(self, arr):
                self._arr = arr
            def agg_data(self):
                return self._arr
        return FakeImg(data)

    monkeypatch.setattr("eigenstrapping.datasets.base.nib.load", fake_nib_load)
    monkeypatch.setattr("eigenstrapping.datasets.base.datasets.fetch_annotation", lambda **_kw: tmp_path / "ann.gii")

    class Medial:
        L = tmp_path / "maskL.gii"
        R = tmp_path / "maskR.gii"

    class FsAvg:
        medial = Medial()

    monkeypatch.setattr("eigenstrapping.datasets.base.datasets.fetch_fsaverage", lambda density="10k": FsAvg())

    result = get_surface_examples()
    assert calls, "gdown download not invoked"
    assert len(result) == 6
    for arr in result:
        assert isinstance(arr, np.ndarray)


def test_txt2memmap_leaves_out_masked_vertices(tmp_path):
    distances = np.random.default_rng(0).random((6, 6)).astype(np.float32)
    np.savetxt(tmp_path / "distances.txt", distances)
    mask = np.array([0, 1, 0, 0, 0, 0])

    files = txt2memmap(tmp_path / "distances.txt", tmp_path, maskfile=mask)

    kept = np.delete(np.delete(distances, 1, axis=0), 1, axis=1)
    index = load_memmap(files["index"])
    np.testing.assert_allclose(load_memmap(files["distmat"]), np.sort(kept, axis=1), rtol=1e-6)
    np.testing.assert_array_equal(index, np.argsort(kept, axis=1))


def test_match_files_accepts_all_sizes():
    files = [{"den": "10k", "hemi": "lh"}, {"res": "2mm"}]
    assert _match_files(files, den="all") == files
    assert _match_files(files, den="10k") == files[:1]


def test_get_schaefer_uses_networks_and_downloads_once(tmp_path, monkeypatch):
    downloads = []

    def fake_download(entry, target, verbose=1):
        downloads.append(entry["url"])
        target.parent.mkdir(parents=True)
        with tarfile.open(target, "w:gz") as tar:
            for hemi in "LR":
                for networks in ("7", "17"):
                    name = (f"atl-Schaefer2018_space-fsaverage5_hemi-{hemi}_"
                            f"desc-400Parcels{networks}Networks_deterministic.annot")
                    (tmp_path / name).write_text(f"{hemi}{networks}")
                    tar.add(tmp_path / name, f"atl-schaefer2018/fsaverage5/{name}")

    monkeypatch.setattr("eigenstrapping.datasets.base._download", fake_download)

    for networks in ("7", "17"):
        files = get_schaefer(data_dir=tmp_path / "data", networks=networks)
        assert Path(files.lh).read_text() == f"L{networks}"
        assert Path(files.rh).read_text() == f"R{networks}"
    assert len(downloads) == 1
