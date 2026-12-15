"""Tests for tilt series sorting (run_sort, MRC.sortStackInPlace): T-48 (mdoc backup location) and T-49 (memory use)."""

import struct
import tracemalloc

import mrcfile
import numpy as np
import pytest

from SPACEtomo import run_sort
from SPACEtomo.modules.mrc import MRC

ANGLES = [0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0, 12.0, -12.0]   # dose-symmetric acquisition order
SERI_FLAGS = 1 | 4 | 8      # tilt angle, stage position, magnification (8 bytes per section)


def _section(i, shape):
    """Section i is filled with a recognisable pattern."""
    return (np.arange(np.prod(shape), dtype=np.int32).reshape(shape) % 1000 + 1000 * i).astype(np.int16)


def fei_records(n):
    """FEI1 extended header records: magic number, record size (768), then the record index as filler."""
    records = np.repeat(np.arange(n, dtype=np.uint8), 768).reshape(n, 768)
    records[:, 0:4] = np.frombuffer(b"FEI1", dtype=np.uint8)
    records[:, 4:8] = np.frombuffer((768).to_bytes(4, "little"), dtype=np.uint8)
    return records.tobytes()


def _write_mdoc(path, angles):
    stack = MRC(path, new=True)
    stack.mdoc["header"] = {"PixelSpacing": 2.5, "T": ["[T = SerialEM: test]"]}
    stack.mdoc["items"] = [{"TiltAngle": a, "SubFramePath": f"frames_{i}.tif", "ExposureDose": 3.0} for i, a in enumerate(angles)]
    stack.writeMdoc()


def make_stack(path, angles=ANGLES, shape=(16, 24), ext="SERI", mdoc=True, n_records=None):
    """Writes a tilt series stack in acquisition order (section i was acquired at angles[i])."""
    n = len(angles)
    data = np.stack([_section(i, shape) for i in range(n)])
    with mrcfile.new(path) as mrc:
        mrc.set_data(data)
        mrc.set_image_stack()
        mrc.voxel_size = 2.5
        mrc.add_label("SerialEM: test stack")
        if ext == "SERI":
            mrc.set_extended_header(np.zeros(8 * n, dtype="V1"))
        elif ext == "FEI":
            mrc.header.exttyp = b"FEI1"
            mrc.set_extended_header(np.frombuffer(fei_records(n_records or n), dtype="V1"))
    if ext == "SERI":
        stack = MRC(path, new=True)
        stack.extended_header_bitflags = SERI_FLAGS
        stack.extended_header = [{"TiltAngle": a, "StagePosition": (i, -i), "Magnification": 64000} for i, a in enumerate(angles)]
        stack.writeExtendedHeader()
    if mdoc:
        _write_mdoc(path, angles)
    return data


def expected_order(angles=ANGLES):
    return sorted(range(len(angles)), key=lambda i: angles[i])


def check_sorted(path, original, ext="SERI"):
    order = expected_order()
    with mrcfile.open(path, permissive=True) as mrc:
        np.testing.assert_array_equal(mrc.data, original[order])
        assert mrc.data.dtype == original.dtype
        assert mrc.voxel_size.x == pytest.approx(2.5)
        labels = mrc.get_labels()
        if ext == "FEI":
            records = np.frombuffer(mrc.extended_header.tobytes(), dtype=np.uint8).reshape(-1, 768)
            assert list(records[:len(order), 8]) == order
            assert (records[:, 8:] == records[:, 8:9]).all()
            assert (records[:, 0:8] == np.frombuffer(fei_records(1)[:8], dtype=np.uint8)).all()
    assert any("SerialEM: test stack" in label for label in labels)
    assert any("Sorted by TiltAngle" in label for label in labels)

    stack = MRC(path)
    assert [item["TiltAngle"] for item in stack.mdoc["items"]] == sorted(ANGLES)
    assert [item["SubFramePath"] for item in stack.mdoc["items"]] == [f"frames_{i}.tif" for i in order]
    assert stack.mdoc["header"]["PixelSpacing"] == 2.5
    if ext == "SERI":
        assert [s["TiltAngle"] for s in stack.extended_header] == sorted(ANGLES)
        assert [s["StagePosition"] for s in stack.extended_header] == [(i, -i) for i in order]


@pytest.mark.parametrize("ext", ["SERI", "FEI"])
def test_sort_in_place_reorders_data_headers_and_mdoc(tmp_path, ext):
    path = tmp_path / "ts_01.mrc"
    original = make_stack(path, ext=ext)
    run_sort.main(path)
    check_sorted(path, original, ext=ext)


def test_sort_in_place_matches_in_memory_sort(tmp_path):
    in_place, in_memory = tmp_path / "a.mrc", tmp_path / "b.mrc"
    make_stack(in_place)
    make_stack(in_memory)

    MRC(in_place, lazy=True).sortStackInPlace(key="TiltAngle")
    stack = MRC(in_memory)
    stack.sortStack(key="TiltAngle")
    stack.updateMrc()

    with mrcfile.open(in_place) as a, mrcfile.open(in_memory) as b:
        np.testing.assert_array_equal(a.data, b.data)
        assert a.extended_header.tobytes() == b.extended_header.tobytes()
        assert a.get_labels() == b.get_labels()
    assert in_place.with_suffix(".mrc.mdoc").read_text() == in_memory.with_suffix(".mrc.mdoc").read_text()


def test_unsorted_mdoc_backup_next_to_stack(tmp_path, monkeypatch):
    """T-48: the backup must not land in the working directory of the (detached) sort process."""
    data_dir, cwd = tmp_path / "data", tmp_path / "cwd"
    data_dir.mkdir()
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    path = data_dir / "ts_01.mrc"
    make_stack(path)
    original_mdoc = path.with_suffix(".mrc.mdoc").read_text()

    run_sort.main(path)

    backup = data_dir / "ts_01_unsorted.mrc.mdoc"
    assert backup.exists()
    assert backup.read_text() == original_mdoc
    assert not any(cwd.iterdir())


def test_missing_mdoc_logs_warning_and_keeps_stack(tmp_path):
    """T-48: a stack without mdoc must not crash the sort."""
    path = tmp_path / "ts_01.mrc"
    original = make_stack(path, mdoc=False)

    run_sort.main(path)

    with mrcfile.open(path) as mrc:
        np.testing.assert_array_equal(mrc.data, original)
    assert not (tmp_path / "ts_01_unsorted.mrc.mdoc").exists()


def test_mismatched_mdoc_does_not_touch_stack(tmp_path):
    path = tmp_path / "ts_01.mrc"
    original = make_stack(path)
    _write_mdoc(path, ANGLES[:-1])

    assert not MRC(path, lazy=True).sortStackInPlace(key="TiltAngle")
    with mrcfile.open(path, permissive=True) as mrc:
        np.testing.assert_array_equal(mrc.data, original)


def test_sort_memory_is_independent_of_stack_size(tmp_path):
    """T-49: sorting must not hold copies of the whole stack in memory."""
    path = tmp_path / "ts_01.mrc"
    original = make_stack(path, shape=(512, 512))
    stack_bytes = original.nbytes
    del original

    tracemalloc.start()
    try:
        run_sort.main(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 0.5 * stack_bytes, f"peak {peak / 1e6:.1f} MB for a {stack_bytes / 1e6:.1f} MB stack"


def test_seri_extended_header_bytes_are_permuted_exactly(tmp_path):
    """Sorting must not re-encode the SERI extended header (int() truncation changes e.g. raw tilt 115 to 114)."""
    raw_tilts = [0, 115, -113, 229, -6999, 6999, -57]
    angles = [t / 100 for t in raw_tilts]
    path = tmp_path / "ts_01.mrc"
    make_stack(path, angles=angles)
    records = [struct.pack("hhhh", t, 3 * i + 1, -7 * i - 1, 641) for i, t in enumerate(raw_tilts)]
    with open(path, "r+b") as f:
        f.seek(1024)
        f.write(b"".join(records))
    order = expected_order(angles)

    run_sort.main(path)

    with open(path, "rb") as f:
        f.seek(1024)
        assert f.read(8 * len(angles)) == b"".join(records[i] for i in order)


def test_fei_header_with_spare_records(tmp_path):
    """FEI header allocated for more records than sections: only the used records are permuted."""
    path = tmp_path / "ts_01.mrc"
    original = make_stack(path, ext="FEI", n_records=len(ANGLES) + 4)
    run_sort.main(path)
    check_sorted(path, original, ext="FEI")
    with mrcfile.open(path, permissive=True) as mrc:
        records = np.frombuffer(mrc.extended_header.tobytes(), dtype=np.uint8).reshape(-1, 768)
    assert list(records[len(ANGLES):, 8]) == list(range(len(ANGLES), len(ANGLES) + 4))


def test_existing_backup_is_kept_on_resort(tmp_path):
    """Sorting again must not replace the acquisition-order backup with the sorted mdoc."""
    path = tmp_path / "ts_01.mrc"
    make_stack(path)
    original_mdoc = path.with_suffix(".mrc.mdoc").read_text()
    run_sort.main(path)
    run_sort.main(path)
    assert (tmp_path / "ts_01_unsorted.mrc.mdoc").read_text() == original_mdoc


def test_in_memory_sort_with_fei_header(tmp_path):
    path = tmp_path / "ts_01.mrc"
    original = make_stack(path, ext="FEI")
    stack = MRC(path)
    stack.sortStack(key="TiltAngle")
    stack.updateMrc()
    check_sorted(path, original, ext="FEI")
