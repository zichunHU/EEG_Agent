from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, ClassVar

import h5py  # type: ignore[import-untyped]
import mne  # type: ignore[import-untyped]
import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray
from scipy.io import savemat  # type: ignore[import-untyped]

import eeg_agent.eeg as eeg_module
from conftest import create_run
from eeg_agent.api.app import create_app
from eeg_agent.config import Settings
from eeg_agent.eeg import EegParseError, read_eeg_info, read_eeg_window


def _mat_bytes(payload: dict[str, Any]) -> bytes:
    output = BytesIO()
    savemat(output, payload)
    return output.getvalue()


def _upload_mat(client: TestClient, payload: dict[str, Any]) -> tuple[str, str]:
    run_id = create_run(client)["run"]["run_id"]
    response = client.post(
        f"/api/runs/{run_id}/uploads",
        files={"files": ("recording.mat", _mat_bytes(payload), "application/octet-stream")},
    )
    assert response.status_code == 200, response.text
    return run_id, response.json()["files"][0]["file_id"]


def test_mat_info_and_raw_api_return_real_values(client: TestClient) -> None:
    signal = np.array(
        [
            [0.0, 1.0, np.nan, 3.0, 4.0, 5.0],
            [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        ]
    )
    run_id, file_id = _upload_mat(
        client,
        {
            "data": signal,
            "channel_names": np.array(["Fp1", "Cz"], dtype=object),
            "sampling_rate": 2.0,
            "units": "uV",
        },
    )

    info_response = client.get("/api/eeg/info", params={"run_id": run_id, "file_id": file_id})
    assert info_response.status_code == 200, info_response.text
    assert info_response.json() == {
        "run_id": run_id,
        "file_id": file_id,
        "file_name": "recording.mat",
        "channel_names": ["Fp1", "Cz"],
        "channel_types": ["eeg", "eeg"],
        "channel_units": ["µV", "µV"],
        "channel_count": 2,
        "eeg_channel_count": 2,
        "auxiliary_channel_count": 0,
        "sampling_rate": 2.0,
        "duration": 3.0,
        "sample_count": 6,
    }

    raw_response = client.get(
        "/api/eeg/raw",
        params=[
            ("run_id", run_id),
            ("file_id", file_id),
            ("start", "0.5"),
            ("end", "2"),
            ("channels", "Fp1"),
        ],
    )
    assert raw_response.status_code == 200, raw_response.text
    raw = raw_response.json()
    assert raw["channel_names"] == ["Fp1"]
    assert raw["sampling_rate"] == 2.0
    assert raw["start"] == 0.5
    assert raw["end"] == 2.0
    assert raw["sample_count"] == 3
    assert raw["channel_types"] == ["eeg"]
    assert raw["channel_units"] == ["µV"]
    assert raw["data"] == [[1.0, None, 3.0]]

    unknown = client.get(
        "/api/eeg/raw",
        params={
            "run_id": run_id,
            "file_id": file_id,
            "start": 0,
            "end": 1,
            "channels": "missing",
        },
    )
    assert unknown.status_code == 422
    assert "Unknown EEG channels" in unknown.json()["detail"]


def test_eeg_api_validates_files_windows_and_response_size(
    tmp_path: Path, client: TestClient
) -> None:
    run_id, file_id = _upload_mat(
        client,
        {"data": np.ones((2, 20)), "fs": 10.0},
    )
    assert (
        client.get(
            "/api/eeg/raw",
            params={"run_id": run_id, "file_id": file_id, "start": 1, "end": 1},
        ).status_code
        == 422
    )
    outside = client.get(
        "/api/eeg/raw",
        params={"run_id": run_id, "file_id": file_id, "start": 3, "end": 4},
    )
    assert outside.status_code == 422
    assert "outside" in outside.json()["detail"]
    assert (
        client.get(
            "/api/eeg/info", params={"run_id": run_id, "file_id": "file_missing"}
        ).status_code
        == 404
    )

    other_run = create_run(client)["run"]["run_id"]
    uploaded = client.post(
        f"/api/runs/{other_run}/uploads",
        files={"files": ("notes.txt", b"not eeg", "text/plain")},
    ).json()["files"][0]
    assert (
        client.get(
            "/api/eeg/info", params={"run_id": other_run, "file_id": uploaded["file_id"]}
        ).status_code
        == 422
    )

    settings = Settings(
        data_dir=tmp_path / "limited",
        eeg_max_window_seconds=1,
        eeg_max_response_values=2,
    )
    with TestClient(create_app(settings)) as limited_client:
        limited_run, limited_file = _upload_mat(
            limited_client,
            {"data": np.ones((2, 20)), "fs": 10.0},
        )
        too_long = limited_client.get(
            "/api/eeg/raw",
            params={
                "run_id": limited_run,
                "file_id": limited_file,
                "start": 0,
                "end": 2,
            },
        )
        assert too_long.status_code == 422
        too_large = limited_client.get(
            "/api/eeg/raw",
            params={
                "run_id": limited_run,
                "file_id": limited_file,
                "start": 0,
                "end": 1,
            },
        )
        assert too_large.status_code == 413


class _FakeRaw:
    def __init__(self) -> None:
        self.ch_names = ["Fz", "Cz"]
        self.info = {"sfreq": 4.0}
        self.n_times = 8
        self.closed = False

    def get_data(self, *, picks: list[int], start: int, stop: int) -> NDArray[np.float64]:
        source = np.array([[0.0, 1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6, 7e-6], [1e-5] * 8])
        return source[picks, start:stop]

    def get_channel_types(self) -> list[str]:
        return ["eeg", "eeg"]

    def close(self) -> None:
        self.closed = True


class _FakeMixedRaw:
    def __init__(self) -> None:
        self.ch_names = ["Fz", "x_dir"]
        self.info = {"sfreq": 2.0}
        self.n_times = 4
        self.closed = False

    def get_data(self, *, picks: list[int], start: int, stop: int) -> NDArray[np.float64]:
        source = np.array(
            [
                [1e-6, 2e-6, 3e-6, 4e-6],
                [100.0, 200.0, 300.0, 400.0],
            ]
        )
        return source[picks, start:stop]

    def get_channel_types(self) -> list[str]:
        return ["eeg", "misc"]

    def close(self) -> None:
        self.closed = True


class _FakeEpochs:
    ch_names: ClassVar[list[str]] = ["Pz", "Oz"]
    info: ClassVar[dict[str, float]] = {"sfreq": 2.0}

    def get_data(self) -> NDArray[np.float64]:
        return np.array([[[1e-6, 2e-6], [3e-6, 4e-6]], [[5e-6, 6e-6], [7e-6, 8e-6]]])


def test_mne_cnt_edf_brainvision_and_set_readers_convert_volts_to_microvolts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cnt = tmp_path / "sample.cnt"
    cnt.write_bytes(b"fixture")
    fake_cnt_raw = _FakeRaw()
    monkeypatch.setattr(mne.io, "read_raw_cnt", lambda *args, **kwargs: fake_cnt_raw)
    cnt_window = read_eeg_window(cnt, start=0, end=0.5, channels=["Cz"])
    assert cnt_window.channel_names == ["Cz"]
    assert cnt_window.data.tolist() == [[10.0, 10.0]]
    assert fake_cnt_raw.closed is True

    edf = tmp_path / "sample.edf"
    edf.write_bytes(b"fixture")
    fake_raw = _FakeRaw()
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *args, **kwargs: fake_raw)
    info = read_eeg_info(edf)
    assert info.channel_names == ["Fz", "Cz"]
    assert info.duration == 2.0
    assert fake_raw.closed is True

    fake_raw.closed = False
    window = read_eeg_window(edf, start=0.25, end=0.75, channels=["fz"])
    assert window.channel_names == ["Fz"]
    assert window.data.tolist() == [[1.0, 2.0]]
    assert fake_raw.closed is True

    vhdr = tmp_path / "sample.vhdr"
    vhdr.write_bytes(b"fixture")
    fake_brainvision_raw = _FakeRaw()
    monkeypatch.setattr(
        mne.io,
        "read_raw_brainvision",
        lambda *args, **kwargs: fake_brainvision_raw,
    )
    brainvision_window = read_eeg_window(vhdr, start=0, end=0.5, channels=["Cz"])
    assert brainvision_window.channel_names == ["Cz"]
    assert brainvision_window.data.tolist() == [[10.0, 10.0]]
    assert fake_brainvision_raw.closed is True

    set_path = tmp_path / "epochs.set"
    set_path.write_bytes(b"fixture")
    monkeypatch.setattr(
        mne.io,
        "read_raw_eeglab",
        lambda *args, **kwargs: (_ for _ in ()).throw(TypeError("epoched")),
    )
    monkeypatch.setattr(mne, "read_epochs_eeglab", lambda *args, **kwargs: _FakeEpochs())
    set_window = read_eeg_window(set_path, start=0, end=2, channels=None)
    assert set_window.channel_names == ["Pz", "Oz"]
    assert set_window.data.tolist() == [[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]]


def test_brainvision_preserves_auxiliary_channel_units_and_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vhdr = tmp_path / "mixed.vhdr"
    vhdr.write_text(
        "\n".join(
            [
                "Brain Vision Data Exchange Header File Version 1.0",
                "[Channel Infos]",
                "Ch1=Fz,,1,µV",
                "Ch2=x_dir,,1,mg",
            ]
        ),
        encoding="utf-8",
    )
    fake_raw = _FakeMixedRaw()
    monkeypatch.setattr(mne.io, "read_raw_brainvision", lambda *args, **kwargs: fake_raw)

    info = read_eeg_info(vhdr)
    assert info.channel_names == ["Fz", "x_dir"]
    assert info.channel_types == ["eeg", "misc"]
    assert info.channel_units == ["µV", "mg"]
    assert info.eeg_channel_count == 1
    assert info.auxiliary_channel_count == 1

    fake_raw.closed = False
    window = read_eeg_window(vhdr, start=0, end=1, channels=None)
    assert window.channel_types == ["eeg", "misc"]
    assert window.channel_units == ["µV", "mg"]
    assert window.data.tolist() == [[1.0, 2.0], [100.0, 200.0]]
    assert fake_raw.closed is True


def test_brainvision_upload_is_available_to_eeg_api(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = create_run(client)["run"]["run_id"]
    response = client.post(
        f"/api/runs/{run_id}/uploads",
        files={"files": ("recording.vhdr", b"fixture", "application/octet-stream")},
    )
    assert response.status_code == 200, response.text
    file_id = response.json()["files"][0]["file_id"]
    fake_raw = _FakeRaw()
    monkeypatch.setattr(mne.io, "read_raw_brainvision", lambda *args, **kwargs: fake_raw)

    info_response = client.get(
        "/api/eeg/info",
        params={"run_id": run_id, "file_id": file_id},
    )

    assert info_response.status_code == 200, info_response.text
    assert info_response.json()["channel_names"] == ["Fz", "Cz"]
    assert info_response.json()["channel_units"] == ["µV", "µV"]
    assert fake_raw.closed is True


def test_mat_variants_and_parse_errors(tmp_path: Path) -> None:
    volts = tmp_path / "volts.mat"
    savemat(
        volts,
        {
            "EEG": {
                "signal": np.arange(12, dtype=float).reshape(6, 2) / 1_000_000,
                "labels": np.array(["A", "B"], dtype=object),
                "srate": 3,
                "unit": "V",
            }
        },
    )
    window = read_eeg_window(volts, start=0, end=1, channels=None)
    assert window.channel_names == ["A", "B"]
    assert window.data.tolist() == [[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]

    no_rate = tmp_path / "no-rate.mat"
    savemat(no_rate, {"data": np.ones((2, 5))})
    with pytest.raises(EegParseError, match="sampling rate"):
        read_eeg_info(no_rate)

    complex_path = tmp_path / "complex.mat"
    savemat(complex_path, {"data": np.ones((2, 5), dtype=complex), "fs": 10})
    with pytest.raises(EegParseError, match="Complex-valued"):
        read_eeg_info(complex_path)

    unsupported = tmp_path / "sample.csv"
    unsupported.write_text("x", encoding="utf-8")
    with pytest.raises(EegParseError, match="Only"):
        read_eeg_info(unsupported)
    with pytest.raises(EegParseError, match="missing"):
        read_eeg_info(tmp_path / "missing.edf")
    with pytest.raises(EegParseError, match="0 <= start"):
        read_eeg_window(volts, start=-1, end=1)

    v73 = tmp_path / "v73.mat"
    with h5py.File(v73, "w") as handle:
        handle.create_dataset("data", data=np.array([[0.001, 0.002], [0.003, 0.004]]))
        handle.create_dataset("channel_names", data=np.array([b"C3", b"C4"]))
        handle.create_dataset("fs", data=2.0)
        handle.create_dataset("units", data=np.bytes_("mV"))
    v73_window = read_eeg_window(v73, start=0, end=1, channels=None)
    assert v73_window.channel_names == ["C3", "C4"]
    assert v73_window.data.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_parser_fallbacks_and_helper_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fallback = tmp_path / "fallback.mat"
    savemat(fallback, {"unrelated_matrix": np.arange(8).reshape(2, 4), "fs": 4})
    fallback_info = read_eeg_info(fallback)
    assert fallback_info.channel_names == ["CH01", "CH02"]

    vector = tmp_path / "vector.mat"
    savemat(vector, {"data": np.arange(5), "srate": 5})
    assert read_eeg_info(vector).channel_names == ["CH01"]

    empty = tmp_path / "empty.mat"
    savemat(empty, {"description": "no signal"})
    with pytest.raises(EegParseError, match="signal matrix"):
        read_eeg_info(empty)

    invalid = tmp_path / "invalid.mat"
    invalid.write_bytes(b"not a mat file")
    with pytest.raises(EegParseError, match=r"Could not parse|Invalid MAT"):
        read_eeg_info(invalid)

    raw_set = tmp_path / "raw.set"
    raw_set.write_bytes(b"fixture")
    fake_raw = _FakeRaw()
    monkeypatch.setattr(mne.io, "read_raw_eeglab", lambda *args, **kwargs: fake_raw)
    assert read_eeg_info(raw_set).channel_names == ["Fz", "Cz"]

    broken_edf = tmp_path / "broken.edf"
    broken_edf.write_bytes(b"fixture")
    monkeypatch.setattr(
        mne.io, "read_raw_edf", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("bad"))
    )
    with pytest.raises(EegParseError, match="Could not parse"):
        read_eeg_info(broken_edf)

    three_dimensional = np.arange(24).reshape(2, 3, 4)
    flattened, generated = eeg_module._normalise_mat_data(three_dimensional, [])
    assert flattened.shape == (2, 12)
    assert generated == ["CH01", "CH02"]
    second_axis, _ = eeg_module._normalise_mat_data(np.arange(3600).reshape(600, 2, 3), [])
    assert second_axis.shape == (2, 1800)
    with pytest.raises(EegParseError, match="dimensional"):
        eeg_module._normalise_mat_data(np.ones((2, 2, 2, 2)), [])

    assert eeg_module._extract_channel_names(b" Fp1 ") == ["Fp1"]
    assert eeg_module._extract_channel_names(" ") == []
    assert eeg_module._extract_channel_names({"labels": np.array(["Pz", "Oz"])}) == [
        "Pz",
        "Oz",
    ]
    assert eeg_module._extract_channel_names([{"name": "Cz"}, {"label": "Fz"}]) == [
        "Cz",
        "Fz",
    ]
    assert eeg_module._positive_scalar([1, 2]) is None
    assert eeg_module._positive_scalar("invalid") is None
    assert eeg_module._unit_scale_to_uv(b"nV") == 0.001
    assert eeg_module._decode_hdf_text(np.array(["A", "B"])) == ["A", "B"]
    assert eeg_module._decode_hdf_text(np.array([70, 122], dtype=np.uint16)) == "Fz"
    picks, names = eeg_module._resolve_channels(["Fz", "Cz"], ["fz", "Fz", "Cz"])
    assert picks == [0, 1]
    assert names == ["Fz", "Cz"]


def test_mat_v73_references_fallbacks_and_errors(tmp_path: Path) -> None:
    referenced = tmp_path / "referenced-v73.mat"
    with h5py.File(referenced, "w") as handle:
        group = handle.create_group("EEG")
        group.create_dataset("matrix", data=np.ones((2, 4)))
        group.create_dataset("fs", data=4.0)
        first = handle.create_dataset("first_label", data=np.array([70, 122], dtype=np.uint16))
        second = handle.create_dataset("second_label", data=np.array([67, 122], dtype=np.uint16))
        references = group.create_dataset("channel_names", (2,), dtype=h5py.ref_dtype)
        references[0] = first.ref
        references[1] = second.ref
    referenced_info = read_eeg_info(referenced)
    assert referenced_info.channel_names == ["Fz", "Cz"]

    missing_rate = tmp_path / "missing-rate-v73.mat"
    with h5py.File(missing_rate, "w") as handle:
        handle.create_dataset("data", data=np.ones((2, 4)))
    with pytest.raises(EegParseError, match="sampling rate"):
        read_eeg_info(missing_rate)

    no_data = tmp_path / "no-data-v73.mat"
    with h5py.File(no_data, "w") as handle:
        handle.create_dataset("fs", data=2.0)
    with pytest.raises(EegParseError, match="signal matrix"):
        read_eeg_info(no_data)
