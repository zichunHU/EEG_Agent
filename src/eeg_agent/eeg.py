"""Read-only EEG dataset parsing for waveform visualization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import h5py  # type: ignore[import-untyped]
import mne  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat  # type: ignore[import-untyped]


class EegParseError(ValueError):
    """Raised when an uploaded file cannot be interpreted as an EEG dataset."""


@dataclass(frozen=True, slots=True)
class EegInfo:
    channel_names: list[str]
    sampling_rate: float
    sample_count: int

    @property
    def channel_count(self) -> int:
        return len(self.channel_names)

    @property
    def duration(self) -> float:
        return self.sample_count / self.sampling_rate


@dataclass(frozen=True, slots=True)
class EegWindow:
    channel_names: list[str]
    sampling_rate: float
    start: float
    end: float
    data: NDArray[np.float64]

    def json_data(self) -> list[list[float | None]]:
        """Convert NumPy data to strict JSON, preserving gaps as null values."""

        return [
            [float(value) if math.isfinite(float(value)) else None for value in row]
            for row in self.data
        ]


class _EegSource(Protocol):
    info: EegInfo

    def read(self, picks: list[int], start: int, stop: int) -> NDArray[np.float64]: ...

    def close(self) -> None: ...


class _MneSource:
    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.info = EegInfo(
            channel_names=list(raw.ch_names),
            sampling_rate=float(raw.info["sfreq"]),
            sample_count=int(raw.n_times),
        )

    def read(self, picks: list[int], start: int, stop: int) -> NDArray[np.float64]:
        data = self.raw.get_data(picks=picks, start=start, stop=stop)
        return np.asarray(data, dtype=np.float64) * 1_000_000.0

    def close(self) -> None:
        self.raw.close()


class _ArraySource:
    def __init__(
        self,
        data: NDArray[np.float64],
        channel_names: list[str],
        sampling_rate: float,
        unit_scale_to_uv: float,
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64) * unit_scale_to_uv
        self.info = EegInfo(
            channel_names=channel_names,
            sampling_rate=sampling_rate,
            sample_count=int(self.data.shape[1]),
        )

    def read(self, picks: list[int], start: int, stop: int) -> NDArray[np.float64]:
        return self.data[picks, start:stop]

    def close(self) -> None:
        return


class _ExternalFdtSource:
    """Read an EEGLAB external float32 FDT using audited inspection metadata."""

    def __init__(
        self,
        path: Path,
        channel_names: list[str],
        sampling_rate: float,
        sample_count: int,
    ) -> None:
        self.data = np.memmap(path, dtype="<f4", mode="r")
        self.matrix = self.data.reshape((len(channel_names), sample_count), order="F")
        self.info = EegInfo(
            channel_names=channel_names,
            sampling_rate=sampling_rate,
            sample_count=sample_count,
        )

    def read(self, picks: list[int], start: int, stop: int) -> NDArray[np.float64]:
        return np.asarray(self.matrix[np.asarray(picks), start:stop], dtype=np.float64)

    def close(self) -> None:
        del self.matrix
        del self.data


def read_eeg_info(path: Path, fallback_metadata: dict[str, Any] | None = None) -> EegInfo:
    """Read channel and timing metadata without changing the source file."""

    source = _open_source(path, fallback_metadata)
    try:
        return source.info
    finally:
        source.close()


def read_eeg_window(
    path: Path,
    *,
    start: float,
    end: float,
    channels: list[str] | None = None,
    fallback_metadata: dict[str, Any] | None = None,
) -> EegWindow:
    """Read a channels-by-samples time window and convert amplitudes to microvolts."""

    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise EegParseError("The EEG time window must satisfy 0 <= start < end")

    source = _open_source(path, fallback_metadata)
    try:
        info = source.info
        if start >= info.duration:
            raise EegParseError(
                f"Window start {start:g}s is outside the {info.duration:g}s recording"
            )
        picks, selected_names = _resolve_channels(info.channel_names, channels)
        start_sample = min(math.floor(start * info.sampling_rate), info.sample_count - 1)
        stop_sample = min(math.ceil(end * info.sampling_rate), info.sample_count)
        data = source.read(picks, start_sample, stop_sample)
        return EegWindow(
            channel_names=selected_names,
            sampling_rate=info.sampling_rate,
            start=start_sample / info.sampling_rate,
            end=stop_sample / info.sampling_rate,
            data=data,
        )
    finally:
        source.close()


def _open_source(
    path: Path, fallback_metadata: dict[str, Any] | None = None
) -> _EegSource:
    if not path.is_file() or path.is_symlink():
        raise EegParseError("EEG source file is missing or is not a regular file")
    suffix = path.suffix.lower()
    try:
        if suffix == ".cnt":
            return _MneSource(mne.io.read_raw_cnt(path, preload=False, verbose="ERROR"))
        if suffix == ".edf":
            return _MneSource(mne.io.read_raw_edf(path, preload=False, verbose="ERROR"))
        if suffix == ".vhdr":
            return _MneSource(mne.io.read_raw_brainvision(path, preload=False, verbose="ERROR"))
        if suffix == ".set":
            try:
                return _open_set(path)
            except Exception:
                if fallback_metadata is None:
                    raise
                return _open_external_fdt(path, fallback_metadata)
        if suffix == ".mat":
            return _open_mat(path)
    except EegParseError:
        raise
    except Exception as exc:
        raise EegParseError(f"Could not parse {path.name}: {exc}") from exc
    raise EegParseError("Only .cnt, .edf, .vhdr, .set, and .mat EEG files are supported")


def _open_set(path: Path) -> _EegSource:
    try:
        raw = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
    except TypeError:
        epochs = mne.read_epochs_eeglab(path, verbose="ERROR")
        epoch_data = np.asarray(epochs.get_data(), dtype=np.float64)
        continuous = epoch_data.transpose(1, 0, 2).reshape(len(epochs.ch_names), -1)
        return _ArraySource(
            continuous,
            list(epochs.ch_names),
            float(epochs.info["sfreq"]),
            1_000_000.0,
        )
    return _MneSource(raw)


def _open_external_fdt(path: Path, metadata: dict[str, Any]) -> _EegSource:
    """Fallback for old EEGLAB SET headers that SciPy/MNE cannot decode."""

    channel_count = _positive_integer(metadata.get("channel_count"))
    point_count = _positive_integer(metadata.get("point_count"))
    trial_count = _positive_integer(metadata.get("trial_count")) or 1
    sampling_rate = _positive_scalar(metadata.get("sampling_rate"))
    names_value = metadata.get("channel_names")
    channel_names = (
        [str(item) for item in names_value]
        if isinstance(names_value, list) and all(isinstance(item, str) for item in names_value)
        else []
    )
    if (
        channel_count is None
        or point_count is None
        or sampling_rate is None
        or len(channel_names) != channel_count
    ):
        raise EegParseError("Inspection metadata is incomplete for the external FDT fallback")

    sample_count = point_count * trial_count
    data_path = path.with_suffix(".fdt")
    if not data_path.is_file() or data_path.is_symlink():
        raise EegParseError(f"External EEGLAB data file is missing: {data_path.name}")
    expected_bytes = channel_count * sample_count * np.dtype("<f4").itemsize
    if data_path.stat().st_size != expected_bytes:
        raise EegParseError(
            f"External FDT size does not match {channel_count} channels × "
            f"{sample_count} samples"
        )
    return _ExternalFdtSource(data_path, channel_names, sampling_rate, sample_count)


def _open_mat(path: Path) -> _EegSource:
    try:
        payload = loadmat(path, simplify_cells=True)
    except (NotImplementedError, ValueError) as exc:
        if h5py.is_hdf5(path):
            return _open_mat_v73(path)
        raise EegParseError(f"Invalid MAT file: {exc}") from exc
    except OSError as exc:
        raise EegParseError(f"Invalid MAT file: {exc}") from exc

    contexts = _mat_contexts(payload)
    raw_data = _lookup(contexts, ("data", "eeg", "signal", "signals", "raw", "x"))
    if not _is_signal_array(raw_data):
        candidates = [
            value
            for context in contexts
            for key, value in context.items()
            if not key.startswith("__") and _is_signal_array(value)
        ]
        raw_data = max(candidates, key=lambda value: np.asarray(value).size, default=None)
    if raw_data is None:
        raise EegParseError("MAT file does not contain a numeric EEG signal matrix")

    names_value = _lookup(
        contexts,
        ("channel_names", "ch_names", "channels", "chanlabels", "labels", "label", "chanlocs"),
    )
    names = _extract_channel_names(names_value)
    data, names = _normalise_mat_data(np.asarray(raw_data), names)

    sampling_value = _lookup(
        contexts,
        ("sampling_rate", "sample_rate", "sfreq", "srate", "fs"),
    )
    sampling_rate = _positive_scalar(sampling_value)
    if sampling_rate is None:
        raise EegParseError(
            "MAT file must include a positive sampling rate (sampling_rate, sfreq, srate, or fs)"
        )

    unit_value = _lookup(contexts, ("unit", "units", "data_unit", "amplitude_unit"))
    return _ArraySource(data, names, sampling_rate, _unit_scale_to_uv(unit_value))


def _open_mat_v73(path: Path) -> _EegSource:
    """Read common numeric datasets used by MATLAB v7.3 (HDF5) files."""

    try:
        with h5py.File(path, "r") as handle:
            datasets: dict[str, Any] = {}

            def collect(name: str, item: Any) -> None:
                if isinstance(item, h5py.Dataset):
                    datasets[name] = item

            handle.visititems(collect)
            data_dataset = _find_hdf_dataset(
                datasets, ("data", "eeg", "signal", "signals", "raw", "x")
            )
            if data_dataset is None:
                numeric = [
                    item
                    for item in datasets.values()
                    if item.ndim in {1, 2, 3}
                    and item.size > 1
                    and np.issubdtype(item.dtype, np.number)
                ]
                data_dataset = max(numeric, key=lambda item: item.size, default=None)
            if data_dataset is None:
                raise EegParseError("MAT file does not contain a numeric EEG signal matrix")
            raw_data = np.asarray(data_dataset[()])

            names_dataset = _find_hdf_dataset(
                datasets,
                (
                    "channel_names",
                    "ch_names",
                    "channels",
                    "chanlabels",
                    "labels",
                    "label",
                    "chanlocs",
                ),
            )
            names_value = (
                _read_hdf_value(handle, names_dataset) if names_dataset is not None else None
            )
            names = _extract_channel_names(names_value)
            data, names = _normalise_mat_data(raw_data, names)

            sampling_dataset = _find_hdf_dataset(
                datasets, ("sampling_rate", "sample_rate", "sfreq", "srate", "fs")
            )
            sampling_value = (
                _read_hdf_value(handle, sampling_dataset, decode_text=False)
                if sampling_dataset is not None
                else None
            )
            sampling_rate = _positive_scalar(sampling_value)
            if sampling_rate is None:
                raise EegParseError(
                    "MAT file must include a positive sampling rate "
                    "(sampling_rate, sfreq, srate, or fs)"
                )

            unit_dataset = _find_hdf_dataset(
                datasets, ("unit", "units", "data_unit", "amplitude_unit")
            )
            unit_value = _read_hdf_value(handle, unit_dataset) if unit_dataset is not None else None
    except EegParseError:
        raise
    except OSError as exc:
        raise EegParseError(f"Invalid MATLAB v7.3 file: {exc}") from exc
    return _ArraySource(data, names, sampling_rate, _unit_scale_to_uv(unit_value))


def _find_hdf_dataset(datasets: dict[str, Any], names: tuple[str, ...]) -> Any | None:
    wanted = {name.casefold() for name in names}
    for path, dataset in datasets.items():
        if path.rsplit("/", 1)[-1].casefold() in wanted:
            return dataset
    return None


def _read_hdf_value(handle: Any, dataset: Any, *, decode_text: bool = True) -> Any:
    value = dataset[()]
    if not decode_text:
        return value
    if h5py.check_dtype(ref=dataset.dtype) is not None:
        decoded: list[Any] = []
        for reference in np.asarray(value).reshape(-1):
            if reference:
                decoded.append(_decode_hdf_text(handle[reference][()]))
        return decoded
    return _decode_hdf_text(value)


def _decode_hdf_text(value: Any) -> Any:
    array = np.asarray(value)
    if array.dtype.kind == "S":
        decoded = [item.decode("utf-8", errors="replace") for item in array.reshape(-1)]
        return decoded[0] if array.ndim == 0 else decoded
    if array.dtype.kind == "U":
        decoded = [str(item) for item in array.reshape(-1)]
        return decoded[0] if array.ndim == 0 else decoded
    if array.dtype == np.uint16 and array.ndim > 0 and array.size and array.max() <= 0x10FFFF:
        text = "".join(chr(int(code)) for code in array.reshape(-1) if int(code)).strip()
        if text:
            return text
    return value


def _mat_contexts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    contexts = [payload]
    for key, value in payload.items():
        if key.casefold() in {"eeg", "dataset", "raw"} and isinstance(value, dict):
            contexts.insert(0, value)
    return contexts


def _lookup(contexts: list[dict[str, Any]], names: tuple[str, ...]) -> Any | None:
    wanted = {name.casefold() for name in names}
    for context in contexts:
        for key, value in context.items():
            if key.casefold() in wanted:
                return value
    return None


def _is_signal_array(value: Any) -> bool:
    if value is None:
        return False
    array = np.asarray(value)
    return array.ndim in {1, 2, 3} and array.size > 1 and np.issubdtype(array.dtype, np.number)


def _normalise_mat_data(
    source: NDArray[Any], channel_names: list[str]
) -> tuple[NDArray[np.float64], list[str]]:
    if np.iscomplexobj(source):
        raise EegParseError("Complex-valued MAT signals are not supported")
    array = np.squeeze(source)
    was_vector = array.ndim == 1
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim not in {2, 3}:
        raise EegParseError("MAT EEG data must be one-, two-, or three-dimensional")

    matching_axes = [axis for axis, size in enumerate(array.shape) if size == len(channel_names)]
    if was_vector:
        channel_axis = 0
    elif channel_names and matching_axes:
        channel_axis = matching_axes[0]
    elif array.ndim == 3 and 1 < array.shape[0] <= 512:
        channel_axis = 0
    elif array.ndim == 3 and 1 < array.shape[1] <= 512:
        channel_axis = 1
    else:
        plausible = [axis for axis, size in enumerate(array.shape) if 1 < size <= 512]
        channel_axis = min(plausible, key=lambda axis: array.shape[axis]) if plausible else 0
    array = np.moveaxis(array, channel_axis, 0)
    if array.ndim == 3:
        array = np.stack([channel.reshape(-1, order="F") for channel in array])
    data = np.asarray(array, dtype=np.float64)

    if len(channel_names) != data.shape[0]:
        width = max(2, len(str(data.shape[0])))
        channel_names = [f"CH{index + 1:0{width}d}" for index in range(data.shape[0])]
    return data, channel_names


def _extract_channel_names(value: Any) -> list[str]:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, dict):
        nested = value.get("labels")
        if nested is None:
            nested = value.get("label")
        return _extract_channel_names(nested)
    if value is None:
        return []

    names: list[str] = []
    for item in np.asarray(value, dtype=object).reshape(-1):
        if isinstance(item, bytes):
            item = item.decode("utf-8", errors="replace")
        if isinstance(item, dict):
            nested = item.get("labels")
            if nested is None:
                nested = item.get("label")
            if nested is None:
                nested = item.get("name")
            item = nested
        if isinstance(item, str) and item.strip():
            names.append(item.strip())
    return names


def _positive_scalar(value: Any) -> float | None:
    if value is None:
        return None
    array = np.asarray(value).reshape(-1)
    if array.size != 1:
        return None
    try:
        number = float(array[0])
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _positive_integer(value: Any) -> int | None:
    number = _positive_scalar(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _unit_scale_to_uv(value: Any) -> float:
    if value is None:
        return 1.0
    unit_value = np.asarray(value).reshape(-1)[0]
    if isinstance(unit_value, bytes):
        unit_value = unit_value.decode("utf-8", errors="replace")
    unit = str(unit_value).strip().casefold().replace("μ", "u").replace("µ", "u")
    if unit in {"v", "volt", "volts"}:
        return 1_000_000.0
    if unit in {"mv", "millivolt", "millivolts"}:
        return 1_000.0
    if unit in {"nv", "nanovolt", "nanovolts"}:
        return 0.001
    return 1.0


def _resolve_channels(
    all_names: list[str], requested: list[str] | None
) -> tuple[list[int], list[str]]:
    if not requested:
        return list(range(len(all_names))), list(all_names)
    by_name = {name.casefold(): (index, name) for index, name in enumerate(all_names)}
    picks: list[int] = []
    selected: list[str] = []
    missing: list[str] = []
    for name in requested:
        match = by_name.get(name.casefold())
        if match is None:
            missing.append(name)
        elif match[0] not in picks:
            picks.append(match[0])
            selected.append(match[1])
    if missing:
        raise EegParseError(f"Unknown EEG channels: {', '.join(missing)}")
    if not picks:
        raise EegParseError("At least one EEG channel must be selected")
    return picks, selected
