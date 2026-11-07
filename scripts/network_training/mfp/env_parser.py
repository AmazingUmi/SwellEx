"""KRAKEN-format geoacoustic waveguide `.env` parser for physical MFP."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

DB_PER_NEPER = 20.0 / math.log(10.0)


@dataclass(frozen=True)
class LayerProfile:
    n_mesh: int
    rms_rough_m: float
    top_depth_m: float
    bottom_depth_m: float
    z_m: np.ndarray
    cp_m_s: np.ndarray
    cs_m_s: np.ndarray
    rho_g_cm3: np.ndarray
    atten_p: np.ndarray
    atten_s: np.ndarray


@dataclass(frozen=True)
class HalfspaceSpec:
    bc_opt: str
    rms_rough_m: float
    z_m: float
    cp_m_s: float
    cs_m_s: float
    rho_g_cm3: float
    atten_p: float
    atten_s: float


@dataclass(frozen=True)
class WaveguideEnv:
    title: str
    reference_freq_hz: float
    options: str
    interp_opt: str
    top_bc: str
    atten_unit: str
    layers: tuple[LayerProfile, ...]
    halfspace: HalfspaceSpec
    c_low_m_s: float
    c_high_m_s: float
    source_path: str

    @property
    def water_bottom_m(self) -> float:
        return float(self.layers[0].bottom_depth_m)

    @property
    def waveguide_bottom_m(self) -> float:
        return float(self.layers[-1].bottom_depth_m)


def _strip_comment(line: str) -> str:
    in_quote = False
    out: list[str] = []
    for ch in line:
        if ch == "'":
            in_quote = not in_quote
            out.append(ch)
        elif ch == "!" and not in_quote:
            break
        elif ch == "," and not in_quote:
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out).strip()


def _extract_quoted_or_first(line: str) -> tuple[str, str]:
    if "'" in line:
        first = line.find("'")
        second = line.find("'", first + 1)
        if second == -1:
            raise ValueError(f"Unclosed single quote in `.env` line: {line!r}")
        return line[first + 1 : second].strip(), line[second + 1 :].strip()
    parts = line.split(maxsplit=1)
    if not parts:
        raise ValueError("Expected non-empty `.env` token line.")
    return parts[0], (parts[1] if len(parts) > 1 else "")


def _parse_profile_row(
    line: str,
    *,
    default_rho: float,
    default_atten_p: float,
) -> tuple[float, float, float, float, float, float]:
    truncated = line.split("/", maxsplit=1)[0].strip()
    tokens = truncated.split()
    if len(tokens) < 2:
        raise ValueError(f"Waveguide profile row requires at least depth and sound speed: {line!r}")
    values = [float(tok) for tok in tokens]
    z_m = values[0]
    cp_m_s = values[1]
    cs_m_s = values[2] if len(values) >= 3 else 0.0
    rho_g_cm3 = values[3] if len(values) >= 4 else default_rho
    atten_p = values[4] if len(values) >= 5 else default_atten_p
    atten_s = values[5] if len(values) >= 6 else 0.0
    if cp_m_s <= 0.0 or rho_g_cm3 <= 0.0:
        raise ValueError(f"Sound speed and density must be positive in `.env` row: {line!r}")
    return z_m, cp_m_s, cs_m_s, rho_g_cm3, atten_p, atten_s


def parse_env_file(path: str | Path) -> WaveguideEnv:
    env_path = Path(path)
    if not env_path.is_file():
        raise FileNotFoundError(f"Waveguide `.env` file not found: {env_path}")

    raw_lines = env_path.read_text(encoding="utf-8").splitlines()
    lines = [cleaned for raw in raw_lines if (cleaned := _strip_comment(raw))]
    if len(lines) < 7:
        raise ValueError(f"Waveguide `.env` file has too few active lines: {env_path}")

    cursor = 0
    title, _ = _extract_quoted_or_first(lines[cursor])
    cursor += 1

    ref_freq_hz = float(lines[cursor].split("/")[0].split()[0])
    if ref_freq_hz <= 0.0:
        raise ValueError(f"Reference frequency in `.env` must be positive, got {ref_freq_hz}")
    cursor += 1

    n_layers = int(lines[cursor].split("/")[0].split()[0])
    if n_layers < 1:
        raise ValueError(f"Number of waveguide layers must be >= 1, got {n_layers}")
    cursor += 1

    options, _ = _extract_quoted_or_first(lines[cursor])
    options = options.upper()
    if len(options) < 2:
        raise ValueError(f"Waveguide options string must specify interpolation and top BC: {options!r}")
    interp_opt = options[0]
    top_bc = options[1]
    atten_unit = options[2] if len(options) >= 3 else "N"
    if top_bc not in {"V", "R"}:
        raise ValueError(f"Unsupported top boundary condition {top_bc!r}; expected 'V' or 'R'.")
    if atten_unit not in {"F", "W", "M", "N", "Q", " "}:
        raise ValueError(f"Unsupported attenuation unit {atten_unit!r} in `.env` options {options!r}.")
    cursor += 1

    layers: list[LayerProfile] = []
    top_depth_m = 0.0
    for layer_idx in range(n_layers):
        header_tokens = lines[cursor].split("/")[0].split()
        if len(header_tokens) < 3:
            raise ValueError(f"Layer {layer_idx + 1} header requires n_mesh, roughness, bottom_depth: {lines[cursor]!r}")
        n_mesh = int(float(header_tokens[0]))
        rms_rough_m = float(header_tokens[1])
        bottom_depth_m = float(header_tokens[2])
        if bottom_depth_m <= top_depth_m:
            raise ValueError(
                f"Layer {layer_idx + 1} bottom depth {bottom_depth_m} must exceed top depth {top_depth_m}."
            )
        cursor += 1

        rows: list[tuple[float, float, float, float, float, float]] = []
        default_rho = 1.0
        default_atten_p = 0.0
        while cursor < len(lines):
            row = _parse_profile_row(
                lines[cursor],
                default_rho=default_rho,
                default_atten_p=default_atten_p,
            )
            rows.append(row)
            default_rho = row[3]
            default_atten_p = row[4]
            cursor += 1
            if abs(row[0] - bottom_depth_m) <= 1.0e-5:
                break
        else:
            raise ValueError(f"Layer {layer_idx + 1} did not reach declared bottom depth {bottom_depth_m} m.")

        if len(rows) < 2:
            raise ValueError(f"Layer {layer_idx + 1} requires at least two depth points.")
        arr = np.asarray(rows, dtype=np.float64)
        if abs(arr[0, 0] - top_depth_m) > 1.0e-4:
            raise ValueError(
                f"Layer {layer_idx + 1} starts at {arr[0, 0]} m instead of expected interface {top_depth_m} m."
            )
        if np.any(np.diff(arr[:, 0]) <= 0.0):
            raise ValueError(f"Layer {layer_idx + 1} depths must be strictly increasing.")

        layers.append(
            LayerProfile(
                n_mesh=max(0, n_mesh),
                rms_rough_m=rms_rough_m,
                top_depth_m=top_depth_m,
                bottom_depth_m=bottom_depth_m,
                z_m=arr[:, 0],
                cp_m_s=arr[:, 1],
                cs_m_s=arr[:, 2],
                rho_g_cm3=arr[:, 3],
                atten_p=arr[:, 4],
                atten_s=arr[:, 5],
            )
        )
        top_depth_m = bottom_depth_m

    hs_opt, hs_rest = _extract_quoted_or_first(lines[cursor])
    hs_opt = hs_opt.upper()
    hs_rough = float(hs_rest.split("/")[0].split()[0]) if hs_rest.split("/")[0].split() else 0.0
    cursor += 1
    if hs_opt == "A":
        z_m, cp_m_s, cs_m_s, rho_g_cm3, atten_p, atten_s = _parse_profile_row(
            lines[cursor],
            default_rho=layers[-1].rho_g_cm3[-1],
            default_atten_p=0.0,
        )
        cursor += 1
        halfspace = HalfspaceSpec(
            bc_opt="A",
            rms_rough_m=hs_rough,
            z_m=z_m,
            cp_m_s=cp_m_s,
            cs_m_s=cs_m_s,
            rho_g_cm3=rho_g_cm3,
            atten_p=atten_p,
            atten_s=atten_s,
        )
    elif hs_opt in {"V", "R"}:
        halfspace = HalfspaceSpec(
            bc_opt=hs_opt,
            rms_rough_m=hs_rough,
            z_m=top_depth_m,
            cp_m_s=float(layers[-1].cp_m_s[-1]),
            cs_m_s=0.0,
            rho_g_cm3=float(layers[-1].rho_g_cm3[-1]),
            atten_p=0.0,
            atten_s=0.0,
        )
    else:
        raise ValueError(f"Unsupported bottom boundary condition {hs_opt!r}; expected 'A', 'V', or 'R'.")

    speed_tokens = lines[cursor].split("/")[0].split()
    if len(speed_tokens) < 2:
        raise ValueError(f"Expected lower/upper phase speed cutoffs on `.env` line: {lines[cursor]!r}")
    c_low_m_s = float(speed_tokens[0])
    c_high_m_s = float(speed_tokens[1])
    if c_high_m_s <= 0.0 or (c_low_m_s > 0.0 and c_low_m_s >= c_high_m_s):
        raise ValueError(f"Invalid phase speed window [{c_low_m_s}, {c_high_m_s}] m/s.")

    return WaveguideEnv(
        title=title,
        reference_freq_hz=ref_freq_hz,
        options=options,
        interp_opt=interp_opt,
        top_bc=top_bc,
        atten_unit=atten_unit.strip() or "N",
        layers=tuple(layers),
        halfspace=halfspace,
        c_low_m_s=c_low_m_s,
        c_high_m_s=c_high_m_s,
        source_path=str(env_path.resolve()),
    )


def attenuation_np_per_m(
    atten_raw: np.ndarray | float,
    *,
    cp_m_s: np.ndarray | float,
    freq_hz: float,
    atten_unit: str,
) -> np.ndarray:
    """Convert KRAKEN compressional attenuation into Nepers per meter."""
    raw = np.asarray(atten_raw, dtype=np.float64)
    cp = np.asarray(cp_m_s, dtype=np.float64)
    if np.all(raw == 0.0):
        return np.zeros_like(cp, dtype=np.float64)
    unit = atten_unit.upper()
    if unit == "F":
        # dB / (m * kHz) == dB / (km * Hz)
        return raw * (float(freq_hz) * 1.0e-3) / DB_PER_NEPER
    if unit == "M":
        # dB / m
        return raw / DB_PER_NEPER
    if unit == "W":
        # dB / wavelength
        wavelength_m = cp / float(freq_hz)
        return raw / (wavelength_m * DB_PER_NEPER)
    if unit == "N":
        # Nepers / wavelength
        wavelength_m = cp / float(freq_hz)
        return raw / wavelength_m
    if unit == "Q":
        omega = 2.0 * math.pi * float(freq_hz)
        return np.where(raw > 0.0, omega / (2.0 * cp * np.maximum(raw, 1.0e-12)), 0.0)
    raise ValueError(f"Unsupported attenuation unit {atten_unit!r}")


def water_sound_speed_profile(env: WaveguideEnv) -> tuple[np.ndarray, np.ndarray]:
    water = env.layers[0]
    return water.z_m.copy(), water.cp_m_s.copy()
