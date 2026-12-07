#!/usr/bin/env python3
import os
import glob
import csv
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

from _repo_bootstrap import ensure_repo_src_on_path


ensure_repo_src_on_path()

from mode_csv import read_mode_csv_entries  # noqa: E402
from cont_features import (  # noqa: E402
    continuum_crossing_features,
    continuum_scalars,
    load_datcon_for_mode,
)
from sort_shot_rules import load_manual_overrides  # noqa: E402
from tae_rule_io import (  # noqa: E402
    MANUAL_OVERRIDE_FIELDS,
    datcon_path_for_mode,
    input_fingerprint,
    portable_mode_key,
    read_dict_csv,
    rule_row_sort_key,
    write_dict_csv,
)


plt.ion()

# =========================
# Loader (same format)
# =========================
def load_mode_from_nova(path: str):
    """
    Returns:
      mode (nhar, nr) real array (xi_psi assumed)
      omega (float)
      gamma_d (float)
      ntor (int)
    File format:
      f1[0]   = omega
      f1[-3]  = nr
      f1[-2]  = gamma_d
      f1[-1]  = ntor
      f1[1:-3] reshapes to (3, nhar, nr): (xi_psi, delta_p, xi_surf)
    """
    f1 = np.fromfile(path)
    omega = float(f1[0])
    nr = int(f1[-3])
    gamma_d = float(f1[-2])
    ntor = int(round(float(f1[-1])))

    nhar = int((f1.size - 4) / (3 * nr))
    f11 = f1[1:-3].reshape(3, nhar, nr)
    mode = f11[0, :, :]  # xi_psi

    return mode, omega, gamma_d, ntor

# =========================
# get continuum info
# =========================
def get_continuum_markers_for_mode(
    mode_path: str,
    mode: np.ndarray,
    omega: float,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Return (r_star, r_star_max) or (None, None) if continuum is unavailable.

    r_star is the legacy closest-approach location. r_star_max is the
    continuum-boundary crossing with the largest peak-normalized mode energy.
    """
    n_r = mode.shape[1]
    r = np.linspace(0.0, 1.0, n_r)

    try:
        low2, high2, *_ = load_datcon_for_mode(mode_path, n_r=n_r)
        cont = continuum_scalars(mode, omega, low2, high2, r=r)
        r_star = float(cont["r_star"])
        crossing = continuum_crossing_features(
            mode, omega, low2, high2, r=r
        )
        r_star_max = (
            float(crossing["r_star_max"])
            if crossing["n_cross"] > 0
            else None
        )
        return r_star, r_star_max
    except Exception:
        return None, None

# =========================
# CSV helpers (resume-friendly)
# =========================
def read_labels(csv_path: str) -> Dict[str, str]:
    labels = {}
    if not os.path.exists(csv_path):
        return labels
    for path, label in read_mode_csv_entries(csv_path, resolve_paths=False):
        if label is None:
            continue
        labels[path] = label.strip().lower()
    return labels


def append_label(csv_path: str, path: str, label: str):
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([path, label])


# =========================
# Plotting
# =========================
def plot_all_harmonics_1d(ax, mode: np.ndarray, r: np.ndarray, use_abs: bool,
                          max_lines: Optional[int] = None,
                          r_star: Optional[float] = None,
                          r_star_max: Optional[float] = None):
    """
    Overlays xi_m(r) for all m on one axis.
    If max_lines is set, plots only the strongest harmonics (by max|xi_m|).
    """
    ax.clear()
    nhar, nr = mode.shape
    y = np.abs(mode) if use_abs else mode

    # choose which m lines to plot
    strength = np.max(np.abs(mode), axis=1)  # shape (nhar,)
    order = np.argsort(strength)[::-1]  # strongest first
    if max_lines is not None:
        order = order[:max_lines]

    for k, mi in enumerate(order):
        ax.plot(r, y[mi, :], linewidth=1.0, alpha=0.9)

    # Mark nearest continuum location if provided
    has_continuum_marker = False
    if r_star is not None and np.isfinite(r_star):
        ax.axvline(
            r_star,
            color="k",
            linestyle="--",
            linewidth=1.5,
            alpha=0.8,
            zorder=5,
            label=r"$R^\ast$",
        )
        has_continuum_marker = True

    if r_star_max is not None and np.isfinite(r_star_max):
        ax.axvline(
            r_star_max,
            color="tab:purple",
            linestyle=":",
            linewidth=1.8,
            alpha=0.9,
            zorder=5,
            label=r"$R^\ast_{\rm max}$",
        )
        has_continuum_marker = True

    ax.set_xlabel("r (normalized index)")
    ax.set_ylabel("|xi_m(r)|" if use_abs else "xi_m(r)")
    ax.grid(True, alpha=0.3)
    if has_continuum_marker:
        ax.legend(loc="best", fontsize=8)


def plot_m_spectrum(ax, mode: np.ndarray):
    """Simple diagnostic: max_r |xi_m| vs m-index."""
    ax.clear()
    strength = np.max(np.abs(mode), axis=1)
    m = np.arange(len(strength))
    ax.plot(m, strength, marker="o", linewidth=1.0)
    ax.set_xlabel("m index")
    ax.set_ylabel("max_r |xi_m|")
    ax.grid(True, alpha=0.3)

def plot_continuum_panel(ax, r: np.ndarray, omega: float,
                         low2: np.ndarray, high2: np.ndarray,
                         title: str = "Continuum",
                         r_star: Optional[float] = None,
                         r_star_max: Optional[float] = None):
    """
    Plots sqrt(low2) and sqrt(high2) vs r, plus a horizontal line at omega.
    low2/high2 can contain NaNs on skipped edge points.
    """
    ax.clear()

    # Safe sqrt: ignore NaNs; clamp tiny negatives if any numerical noise
    low = np.sqrt(np.maximum(low2, 0.0))
    high = np.sqrt(np.maximum(high2, 0.0))

    ax.plot(r, low, linewidth=1.2, label="sqrt(low2)")
    ax.plot(r, high, linewidth=1.2, label="sqrt(high2)")
    ax.axhline(omega, linestyle="--", linewidth=1.2, label="mode omega")

    if r_star is not None and np.isfinite(r_star):
        ax.axvline(
            r_star,
            color="k",
            linestyle="--",
            linewidth=1.0,
            label="r*",
        )
    if r_star_max is not None and np.isfinite(r_star_max):
        ax.axvline(
            r_star_max,
            color="tab:purple",
            linestyle=":",
            linewidth=1.4,
            label="r* max crossing",
        )

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("r")
    ax.set_ylabel(r"$\omega$")

    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

def load_rf_classifier(rf_model_path: str):
    try:
        import joblib
    except ImportError as exc:
        print(f"WARNING: joblib is not available; RF disabled ({exc}).")
        return None

    model_path = Path(rf_model_path).expanduser()
    if not model_path.exists():
        print(f"WARNING: RF model not found: {model_path}; RF disabled.")
        return None

    try:
        clf = joblib.load(model_path)
    except Exception as exc:
        print(f"WARNING: failed to load RF model {model_path}: {exc}; RF disabled.")
        return None

    print(f"Loaded RF model: {model_path}")
    return clf


def rf_opinion(clf, mode, omega, gamma_d, ntor, file_path):
    from mode_features import compute_features_for_mode

    X = compute_features_for_mode(
        mode,
        extra_info={"omega": omega, "gamma_d": gamma_d, "ntor": ntor, "path": file_path}
        #extra_info={"omega": omega, "gamma_d": gamma_d, "path": file_path}
    ).reshape(1, -1)
    p_good = float(clf.predict_proba(X)[0, 1])
    lab = "good" if p_good >= 0.5 else "bad"
    return p_good, lab


# =========================
# Main interactive labeling
# =========================

@dataclass
class Config:
    data_dir: Optional[str] = None
    pattern: str = "egn*"
    out_csv: str = "mode_labels.csv"
    mode_list: Optional[str] = None
    sort: bool = True
    use_rf: bool = True
    rf_model: str = "nova_mode_classifier.joblib"
    allow_n_file_match: bool = False

    # plotting choices
    use_abs: bool = False          # if True, plot |mode| instead of signed
    max_lines: Optional[int] = None  # None = plot all m; else strongest N only
    r_is_uniform_0_1: bool = True  # r = linspace(0,1,nr)
    show_m_spectrum: bool = True   # add a small 2nd panel


def resolve_mode_dir(mode_dir: str, data_dir: Optional[str]) -> Path:
    raw_path = Path(mode_dir).expanduser()
    if raw_path.is_absolute():
        return raw_path.resolve()

    if data_dir:
        return (Path(data_dir).expanduser() / raw_path).resolve()

    raise ValueError(
        f"Relative mode directory '{mode_dir}' requires --data_dir or $NOVA_DATA."
    )


def path_key(path: str, data_dir: Optional[str] = None) -> str:
    raw_path = Path(path).expanduser()
    if raw_path.is_absolute() or data_dir is None:
        return str(raw_path.resolve())
    return str((Path(data_dir).expanduser() / raw_path).resolve())


def path_match_keys(
    path: str,
    data_dir: Optional[str] = None,
    *,
    include_n_file: bool = False,
) -> set[str]:
    """
    Build exact and suffix keys for matching mode-list rows to scanned files.

    Split outputs may contain absolute paths from a different filesystem root
    than the current run, especially across Perlmutter/Flux. The
    shot/N/file suffix is stable across those roots. Matching by N/file alone
    is unsafe for multi-shot CSVs because mode filenames repeat across shots,
    so it is only enabled by an explicit legacy option.
    """
    keys = {path_key(path, data_dir)}
    raw_path = Path(path).expanduser()
    resolved_path = Path(next(iter(keys)))

    for candidate in (raw_path, resolved_path):
        parts = candidate.parts
        if len(parts) >= 3:
            keys.add(str(Path(*parts[-3:])))
        if include_n_file and len(parts) >= 2:
            keys.add(str(Path(*parts[-2:])))

    return keys


def read_mode_list_keys(
    csv_path: str,
    data_dir: Optional[str],
    *,
    include_n_file: bool = False,
) -> set[str]:
    keys: set[str] = set()
    for path, _label in read_mode_csv_entries(csv_path, data_root=data_dir):
        keys.update(path_match_keys(path, include_n_file=include_n_file))
    return keys


def adjudication_candidate_rows(
    csv_path: str,
    *,
    mode_dir: Path,
    data_dir: Optional[str],
    scope: str,
) -> list[dict[str, Any]]:
    """Read structured sorter rows and select reproducibly ordered candidates."""
    fields, rows = read_dict_csv(csv_path)
    required = {
        "path",
        "mode_key",
        "input_fingerprint",
        "ntor",
        "omega",
        "rule_decision",
    }
    missing = required - set(fields)
    if missing:
        raise ValueError(
            "adjudication mode list is missing required columns: "
            + ", ".join(sorted(missing))
        )

    selected: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for row in rows:
        rule_decision = row["rule_decision"].strip().upper()
        if rule_decision not in {"GOOD", "BAD", "REVIEW"}:
            continue
        if scope == "review" and rule_decision != "REVIEW":
            continue

        raw_path = Path(row["path"]).expanduser()
        if raw_path.is_absolute():
            resolved = raw_path.resolve()
        elif data_dir:
            resolved = (Path(data_dir).expanduser() / raw_path).resolve()
        else:
            raise ValueError(
                f"relative adjudication path requires --data_dir or $NOVA_DATA: {raw_path}"
            )
        try:
            resolved.relative_to(mode_dir)
        except ValueError:
            continue
        expected_key = portable_mode_key(resolved)
        if row["mode_key"].strip() != expected_key:
            raise ValueError(
                f"mode_key {row['mode_key']!r} does not match resolved path {expected_key!r}"
            )
        if expected_key in seen_keys:
            raise ValueError(f"duplicate adjudication mode_key: {expected_key}")
        seen_keys.add(expected_key)
        candidate = dict(row)
        candidate["path"] = str(resolved)
        selected.append(candidate)
    return sorted(selected, key=rule_row_sort_key)


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _write_override_map(
    output: Path, overrides: dict[str, dict[str, str]]
) -> None:
    def override_sort_key(row: dict[str, str]) -> tuple[Any, ...]:
        mode_key = row.get("mode_key", "")
        shot = mode_key.split("/", 1)[0]
        try:
            ntor = int(row.get("ntor", ""))
        except ValueError:
            ntor = float("inf")
        try:
            frequency = float(row.get("frequency", ""))
        except ValueError:
            frequency = float("inf")
        return (shot, ntor, frequency, Path(row.get("path", "")).name, mode_key)

    rows = sorted(
        overrides.values(),
        key=override_sort_key,
    )
    write_dict_csv(output, MANUAL_OVERRIDE_FIELDS, rows)


def run_adjudication(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Interactively create reusable manual overrides without RF guidance."""
    if not args.no_rf:
        parser.error("--adjudication requires --no-rf")
    if not args.mode_list:
        parser.error("--adjudication requires --mode-list from sort_shot_rules.py")
    reviewer = (args.reviewer or "").strip()
    if not reviewer:
        parser.error("--adjudication requires a nonempty --reviewer")
    if args.abs:
        parser.error("--adjudication uses signed harmonics; do not pass --abs")

    try:
        mode_dir = resolve_mode_dir(args.mode_dir, args.data_dir)
    except ValueError as exc:
        parser.error(str(exc))
    if not mode_dir.is_dir():
        parser.error(f"mode directory not found: {mode_dir}")

    output = Path(args.csv_out).expanduser()
    if args.csv_out == "mode_labels.csv":
        output = Path("manual_overrides.csv")
    existing_rows: list[dict[str, str]] = []
    if output.exists():
        try:
            existing_rows = load_manual_overrides(output)
        except (OSError, ValueError) as exc:
            parser.error(f"Could not resume manual overrides {output}: {exc}")
    overrides: dict[str, dict[str, str]] = {}
    for row in existing_rows:
        mode_key = row.get("mode_key", "").strip()
        if not mode_key:
            continue
        if mode_key in overrides:
            parser.error(
                f"manual override file contains duplicate mode_key {mode_key!r}; "
                "resolve the ambiguity before resuming adjudication"
            )
        overrides[mode_key] = dict(row)

    try:
        candidates = adjudication_candidate_rows(
            args.mode_list,
            mode_dir=mode_dir,
            data_dir=args.data_dir,
            scope=args.adjudication,
        )
    except (OSError, ValueError) as exc:
        parser.error(f"Could not read adjudication mode list {args.mode_list!r}: {exc}")

    pending: list[dict[str, Any]] = []
    for row in candidates:
        existing = overrides.get(row["mode_key"])
        if (
            existing
            and existing.get("manual_decision", "").strip()
            and existing.get("input_fingerprint") == row.get("input_fingerprint")
        ):
            continue
        pending.append(row)

    print("Manual adjudication mode: RF guidance is disabled.")
    print(f"Scope:             {args.adjudication}")
    print(f"Mode directory:    {mode_dir}")
    print(f"Classification CSV: {Path(args.mode_list).expanduser()}")
    print(f"Override CSV:      {output}")
    print(f"Reviewer:          {reviewer}")
    if args.good_reason:
        print(f"GOOD reason:       {args.good_reason}")
    print(
        f"Eligible {len(candidates)}; already reviewed with matching inputs "
        f"{len(candidates) - len(pending)}; remaining {len(pending)}"
    )
    print("Keys: g=GOOD, b=BAD, r=REVIEW, u=undo, q=quit")

    if not output.exists():
        _write_override_map(output, overrides)
    if not pending:
        print("Nothing to adjudicate.")
        return

    fig, (ax1, ax_continuum, ax_spectrum) = plt.subplots(
        3,
        1,
        figsize=(9, 9),
        gridspec_kw={"height_ratios": [3, 1, 1]},
        constrained_layout=True,
    )
    ax_continuum.sharex(ax1)
    history: list[tuple[int, str, dict[str, str] | None]] = []
    index = 0
    while index < len(pending):
        row = pending[index]
        path = str(row["path"])
        mode_key = str(row["mode_key"])
        try:
            current_fingerprint = input_fingerprint(
                path, datcon_path_for_mode(path, int(row["ntor"]))
            )
        except Exception as exc:
            print(
                f"ERROR fingerprinting {mode_key}: {type(exc).__name__}: {exc}. "
                "Rerun sort_shot_rules.py after repairing the input."
            )
            index += 1
            continue
        if current_fingerprint != row["input_fingerprint"]:
            print(
                f"STALE sorter row for {mode_key}: current mode/datcon fingerprint "
                "differs. Rerun sort_shot_rules.py before adjudicating this mode."
            )
            index += 1
            continue

        try:
            mode, omega, gamma_d, ntor = load_mode_from_nova(path)
        except Exception as exc:
            print(
                f"ERROR reading {mode_key}: {type(exc).__name__}: {exc}. "
                "No override was written."
            )
            index += 1
            continue

        nhar, nr = mode.shape
        r = np.linspace(0.0, 1.0, nr)
        r_star, r_star_max = get_continuum_markers_for_mode(path, mode, omega)
        plot_all_harmonics_1d(
            ax1,
            mode,
            r,
            use_abs=False,
            max_lines=args.max_harmonics,
            r_star=r_star,
            r_star_max=r_star_max,
        )
        ax1.set_xlim(float(r[0]), float(r[-1]))
        ax1.set_title(
            f"[{index + 1}/{len(pending)}] {mode_key}  n={ntor}  "
            f"omega={omega:.4g}  gamma_d={gamma_d:.3g}\n"
            f"preliminary={row['rule_decision']}  [g/b/r, u=undo, q=quit]"
        )
        ax_continuum.set_axis_on()
        try:
            low2, high2, *_ = load_datcon_for_mode(path, n_r=nr)
            plot_continuum_panel(
                ax_continuum,
                r,
                omega,
                low2,
                high2,
                title="Alfvén continuum",
                r_star=r_star,
                r_star_max=r_star_max,
            )
        except Exception as exc:
            ax_continuum.clear()
            ax_continuum.text(
                0.5,
                0.5,
                f"continuum unavailable: {type(exc).__name__}: {exc}",
                ha="center",
                va="center",
                transform=ax_continuum.transAxes,
            )
            ax_continuum.set_axis_off()
        plot_m_spectrum(ax_spectrum, mode)
        plt.show(block=False)
        fig.canvas.draw()
        plt.pause(0.01)

        key = input(
            "\nDecision (g=GOOD, b=BAD, r=REVIEW, u=undo, q=quit): "
        ).strip().lower()[:1]
        if key == "q":
            print("Quitting. Manual overrides are saved.")
            break
        if key == "u":
            if not history:
                print("Nothing to undo.")
                continue
            previous_index, previous_key, previous_record = history.pop()
            if previous_record is None:
                overrides.pop(previous_key, None)
            else:
                overrides[previous_key] = previous_record
            _write_override_map(output, overrides)
            index = previous_index
            print(f"Undid manual decision for {previous_key}")
            continue
        if key not in {"g", "b", "r"}:
            print("Unrecognized key. Use g/b/r/u/q.")
            continue

        # A shared GOOD reason supports a reviewed exception cohort while BAD
        # and REVIEW decisions still record their individual morphology evidence.
        manual_reason = (
            args.good_reason
            if key == "g" and args.good_reason
            else input("Manual reason (required): ").strip()
        )
        if not manual_reason:
            print("manual_reason must be nonempty; decision was not saved.")
            continue
        decision = {"g": "GOOD", "b": "BAD", "r": "REVIEW"}[key]
        previous = dict(overrides[mode_key]) if mode_key in overrides else None
        timestamp = (
            previous.get("adjudication_timestamp", "")
            if previous
            and previous.get("input_fingerprint") == current_fingerprint
            and previous.get("adjudication_timestamp", "")
            else _utc_timestamp()
        )
        overrides[mode_key] = {
            "mode_key": mode_key,
            "path": path,
            "input_fingerprint": current_fingerprint,
            "ntor": str(ntor),
            "frequency": f"{float(omega):.17g}",
            "original_rule_decision": row["rule_decision"],
            "manual_decision": decision,
            "manual_reason": manual_reason,
            "reviewer": reviewer,
            "adjudication_timestamp": timestamp,
        }
        history.append((index, mode_key, previous))
        _write_override_map(output, overrides)
        print(f"Adjudicated: {mode_key} -> {decision}")
        index += 1

    plt.close(fig)
    plt.ioff()
    print(f"Wrote structured manual overrides: {output}")
    print(
        "Rerun scripts/sort_shot_mixed.py --method rules with --manual_overrides to rebuild "
        "final lists, duplicate outputs, and summaries."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fast interactive labeling of NOVA modes"
    )
    parser.add_argument(
        "mode_dir",
        help=(
            "Directory containing mode files. Absolute paths are used directly; "
            "relative paths are resolved under --data_dir or $NOVA_DATA "
            "(e.g. 'nstx_120113/N5')."
        )
    )
    parser.add_argument(
        "--csv_out",
        default="mode_labels.csv",
        dest="csv_out",
        help="Output CSV for labels (default: mode_labels.csv)"
    )
    parser.add_argument(
        "--csv",
        dest="csv_out",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--mode-list",
        help=(
            "Optional CSV list of candidate modes to label, such as "
            "training_labels/tae_like_train.csv or training_labels/eae_like.csv. "
            "Only files in mode_dir whose resolved path or shot/N/file suffix "
            "appears in this list are shown."
        )
    )
    parser.add_argument(
        "--adjudication",
        nargs="?",
        const="review",
        choices=("review", "all"),
        help=(
            "Write structured manual overrides from sort_shot_rules.py output. "
            "Without a value, inspect preliminary REVIEW rows; use 'all' to "
            "permit GOOD, BAD, and REVIEW overrides. Requires --mode-list, "
            "--reviewer, and --no-rf."
        ),
    )
    parser.add_argument(
        "--reviewer",
        help="Reviewer identifier required by --adjudication",
    )
    parser.add_argument(
        "--good-reason",
        help=(
            "Use this nonempty reason for each explicit g/GOOD decision instead "
            "of prompting again. Requires --adjudication; BAD and REVIEW still "
            "prompt for a reason. Example: SUSPICIOUS_SMOOTH_CROSSING."
        ),
    )
    parser.add_argument(
        "--allow-n-file-match",
        action="store_true",
        help=(
            "Legacy fallback: also match mode-list and resume entries by N/file "
            "suffix only. This can cause cross-shot collisions when a CSV covers "
            "more than one shot, so leave it off for normal reviews."
        ),
    )
    parser.add_argument(
        "--data_dir",
        default=os.environ.get("NOVA_DATA"),
        help="Data directory for relative mode_dir paths (default: $NOVA_DATA)"
    )
    parser.add_argument(
        "--pattern",
        default="egn*",
        help="Glob pattern for mode files inside mode_dir (default: egn*)"
    )
    parser.add_argument(
        "--max-harmonics",
        type=int,
        default=None,
        help=(
            "Plot only the strongest N poloidal harmonics by max|xi_m|. "
            "By default, plot all harmonics stored in each mode file."
        ),
    )
    parser.add_argument(
        "--abs",
        action="store_true",
        help=(
            "Plot |xi_m(r)| instead of signed xi_m(r). The default is signed, "
            "matching viz/view_modes_csv.py."
        ),
    )
    parser.add_argument(
        "--rf-model",
        default="nova_mode_classifier.joblib",
        help="Random Forest model path used for optional guidance (default: nova_mode_classifier.joblib)"
    )
    parser.add_argument(
        "--no-rf",
        action="store_true",
        help="Disable Random Forest evaluation/display."
    )
    args = parser.parse_args()
    if args.max_harmonics is not None and args.max_harmonics <= 0:
        parser.error("--max-harmonics must be a positive integer")
    if args.good_reason is not None:
        if not args.adjudication:
            parser.error("--good-reason requires --adjudication")
        args.good_reason = args.good_reason.strip()
        if not args.good_reason:
            parser.error("--good-reason must be nonempty")
    if args.adjudication:
        run_adjudication(args, parser)
        return

    cfg = Config(
        data_dir=args.data_dir,
        pattern=args.pattern,
        out_csv=args.csv_out,
        mode_list=args.mode_list,
        use_rf=not args.no_rf,
        rf_model=args.rf_model,
        allow_n_file_match=args.allow_n_file_match,
        use_abs=args.abs,
        max_lines=args.max_harmonics,
    )

    try:
        mode_dir = resolve_mode_dir(args.mode_dir, cfg.data_dir)
    except ValueError as exc:
        parser.error(str(exc))

    clf = load_rf_classifier(cfg.rf_model) if cfg.use_rf else None
    if cfg.use_rf and clf is None:
        print("Continuing without RF guidance.")
    elif not cfg.use_rf:
        print("RF guidance disabled by --no-rf.")

    input_glob = str(mode_dir / cfg.pattern)
    files = glob.glob(input_glob)

    if cfg.sort:
        files = sorted(files)

    mode_list_keys = None
    files_before_mode_list_filter = None
    if cfg.mode_list:
        try:
            mode_list_keys = read_mode_list_keys(
                cfg.mode_list,
                cfg.data_dir,
                include_n_file=cfg.allow_n_file_match,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(f"Could not read --mode-list {cfg.mode_list!r}: {exc}")
        files_before_mode_list_filter = len(files)
        files = [
            p
            for p in files
            if path_match_keys(
                p,
                cfg.data_dir,
                include_n_file=cfg.allow_n_file_match,
            )
            & mode_list_keys
        ]
        print(
            f"Mode list filter: {Path(cfg.mode_list).expanduser()} "
            f"({len(mode_list_keys)} entries)"
        )
        print(
            f"Matched {len(files)} of {files_before_mode_list_filter} files in mode_dir "
            "against the mode list."
        )

    labels = read_labels(cfg.out_csv)
    labeled_keys = set()
    for p in labels:
        labeled_keys.update(
            path_match_keys(
                p,
                cfg.data_dir,
                include_n_file=cfg.allow_n_file_match,
            )
        )
    files_to_do = [
        p
        for p in files
        if not (
            path_match_keys(
                p,
                cfg.data_dir,
                include_n_file=cfg.allow_n_file_match,
            )
            & labeled_keys
        )
    ]
    labeled_in_scope = len(files) - len(files_to_do)

    print(f"Mode directory: {mode_dir}")
    print(f"File pattern:    {cfg.pattern}")
    print(f"Input glob:      {input_glob}")
    if cfg.mode_list:
        print(f"Mode list:       {Path(cfg.mode_list).expanduser()}")
    print(f"Output CSV:      {Path(cfg.out_csv).expanduser()}")
    if cfg.max_lines is None:
        print("Harmonics plot:  all harmonics stored in each mode file")
    else:
        print(f"Harmonics plot:  strongest {cfg.max_lines} harmonics per mode")
    if cfg.use_abs:
        print("Amplitude plot:  absolute |xi_m(r)|")
    else:
        print("Amplitude plot:  signed xi_m(r)")
    print(
        f"Found {len(files)} files; already labeled {labeled_in_scope}; "
        f"remaining {len(files_to_do)}"
    )
    print("Keys: g=good, b=bad, s=skip, u=undo, q=quit")

    if not files:
        if cfg.mode_list and files_before_mode_list_filter:
            print(
                "No mode files matched --mode-list. Check that the list and "
                "mode_dir refer to the same shot/N directory."
            )
        else:
            print("No mode files found. Check mode_dir, --data_dir, and --pattern.")
        return

    if not files_to_do:
        print("Nothing to label.")
        return

    history: List[Tuple[str, str]] = []

    if cfg.show_m_spectrum:
        fig, (ax1, axC, ax2) = plt.subplots(
            3, 1, figsize=(9, 9),
            gridspec_kw={"height_ratios": [3, 1, 1]},
            constrained_layout=True
        )
        axC.sharex(ax1)
    else:
        fig, (ax1, axC) = plt.subplots(
            2, 1, figsize=(9, 7),
            gridspec_kw={"height_ratios": [3, 1]},
            constrained_layout=True
        )
        axC.sharex(ax1)
        ax2 = None


    i = 0
    while i < len(files_to_do):
        path = files_to_do[i]
        base = os.path.basename(path)

        try:
            mode, omega, gamma_d, ntor = load_mode_from_nova(path)
        except Exception as e:
            print(f"\nERROR reading {path}: {e}\nMarking as skip.")
            append_label(cfg.out_csv, path, "skip")
            labels[path] = "skip"
            i += 1
            plt.pause(0.01)
            continue

        nhar, nr = mode.shape
        r = np.linspace(0.0, 1.0, nr) if cfg.r_is_uniform_0_1 else np.arange(nr)

        rf_text = ""
        if clf is not None:
            try:
                p_rf, rf_lab = rf_opinion(clf, mode, omega, gamma_d, ntor, path)
                rf_text = f"  RF:{rf_lab} (P={p_rf:.3f})"
            except Exception as exc:
                print(f"WARNING: RF evaluation failed for {path}: {exc}")

        harmonics_plotted = (
            nhar if cfg.max_lines is None else min(cfg.max_lines, nhar)
        )
        title = (
            f"{base}  n={ntor}  omega={omega:.4g}  g_d={gamma_d:.3g}  "
            f"{rf_text}  [g/b/s, u=undo, q=quit]\n"
            f"Poloidal harmonics plotted: {harmonics_plotted}/{nhar}; "
            f"amplitude: {'|xi_m(r)|' if cfg.use_abs else 'signed xi_m(r)'}"
        )

        r_star, r_star_max = get_continuum_markers_for_mode(
            path, mode, omega
        )

        plot_all_harmonics_1d(
            ax1,
            mode,
            r,
            use_abs=cfg.use_abs,
            max_lines=cfg.max_lines,
            r_star=r_star,
            r_star_max=r_star_max,
        )
        ax1.set_xlim(float(r[0]), float(r[-1]))

        ax1.set_title(title)

        # Continuum mini-panel
        n_r = mode.shape[1]
        r = np.linspace(0.0, 1.0, n_r)
        axC.set_axis_on()
        try:
            low2, high2, *_ = load_datcon_for_mode(path, n_r=n_r)
            low2 = low2.copy()
            high2 = high2.copy()
            low2[low2 > 999] = np.nan
            high2[high2 > 999] = np.nan
            plot_continuum_panel(
                axC,
                r,
                omega,
                low2,
                high2,
                title="Alfvén continuum",
                r_star=r_star,
                r_star_max=r_star_max,
            )
        except Exception:
            axC.clear()
            axC.text(0.5, 0.5, "no datcon", ha="center", va="center", transform=axC.transAxes)
            axC.set_axis_off()

        if ax2 is not None:
            plot_m_spectrum(ax2, mode)

        plt.show(block=False)
        fig.canvas.draw()
        plt.pause(0.01)

        key = input("\nLabel (g=good, b=bad, s=skip, u=undo, q=quit): ").strip().lower()[:1]

        if key == "q":
            print("Quitting. Progress saved.")
            break

        if key == "u":
            if not history:
                print("Nothing to undo.")
                continue
            last_path, last_label = history.pop()
            print(f"Undo: {os.path.basename(last_path)} was {last_label}")
            if last_path in labels:
                del labels[last_path]
            # Put it back right before current item
            files_to_do.insert(i, last_path)
            continue

        if key not in ("g", "b", "s"):
            print("Unrecognized key. Use g/b/s/u/q.")
            continue

        label = {"g": "good", "b": "bad", "s": "skip"}[key]
        append_label(cfg.out_csv, path, label)
        labels[path] = label
        history.append((path, label))
        print(f"Labeled: {base} -> {label}")
        i += 1
        plt.pause(0.01)

        fig.canvas.draw_idle()
        plt.pause(0.01)


    plt.close(fig)
    plt.ioff()

    # de-duplicate (latest label wins) into a clean CSV
    clean_csv = os.path.splitext(cfg.out_csv)[0] + "_clean.csv"
    final_labels = read_labels(cfg.out_csv)
    with open(clean_csv, "w", newline="") as f:
        w = csv.writer(f)
        for p in sorted(final_labels.keys()):
            w.writerow([p, final_labels[p]])
    print(f"\nWrote de-duplicated labels to: {clean_csv}")
    print("Done.")


if __name__ == "__main__":
    main()
