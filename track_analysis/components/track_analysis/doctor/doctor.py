from __future__ import annotations

import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from pathlib import Path
from typing import Protocol, runtime_checkable, Callable, List, Tuple, TypeVar, Optional, Any, Iterable, Sequence

from cloudpickle import cloudpickle
import psutil

from track_analysis.components.md_common_python.py_common.type_checking.protocol_enforcing import \
    protocol_signatures_check_minimally_valid
from track_analysis.components.track_analysis.doctor._internal.accuracy_report_formatter import AccuracyReportFormatter
from track_analysis.components.track_analysis.doctor._internal.comprehensive_report_formatter import \
    ComprehensiveReportFormatter

from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_map_entry import \
    AlgorithmStepMapEntry
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.memory_stats import MemoryStats
from track_analysis.components.track_analysis.doctor._internal.performance_formatter import PerformanceReportFormatter

# Optional deps
try:
    import torch  # type: ignore
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

# Optional: Numba NRT counters
try:
    from numba.core.runtime import rtsys as _nrt_rtsys  # type: ignore
    _HAS_NUMBA_NRT = True
except Exception:
    _HAS_NUMBA_NRT = False


T = TypeVar("T")


def _read_nrt_counters() -> Optional[Tuple[int, int, int, int]]:
    """
    Returns (alloc, free, mi_alloc, mi_free) or None if unavailable.
    Requires NUMBA_NRT_STATS=1 and importing Numba's runtime in the child.
    These are process-wide totals.
    """
    if not _HAS_NUMBA_NRT:
        return None
    try:
        stats = _nrt_rtsys.get_allocation_stats()
        return int(stats.alloc), int(stats.free), int(stats.mi_alloc), int(stats.mi_free)
    except Exception:
        return None


def _domains_for_tracemalloc(user_domains: Optional[List[int]]) -> List[int]:
    doms: List[int] = list(user_domains or [])
    # Domain 0 = Python
    if 0 not in doms:
        doms.append(0)
    # Try to include NumPy's domain if present
    try:
        import numpy as _np  # type: ignore
        dom = getattr(_np.lib, "tracemalloc_domain", None)
        if isinstance(dom, int) and dom not in doms:
            doms.append(dom)
    except Exception:
        pass
    return doms


@runtime_checkable
class LoggerProtocol(Protocol):
    def trace(self, message: str, separator: str): ...
    def info(self, message: str, separator: str): ...
    def warning(self, message: str, separator: str): ...


class Doctor:
    """
    Diagnose & compare algorithms (+VTune profiles) without AOT.

    Key VTune behavior for Numba JIT:
    - Use NUMBA_ENABLE_PROFILING=1 + NUMBA_DEBUGINFO=1 in the child so VTune sees
      real function names and line tables mapped to your .py files.
    - Pass source directories via -source-search-dir (and optionally -search-dir src:r=…)
      so VTune's Source view opens your code.
    """

    # -------------------------
    # Construction / settings
    # -------------------------

    def __init__(
            self,
            logger: LoggerProtocol,
            *,
            capture_memory: bool = True,
            py_alloc_domains_include: Optional[List[int]] = None,
            py_alloc_include_globs: Optional[List[str]] = None,
            py_alloc_exclude_globs: Optional[List[str]] = None,
            disable_gc_during_run: bool = True,
            track_numba_nrt: bool = True,
    ):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        if not isinstance(self._logger, LoggerProtocol):
            raise TypeError("Logger must adhere to LoggerProtocol (missing attributes).")

        sig_errors = protocol_signatures_check_minimally_valid(self._logger, LoggerProtocol)
        if sig_errors:
            raise TypeError("Logger has incompatible signatures:\n  - " + "\n  - ".join(sig_errors))

        self._algorithm_steps: List[AlgorithmStepMapEntry] = []

        self._comprehensive_report_formatter: ComprehensiveReportFormatter = ComprehensiveReportFormatter()
        self._accuracy_report_formatter: AccuracyReportFormatter = AccuracyReportFormatter()
        self._performance_report_formatter: PerformanceReportFormatter = PerformanceReportFormatter()

        self._capture_memory = bool(capture_memory)
        self._py_alloc_domains_include = list(py_alloc_domains_include or [])
        self._py_alloc_include_globs = list(py_alloc_include_globs or [])
        self._py_alloc_exclude_globs = list(py_alloc_exclude_globs or [])
        self._disable_gc_during_run = bool(disable_gc_during_run)
        self._track_numba_nrt = bool(track_numba_nrt)

        self._logger.trace("Successfully initialized.", separator=self._separator)

    # -------------------------
    # Step preparation
    # -------------------------

    @staticmethod
    def preparation_algorithm_step_create(
            step_name: str,
            to_diagnose_funcs: List[Callable[[], T]],
            reference_funcs: List[Callable[[], T]],
            accuracy_func: Callable[[T, T], Tuple[bool, str]],
    ) -> AlgorithmStepMapEntry:
        return AlgorithmStepMapEntry(
            step_name=step_name,
            algorithm_a_funcs=to_diagnose_funcs,
            algorithm_b_funcs=reference_funcs,
            accuracy_func=accuracy_func,
        )

    @staticmethod
    def preparation_single_algorithm_step_create(
            step_name: str,
            funcs: List[Callable[[], T]],
    ) -> AlgorithmStepMapEntry:
        return AlgorithmStepMapEntry(
            step_name=step_name,
            algorithm_a_funcs=funcs,
            algorithm_b_funcs=None,
            accuracy_func=None,
        )

    def preparation_algorithm_steps_add(self, steps: List[AlgorithmStepMapEntry]) -> None:
        self._algorithm_steps.extend(steps)

    def preparation_algorithm_steps_clear(self) -> None:
        self._algorithm_steps.clear()

    # -------------------------
    # Reports
    # -------------------------

    def diagnosis_comprehensive_report_log(self) -> None:
        step_reports = self._diagnosis_reports_run_and_collect()
        report = self._comprehensive_report_formatter.format_report(step_reports)
        self._logger.info(f"Comprehensive report:\n{report}", separator=self._separator)

    def diagnosis_accuracy_only_report_log(self) -> None:
        step_reports = self._diagnosis_reports_run_and_collect()
        report = self._accuracy_report_formatter.format_report(step_reports)
        self._logger.info(f"Accuracy-only report:\n{report}", separator=self._separator)

    def diagnosis_performance_only_report_log(self) -> None:
        step_reports = self._diagnosis_reports_run_and_collect()
        report = self._performance_report_formatter.format_report(step_reports)
        self._logger.info(f"Performance report:\n{report}", separator=self._separator)

    # -------------------------
    # VTune profiling (no AOT)
    # -------------------------

    def profile_vtune_import_path(
            self,
            import_path: str,
            result_dir: Path,
            *,
            args: tuple = (),
            kwargs: Optional[dict] = None,
            analysis_type: str = "hotspots",
            repetitions: int = 1,
            warmup: int = 1,
            sampling_interval_ms: float = 1.0,
            hw_sampling: bool = True,
            finalize: bool = True,
            collect_python: bool = True,
            extra_source_dirs: Optional[Iterable[Path]] = None,
            extra_recursive_source_dirs: Optional[Iterable[Path]] = None,
            vtune_extra_knobs: Optional[Sequence[str]] = None,
            vtune_extra_options: Optional[Sequence[str]] = None,
            child_env_overrides: Optional[dict] = None,
            extra_binary_dirs: Optional[Iterable[Path]] = None,
            extra_symbol_dirs: Optional[Iterable[Path]] = None,
            use_ms_symbol_server: bool = True,
            symbol_cache_dir: Optional[Path] = None,
    ) -> Path:
        """
        Run VTune by importing a top-level function (no pickling).
        `import_path` is 'module.submod:qualname'.
        """
        run_dir = self._make_run_dir(result_dir)
        spec = {
            "import_path": import_path,
            "args": list(args),
            "kwargs": dict(kwargs or {}),
            "repetitions": int(max(1, repetitions)),
            "warmup": int(max(0, warmup)),
        }
        spec_path = self._write_payload_json(spec)

        runner_script = textwrap.dedent(
            """
            import sys, json, importlib, time
            spec_path = sys.argv[1]
            with open(spec_path, "r", encoding="utf-8") as f:
                spec = json.load(f)

            mod_name, func_path = spec["import_path"].split(":", 1)
            mod = importlib.import_module(mod_name)
            fn = mod
            for attr in func_path.split("."):
                fn = getattr(fn, attr)

            args = spec.get("args", [])
            kwargs = spec.get("kwargs", {}) or {}
            warmup = int(spec.get("warmup", 0))
            reps = int(spec.get("repetitions", 1))

            # Warm-up (e.g., trigger Numba JIT outside your measured loop)
            for _ in range(warmup):
                fn(*args, **kwargs)

            if reps <= 1:
                fn(*args, **kwargs)
            else:
                for _ in range(reps):
                    fn(*args, **kwargs)
            """
        )
        runner_path = self._write_tempfile(runner_script)

        try:
            self._run_vtune_subprocess(
                script_path=str(runner_path),
                payload_path=str(spec_path),
                result_dir=run_dir,
                analysis_type=analysis_type,
                sampling_interval_ms=sampling_interval_ms,
                hw_sampling=hw_sampling,
                finalize=finalize,
                collect_python=collect_python,
                extra_source_dirs=extra_source_dirs,
                extra_recursive_source_dirs=extra_recursive_source_dirs,
                vtune_extra_knobs=vtune_extra_knobs,
                child_env_overrides=child_env_overrides,
                extra_binary_dirs=extra_binary_dirs,
                extra_symbol_dirs=extra_symbol_dirs,
                use_ms_symbol_server=use_ms_symbol_server,
                symbol_cache_dir=symbol_cache_dir,
                vtune_extra_options=vtune_extra_options,
            )
            return run_dir
        finally:
            for p in (spec_path, runner_path):
                try:
                    os.unlink(p)
                except Exception:
                    pass

    def profile_vtune_profile(
            self,
            func: Callable[[], Any],
            result_dir: Path,
            *,
            analysis_type: str = "hotspots",
            repetitions: int = 1,
            warmup: int = 1,
            sampling_interval_ms: float = 1.0,
            hw_sampling: bool = True,
            finalize: bool = True,
            collect_python: bool = True,
            extra_source_dirs: Optional[Iterable[Path]] = None,
            extra_recursive_source_dirs: Optional[Iterable[Path]] = None,
            vtune_extra_knobs: Optional[Sequence[str]] = None,
            vtune_extra_options: Optional[Sequence[str]] = None,
            child_env_overrides: Optional[dict] = None,
            extra_binary_dirs: Optional[Iterable[Path]] = None,
            extra_symbol_dirs: Optional[Iterable[Path]] = None,
            use_ms_symbol_server: bool = True,
            symbol_cache_dir: Optional[Path] = None,
    ) -> Path:
        """
        Profile a no-arg callable with Intel VTune.
        """
        run_dir = self._make_run_dir(result_dir)

        # Wrap target + warmup/reps in the child process (so imports happen there)
        payload = {
            "warmup": int(max(0, warmup)),
            "repetitions": int(max(1, repetitions)),
        }
        pkl_path = self._write_payload_pickle((func, payload))

        runner_path = self._write_tempfile(self._get_runner_script_content())

        try:
            self._run_vtune_subprocess(
                script_path=str(runner_path),
                payload_path=str(pkl_path),
                result_dir=run_dir,
                analysis_type=analysis_type,
                sampling_interval_ms=sampling_interval_ms,
                hw_sampling=hw_sampling,
                finalize=finalize,
                collect_python=collect_python,
                extra_source_dirs=extra_source_dirs,
                extra_recursive_source_dirs=extra_recursive_source_dirs,
                vtune_extra_knobs=vtune_extra_knobs,
                child_env_overrides=child_env_overrides,
                extra_binary_dirs=extra_binary_dirs,
                extra_symbol_dirs=extra_symbol_dirs,
                use_ms_symbol_server=use_ms_symbol_server,
                symbol_cache_dir=symbol_cache_dir,
                vtune_extra_options=vtune_extra_options,
            )
            return run_dir
        finally:
            for p in (pkl_path, runner_path):
                try:
                    os.unlink(p)
                except Exception:
                    pass

    # -------------------------
    # Internal helpers
    # -------------------------

    @staticmethod
    def _get_runner_script_content() -> str:
        # Runs inside the child process
        return textwrap.dedent(
            """
            import sys, time, cloudpickle
            pickle_path = sys.argv[1]
            try:
                with open(pickle_path, 'rb') as f:
                    func, meta = cloudpickle.load(f)
                warm = int(meta.get("warmup", 0))
                reps = int(meta.get("repetitions", 1))

                for _ in range(warm):
                    func()
                if reps <= 1:
                    func()
                else:
                    for _ in range(reps):
                        func()
            except Exception as e:
                print(f"VTune Runner Error: Failed to load or execute function. {e}", file=sys.stderr)
                sys.exit(1)
            """
        )

    # noinspection t
    def _find_vtune_exe(self) -> Optional[str]:
        """
        Find the VTune CLI. We prefer 'vtune' on PATH, but also try common oneAPI layouts.
        """
        exe = shutil.which("vtune")
        if exe:
            return exe

        # Try environment variables commonly set by oneAPI/VTune installers
        candidates: List[Path] = []
        for var in ("VTUNE_PROFILER_DIR", "VTUNE_BIN_DIR", "ONEAPI_ROOT"):
            root = os.environ.get(var)
            if not root:
                continue
            p = Path(root)
            if p.is_file() and p.name.lower() in {"vtune", "vtune.exe"}:
                return str(p)
            # typical layout: <root>/vtune/latest/bin64/vtune.exe
            candidates.extend(p.rglob("vtune.exe"))

        for cand in candidates:
            if cand.is_file():
                return str(cand)

        return None

    # noinspection PyMethodMayBeStatic
    def _collect_pin_runtime_dir(self, vtune_exe: str) -> Optional[str]:
        """
        Locate a 'pincrt.dll' directory to help the finalizer resolve runtime dependencies.
        """
        vtune_root = Path(vtune_exe).resolve().parent.parent  # .../vtune/<ver>
        for p in glob.glob(str(vtune_root / "**" / "pincrt.dll"), recursive=True):
            return str(Path(p).parent)
        return None

    # noinspection PyMethodMayBeStatic
    def _format_cmd(self, parts: Sequence[str]) -> str:
        return " ".join((f'"{p}"' if (" " in p and not p.startswith("-")) else p) for p in parts)

    # noinspection t
    def _run_vtune_subprocess(
            self,
            *,
            script_path: str,
            payload_path: str,
            result_dir: Path,
            analysis_type: str,
            sampling_interval_ms: float,
            hw_sampling: bool,
            finalize: bool,
            collect_python: bool,
            extra_source_dirs: Optional[Iterable[Path]],
            extra_recursive_source_dirs: Optional[Iterable[Path]],
            vtune_extra_knobs: Optional[Sequence[str]],
            vtune_extra_options: Optional[Sequence[str]],
            child_env_overrides: Optional[dict],
            extra_binary_dirs: Optional[Iterable[Path]] = None,
            extra_symbol_dirs: Optional[Iterable[Path]] = None,
            use_ms_symbol_server: bool = True,
            symbol_cache_dir: Optional[Path] = None,
    ) -> None:

        vtune_exe = self._find_vtune_exe()
        if not vtune_exe:
            self._logger.warning("`vtune` not found. Load oneAPI env or add VTune to PATH.", separator=self._separator)
            return

        result_dir = Path(result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)

        pin_dir = self._collect_pin_runtime_dir(vtune_exe)

        # ----------------------------
        # Build 'collect' command line
        # ----------------------------
        cmd: List[str] = [vtune_exe, "-collect", analysis_type, "-result-dir", str(result_dir)]

        # Sampling mode & interval
        cmd += ["-knob", f"sampling-mode={'hw' if hw_sampling else 'sw'}"]
        if sampling_interval_ms is not None:
            cmd += ["-knob", f"sampling-interval={sampling_interval_ms}"]

        # Stacks are essential for call attribution
        cmd += ["-knob", "enable-stack-collection=true", "-knob", "stack-size=4096"]

        # Extra VTune knobs (power users)
        if vtune_extra_knobs:
            for k in vtune_extra_knobs:
                if k and isinstance(k, str):
                    cmd += ["-knob", k]

        if vtune_extra_options:
            for o in vtune_extra_options:
                if o and isinstance(o, str):
                    cmd += [f"-{o}"]

        # Use deferred finalization; we'll run a proper -finalize step below
        cmd += ["-finalization-mode", "deferred"]

        # Source search directories (for VTune Source view)
        # 1) Pin runtime dir—mostly for the finalizer
        # 2) User-specified source dirs (non-recursive)
        # 3) User-specified recursive dirs via -search-dir src:r=...
        if pin_dir:
            cmd += ["-source-search-dir", pin_dir]
        if extra_source_dirs:
            for d in extra_source_dirs:
                p = Path(d)
                cmd += ["-source-search-dir", str(p)]
        if extra_recursive_source_dirs:
            for d in extra_recursive_source_dirs:
                p = Path(d)
                cmd += ["-search-dir", f"src:r={p}"]

        # Binary & symbol search dirs (reduce 'func@0x...' frames)
        if extra_binary_dirs:
            for d in extra_binary_dirs:
                p = Path(d)
                if p.exists():
                    cmd += ["-search-dir", f"bin={p}"]
        if extra_symbol_dirs:
            for d in extra_symbol_dirs:
                p = Path(d)
                if p.exists():
                    cmd += ["-search-dir", f"sym={p}"]

        # Microsoft Symbol Server (Windows only)
        sym_cache = None
        if use_ms_symbol_server and os.name == "nt":
            sym_cache = Path(symbol_cache_dir or (Path(tempfile.gettempdir()) / "vtune_sym_cache"))
            sym_cache.mkdir(parents=True, exist_ok=True)
            sym_srv = f"sym=srv*{sym_cache}*https://msdl.microsoft.com/download/symbols"
            cmd += ["-search-dir", sym_srv]

        # Payload runner
        cmd += ["--", sys.executable, script_path, payload_path]

        # ----------------------------
        # Child environment
        # ----------------------------
        env = os.environ.copy()

        # Ensure VTune folders appear early in PATH for the child process
        vtune_bin = str(Path(vtune_exe).parent)
        path_parts = [vtune_bin]
        if pin_dir:
            path_parts.insert(0, pin_dir)
        env["PATH"] = os.pathsep.join(path_parts + [env.get("PATH", "")])

        # Help OS loader find symbols (Windows)
        if sym_cache and os.name == "nt":
            existing = env.get("_NT_SYMBOL_PATH", "")
            nt_sym = f"srv*{sym_cache}*https://msdl.microsoft.com/download/symbols"
            env["_NT_SYMBOL_PATH"] = (nt_sym + ";" + existing) if existing else nt_sym

        # Python frame collection (optional)
        env["VTUNE_PROFILER_COLLECT_PYTHON"] = "1" if collect_python else "0"
        env["VTUNE_PROFILER_ENABLE_USERAPI"] = "0"  # keep it simple unless you add ITT

        # *** CRITICAL for JIT names + line tables ***
        env.setdefault("NUMBA_ENABLE_PROFILING", "1")
        env.setdefault("NUMBA_DEBUGINFO", "1")

        # NRT counters (optional)
        if self._track_numba_nrt:
            env.setdefault("NUMBA_NRT_STATS", "1")

        # Optional: stabilize line mapping (turn off aggressive opts for profiling runs only)
        # env.setdefault("NUMBA_OPT", "0")

        # Optional: route Numba cache to a stable tmp dir (reduces cross-run churn)
        env.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_cache"))

        # Allow caller overrides (e.g., PYTHONPATH tweaks)
        if child_env_overrides:
            for k, v in child_env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[str(k)] = str(v)

        pretty_cmd = self._format_cmd(cmd)
        self._logger.info(f"Executing VTune: {pretty_cmd}", separator=self._separator)

        # Collect
        try:
            subprocess.run(cmd, check=True, env=env)
            self._logger.info(f"VTune collection complete. Results in '{result_dir}'.", separator=self._separator)
        except subprocess.CalledProcessError as e:
            self._logger.warning(
                f"VTune exited with error (code {e.returncode}). See console output.",
                separator=self._separator,
            )
            return

        if not finalize:
            return

        # ----------------------------
        # Finalization
        # ----------------------------
        finalize_cmd: List[str] = [vtune_exe, "-finalize", "-finalization-mode", "full", "-r", str(result_dir)]
        if pin_dir:
            finalize_cmd += ["-source-search-dir", pin_dir]
        if extra_source_dirs:
            for d in extra_source_dirs:
                finalize_cmd += ["-source-search-dir", str(Path(d))]
        if extra_recursive_source_dirs:
            for d in extra_recursive_source_dirs:
                finalize_cmd += ["-search-dir", f"src:r={Path(d)}"]

        # Mirror binary/symbol dirs in finalizer
        if extra_binary_dirs:
            for d in extra_binary_dirs:
                p = Path(d)
                if p.exists():
                    finalize_cmd += ["-search-dir", f"bin={p}"]
        if extra_symbol_dirs:
            for d in extra_symbol_dirs:
                p = Path(d)
                if p.exists():
                    finalize_cmd += ["-search-dir", f"sym={p}"]
        if sym_cache and os.name == "nt":
            sym_srv = f"sym=srv*{sym_cache}*https://msdl.microsoft.com/download/symbols"
            finalize_cmd += ["-search-dir", sym_srv]

        pretty_fin = self._format_cmd(finalize_cmd)
        self._logger.info(f"Finalizing VTune result: {pretty_fin}", separator=self._separator)

        try:
            subprocess.run(finalize_cmd, check=True, env=env)
        except subprocess.CalledProcessError as e:
            self._logger.warning(
                f"VTune finalize failed (code {e.returncode}). See console output.",
                separator=self._separator,
            )

    # -------------------------
    # Measurement runner
    # -------------------------

    # noinspection t
    def _diagnosis_reports_run_and_collect(self) -> List[AlgorithmStepReport]:
        step_reports: List[AlgorithmStepReport] = []
        for algorithm_step in self._algorithm_steps:
            a_out, a_time, a_mem = self._run_with_metrics(algorithm_step.algorithm_a_funcs)

            b_time = None
            b_mem = None
            passed = None
            reason = None

            if getattr(algorithm_step, "algorithm_b_funcs", None):
                b_out, b_time, b_mem = self._run_with_metrics(algorithm_step.algorithm_b_funcs)
                if getattr(algorithm_step, "accuracy_func", None):
                    passed, reason = algorithm_step.accuracy_func(a_out, b_out)
                else:
                    passed, reason = None, "No accuracy function provided."

            step_reports.append(
                AlgorithmStepReport(
                    step_name=algorithm_step.step_name,
                    accuracy_passed=passed,
                    accuracy_failure_reason=reason,
                    algorithm_a_time_taken_seconds=a_time,
                    algorithm_b_time_taken_seconds=b_time,
                    algorithm_a_memory=a_mem,
                    algorithm_b_memory=b_mem,
                )
            )
        return step_reports

    # noinspection t
    def _run_with_metrics(self, funcs: List[Callable[[], T]]) -> tuple[Optional[T], float, Optional[MemoryStats]]:
        proc = psutil.Process()
        gpu_peak = None

        if self._disable_gc_during_run:
            gc.collect()
            gc.disable()
        try:
            rss_before = proc.memory_info().rss

            # --- NRT counters (totals) before ---
            nrt_before = _read_nrt_counters() if self._track_numba_nrt else None

            snap_before = None
            if self._capture_memory:
                import tracemalloc

                tracemalloc.clear_traces()
                tracemalloc.start()
                snap_before = tracemalloc.take_snapshot()
                if _HAS_TORCH and torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()

            start = time.perf_counter()
            out: Optional[T] = None
            for f in funcs:
                out = f()
            elapsed = time.perf_counter() - start

            py_cur = py_peak = alloc_count = 0
            if self._capture_memory and snap_before is not None:
                import tracemalloc

                snap_after = tracemalloc.take_snapshot()

                # Apply domain filters first (Python + NumPy unless overridden)
                dom_ids = _domains_for_tracemalloc(self._py_alloc_domains_include)
                dom_filters = [tracemalloc.DomainFilter(True, d) for d in dom_ids]
                snap_before = snap_before.filter_traces(dom_filters)
                snap_after = snap_after.filter_traces(dom_filters)

                # Then filename include/exclude
                file_filters: List[tracemalloc.Filter] = []
                for pat in self._py_alloc_include_globs:
                    file_filters.append(tracemalloc.Filter(True, pat))
                for pat in self._py_alloc_exclude_globs:
                    file_filters.append(tracemalloc.Filter(False, pat))
                if file_filters:
                    snap_before = snap_before.filter_traces(file_filters)
                    snap_after = snap_after.filter_traces(file_filters)

                stats = snap_after.compare_to(snap_before, "lineno")
                alloc_count = int(sum(max(0, s.count_diff) for s in stats))
                py_cur, py_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                if _HAS_TORCH and torch.cuda.is_available():
                    torch.cuda.synchronize()
                    gpu_peak = int(torch.cuda.max_memory_allocated())

            rss_after = proc.memory_info().rss
            rss_delta = max(0, int(rss_after - rss_before))

            # --- NRT counters after + deltas ---
            nrt_after = _read_nrt_counters() if self._track_numba_nrt else None
            if nrt_before and nrt_after:
                a0, f0, mia0, mif0 = nrt_before
                a1, f1, mia1, mif1 = nrt_after
                nrt_allocs_total = a1
                nrt_frees_total = f1
                nrt_mi_allocs_total = mia1
                nrt_mi_frees_total = mif1
                nrt_allocs_delta = max(0, a1 - a0)
                nrt_frees_delta = max(0, f1 - f0)
                nrt_mi_allocs_delta = max(0, mia1 - mia0)
                nrt_mi_frees_delta = max(0, mif1 - mif0)
            else:
                nrt_allocs_total = nrt_frees_total = nrt_mi_allocs_total = nrt_mi_frees_total = None
                nrt_allocs_delta = nrt_frees_delta = nrt_mi_allocs_delta = nrt_mi_frees_delta = None

            mem = (
                MemoryStats(
                    process_rss_before_bytes=int(rss_before),
                    process_rss_after_bytes=int(rss_after),
                    process_rss_delta_bytes=rss_delta,
                    py_current_bytes=int(py_cur),
                    py_peak_bytes=int(py_peak),
                    py_alloc_count=int(alloc_count),
                    gpu_peak_bytes=(int(gpu_peak) if gpu_peak is not None else None),
                    nrt_allocs_total=nrt_allocs_total,
                    nrt_frees_total=nrt_frees_total,
                    nrt_mi_allocs_total=nrt_mi_allocs_total,
                    nrt_mi_frees_total=nrt_mi_frees_total,
                    nrt_allocs_delta=nrt_allocs_delta,
                    nrt_frees_delta=nrt_frees_delta,
                    nrt_mi_allocs_delta=nrt_mi_allocs_delta,
                    nrt_mi_frees_delta=nrt_mi_frees_delta,
                )
                if self._capture_memory
                else None
            )

            return out, elapsed, mem
        finally:
            if self._disable_gc_during_run:
                gc.enable()

    # -------------------------
    # File/IO helpers
    # -------------------------

    def _make_run_dir(self, result_dir: Path) -> Path:
        """
        Create a unique run directory with human-readable timestamp + short UUID.
        Example: run_2025-08-17_04-12-28_ab12cd
        """
        result_dir = Path(result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)

        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        short_id = uuid.uuid4().hex[:6]
        run_dir = result_dir / f"run_{timestamp}_{short_id}"
        run_dir.mkdir(exist_ok=False)
        return run_dir

    def _write_tempfile(self, content: str, suffix: str = ".py", mode: str = "w") -> Path:
        with tempfile.NamedTemporaryFile(mode=mode, delete=False, suffix=suffix, encoding="utf-8") as f:
            f.write(content)
            return Path(f.name)

    def _write_payload_json(self, payload: dict) -> Path:
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json", encoding="utf-8") as f:
            json.dump(payload, f)
            return Path(f.name)

    def _write_payload_pickle(self, obj: Any) -> Path:
        with tempfile.NamedTemporaryFile(mode="wb", delete=False, suffix=".pkl") as f:
            cloudpickle.dump(obj, f)
            return Path(f.name)
