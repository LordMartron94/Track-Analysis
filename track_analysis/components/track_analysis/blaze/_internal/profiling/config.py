from typing import Callable, Any, Tuple

import numba
import pyitt

PROFILING: bool = True

_DOMAIN = pyitt.domain("Blaze")

def blaze_kernel(*maybe_sig: Any, **maybe_opts: Any):
    """
    Numba @njit with Blaze profiling rules:
    - PROFILING=True -> force inline='never', debug=True
    - Otherwise honor user options (defaults inline='never', debug=False).

    Works as:
      @blaze_kernel
      @blaze_kernel(cache=True, fastmath=True)
      h = blaze_kernel(h, cache=True)  # factory
      @blaze_kernel(numba.float64(numba.float64))
    """

    def _apply(func: Callable, sig_args: Tuple[Any, ...], opts: dict) -> Callable:
        opts = dict(opts)

        inline_user = opts.pop("inline", "never")
        debug_user  = opts.pop("debug", False)

        inline = "never" if PROFILING else inline_user
        debug  = True     if PROFILING else debug_user

        nj = numba.njit(*sig_args, inline=inline, debug=debug, **opts)
        compiled = nj(func)

        # Attach a few useful flags
        compiled._blaze_inline = inline
        compiled._blaze_debug  = debug

        return compiled

    # Dual-mode: direct call vs decorator
    if maybe_sig and callable(maybe_sig[0]):
        func = maybe_sig[0]
        sig_args = maybe_sig[1:]
        return _apply(func, sig_args, maybe_opts)

    def decorator(func: Callable) -> Callable:
        return _apply(func, maybe_sig, maybe_opts)

    return decorator
