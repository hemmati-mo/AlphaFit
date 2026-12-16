# AlphaFit: automatic device-memory planning (LPAF_AUTO=1).
#
# The budget is the device memory this process can use: free memory reported by
# the driver plus what JAX already holds, minus a safety margin. A program fits
# when (bytes of live device arrays) + XLA temp + new output bytes <= budget;
# its arguments are live arrays already. compile_fit compiles a program at
# blocking level 0, 1, ... (lpaf.set_level) and keeps the first one that fits.

"""Device memory budget and fit-driven compilation for AlphaFit."""

import ctypes
import glob
import os
import sys
import time

from alphafold3.model import lpaf
import jax

GiB = 2**30


def _cudart():
  base = os.path.dirname(os.path.abspath(sys.executable))
  pats = [os.path.join(base, '..', 'lib', 'python3*', 'site-packages', 'nvidia',
                       'cuda_runtime', 'lib', 'libcudart.so*')]
  for path in sorted(sum((glob.glob(p) for p in pats), [])) + [
      'libcudart.so.12', 'libcudart.so']:
    try:
      return ctypes.CDLL(path)
    except OSError:
      continue
  return None


def _driver_free_total(device):
  """(free, total) bytes of `device` from the CUDA runtime, or None."""
  rt = _cudart()
  if rt is None:
    return None
  prev = ctypes.c_int()
  rt.cudaGetDevice(ctypes.byref(prev))
  rt.cudaSetDevice(ctypes.c_int(device.local_hardware_id or 0))
  free, total = ctypes.c_size_t(), ctypes.c_size_t()
  err = rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
  rt.cudaSetDevice(prev)
  return None if err else (free.value, total.value)


def live_bytes(device) -> int:
  """Bytes of live jax arrays on `device` (on-device copies only)."""
  n = 0
  for a in jax.live_arrays():
    try:
      if a.is_deleted() or device not in a.devices():
        continue
      n += a.nbytes // max(1, len(a.devices()))
    except Exception:  # pylint: disable=broad-except
      continue
  return n


class Budget:
  """How much device memory the model may use, measured once at start."""

  def __init__(self, device):
    self.device = device
    stats = None
    try:
      stats = device.memory_stats()
    except Exception:  # pylint: disable=broad-except
      pass
    live = live_bytes(device)
    if stats and stats.get('bytes_limit'):
      # BFC allocator: its pool limit is what the process can use.
      total = int(stats['bytes_limit'])
      self.source = 'allocator bytes_limit'
    else:
      ft = _driver_free_total(device)
      if ft is None:
        raise RuntimeError('LPAF_AUTO: cannot query device memory')
      total = ft[0] + live
      self.source = f'driver free {ft[0] / GiB:.2f} of {ft[1] / GiB:.2f} GiB + live'
    margin_env = os.environ.get('LPAF_MEM_MARGIN_GIB', '').strip()
    margin = (float(margin_env) * GiB if margin_env
              else 0.25 * GiB + 0.03 * total)
    self.total = total
    self.margin = int(margin)
    self.bytes = int(total - margin)
    print(f'LPAF plan budget: {self.bytes / GiB:.2f} GiB usable '
          f'({self.source}; live now {live / GiB:.2f} GiB, '
          f'margin {self.margin / GiB:.2f} GiB)', flush=True)


BUDGET = None  # set by run_alphafold in LPAF_AUTO mode
LAST_FITS = True  # whether the last compile_fit program fit the budget


def _abstract_bytes(args):
  n = 0
  for x in jax.tree.leaves(args):
    if isinstance(x, jax.ShapeDtypeStruct):
      n += x.size * x.dtype.itemsize
  return n


def program_bytes(compiled):
  ma = compiled.memory_analysis()
  return ma.temp_size_in_bytes, ma.argument_size_in_bytes, \
      ma.output_size_in_bytes, ma.alias_size_in_bytes


def compile_fit(label, build, args=(), extra_live=0, max_level=None):
  """Compiles `build()` (-> jax Compiled) at the lowest level that fits.

  `args`: the call's arguments; abstract (ShapeDtypeStruct) ones count as live
  (they are real arrays in a real run). `extra_live`: further bytes that will be
  live at call time but are not live now. Without a budget (LPAF_AUTO unset)
  this is just build(). Returns (compiled, level).
  """
  global LAST_FITS
  LAST_FITS = True
  if BUDGET is None:
    return build(), lpaf.LEVEL
  live = live_bytes(BUDGET.device) + _abstract_bytes(args) + extra_live
  best = None
  top = lpaf.MAX_LEVEL if max_level is None else min(max_level, lpaf.MAX_LEVEL)
  for level in range(0, top + 1):
    lpaf.set_level(level)
    jax.clear_caches()  # flags are read at trace time
    t0 = time.time()
    try:
      compiled = build()
    finally:
      lpaf.set_level(0)
    temp, _, out, alias = program_bytes(compiled)
    need = live + temp + out - alias
    fits = need <= BUDGET.bytes
    if level or not fits:
      print(f'LPAF plan {label:22s} level {level}: needs {need / GiB:6.2f} GiB '
            f'(live {live / GiB:.2f} + temp {temp / GiB:.2f} + out '
            f'{(out - alias) / GiB:.2f}) of {BUDGET.bytes / GiB:.2f} GiB '
            f'[{time.time() - t0:.1f} s] {"fits" if fits else "too big"}',
            flush=True)
    if fits:
      return compiled, level
    if best is None or need < best[0]:
      best = (need, compiled, level)
    elif level >= 2 and need >= best[0]:
      break  # smaller blocks no longer help this program
  LAST_FITS = False
  print(f'LPAF plan WARNING: {label} does not fit at any level; using level '
        f'{best[2]} ({best[0] / GiB:.2f} GiB needed, {BUDGET.bytes / GiB:.2f} '
        'GiB budget); parking or a smaller input may be needed.', flush=True)
  return best[1], best[2]


def _host_available_bytes():
  """RAM this process can still use: MemAvailable, capped by a cgroup limit."""
  avail = None
  try:
    with open('/proc/meminfo') as fh:
      for line in fh:
        if line.startswith('MemAvailable:'):
          avail = int(line.split()[1]) * 1024
  except OSError:
    pass
  for lim_f, use_f in (('/sys/fs/cgroup/memory.max',
                        '/sys/fs/cgroup/memory.current'),
                       ('/sys/fs/cgroup/memory/memory.limit_in_bytes',
                        '/sys/fs/cgroup/memory/memory.usage_in_bytes')):
    try:
      with open(lim_f) as fh:
        lim = fh.read().strip()
      with open(use_f) as fh:
        use = int(fh.read().strip())
      if lim != 'max' and int(lim) < (1 << 60):
        free = int(lim) - use
        avail = free if avail is None else min(avail, free)
      break
    except (OSError, ValueError):
      continue
  return avail


def setup_exact_unified_memory(gpu_index=0):
  """Environment for LPAF_MODE=exact, before the GPU backend starts.

  CUDA unified memory lets the unchanged stock program use more memory than
  the GPU has: allocations beyond device memory are paged to host RAM by the
  driver. The kernels and their arithmetic are those of stock AF3, so results
  are bit-identical; only speed changes (none while everything fits). The pool
  limit (XLA_CLIENT_MEM_FRACTION, a multiple of device memory) is set from the
  RAM available to this process. Explicit settings are kept; LPAF_EXACT_UM=0
  turns unified memory off.
  """
  if os.environ.get('LPAF_EXACT_UM', '1').strip() in ('0', 'false', 'no'):
    print('LPAF mode exact: unified memory disabled (LPAF_EXACT_UM=0)',
          flush=True)
    return
  os.environ.setdefault('TF_FORCE_UNIFIED_MEMORY', 'true')
  os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
  if 'XLA_CLIENT_MEM_FRACTION' not in os.environ:
    frac = 3.2  # AlphaFold 3's documented unified-memory setting
    gpu = None
    rt = _cudart()
    if rt is not None:
      free, total = ctypes.c_size_t(), ctypes.c_size_t()
      rt.cudaSetDevice(ctypes.c_int(gpu_index))
      if not rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)):
        gpu = total.value
    host = _host_available_bytes()
    if gpu and host:
      # Leave room for the host side of the pipeline (features, outputs).
      frac = max(1.0, (gpu + 0.75 * host) / gpu)
    os.environ['XLA_CLIENT_MEM_FRACTION'] = f'{frac:.2f}'
  print('LPAF mode exact: stock program; CUDA unified memory on, pool limit '
        f'{os.environ["XLA_CLIENT_MEM_FRACTION"]} x device memory',
        flush=True)
