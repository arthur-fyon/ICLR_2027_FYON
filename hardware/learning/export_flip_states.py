"""Cell states of hardware (Cadence) and software, sampled once per frame, for the flip rates.

For every clip with an inference export (exports/inference_N.pkl) and Cadence signals
(Iout_cell_data{layer}_{cell}_N.dat, agreement_time_HW_N.dat):
- software: states of the deterministic network (numpy forward of virtual_chips_kws.py,
  no dropout) on the exported input;
- hardware: Iout of each BMRU cell, linearly interpolated 9.5 ms after the start of each
  of the 101 frames.
Writes states_SW_L{layer}_N.dat and states_HW_L{layer}_N.dat (101 frames x 4 cells, nA) and
alphas_L{layer}.dat. The flip rates are computed from these files in
hardware/Cadence/compute_SW_HW_agreement.ipynb.

Run from hardware/learning:
    python export_flip_states.py --cadence ../Cadence/Cadence_output --out ../Cadence/flip_states
"""
import argparse
import glob
import os
import pickle
import re

import numpy as np

from virtual_chips_kws import N_LAYERS, get_params, forward

N_CELLS = 4
N_FRAMES = 101
FRAME_S = 0.01


class _Unpickler(pickle.Unpickler):
    """Lets numpy 1.x read pickles written with numpy >= 2."""

    def find_class(self, module, name):
        return super().find_class(module.replace("numpy._core", "numpy.core"), name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports", default="exports")
    parser.add_argument("--cadence", default="../Cadence/Cadence_output")
    parser.add_argument("--out", default="../Cadence/flip_states")
    parser.add_argument("--offset_ms", type=float, default=9.5)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    grid = np.arange(N_FRAMES) * FRAME_S + args.offset_ms / 1000.0
    names = glob.glob(os.path.join(args.exports, "inference_*.pkl"))
    clips = sorted(int(re.search(r"_(\d+)\.pkl$", n).group(1)) for n in names)
    params = None
    for clip in clips:
        time_file = os.path.join(args.cadence, "agreement_time_HW_%d.dat" % clip)
        if not os.path.exists(time_file):
            continue
        with open(os.path.join(args.exports, "inference_%d.pkl" % clip), "rb") as f:
            bundle = _Unpickler(f).load()
        current = get_params(bundle["model_parameters"])
        if params is None:
            params = current
            for layer in range(N_LAYERS):
                np.savetxt(os.path.join(args.out, "alphas_L%d.dat" % (layer + 1)),
                           np.abs(params["L%d_alphas" % layer]).reshape(-1))
        elif any(not np.array_equal(params[k], current[k]) for k in params):
            raise RuntimeError("clip %d: not the same network as the other exports" % clip)
        inputs = np.asarray(bundle["inference_data"]["inputs"], dtype=np.float32)
        _, sw = forward(params, inputs[None], return_states=True)
        time = np.loadtxt(time_file).ravel()
        for layer in range(N_LAYERS):
            hw = np.stack([np.interp(grid, time, np.loadtxt(os.path.join(
                args.cadence, "Iout_cell_data%d_%d_%d.dat" % (layer + 1, cell + 1, clip))).ravel())
                for cell in range(N_CELLS)], axis=1)
            np.savetxt(os.path.join(args.out, "states_HW_L%d_%d.dat" % (layer + 1, clip)), hw, fmt="%.6g")
            np.savetxt(os.path.join(args.out, "states_SW_L%d_%d.dat" % (layer + 1, clip)), sw[layer][0], fmt="%.6g")
        print("clip %d: saved" % clip)


if __name__ == "__main__":
    main()
