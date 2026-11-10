"""Virtual chips for the binary 'yes' KWS network (hardware backbone).

A virtual chip is the trained network with one frozen draw of device errors:
every parameter is multiplied by (1 + N(0, p/3)), independently for every scalar,
and the draw is kept for the whole test set. 1x = p = 0.10 (+-10 %), 2x = p = 0.20.
Chip k uses seed k at both levels (so chip k at 2x has twice the deviations of chip k at 1x).

Test set: the 'yes' test split of create_binary_dataset (same loader as training),
sorted by file path, then cut to the same number of 'yes' and non-'yes' clips.
Accuracy: majority vote over the frames, as on chip.

The forward pass is a numpy copy of models/rnn.py + cells/cmos_sbc.py (2 layers,
no PE, skip, one FC); it is checked against the JAX model before adding any noise.

Place this file in hardware/learning/ and run it from there (it uses ./data):
    python virtual_chips_kws.py --model "d = 4" exports/inference_69.pkl \
                                --model "d = 16" models/real_audio_binary_cmos_16_seed4*.pkl
Each --model takes a name and one or more files: training checkpoints (utils.load_model)
or inference exports (they hold 'model_parameters'). The chips of all files of a model
are pooled. Writes virtual_chips_kws.md and virtual_chips_kws_per_chip.csv.
"""
import argparse
import csv
import os
import pickle

import numpy as np

N_LAYERS = 2
CELL = "cmos_sbc"
LEVELS = (0.10, 0.20)


def get_params(model_parameters):
    """Flat {name: float32 array} of every parameter of the network."""
    mp = model_parameters
    p = {
        "pre_kernel": mp["pre_proj"]["kernel"],
        "pre_bias": mp["pre_proj"]["bias"],
        "fc_kernel": mp["fcs"][0]["kernel"],
        "fc_bias": mp["fcs"][0]["bias"],
    }
    for layer in range(N_LAYERS):
        cell = mp["recurrent_layers"][layer]["cells"][CELL]
        for key in ("alphas", "beta1", "delta", "initial_state", "cand_nn_kernel",
                    "cand_nn_bias", "post_proj_nn_kernel", "post_proj_nn_bias"):
            p["L%d_%s" % (layer, key)] = cell[key]
    return {k: np.asarray(v, dtype=np.float32) for k, v in p.items()}


def forward(p, inputs, return_states=False):
    """inputs (B, T, F) -> logits (B, T, C) [and the states (B, T, d) of each layer]."""
    x = inputs @ p["pre_kernel"] + p["pre_bias"]
    batch, steps = x.shape[0], x.shape[1]
    all_states = []
    for layer in range(N_LAYERS):
        name = "L%d_" % layer
        skip = x
        cands = np.maximum(
            np.maximum(x, 0.0) @ p[name + "cand_nn_kernel"] + p[name + "cand_nn_bias"], 0.0)
        alphas = np.abs(p[name + "alphas"]).reshape(-1)
        beta1 = np.abs(p[name + "beta1"]).reshape(-1)
        beta2 = beta1 + np.abs(p[name + "delta"]).reshape(-1)
        above1 = (cands >= beta1).astype(np.float32)
        above2 = (cands >= beta2).astype(np.float32)
        hold = above1 * (1.0 - above2)
        # The scan starts from binary * alpha and multiplies by alpha at the end, as in the cell.
        init = (np.abs(p[name + "initial_state"]).reshape(-1) >= 0.5).astype(np.float32)
        state = np.repeat((init * alphas)[None, :], batch, axis=0)
        raw = np.empty_like(cands)
        for t in range(steps):
            state = hold[:, t] * state + above2[:, t]
            raw[:, t] = state
        states = np.maximum(raw * alphas, 0.0)
        all_states.append(states)
        out = np.maximum(states @ p[name + "post_proj_nn_kernel"] + p[name + "post_proj_nn_bias"], 0.0)
        x = out + skip
    logits = x @ p["fc_kernel"] + p["fc_bias"]
    return (logits, all_states) if return_states else logits


def vote(logits):
    """Majority vote over frames: logits (B, T, C) -> predicted class (B,)."""
    winners = logits.argmax(-1)
    votes = np.stack([(winners == c).sum(-1) for c in range(logits.shape[-1])], axis=-1)
    return votes.argmax(-1)


def perturb(params, sigma_rel, seed):
    """One virtual chip, always drawn from the nominal parameters."""
    rng = np.random.RandomState(seed)
    return {k: (params[k] * (1.0 + rng.normal(0.0, sigma_rel, size=params[k].shape))).astype(np.float32)
            for k in sorted(params)}


def balanced_test_set():
    from google_speech_commands import create_binary_dataset
    features, labels, paths = create_binary_dataset(
        positive_word="yes", max_positive=500, max_negative=500, split="test", return_paths=True)
    order = np.argsort(np.array(paths))   # the loader shuffles differently in every process
    features = np.asarray(features, dtype=np.float32)[order]
    labels = np.asarray(labels, dtype=np.int32)[order]
    n = min(int((labels == 1).sum()), int((labels == 0).sum()))
    keep = np.concatenate([np.flatnonzero(labels == 1)[:n], np.flatnonzero(labels == 0)[:n]])
    keep.sort()
    print("test set: %d 'yes' + %d other clips (from %d + %d)"
          % (n, n, int((labels == 1).sum()), int((labels == 0).sum())), flush=True)
    return features[keep], labels[keep]


def load_params(path, features):
    """Parameters of an export or a checkpoint, with a check of the numpy forward."""
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    if "model_parameters" in bundle:   # inference export: compare with its own recorded run
        params = get_params(bundle["model_parameters"])
        data = bundle["inference_data"]
        x, ref = np.asarray(data["inputs"], dtype=np.float32)[None], np.asarray(data["outputs"])[None]
    else:                              # training checkpoint: compare with the JAX model
        import jax.numpy as jnp
        from train_test import extract_all_model_parameters
        from utils import load_model
        model, _ = load_model(path)
        params = get_params(extract_all_model_parameters(model))
        model.eval()
        x = features
        ref = np.concatenate([
            np.asarray(model(jnp.asarray(x[i:i + 256]), model.init_state(len(x[i:i + 256])))["outputs"])
            for i in range(0, len(x), 256)])
    logits = forward(params, x)
    diff = np.abs(logits - ref).max(axis=(1, 2))
    frames = int((np.abs(logits - ref).max(-1) > 5e-3).sum())
    preds = int((vote(logits) != vote(ref)).sum())
    print("%s: max |numpy - reference logits| = %.1e; frames differing (> 5e-3): %d; clips differing: %d; "
          "predictions differing: %d" % (os.path.basename(path), diff.max(), frames, int((diff > 5e-3).sum()), preds),
          flush=True)
    if preds:
        print("  WARNING: the numpy forward changes %d predictions of this file" % preds)
    return params


def cell(a):
    return "%.1f ± %.1f (%.1f)" % (np.mean(a), np.std(a), np.percentile(a, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", action="append", required=True, metavar=("NAME", "FILE"),
                        help="model name followed by one or more .pkl files (seeds are pooled)")
    parser.add_argument("--chips", type=int, default=200)
    parser.add_argument("--out", default="virtual_chips_kws")
    args = parser.parse_args()

    features, labels = balanced_test_set()
    rows, per_chip = [], []
    for name, *files in args.model:
        nominal, accs = [], {level: [] for level in LEVELS}
        for path in files:
            params = load_params(path, features)
            nominal.append(100.0 * np.mean(vote(forward(params, features)) == labels))
            for level in LEVELS:
                for chip in range(args.chips):
                    acc = 100.0 * np.mean(vote(forward(perturb(params, level / 3.0, chip), features)) == labels)
                    accs[level].append(acc)
                    per_chip.append({"model": name, "file": os.path.basename(path), "level": level,
                                     "chip": chip, "accuracy": "%.2f" % acc})
            print("  %s nominal %.1f, 1x %.1f, 2x %.1f" % (os.path.basename(path), nominal[-1],
                  np.mean(accs[0.10][-args.chips:]), np.mean(accs[0.20][-args.chips:])), flush=True)
        rows.append("| %s | %d | %.1f | %s | %s |" % (name, len(files), np.mean(nominal),
                                                      cell(accs[0.10]), cell(accs[0.20])))

    md = ["Virtual chips, binary 'yes' KWS, balanced test set (%d clips), %d chips per network. "
          "Accuracy (%%), majority vote. Cell: mean ± std (5th percentile); chips of all seeds pooled."
          % (len(labels), args.chips), "",
          "| Model | Seeds | Nominal | 1× (±10 %) | 2× (±20 %) |", "|---|---|---|---|---|"] + rows
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    with open(args.out + "_per_chip.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_chip[0]))
        writer.writeheader()
        writer.writerows(per_chip)
    print("\n".join(md))


if __name__ == "__main__":
    main()
