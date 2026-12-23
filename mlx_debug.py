"""Step-by-step LLM internals viewer for the 'Debug LLM' tab.

Ollama is a black box: its API only returns the final generated text, never
the intermediate numbers. To show real tokenization, real embedding vectors,
and real activations layer by layer, this module bypasses Ollama entirely and
runs the model through MLX (Apple's own framework), which lets us call each
transformer layer ourselves and read out whatever we want in between.

Important distinction kept honest throughout: during a normal forward pass
the model's WEIGHTS never change (they were fixed during training). What
changes from layer to layer are the ACTIVATIONS - the numbers flowing through
the network for this particular input. Everything below reports activations,
never claims a weight changed.

Model switching: only models that already have a local MLX download appear
as choices (see AVAILABLE_MODELS / list_available_models) - the app never
downloads a multi-GB model on its own without being asked first. The deep
"worked example" attention/MLP breakdown (exactly which real numbers got
multiplied with which) is currently only verified for Qwen3's architecture;
other architectures still get fully real per-layer numbers (via a generic
hook that reads out each layer's real output without touching its own
math), just without that specific deep-dive.
"""

import math
import uuid
from pathlib import Path
from typing import Optional

import mlx.core as mx
import requests
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import get_total_parameters, load

from config import AGENT_MODEL, OLLAMA_HOST

MLX_MODEL_DIR = Path(__file__).parent / "models_mlx"
PREVIEW_N = 5
TOP_K = 8
TOP_CONTRIBUTORS = 3

# Only models listed here can ever be selected in Debug LLM, and only once a
# local MLX download for them actually exists (checked by
# list_available_models) - selecting a model never triggers an automatic
# multi-GB download.
AVAILABLE_MODELS = {
    # release_date/training_cutoff are NOT in the model's own config/weights -
    # unlike every other number in "Model architecture", these two come from
    # the publisher's own official announcement/model card, not the live
    # model, and are hardcoded here as plain documented facts (sources: Qwen's
    # own blog post qwenlm.github.io/blog/qwen3/ and Alibaba's press release
    # for the release date, since Qwen never states a training cutoff
    # anywhere; Google's official Gemma 3 model card at ai.google.dev for
    # both Gemma3 fields).
    "qwen3:4b": {
        "repo": "mlx-community/Qwen3-4B-4bit", "label": "Qwen3 4B (4-bit)",
        "release_date": "April 28-29, 2025 (official Qwen blog)",
        "training_cutoff": "not stated by Qwen (no official source gives one)",
    },
    "gemma3:4b": {
        "repo": "mlx-community/gemma-3-text-4b-it-4bit", "label": "Gemma3 4B (4-bit)",
        "release_date": "March 12, 2025 (official Google blog)",
        "training_cutoff": "August 2024 (official Google Gemma 3 model card)",
    },
}
DEFAULT_MODEL_KEY = "qwen3:4b"

_model = None
_tokenizer = None
_loaded_repo = None
_sessions: dict[str, "DebugSession"] = {}


def _snapshot_dir(repo: str) -> Path:
    return MLX_MODEL_DIR / ("models--" + repo.replace("/", "--"))


def list_available_models() -> list[dict]:
    """Only models that already have a real local MLX download - so picking
    one from the UI never kicks off a surprise multi-GB download."""
    out = []
    for key, info in AVAILABLE_MODELS.items():
        snapshots_dir = _snapshot_dir(info["repo"]) / "snapshots"
        if snapshots_dir.exists() and any(d.is_dir() for d in snapshots_dir.iterdir()):
            out.append({"key": key, "label": info["label"]})
    return out


def _resolve_mlx_model_path(repo: str) -> str:
    """Find the actual snapshot directory produced by huggingface_hub's
    snapshot_download(..., cache_dir=MLX_MODEL_DIR) so mlx_lm.load() can read
    it directly instead of re-downloading into its own default cache."""
    snapshots_dir = _snapshot_dir(repo) / "snapshots"
    if not snapshots_dir.exists():
        raise RuntimeError(
            f"MLX model not found under {snapshots_dir}. Run the download step first."
        )
    revisions = [d for d in snapshots_dir.iterdir() if d.is_dir()]
    if not revisions:
        raise RuntimeError(f"No snapshot found under {snapshots_dir}.")
    return str(revisions[0])


def unload_ollama_model(model: str = AGENT_MODEL, host: str = OLLAMA_HOST) -> None:
    """Ask Ollama to drop the model from memory immediately, so we don't end
    up with the same weights loaded twice (once in Ollama, once in MLX) on an
    8GB machine."""
    try:
        requests.post(
            f"{host}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=5,
        )
    except requests.exceptions.RequestException:
        pass  # Ollama not running is fine - nothing to unload.


def _load_model(repo: str):
    """Lazily load (and cache) the MLX model for `repo`. If a *different*
    model was previously loaded, it's dropped first - only one model's
    weights are ever kept in memory at once (important on an 8GB machine)."""
    global _model, _tokenizer, _loaded_repo
    if _model is None or _loaded_repo != repo:
        unload_ollama_model()
        _model, _tokenizer = None, None  # let the old weights be freed before loading new ones
        model_path = _resolve_mlx_model_path(repo)
        _model, _tokenizer = load(model_path, lazy=False)
        _loaded_repo = repo
    return _model, _tokenizer


def _model_family(lm) -> str:
    """Which models get the fully-verified, hand-decomposed attention/MLP
    worked example (currently just Qwen3) vs. the generic hook-based path
    that works for any architecture but skips that specific deep-dive."""
    return "qwen3" if type(lm.model).__name__ == "Qwen3Model" else "generic"


def _is_tied(lm) -> bool:
    """Whether the output projection reuses the embedding table. Some model
    classes (e.g. gemma3_text.Model) set this as an instance attribute,
    others (e.g. Qwen3's Model) only have it on .args - check both so this
    works for any architecture."""
    if hasattr(lm, "tie_word_embeddings"):
        return bool(lm.tie_word_embeddings)
    return bool(getattr(lm.args, "tie_word_embeddings", False))


class _CapturingLayer:
    """Thin pass-through wrapper placed into model.model.layers for one
    forward pass, so we can read out each layer's real input/output as a
    side effect - WITHOUT touching that layer's own (architecture-specific)
    math at all. Verified to produce bit-identical output to calling the
    un-wrapped model (0.0 max diff) - this is how per-layer numbers stay
    correct for any model family, including ones whose masking/scaling we
    haven't hand-replicated."""

    def __init__(self, inner):
        self.inner = inner
        self.last_input = None
        self.last_output = None

    def __call__(self, x, mask=None, cache=None):
        self.last_input = x
        out = self.inner(x, mask, cache)
        self.last_output = out
        return out

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _forward_capturing_layers(lm, inputs: mx.array, cache) -> tuple[list["_CapturingLayer"], mx.array]:
    """Run the (unwrapped) text model's own forward pass unmodified (so it
    picks its own correct masks/embedding-scaling internally), capturing
    each layer's real output along the way. Returns (wrapped layers, final
    normalized hidden state - the model's real return value)."""
    original_layers = list(lm.model.layers)
    wrapped = [_CapturingLayer(layer) for layer in original_layers]
    lm.model.layers = wrapped
    try:
        h_normed = lm.model(inputs, cache)
    finally:
        lm.model.layers = original_layers
    return wrapped, h_normed


def _fmt_num(n) -> str:
    """Thousands-separated display of a number, e.g. 151936 -> '151 936'."""
    return f"{n:,}".replace(",", " ")


def _ordinal(n: int) -> str:
    """1 -> '1st', 2 -> '2nd', 3 -> '3rd', 4 -> '4th', 11 -> '11th', etc."""
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _round(v, decimals: int = 4):
    """round(), but also turns an exact -0.0 result into plain 0.0. A tiny
    negative float (e.g. -0.0000003) that rounds away to nothing is
    mathematically identical to 0.0 - Python's round() just keeps the sign
    bit on zero, which reads as a confusing (and wrong-looking) '-0.0' to
    someone checking the real numbers by hand."""
    r = round(v, decimals)
    return 0.0 if r == 0 else r


def _fmt_formula_num(raw: float, rounded) -> str:
    """Display value for one number plugged into a 'formula, with our real
    numbers' substitution. Normally just the table's own rounded (4
    decimal) value - but if that rounds all the way down to 0.0 while the
    real value isn't actually zero (e.g. a weight of -0.0000208), showing
    "x 0.0 =" in a multiplication would make the worked-out result look
    wrong (0.0 times anything is 0, yet the real nonzero value clearly
    contributed) - so for just this one number in the formula text (never
    in the table cell itself, which keeps its normal 4-decimal rounding),
    show as many extra decimals as it takes to reveal a nonzero digit."""
    if rounded == 0.0 and raw != 0:
        for decimals in (6, 8, 10, 12, 15):
            r = round(raw, decimals)
            if r != 0:
                # Fixed-point, not str()'s scientific notation (e.g. "-2.1e-05")
                # - a plain decimal number is easier to read by hand.
                return f"{r:.{decimals}f}"
        return f"{raw:.15f}"
    return str(rounded)


def _formula_rounding_note(*entries) -> str:
    """Trailing sentence(s) explaining any multiplicand in a 'with our real
    numbers' substitution that _fmt_formula_num had to show with extra
    decimals - because the table above rounds it to 0.0 at the normal 4
    decimals, even though the real value isn't exactly zero. entries is a
    list of (label, raw, rounded) tuples, one per number used in that
    formula. Returns "" if none of them needed it."""
    notes = [
        f"{label} shows as 0.0 in the table above (rounded to 4 decimals) - the real value is "
        f"{_fmt_formula_num(raw, rounded)}, not exactly zero, so it's written with more decimals here "
        "to make the multiplication check out."
        for label, raw, rounded in entries
        if rounded == 0.0 and raw != 0
    ]
    return ("\n\n" + " ".join(notes)) if notes else ""


def _layer_weight_breakdown(layer) -> list[tuple[str, tuple, int]]:
    """Discover every real weight MATRIX (Linear/QuantizedLinear - identified
    generically by having a 2D .weight, which excludes RMSNorm's 1D weight
    and RoPE's none) directly under one layer's attention and MLP blocks.
    Generic across architectures - not hardcoded to Qwen3's specific
    projection names, so it works for any mlx_lm decoder layer."""
    rows = []
    for block in (layer.self_attn, layer.mlp):
        for name, child in block.children().items():
            w = getattr(child, "weight", None)
            if w is not None and w.ndim == 2:
                shape = _dequantize_linear(child).shape if hasattr(child, "bits") else w.shape
                rows.append((name, tuple(shape), shape[0] * shape[1]))
    return rows


def _layer_norm_weight_breakdown(layer) -> list[tuple[str, int]]:
    """Discover every real weight VECTOR (RMSNorm's 1D weight - the small
    normalization tables shown in steps 1a/1h/1i: input_layernorm,
    post_attention_layernorm, q_norm, k_norm) directly under one layer and
    its attention block. Same generic approach as _layer_weight_breakdown,
    just for ndim == 1 instead of ndim == 2."""
    rows = []
    for name, child in layer.children().items():
        w = getattr(child, "weight", None)
        if w is not None and w.ndim == 1:
            rows.append((name, w.shape[0]))
    for name, child in layer.self_attn.children().items():
        w = getattr(child, "weight", None)
        if w is not None and w.ndim == 1:
            rows.append((f"self_attn.{name}", w.shape[0]))
    return rows


def _matrix_preview_table(
    matrix: mx.array,
    preview_n: int = PREVIEW_N,
    highlight_first_cell: bool = False,
    decimals: int = 4,
    row_sums: Optional[mx.array] = None,
    sum_decimals: int = 4,
) -> dict:
    """Build a real matrix-shaped preview table for a WEIGHT matrix - unlike
    the token tables, this is NOT indexed by token: a layer's weights are
    the exact same numbers no matter which token is being processed, so
    rows/columns here are just numbered internal units, not tokens. Only
    column 0 ("row #") is a label - every other column is a real value, so
    (like _vector_preview_table) this only has 1 label column, not 2.
    decimals defaults to 4 (same as every other weight preview), but callers
    showing tiny per-term products (which would otherwise round to 0.0000)
    can raise it to match whatever precision the worked-example table right
    below uses for the exact same numbers. row_sums (one real number per
    FULL row, not just the previewed columns) adds a trailing "sum" column -
    for a per-token terms matrix (not a real weight matrix), this lets the
    reader see each row's total (e.g. the real result of a dot product)
    right next to its own un-added terms, without a separate table below."""
    rows_total, cols_total = matrix.shape
    headers = ["row #"]
    headers += [f"col {_fmt_num(i)}" for i in range(preview_n)]
    headers.append("...")
    headers += [f"col {_fmt_num(cols_total - preview_n + i)}" for i in range(preview_n)]
    if row_sums is not None:
        headers.append("sum")

    def preview_row(r):
        first_vals = [_round(v, decimals) for v in matrix[r, :preview_n].tolist()]
        last_vals = [_round(v, decimals) for v in matrix[r, -preview_n:].tolist()]
        row = [_fmt_num(r)] + first_vals + ["..."] + last_vals
        if row_sums is not None:
            row.append(_round(row_sums[r].item(), sum_decimals))
        return row

    rows = [preview_row(r) for r in range(preview_n)]
    rows.append(["..."] * len(headers))
    for r in range(rows_total - preview_n, rows_total):
        rows.append(preview_row(r))

    result = {"headers": headers, "rows": rows, "label_cols": 1}
    if highlight_first_cell:
        result["highlight_cells"] = [[0, 1]]  # row 0, "col 0" - matrix[0, 0]
        if row_sums is not None:
            # Also mark row 0's real "sum" cell - the un-added term above
            # and the finished total it's part of, highlighted together.
            result["highlight_cells"].append([0, len(headers) - 1])
    return result


def _proj_terms_breakdown(tok: str, x_row: mx.array, proj_dequant: mx.array, proj_name: str, output_label: str) -> dict:
    """Build the 'activations after <proj_name>, before summing each row'
    breakdown (the real un-added terms matrix, with a trailing per-row "sum"
    column, plus one highlighted worked-example line) for ONE token only -
    shared between q_proj and k_proj (same shape of work, different weight
    matrix and output name)."""
    hidden_size = x_row.shape[0]
    hs = _fmt_num(hidden_size)
    terms_full = proj_dequant.astype(mx.float32) * x_row[None, :]
    row_sums_full = terms_full.sum(axis=-1)
    mx.eval(terms_full, row_sums_full)

    x0 = _round(x_row[0].item(), 4)
    w00 = _round(proj_dequant[0, 0].item(), 4)
    term00 = _round(terms_full[0, 0].item(), 6)
    sum0 = _round(row_sums_full[0].item(), 4)

    return {
        "title": f"Activations after {proj_name}, before summing each row - ONE token only (token \"{tok}\", real values, shape {list(terms_full.shape)})",
        "table": _matrix_preview_table(
            terms_full, highlight_first_cell=True, decimals=6,
            row_sums=row_sums_full, sum_decimals=4,
        ),
        "note": (
            f"This whole table is for ONE token only - here, token \"{tok}\". Where these numbers "
            f"come from: its {hs} normalized activations (from the normalization table, previous "
            f"step) were multiplied column-by-column against {proj_name}'s weights - and that SAME "
            f"set of {hs} activations gets reused for every row of {proj_name}, each row just "
            f"multiplying them by its own different {hs} weights. These numbers are real per-TOKEN "
            f"activations (they change for every token), not fixed weights - unlike the {proj_name} "
            "weight matrix shown below. Every OTHER token in the prompt goes through this exact "
            f"same multiply-and-sum, one token at a time, with its own {hs} activations - just not "
            "shown here, to keep this table readable."
        ),
        "note_parts": [
            {"text": f"Worked example for the highlighted cell (row 0, col 0): normalized[0] ("},
            {"text": str(x0), "highlight": True},
            {"text": f") x {proj_name} weight[row 0][col 0] ("},
            {"text": str(w00), "highlight": True},
            {"text": ") = "},
            {"text": str(term00), "highlight": True},
            {"text": f" - just one of row 0's {hs} terms; all {hs} of them added together give "
                      "the \"sum\" column's "},
            {"text": str(sum0), "highlight": True},
            {"text": f", which is exactly {output_label}[0] in the \"after {proj_name}\" table above. "
                      f"Row 1's sum would give {output_label}[1], and so on."},
        ],
    }


def _head_norm_breakdown(
    tok: str, col: int, head_dim: int, raw_row: mx.array, rms_val: float,
    norm_weight: mx.array, normed_row: mx.array, label: str, num_heads: int,
    norm_a_label: str,
) -> tuple[dict, dict]:
    """Build the worked-example breakdown + 'where RMS came from' extra table
    for q_norm/k_norm applied to ONE head (head_dim numbers) of ONE token -
    same shape of work as the input_layernorm RMSNorm breakdown (this same
    layer's own "a" step, norm_a_label), just on a head-sized slice instead
    of the full hidden size. Shared between q_norm and k_norm (same math,
    different weight vector and head count)."""
    v_raw = raw_row[col].item()
    v = _round(v_raw, 4)
    rms_v_raw = rms_val
    rms_v = _round(rms_v_raw, 4)
    w_raw = norm_weight[col].item()
    w = _round(w_raw, 4)
    x = _round(normed_row[col].item(), 4)
    breakdown = {
        "title": f"Worked example: head0_{label}[i] / RMS x weight[i] = normalized_{label}[i]",
        "table": {
            "headers": ["token", "column", f"head0_{label}[i]", "RMS (head 0 only)", f"weight[i] ({label}_norm, shared)", "= normalized[i]"],
            "rows": [[tok, _fmt_num(col), v, rms_v, w, x]],
            "highlight_cells": [[0, 2], [0, 3], [0, 4], [0, 5]],
        },
        "note_parts": [
            {
                "text": (
                    f"Same recipe as {norm_a_label}, just on {_fmt_num(head_dim)} numbers (one head) instead of "
                    f"the whole token - RMS here comes from ONLY this head's {_fmt_num(head_dim)} numbers, and "
                    f"weight[i] is the SAME one shared row used by all {_fmt_num(num_heads)} {label} heads.\n\n"
                    "How this one number came out - general formula, then with our real numbers:\n\n"
                    f"normalized_{label}[i] = head0_{label}[i] / RMS x weight[i]\n\n"
                    f"normalized_{label}[i] = {_fmt_formula_num(v_raw, v)} / {_fmt_formula_num(rms_v_raw, rms_v)} "
                    f"x {_fmt_formula_num(w_raw, w)} = "
                ),
            },
            {"text": f"{x}", "highlight": True},
            {"text": _formula_rounding_note(
                (f"head0_{label}[i]", v_raw, v), ("RMS", rms_v_raw, rms_v), ("weight[i]", w_raw, w),
            )},
        ],
    }

    preview_n = min(PREVIEW_N, 5)
    sq = raw_row.astype(mx.float32) ** 2
    mx.eval(sq)
    sq_rows = [
        [tok, _fmt_num(i), _round(raw_row[i].item(), 4), _round(sq[i].item(), 6)]
        for i in range(preview_n)
    ]
    sq_rows.append([tok, f"... ({_fmt_num(head_dim - preview_n)} more terms)", "", ""])
    sum_sq = _round(sq.sum().item(), 4)
    mean_sq = _round(sum_sq / head_dim, 6)
    sq_rows.append([tok, f"sum of all {_fmt_num(head_dim)} squares", "", sum_sq])
    sq_rows.append([tok, f"mean = sum / {_fmt_num(head_dim)}", "", mean_sq])
    sq_rows.append([tok, "RMS = sqrt(mean)", "", rms_v])
    extra = {
        "title": f"Where RMS = {rms_v} came from (token \"{tok}\", head 0 only)",
        "table": {
            "headers": ["token", "position / step", f"head0_{label}[i]", f"head0_{label}[i]^2"],
            "rows": sq_rows,
            "highlight_cells": [[len(sq_rows) - 1, 3]],
        },
        "note": f"Same RMS (Root Mean Square) recipe as {norm_a_label}, but computed from only this head's {_fmt_num(head_dim)} numbers, not the full token.",
    }
    return breakdown, extra


def _head_rope_breakdown(
    tok: str, position: int, head_dim: int, pre_row: mx.array, post_row: mx.array,
    base: float, label: str, num_heads: int,
) -> tuple[dict, dict]:
    """Build the worked-example breakdown + 'where the angle came from' extra
    table for RoPE applied to ONE pair of numbers (position 0 and position
    head_dim/2) of ONE head, for ONE token. RoPE uses no learned weight table
    at all - just the token's position and a fixed formula - so unlike every
    other breakdown here there's no weight_preview to go with this one."""
    half = head_dim // 2
    i = 0
    x1 = _round(pre_row[i].item(), 4)
    x2 = _round(pre_row[i + half].item(), 4)
    freq = base ** (-(2 * i) / head_dim)
    angle = position * freq
    cos_v = _round(math.cos(angle), 4)
    sin_v = _round(math.sin(angle), 4)
    new1 = _round(post_row[i].item(), 4)
    new2 = _round(post_row[i + half].item(), 4)
    breakdown = {
        "title": f"Worked example: RoPE rotates position {i} and position {i + half} together (token \"{tok}\", head 0)",
        "table": {
            "headers": [
                "token", "position in sentence", f"pre RoPE {label}[{i}]", f"pre RoPE {label}[{i + half}]",
                "angle = position x freq (radians)", "cos(angle)", "sin(angle)",
                f"= post RoPE {label}[{i}]", f"= post RoPE {label}[{i + half}]",
            ],
            "rows": [[tok, _fmt_num(position), x1, x2, _round(angle, 4), cos_v, sin_v, new1, new2]],
            "highlight_cells": [[0, 7], [0, 8]],
            "label_cols": 1,
        },
        "note": (
            f"RoPE uses NO learned weight table at all - only this token's position ({_fmt_num(position)}) "
            f"and a fixed formula. It rotates numbers in PAIRS: position {i} always pairs with position "
            f"{i + half} (exactly half of this head's {_fmt_num(head_dim)} numbers apart) - this head's "
            f"{_fmt_num(head_dim)} numbers are split into two equal halves (0-{half - 1} and "
            f"{half}-{head_dim - 1}), and position i in the first half always pairs with position i+{half} "
            f"in the second half. That pairing is just this implementation's convention (\"rotate-half\"), "
            f"not something computed."
        ),
        "note_parts": [
            {"text": "Formula: "},
            {
                "text": (
                    f"post RoPE {label}[{i}] = pre RoPE {label}[{i}] x cos(angle) - pre RoPE {label}[{i + half}] x sin(angle), and "
                    f"post RoPE {label}[{i + half}] = pre RoPE {label}[{i}] x sin(angle) + pre RoPE {label}[{i + half}] x cos(angle)"
                ),
                "highlight": "orange",
            },
            {"text": "\nWith our numbers: "},
            {
                "text": (
                    f"post RoPE {label}[{i}] = {x1} x {cos_v} - {x2} x {sin_v} = {new1}, and "
                    f"post RoPE {label}[{i + half}] = {x1} x {sin_v} + {x2} x {cos_v} = {new2}"
                ),
                "highlight": "orange",
            },
        ],
    }
    base_s = _fmt_num(int(base))
    head_dim_s = _fmt_num(head_dim)
    general_formula = "General formula: freq = base^(-(2xi)/head_dim)."
    our_numbers = (
        f"With our numbers (i={i}, head_dim={head_dim_s}): "
        f"freq = {base_s}^(-(2x{i})/{head_dim_s}) = {base_s}^0."
    )
    zero_power_fact = "ANY number to the power 0 equals 1 - that's why freq came out to exactly 1 here."
    extra = {
        "title": f"Where angle = {_round(angle, 4)} came from (token \"{tok}\", pair {i}/{i + half})",
        "table": {
            "headers": ["token", "step", "value"],
            "rows": [
                [tok, "position in sentence (0 = first token)", _fmt_num(position)],
                [tok, f"frequency for this pair = base^(-2x{i}/{_fmt_num(head_dim)})", _round(freq, 8)],
                [tok, "angle = position x frequency (radians)", _round(angle, 4)],
            ],
            "highlight_cells": [[2, 2]],
        },
        "note_parts": [
            {"text": f"i = {i}", "highlight": "orange"},
            {"text": f" is this pair's index (0 to {half - 1} - there are {_fmt_num(half)} pairs in "
                      "this head; we always track pair i=0). "},
            {"text": f"base = {base_s}", "highlight": "orange"},
            {"text": " (the model config calls it rope_theta) is one fixed number - same for every "
                      "layer, every token, every head, never learned or computed.\n"},
            {"text": f"{general_formula} {our_numbers}", "highlight": "orange"},
            {"text": "\n"},
            {"text": zero_power_fact, "highlight": "orange"},
            {"text": " Nothing to do with base's size. For a LATER pair (bigger i), the exponent "
                      "becomes a negative fraction instead of 0, so freq shrinks toward 0. That's the "
                      "whole pattern: pairs near the start of the head (like this one) rotate FAST as "
                      "position grows; pairs near the end rotate almost not at all - that spread of "
                      "speeds is how the model can tell both nearby and far-apart positions apart."},
        ],
    }
    return breakdown, extra


def _vector_preview_table(vector: mx.array, label: str, preview_n: int = PREVIEW_N) -> dict:
    """Build a one-row preview table for a 1D weight VECTOR (e.g. an
    RMSNorm's weight) - same first-N/last-N style as _matrix_preview_table,
    but for something that is a single row, not a 2D matrix. Only ONE column
    (the row label itself) is a label - "pos 0" and onward are real values,
    so the table only has 1 label column (unlike token tables, which have 2:
    "token" + "id")."""
    total = vector.shape[0]
    headers = [label]
    headers += [f"pos {_fmt_num(i)}" for i in range(preview_n)]
    headers.append("...")
    headers += [f"pos {_fmt_num(total - preview_n + i)}" for i in range(preview_n)]
    first_vals = [_round(v, 4) for v in vector[:preview_n].tolist()]
    last_vals = [_round(v, 4) for v in vector[-preview_n:].tolist()]
    row = [label] + first_vals + ["..."] + last_vals
    return {
        "headers": headers,
        "rows": [row],
        "label_cols": 1,
        "highlight_cells": [[0, 1]],  # row 0, "pos 0" - the one value every worked example below also uses
    }


def _token_weights_table(
    token_ids: list[int],
    tokenizer,
    tensor: mx.array,
    preview_n: int = PREVIEW_N,
    highlight_first_row: Optional[int] = None,
    highlight_last_row: Optional[int] = None,
    extra_col: Optional[int] = None,
    highlight_extra_col: bool = False,
) -> dict:
    """Build a real matrix-shaped table: one row per token (with its id),
    one column per value in that token's vector - the first few and last
    few, out of however many there really are, with a '...' column marking
    the ones skipped in between. highlight_first_row (the one example token
    every worked example on this step also uses) gets its single "value 0"
    cell marked - just that one value, not the whole row, and only ever
    value 0 (the column every worked example below also uses), never the
    last column too, so there's only ever ONE marked cell on the whole
    table. highlight_last_row is accepted for backwards compatibility but no
    longer marks anything separately - pass the same row in both. extra_col
    pins one or more extra middle columns into the preview (e.g. RoPE's
    pair-partner column 64 for a 128-wide head, or several real tracked
    columns a later step's worked example uses), so a column that would
    otherwise be hidden behind "..." is directly visible/checkable in this
    table. Pass either a single column index or a list of them.
    highlight_extra_col additionally marks the FIRST pinned column's cell
    too - only where that pinned column is itself the step's own result
    (RoPE), not where it's just there for a later step to cross-check
    against (q_norm/k_norm)."""
    hidden_size = tensor.shape[-1]
    tokens_str = tokenizer.convert_ids_to_tokens(token_ids)
    extra_cols = (
        [] if extra_col is None
        else list(extra_col) if isinstance(extra_col, (list, tuple))
        else [extra_col]
    )

    headers = ["token", "id"]
    headers += [f"value {_fmt_num(i)}" for i in range(preview_n)]
    headers += [f"value {_fmt_num(c)}" for c in extra_cols]
    headers.append("...")
    headers += [f"value {_fmt_num(hidden_size - preview_n + i)}" for i in range(preview_n)]

    rows = []
    for pos, (tok, tid) in enumerate(zip(tokens_str, token_ids)):
        first_vals = [_round(v, 4) for v in tensor[0, pos, :preview_n].tolist()]
        last_vals = [_round(v, 4) for v in tensor[0, pos, -preview_n:].tolist()]
        row = [repr(tok)[1:-1], _fmt_num(tid)] + first_vals
        row += [_round(tensor[0, pos, c].item(), 4) for c in extra_cols]
        row += ["..."] + last_vals
        rows.append(row)

    first_value_col = 2  # right after the "token" and "id" columns - this is "value 0"
    highlight_cells = []
    if highlight_first_row is not None:
        highlight_cells.append([highlight_first_row, first_value_col])
        if extra_cols and highlight_extra_col:
            extra_value_col = 2 + preview_n  # "value 0".."value {preview_n-1}", then the first pinned extra col
            highlight_cells.append([highlight_first_row, extra_value_col])

    return {"headers": headers, "rows": rows, "highlight_cells": highlight_cells}


def _dequantize_linear(layer) -> mx.array:
    """Turn a 4-bit QuantizedLinear's packed weight back into real float
    numbers, so we can show genuine 'what got multiplied with what' numbers
    instead of raw packed bytes. Verified separately to reproduce the
    layer's real output (within ~0.5% - the small gap is the quantization
    rounding itself, already baked into the model on disk)."""
    return mx.dequantize(layer.weight, layer.scales, layer.biases, group_size=layer.group_size, bits=layer.bits)


def _dequantize_row(layer, row_id: int) -> mx.array:
    """Dequantize just ONE row of a (possibly huge) quantized weight matrix -
    e.g. one vocabulary row of the embedding table - instead of materializing
    the whole multi-GB matrix. Verified separately to reproduce the real
    value bit-for-bit (slicing the packed row before dequantizing is valid
    because quantization groups are per-row)."""
    w = layer.weight[row_id:row_id + 1]
    s = layer.scales[row_id:row_id + 1]
    b = layer.biases[row_id:row_id + 1]
    row = mx.dequantize(w, s, b, group_size=layer.group_size, bits=layer.bits)
    return row[0]


def _top_contributors(values: mx.array, weights: mx.array, k: int = TOP_CONTRIBUTORS):
    """values and weights are both 1D vectors of the same length. Returns
    the k (index, value, weight, contribution) tuples with the largest
    |contribution|, the total number of terms, and the real sum of ALL
    contributions (which is the actual output number, not an estimate)."""
    contrib = values * weights
    n = contrib.shape[0]
    order = mx.argsort(-mx.abs(contrib))[:k]
    mx.eval(order)
    total = _round(contrib.sum().item(), 4)
    picks = [
        (i, _round(values[i].item(), 4), _round(weights[i].item(), 4), _round(contrib[i].item(), 4))
        for i in order.tolist()
    ]
    return picks, n, total


def _softmax_top_k(logits: mx.array, tokenizer, k: int = TOP_K) -> list[dict]:
    probs = mx.softmax(logits.astype(mx.float32))
    mx.eval(probs)
    probs_list = probs.tolist()
    top_ids = sorted(range(len(probs_list)), key=lambda i: -probs_list[i])[:k]
    tokens = tokenizer.convert_ids_to_tokens(top_ids)
    return [
        {"token": tok, "id": tid, "probability": probs_list[tid]}
        for tok, tid in zip(tokens, top_ids)
    ]


class DebugSession:
    """Holds one debugging run: the growing token sequence, the real MLX KV
    cache (so we don't recompute the whole prompt for every new token), and a
    small queue of UI-ready step dicts waiting to be handed out one at a
    time via next_step()."""

    def __init__(
        self,
        prompt: str,
        max_new_tokens: int = 300,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        model_key: Optional[str] = None,
        system_prompt: Optional[str] = None,
        rag_context: Optional[str] = None,
    ):
        self.model_key = model_key if model_key in AVAILABLE_MODELS else DEFAULT_MODEL_KEY
        self.model_repo = AVAILABLE_MODELS[self.model_key]["repo"]
        self.model, self.tokenizer = _load_model(self.model_repo)
        # Some mlx_lm wrapper classes (multimodal Gemma3, for example) nest the
        # real text transformer under .language_model instead of being it
        # directly - this finds the real one so the rest of the code stays
        # generic across architectures.
        self.lm = getattr(self.model, "language_model", self.model)
        self.family = _model_family(self.lm)
        # Wrap the raw prompt in the model's real chat template (the same special
        # tokens Ollama's /api/chat applies behind the scenes) - without this the
        # model just sees plain text and treats it as something to continue (e.g.
        # a list of FAQ-style questions) instead of a question to answer.
        # enable_thinking=False skips Qwen3's long <think>...</think> reasoning
        # preamble, so the token budget above is spent on the real answer instead.
        chat_messages = []
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})
        if rag_context:
            chat_messages.append({
                "role": "system",
                "content": (
                    "Use the following excerpts from the user's documents to help answer, "
                    "if they're relevant. Ignore them if they aren't.\n\n" + rag_context
                ),
            })
        chat_messages.append({"role": "user", "content": prompt})
        self.input_ids = self.tokenizer.apply_chat_template(
            chat_messages, add_generation_prompt=True, enable_thinking=False
        )
        self.all_ids = list(self.input_ids)
        self.cache = make_prompt_cache(self.model)
        self.next_forward_ids = list(self.input_ids)
        self.max_new_tokens = max_new_tokens
        # Shown for reference only (see arch_step) - debug mode always picks
        # the highest-probability token (greedy), it doesn't actually sample
        # with these, so changing them here wouldn't change the real numbers.
        self.temperature = temperature
        self.seed = seed
        self.generated_count = 0
        self.done = False
        # Where the user's actual words start/end inside input_ids - everything
        # outside that span is chat-template plumbing (<|im_start|>, role names,
        # etc.), not something the user typed, so examples should point here.
        self.prompt_first_idx, self.prompt_last_idx = self._find_prompt_span(prompt)
        # The ONE token every worked example (and every highlighted cell/row)
        # points at - the 3rd real prompt token, since the 1st can never show
        # real attention mixing under the causal mask (nothing precedes it).
        # Falls back to the last real prompt token for prompts under 3 tokens.
        self.example_row = min(self.prompt_first_idx + 2, self.prompt_last_idx)
        self._queue = self._initial_steps()

    def _find_prompt_span(self, prompt: str) -> tuple[int, int]:
        try:
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        except TypeError:
            prompt_ids = self.tokenizer.encode(prompt)
        ids = self.input_ids
        n = len(prompt_ids)
        if n == 0:
            return 0, len(ids) - 1
        start = None
        for s in range(len(ids) - n + 1):
            if ids[s:s + n] == prompt_ids:
                start = s
                break
        if start is None:
            return 0, len(ids) - 1  # fallback: couldn't match, highlight the whole thing
        end = start + n - 1
        # A lone "." or "?" isn't a meaningful worked example on its own -
        # point at the last real word instead when that's what the prompt ends with.
        if end > start:
            last_tok = self.tokenizer.convert_ids_to_tokens([ids[end]])[0].lstrip("Ġ▁")
            if last_tok in (".", "?"):
                end -= 1
        return start, end

    def _initial_steps(self) -> list[dict]:
        ids = self.input_ids
        tokens_str = self.tokenizer.convert_ids_to_tokens(ids)
        args = self.lm.args

        quant_layer = self.lm.model.layers[0].mlp.down_proj
        total_params = get_total_parameters(self.lm)
        temperature_display = self.temperature if self.temperature is not None else "0 (greedy / deterministic)"
        seed_display = self.seed if self.seed is not None else "not used (deterministic)"

        # Real breakdown of where the "Total parameters" number above comes
        # from: every weight matrix AND every small norm vector in one layer
        # (every fixed-parameter table shown anywhere in the per-layer steps
        # - 1a/1h/1i's included), times the number of layers, plus the
        # embedding table, plus the one real remainder (the single final
        # model.norm vector, which lives outside any layer).
        layer_matrices = _layer_weight_breakdown(self.lm.model.layers[0])
        layer_norm_vectors = _layer_norm_weight_breakdown(self.lm.model.layers[0])
        param_rows = [[name, f"{shape[0]} x {shape[1]}", _fmt_num(count)] for name, shape, count in layer_matrices]
        param_rows += [[name, f"{_fmt_num(count)} (1D vector, shown in 1a/1h/1i)", _fmt_num(count)] for name, count in layer_norm_vectors]
        layer_total = sum(count for _, _, count in layer_matrices) + sum(count for _, count in layer_norm_vectors)
        param_rows.append(["= total for 1 layer", "", _fmt_num(layer_total)])
        all_layers_total = layer_total * args.num_hidden_layers
        param_rows.append([f"x {args.num_hidden_layers} layers", "", _fmt_num(all_layers_total)])
        embed_total = args.vocab_size * args.hidden_size
        param_rows.append([f"+ embedding table ({_fmt_num(args.vocab_size)} x {_fmt_num(args.hidden_size)})", "", _fmt_num(embed_total)])
        extra_total = embed_total
        if not _is_tied(self.lm) and hasattr(self.lm, "lm_head"):
            # Untied models (e.g. this Gemma3 build) keep a SEPARATE output
            # matrix instead of reusing the embedding table - without this
            # row the leftover would wrongly look like "tiny" norm weights.
            lm_head_shape = _dequantize_linear(self.lm.lm_head).shape
            lm_head_total = lm_head_shape[0] * lm_head_shape[1]
            param_rows.append([f"+ lm_head output table ({_fmt_num(lm_head_shape[0])} x {_fmt_num(lm_head_shape[1])}, untied)", "", _fmt_num(lm_head_total)])
            extra_total += lm_head_total
        remainder = total_params - all_layers_total - extra_total
        param_rows.append(["+ final model.norm vector (outside any layer)", "", _fmt_num(remainder)])
        param_rows.append(["= Total parameters", "", _fmt_num(total_params)])

        params_breakdown = {
            "title": "Worked example: where \"Total parameters\" comes from",
            "table": {
                "headers": ["Weight matrix (in 1 layer)", "shape (rows x cols)", "count"],
                "rows": param_rows,
            },
            "note": "Count = rows x cols for each matrix. Add up every matrix in 1 layer, multiply by the number of layers, then add the embedding table and the small remainder - that real sum is the Total parameters number above.",
        }

        quant_weight_shape = quant_layer.weight.shape
        quant_scales_shape = quant_layer.scales.shape
        quant_real_cols = quant_scales_shape[1] * quant_layer.group_size
        quant_packed_sample = quant_layer.weight[0, 0].item()
        quant_indices_sample = [(quant_packed_sample >> (4 * i)) & 0xF for i in range(8)]
        quant_scale_sample = _round(quant_layer.scales[0, 0].item(), 6)
        quant_bias_sample = _round(quant_layer.biases[0, 0].item(), 6)
        quant_real_sample = [_round(idx * quant_scale_sample + quant_bias_sample, 6) for idx in quant_indices_sample]
        quant_breakdown = {
            "title": "Where \"4-bit (group size 64)\" comes from (down_proj, layer 0)",
            "table": {
                "headers": ["4-bit index (0-15)", "scale", "bias", "real value = index x scale + bias"],
                "rows": [
                    [idx, quant_scale_sample, quant_bias_sample, val]
                    for idx, val in zip(quant_indices_sample, quant_real_sample)
                ],
                "highlight_cells": [[0, 3]],
            },
            "note_parts": [
                {"text": "How a quantized weight becomes a real number", "highlight": "blue"},
                {"text": "\n"},
                {"text": "General formula: real value = 4-bit index (0-15) x scale + bias", "highlight": "orange"},
                {"text": "\n"},
                {
                    "text": (
                        f"With our numbers (first 8 weights of row 0, all sharing the same scale "
                        f"{quant_scale_sample} and bias {quant_bias_sample} because they're in the "
                        f"same group of {quant_layer.group_size}): index {quant_indices_sample[0]} x "
                        f"{quant_scale_sample} + {quant_bias_sample} = "
                    ),
                    "highlight": "orange",
                },
                {"text": str(quant_real_sample[0]), "highlight": True},
                {
                    "text": (
                        f"\n\nThis down_proj weight matrix has {_fmt_num(quant_real_cols)} real columns per "
                        f"row, but on disk it's packed as only {_fmt_num(quant_weight_shape[1])} uint32 "
                        f"numbers per row (8 x 4-bit indices packed into each uint32: "
                        f"{_fmt_num(quant_weight_shape[1])} x 8 = {_fmt_num(quant_weight_shape[1] * 8)}). "
                        f"Only {_fmt_num(quant_scales_shape[1])} scale/bias pairs are stored per row - one "
                        f"per group of {quant_layer.group_size} ({_fmt_num(quant_real_cols)} / "
                        f"{quant_layer.group_size} = {_fmt_num(quant_scales_shape[1])}). The real float "
                        "weights shown throughout this whole walkthrough are never stored anywhere - they "
                        "get computed (dequantized) from these compact indices + scale/bias pairs only "
                        "when that layer actually runs."
                    ),
                    "highlight": "blue",
                },
            ],
        }

        bf16_row0 = mx.dequantize(
            quant_layer.weight[0:1], quant_layer.scales[0:1], quant_layer.biases[0:1],
            group_size=quant_layer.group_size, bits=quant_layer.bits,
        )[0]
        mx.eval(bf16_row0)
        bf16_vals = bf16_row0[:256].tolist()
        bf16_diff, bf16_i, bf16_j = max(
            (
                (
                    abs((mx.array(bf16_vals[i], dtype=mx.bfloat16) + mx.array(bf16_vals[j], dtype=mx.bfloat16)).item()
                        - (bf16_vals[i] + bf16_vals[j])),
                    i, j,
                )
                for i in range(len(bf16_vals)) for j in range(i + 1, len(bf16_vals))
            ),
            key=lambda t: t[0],
        )
        bf16_a, bf16_b = bf16_vals[bf16_i], bf16_vals[bf16_j]
        bf16_exact_sum = _round(bf16_a + bf16_b, 6)
        bf16_real_sum = _round((mx.array(bf16_a, dtype=mx.bfloat16) + mx.array(bf16_b, dtype=mx.bfloat16)).item(), 6)
        bf16_breakdown = {
            "title": "Why manual math won't always match the model (bfloat16)",
            "table": {
                "headers": ["number a", "number b", "exact sum (normal math)", "real bfloat16 sum (what the model actually uses)"],
                "rows": [[bf16_a, bf16_b, bf16_exact_sum, bf16_real_sum]],
                "highlight_cells": [[0, 3]],
            },
            "note_parts": [
                {
                    "text": (
                        f"These two real numbers (positions {_fmt_num(bf16_i)} and {_fmt_num(bf16_j)} of "
                        "down_proj's row 0, same row shown above) add up to "
                        f"{bf16_exact_sum} with normal decimal math - but bfloat16 only has a limited, "
                        "fixed list of representable values, so the model has to round that exact sum "
                        f"to the nearest one it actually has: {bf16_real_sum}."
                    ),
                    "highlight": "orange",
                },
                {
                    "text": (
                        "\n\nThis is why, anywhere in this whole walkthrough, manually adding or "
                        "multiplying two numbers shown on screen can land slightly off from a third "
                        "number also shown on screen (e.g. \"input value + attention adds\" vs. "
                        "\"a\"): both displayed numbers are already real bfloat16 values, but the "
                        "model's own addition/multiplication of them ALSO rounds to the nearest "
                        "bfloat16 value - a separate rounding step from the one used just to "
                        "display 4 decimal places. It only applies to decimal numbers like these - "
                        "whole-number things like token ids or the 4-bit index (0-15) are stored as "
                        "exact integers and never suffer this."
                    ),
                    "highlight": "blue",
                },
            ],
        }

        arch_step = {
            "phase": "architecture",
            "title": "Model architecture",
            "table": {
                "headers": ["Parameter", "Value"],
                "rows": [
                    ["Model", self.model_repo],
                    ["Release date", AVAILABLE_MODELS[self.model_key]["release_date"]],
                    ["Training data cutoff", AVAILABLE_MODELS[self.model_key]["training_cutoff"]],
                    ["Total parameters", _fmt_num(total_params)],
                    ["Quantization", f"{quant_layer.bits}-bit (group size {quant_layer.group_size})"],
                    ["Decimal number format (scale/bias + all activations)", str(quant_layer.scales.dtype)],
                    ["Number of layers", _fmt_num(args.num_hidden_layers)],
                    ["Embedding size (hidden_size)", _fmt_num(args.hidden_size)],
                    ["Vocabulary size (vocab_size)", _fmt_num(args.vocab_size)],
                    ["Attention heads", _fmt_num(args.num_attention_heads)],
                    ["Key/value heads", _fmt_num(args.num_key_value_heads)],
                    ["MLP layer size (intermediate_size)", _fmt_num(args.intermediate_size)],
                    ["Temperature (this run)", temperature_display],
                    ["Seed (this run)", seed_display],
                ],
            },
            "explanation": (
                "The model's real matrix sizes and parameter count, read directly from its config. "
                "Debug mode always picks the highest-probability token (greedy) regardless of "
                "temperature/seed - those two are shown for reference since they apply in the "
                "normal Chat tab.\n"
                "Release date and training data cutoff are the two exceptions here: they're NOT "
                "read from the model's config/weights (nothing in there states them) - they're "
                "hardcoded from the publisher's own official announcement/model card."
            ),
            "breakdown": params_breakdown,
            "breakdowns_extra": [quant_breakdown, bf16_breakdown],
        }

        tokenize_step = {
            "phase": "tokenize",
            "title": "Tokenization",
            "table": {
                "headers": ["#", "token", "id"],
                "rows": [[i, repr(t)[1:-1], _fmt_num(tid)] for i, (t, tid) in enumerate(zip(tokens_str, ids))],
                "highlight_row_first": self.example_row,
                "highlight_row_last": self.example_row,
            },
            "explanation": (
                f"Your text became {_fmt_num(len(ids))} tokens. Rows outside yellow are chat-template "
                "plumbing the app adds automatically, not something you typed.\n"
                "Yellow row = the one example token every worked example later uses."
            ),
        }

        return [arch_step, tokenize_step]

    def next_step(self) -> Optional[dict]:
        if self._queue:
            return self._queue.pop(0)
        if self.done:
            return None
        self._queue = self._compute_next_token_steps()
        return self._queue.pop(0) if self._queue else None

    def _compute_next_token_steps(self) -> list[dict]:
        step_num = self.generated_count + 1
        if self.family == "qwen3":
            steps = self._compute_next_token_steps_qwen3()
        else:
            steps = self._compute_next_token_steps_generic()
        prefix = f"Selecting {_ordinal(step_num)} token: "
        for step in steps:
            if "title" in step:
                step["title"] = prefix + step["title"]
        return steps

    def _softmax_and_sample_steps(self, h_normed: mx.array) -> tuple[dict, dict]:
        """Shared by every model family: project the final vector onto the
        vocabulary, softmax it, show a real worked example for the winning
        token's logit, then greedily pick the next token."""
        tied = _is_tied(self.lm)
        lm_head_layer = self.lm.model.embed_tokens if tied else self.lm.lm_head
        if tied:
            logits = self.lm.model.embed_tokens.as_linear(h_normed)
        else:
            logits = self.lm.lm_head(h_normed)
        last_logits = logits[0, -1, :]
        top = _softmax_top_k(last_logits, self.tokenizer, TOP_K)

        # Worked example for the softmax step: the real dot-product that produced
        # the winning token's logit, broken into its biggest real terms - same
        # technique as the attention/MLP breakdowns above, just on a single
        # dequantized embedding-table row instead of the whole (multi-GB) table.
        top_id = top[0]["id"]
        top_token_str = top[0]["token"]
        top_logit = _round(last_logits[top_id].item(), 4)
        emb_row = _dequantize_row(lm_head_layer, top_id)
        last_pos = h_normed.shape[1] - 1
        last_tok = repr(self.tokenizer.convert_ids_to_tokens(self.next_forward_ids)[-1])[1:-1]
        h_vec = h_normed[0, last_pos, :]
        picks, n_terms, _ = _top_contributors(h_vec, emb_row)
        logit_contrib_rows = [[last_tok, top_token_str, _fmt_num(i), val, w, c] for i, val, w, c in picks]
        logit_contrib_rows.append([last_tok, top_token_str, f"... ({_fmt_num(n_terms - TOP_CONTRIBUTORS)} more, each small)", "", "", ""])
        logit_contrib_rows.append([last_tok, top_token_str, f"= logit for \"{top_token_str}\" (real value)", "", "", top_logit])

        # Full preview of the REAL input to this step - h_normed, but only at
        # the LAST position, not the example token tracked everywhere else in
        # this walkthrough (every earlier position's whole job, through every
        # layer, was only to feed INTO this one via attention - only the last
        # position's vector is ever read out to predict the next token).
        h_total = h_normed.shape[-1]
        h_extra_idx = sorted(set(i for i, *_rest in picks))
        h_insert_at = 1 + PREVIEW_N
        h_last_headers = (
            [""] + [f"col {_fmt_num(i)}" for i in range(PREVIEW_N)] + ["..."]
            + [f"col {_fmt_num(h_total - PREVIEW_N + i)}" for i in range(PREVIEW_N)]
        )
        h_last_row = (
            ["value"]
            + [_round(h_normed[0, last_pos, i].item(), 4) for i in range(PREVIEW_N)]
            + ["..."]
            + [_round(h_normed[0, last_pos, h_total - PREVIEW_N + i].item(), 4) for i in range(PREVIEW_N)]
        )
        h_last_headers[h_insert_at:h_insert_at] = [f"col {_fmt_num(i)}" for i in h_extra_idx]
        h_last_row[h_insert_at:h_insert_at] = [_round(h_normed[0, last_pos, i].item(), 4) for i in h_extra_idx]
        h_last_preview = {
            "title": (
                f"h_normed, LAST position only (token \"{last_tok}\", preview, real values, "
                f"{_fmt_num(h_total)} numbers total) - the real input to this step, last row from "
                "table in previous step = Final normalization (model.norm) - outside any layer"
            ),
            "table": {
                "headers": h_last_headers,
                "rows": [h_last_row],
                "label_cols": 1,
                "highlight_cells": [[0, h_insert_at, "blue"]],
            },
            "note": (
                "This is NOT the example token tracked in every table/worked example throughout this "
                "whole walkthrough - it's the LAST position in the sequence, because only the last "
                "position's h_normed is ever used to predict the next token (every earlier position's "
                "job, through every layer's attention, was only to help build up THIS one, not to be "
                "read out directly)."
            ),
        }

        # Preview of the OTHER real input to the dot product above - the one
        # EmbeddingTable row for the candidate token itself ("Michael"), in
        # the exact same "token"/"id"/"value N" column layout as the
        # Embedding step's own table (reusing that same table builder), so
        # it's directly comparable to tables seen earlier in this walkthrough.
        emb_row_preview = {
            "title": (
                f"EmbeddingTable row for \"{top_token_str}\" (id {_fmt_num(top_id)}) - the candidate "
                "next token, preview, real values, same columns as the Embedding step"
            ),
            "table": {
                **_token_weights_table(
                    [top_id], self.tokenizer, emb_row[None, None, :],
                    extra_col=h_extra_idx,
                ),
                "highlight_cells": [[0, 2 + PREVIEW_N, "blue"]],
            },
            "note": (
                f"This is ONE row out of the full EmbeddingTable (one row per vocabulary word) - "
                f"specifically the row for \"{top_token_str}\" (id {_fmt_num(top_id)}), the candidate "
                "next token this whole step is scoring. It's a DIFFERENT row than any input token "
                "shown in the Embedding step - same table, different word."
            ),
        }

        # Full preview of the logits themselves - one real number per
        # vocabulary word, computed the exact same way for every single one
        # (dot product of the SAME h_normed vector above with that word's
        # own row in EmbeddingTable) - plus the winning word's logit pinned
        # in, same idea as every other "first N + last N + the ones that
        # matter" preview used throughout this walkthrough.
        vocab_size = last_logits.shape[0]
        logits_preview_n = min(PREVIEW_N, 5)
        logits_insert_at = 1 + logits_preview_n
        logits_headers = (
            [""] + [f"id {_fmt_num(i)}" for i in range(logits_preview_n)] + ["..."]
            + [f"id {_fmt_num(vocab_size - logits_preview_n + i)}" for i in range(logits_preview_n)]
        )
        logits_row = (
            ["logit"]
            + [_round(last_logits[i].item(), 4) for i in range(logits_preview_n)]
            + ["..."]
            + [_round(last_logits[vocab_size - logits_preview_n + i].item(), 4) for i in range(logits_preview_n)]
        )
        second_id, third_id = top[1]["id"], top[2]["id"]
        second_token_str, third_token_str = top[1]["token"], top[2]["token"]
        top3_ids = [top_id, second_id, third_id]
        top3_tokens = [top_token_str, second_token_str, third_token_str]
        top3_colors = ["orange", "pink", "green"]
        logits_headers[logits_insert_at:logits_insert_at] = [
            f"id {_fmt_num(i)} (\"{t}\")" for i, t in zip(top3_ids, top3_tokens)
        ]
        logits_row[logits_insert_at:logits_insert_at] = [
            _round(last_logits[i].item(), 4) for i in top3_ids
        ]
        logits_preview = {
            "title": (
                f"Logits for ALL {_fmt_num(vocab_size)} vocabulary words (preview, real values) - one "
                "number per word, BEFORE softmax"
            ),
            "table": {
                "headers": logits_headers,
                "rows": [logits_row],
                "label_cols": 1,
                "highlight_cells": [
                    [0, logits_insert_at + i, color] for i, color in enumerate(top3_colors)
                ],
            },
            "note": (
                f"logit[i] = h_normed . EmbeddingTable[i] - the SAME real dot product, done "
                f"independently for EVERY one of the {_fmt_num(vocab_size)} words (same h_normed "
                "vector each time, only the EmbeddingTable row changes). The 3 highlighted here are the "
                f"REAL top 3 by logit - 1st: id {_fmt_num(top_id)} \"{top_token_str}\" (orange, worked "
                f"out in the breakdown below), 2nd: id {_fmt_num(second_id)} \"{second_token_str}\" "
                f"(pink), 3rd: id {_fmt_num(third_id)} \"{third_token_str}\" (green). A bigger logit "
                "always means a bigger probability - softmax (exp, then divide by the same total for "
                "everyone) never changes the ORDER, only turns the gaps between logits into gaps "
                "between probabilities."
            ),
        }

        softmax_step = {
            "phase": "softmax",
            "title": "Projection onto the vocabulary + softmax",
            "table": {
                "headers": ["token", "id", "probability"],
                "rows": [[t["token"], _fmt_num(t["id"]), f"{t['probability']:.1%}"] for t in top],
                "highlight_cells": [[0, 2]],
            },
            "formula": "logit_i = h . EmbeddingTable[i]      p_i = exp(logit_i) / sum_j exp(logit_j)",
            "explanation": (
                f"The last vector is scored against all {_fmt_num(self.lm.args.vocab_size)} vocabulary "
                "rows; softmax turns those scores into probabilities that add up to 100%."
            ),
            "weight_previews": [h_last_preview, emb_row_preview],
            "breakdown": {
                "title": (
                    f"Worked example: how the real logit for \"{top_token_str}\" (the candidate NEXT "
                    f"token that ends up winning) was computed, from h_normed at the LAST position "
                    f"(token \"{last_tok}\", preview above)"
                ),
                "table": {
                    "headers": ["token", "column", "Final normalization(h_normed)'s column / EmbeddingTable's column", "value from step \"Final normalization(h_normed)\"", f"value from EmbeddingTable for token \"{top_token_str}(id {_fmt_num(top_id)})\"", "= value from h_normed x value from EmbeddingTable[token]"],
                    "rows": logit_contrib_rows,
                    "highlight_cells": [
                        [next(idx for idx, (i, *_r) in enumerate(picks) if i == h_extra_idx[0]), 3, "blue"],
                        [next(idx for idx, (i, *_r) in enumerate(picks) if i == h_extra_idx[0]), 4, "blue"],
                        [len(logit_contrib_rows) - 1, 5, "orange"],
                    ],
                },
                "note_parts": [
                    {"text": (
                        f"\"token\" here is \"{last_tok}\" - the LAST position, whose h_normed (preview "
                        f"above) is the real input. \"column\" is \"{top_token_str}\" - the ONE candidate "
                        f"next token this whole table computes a logit FOR (one specific row of the huge "
                        f"EmbeddingTable). logit = {top_logit} - a real dot product between h_normed and "
                        f"that one vocabulary row. Softmax then compares it against all "
                        f"{_fmt_num(self.lm.args.vocab_size)} other logits (already computed above) and "
                        f"turns it into a real probability of {top[0]['probability']:.1%}.\n\n"
                        f"The {_fmt_num(len(h_extra_idx))} rows above (columns "
                        f"{', '.join(_fmt_num(i) for i in h_extra_idx)}) aren't fixed - they're whichever "
                        f"columns, out of all {_fmt_num(h_total)}, happen to have the "
                    )},
                    {"text": (
                        "largest ABSOLUTE contribution (|h_normed[i] x EmbeddingTable[i]|) to this "
                        "logit - not the largest raw number"
                    ), "highlight": "orange"},
                    {"text": (
                        " - a big NEGATIVE contribution lowers the logit just as strongly as a big "
                        "positive one raises it, so it counts equally. For a different token or a "
                        "different candidate word, these would very likely be different columns."
                    )},
                ],
            },
        }

        # Worked example: how the probabilities in the main table above
        # actually come FROM the real logits (softmax) - same "preview +
        # ... + grand total" pattern used for every big-sum calculation in
        # this walkthrough (e.g. the RMS breakdowns).
        exp_logits = mx.exp(last_logits.astype(mx.float32))
        mx.eval(exp_logits)
        sum_exp = exp_logits.sum().item()

        def _fmt_exp(v: float) -> str:
            # At this magnitude (~1e9 and up), float32 can't represent a
            # fractional part at all (its resolution is already way bigger
            # than 1) - so the real value IS a whole number; showing fake
            # decimals here would misrepresent it. _fmt_num adds the same
            # space-separated thousands grouping used everywhere else.
            return f"{v:.4e} (= {_fmt_num(round(v))})"

        softmax_rows = []
        for t in top:
            tid = t["id"]
            logit_v = _round(last_logits[tid].item(), 4)
            exp_v = exp_logits[tid].item()
            p_v = exp_v / sum_exp
            softmax_rows.append([
                t["token"], _fmt_num(tid), logit_v, _fmt_exp(exp_v),
                f"{p_v:.4%} (= {p_v:.1%} rounded, in table above)",
            ])
        softmax_rows.append([
            "...", "", "",
            f"... ({_fmt_num(vocab_size - TOP_K)} more vocabulary words, each its own exp(logit_j))", "",
        ])
        softmax_rows.append([
            "", "", "", f"sum of all {_fmt_num(vocab_size)} exp(logit_j) = {_fmt_exp(sum_exp)}", "",
        ])
        softmax_breakdown = {
            "title": (
                f"Where the real probability for \"{top_token_str}\" ({top[0]['probability']:.1%}) in the "
                "table above comes from - softmax, real numbers"
            ),
            "table": {
                "headers": ["token", "id", "logit", "exp(logit)", "probability = exp(logit) / sum of all exp(logit_j)"],
                "rows": softmax_rows,
                "highlight_cells": [[0, 4], [0, 2, "orange"], [1, 2, "pink"], [2, 2, "green"]],
            },
            "note": (
                "exp(logit) turns every real logit into a positive real number - a bigger logit becomes a "
                f"(much) bigger exp(logit). Dividing each one by the SAME total ({_fmt_exp(sum_exp)}, the "
                f"real sum of exp(logit_j) over all {_fmt_num(vocab_size)} vocabulary words, from the full "
                "logits preview above) turns all of them into real probabilities that add up to exactly "
                "100% - that's the whole \"softmax\" step. (The exp(logit) numbers are whole numbers, not "
                "approximations with hidden decimals - at this size, float32 has no precision left for a "
                "fractional part at all.)"
            ),
        }
        softmax_step["breakdowns_extra"] = [logits_preview, softmax_breakdown]

        next_id = top[0]["id"]
        next_token_str = top[0]["token"]
        self.all_ids.append(next_id)
        self.next_forward_ids = [next_id]
        self.generated_count += 1

        eos_ids = self.tokenizer.eos_token_ids or set()
        is_eos = next_id in eos_ids
        is_last = is_eos or self.generated_count >= self.max_new_tokens
        if is_last:
            self.done = True

        sampled_step = {
            "phase": "sampled_token",
            "title": "Chosen token",
            "token": next_token_str,
            "id": next_id,
            "generated_text_so_far": self.tokenizer.decode(self.all_ids[len(self.input_ids):]),
            "is_final": is_last,
            "explanation": (
                "Highest-probability token picked (greedy). "
                + ("The model finished (hit an end token or reached the limit)." if is_last
                   else "It gets appended to the text and the whole process repeats for the next token.")
            ),
        }

        return softmax_step, sampled_step, h_extra_idx

    def _compute_next_token_steps_generic(self) -> list[dict]:
        """Works for ANY mlx_lm causal-LM architecture: instead of hand
        -replicating each model's own masking/embedding-scaling rules (which
        differ model to model - e.g. Gemma3's sliding-window layers), this
        runs the model's own unmodified forward pass and reads out each
        layer's real output via _forward_capturing_layers. Correct for any
        architecture, but doesn't include the Qwen3-specific attention/MLP
        worked example (see _compute_next_token_steps_qwen3 for that)."""
        inputs = mx.array([self.next_forward_ids])
        embed_raw = self.lm.model.embed_tokens(inputs)
        mx.eval(embed_raw)
        step_num = self.generated_count + 1
        is_prefill_step = step_num == 1
        hidden_size = embed_raw.shape[-1]
        num_layers = len(self.lm.model.layers)

        if is_prefill_step:
            highlight_first_row, highlight_last_row = self.example_row, self.example_row
        else:
            highlight_first_row, highlight_last_row = None, None

        wrapped, h_normed = _forward_capturing_layers(self.lm, inputs, self.cache)
        mx.eval(h_normed)
        layer_outputs = [w.last_output for w in wrapped]
        mx.eval(*layer_outputs)
        layer0_input = wrapped[0].last_input
        mx.eval(layer0_input)

        # Some architectures (e.g. Gemma3) rescale the embedding by a fixed
        # constant before layer 1 - detected generically instead of assumed,
        # so the embedding step's own note stays honest either way.
        rescaled = not bool(mx.allclose(embed_raw, layer0_input, atol=1e-3).item())

        embedding_step = {
            "phase": "embedding",
            "title": "Embedding",
            "shape": list(embed_raw.shape),
            "table": _token_weights_table(
                self.next_forward_ids, self.tokenizer, embed_raw,
                highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
            ),
            "formula": "embedding_vector = EmbeddingTable[token_id]  (a table lookup, no computation)",
            "explanation": (
                f"Each token's row is looked up from the embedding table ({_fmt_num(hidden_size)} numbers "
                "per token, learned once during training) - no math yet, just a copy."
                + (
                    " Note: this model then rescales the vector by a fixed constant before layer 1 - "
                    "the numbers above are the raw table values, before that rescaling."
                    if rescaled else ""
                )
            ),
        }

        layer_steps = []
        for i, out in enumerate(layer_outputs):
            is_last_layer = i == num_layers - 1
            if is_last_layer:
                title = f"Layer {num_layers} of {num_layers} (last)"
            else:
                title = f"Layer {i + 1} of {num_layers}"
            if i == 0:
                explanation = (
                    "The detailed attention/MLP worked example is only available for the Qwen3 "
                    "model for now - these are still this model's real output numbers, just "
                    "without that particular deep-dive."
                )
            else:
                explanation = "Same layer type as layer 1, different learned weights."
            layer_steps.append({
                "phase": "layer_main",
                "is_last_layer": is_last_layer,
                "title": title,
                "shape": list(out.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, out,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                ),
                "formula": "h' = Layer(h)   (this model's own real layer computation)",
                "explanation": explanation,
            })

        softmax_step, sampled_step, _h_extra_idx = self._softmax_and_sample_steps(h_normed)
        return [embedding_step] + layer_steps + [softmax_step, sampled_step]

    def _qwen3_layer_breakdown(self, layer, cache_i, h_in, mask, example_positions, tokens_str, layer_num):
        """Manually decompose ONE Qwen3 TransformerBlock into its real
        documented sub-steps (q/k/v projections, rotary position encoding,
        the cache update, the actual attention math, output projection, then
        the MLP) instead of one opaque call - purely so we can also read out
        "attn_concat"/"hidden_mlp" (the per-head/pre-squeeze values just
        before they get mixed into the final numbers) for a real worked
        example. Verified separately to produce bit-identical output to
        calling the layer normally - this is a mechanical split, not a
        reimplementation. Works for any layer index (the formula is
        identical for every Qwen3 layer, only the learned weights differ),
        dequantizing this layer's o_proj/down_proj on the fly rather than
        keeping every layer's dequantized weights in memory at once."""
        attn = layer.self_attn
        x = layer.input_layernorm(h_in)
        B, L, _ = x.shape

        ln_weight = layer.input_layernorm.weight
        rms_per_token = mx.sqrt(mx.mean(h_in.astype(mx.float32) ** 2, axis=-1))
        mx.eval(ln_weight, rms_per_token)
        norm_weight_preview = {
            "title": f"input_layernorm weight (real values, {_fmt_num(ln_weight.shape[0])} numbers - one shared row, not a token table)",
            "table": _vector_preview_table(ln_weight, "weight"),
        }
        # Only true for layer 1: every other layer's "input_layernorm" input is
        # last layer's real output (that layer's own "r" step), not a fresh
        # embedding lookup - label this column honestly either way.
        norm_input_label = "embedding[i]" if layer_num == 1 else f"h[i] from step {layer_num - 1}r"
        norm_rows = []
        for row, col in example_positions:
            tok = repr(tokens_str[row])[1:-1]
            emb_v_raw = h_in[0, row, col].item()
            emb_v = _round(emb_v_raw, 4)
            rms_v_raw = rms_per_token[0, row].item()
            rms_v = _round(rms_v_raw, 4)
            w_v_raw = ln_weight[col].item()
            w_v = _round(w_v_raw, 4)
            x_v = _round(x[0, row, col].item(), 4)
            norm_rows.append([tok, _fmt_num(col), emb_v, rms_v, w_v, x_v])
        norm_breakdown = {
            "title": f"Worked example: {norm_input_label} / RMS x weight[i] = normalized[i]",
            "table": {
                "headers": ["token", "column", norm_input_label, "RMS (whole token)", "weight[i] (this layer)", "= normalized[i]"],
                "rows": norm_rows,
                # Every real number in this one worked-example row - embedding[i],
                # RMS, weight[i], and the result - highlighted together so it
                # reads as one real calculation, not four unrelated numbers.
                "highlight_cells": [[0, 2], [0, 3], [0, 4], [0, 5]],
            },
            "note_parts": [
                {
                    "text": (
                        f"RMS is one number per token (same for every column); weight[i] is one shared "
                        f"row for the whole layer (same for every token) - only {norm_input_label} and "
                        "weight[i] vary by column.\n\n"
                        "How the last row's number came out - general formula, then with our real numbers:\n\n"
                        "normalized[i] = "
                        f"{norm_input_label} / RMS x weight[i]\n\n"
                        f"normalized[i] = {_fmt_formula_num(emb_v_raw, emb_v)} / "
                        f"{_fmt_formula_num(rms_v_raw, rms_v)} x {_fmt_formula_num(w_v_raw, w_v)} = "
                    ),
                },
                {"text": f"{x_v}", "highlight": True},
                {"text": _formula_rounding_note(
                    (norm_input_label, emb_v_raw, emb_v), ("RMS", rms_v_raw, rms_v), ("weight[i]", w_v_raw, w_v),
                )},
            ],
        }

        rms_breakdowns_extra = []
        seen_rows = set()
        rms_preview_n = min(PREVIEW_N, 5)
        hidden_n = h_in.shape[-1]
        for row, _col in example_positions:
            if row in seen_rows:
                continue
            seen_rows.add(row)
            tok = repr(tokens_str[row])[1:-1]
            emb_row = h_in[0, row, :].astype(mx.float32)
            sq = emb_row ** 2
            mx.eval(sq)
            sq_rows = [
                [tok, _fmt_num(i), _round(emb_row[i].item(), 4), _round(sq[i].item(), 6)]
                for i in range(rms_preview_n)
            ]
            sq_rows.append([tok, f"... ({_fmt_num(hidden_n - rms_preview_n)} more terms)", "", ""])
            sum_sq = _round(sq.sum().item(), 4)
            mean_sq = _round(sum_sq / hidden_n, 6)
            rms_v = _round(rms_per_token[0, row].item(), 4)
            sq_rows.append([tok, f"sum of all {_fmt_num(hidden_n)} squares", "", sum_sq])
            sq_rows.append([tok, f"mean = sum / {_fmt_num(hidden_n)}", "", mean_sq])
            sq_rows.append([tok, "RMS = sqrt(mean)", "", rms_v])
            rms_breakdowns_extra.append({
                "title": f"Where RMS = {rms_v} came from (token \"{tok}\")",
                "table": {
                    "headers": ["token", "position / step", norm_input_label, f"{norm_input_label}^2"],
                    "rows": sq_rows,
                    "highlight_cells": [[len(sq_rows) - 1, 3]],  # the final "RMS = sqrt(mean)" row's real result
                },
                "note": f"RMS (Root Mean Square) = sqrt(mean of {norm_input_label}^2 over all positions) - squaring first means negative and positive numbers don't cancel out.",
            })

        queries_raw = attn.q_proj(x)
        keys_raw = attn.k_proj(x)
        values_raw = attn.v_proj(x)
        mx.eval(queries_raw, keys_raw, values_raw)

        # Real worked example: exactly how query[0]/key[0]/value[0] (one single
        # number out of 4096/1024/1024) was computed for the example token,
        # term by term - the raw q_proj/k_proj/v_proj matrix multiply, before
        # any head-splitting/q_norm/RoPE.
        q_proj_dequant = _dequantize_linear(attn.q_proj)
        k_proj_dequant = _dequantize_linear(attn.k_proj)
        v_proj_dequant = _dequantize_linear(attn.v_proj)
        mx.eval(q_proj_dequant, k_proj_dequant, v_proj_dequant)
        qproj_terms_breakdown = None
        kproj_terms_breakdown = None
        vproj_terms_breakdown = None
        seen_rows_qproj = set()
        for row, col in example_positions:
            if row in seen_rows_qproj:
                continue
            seen_rows_qproj.add(row)
            tok = repr(tokens_str[row])[1:-1]
            x_row = x[0, row, :].astype(mx.float32)
            qproj_terms_breakdown = _proj_terms_breakdown(tok, x_row, q_proj_dequant, "q_proj", "query")
            kproj_terms_breakdown = _proj_terms_breakdown(tok, x_row, k_proj_dequant, "k_proj", "key")
            vproj_terms_breakdown = _proj_terms_breakdown(tok, x_row, v_proj_dequant, "v_proj", "value")

        # Splitting into heads is just a slice (head 0 = the first head_dim
        # columns) - verified to be bit-identical to the real
        # reshape+transpose the model does below, so we can show it as its
        # own simple "cut the table up" step, then run the REAL q_norm/k_norm
        # modules on that same slice to get a real, bit-identical worked
        # example of the per-head normalization.
        head_dim = queries_raw.shape[-1] // attn.n_heads
        q_head0_raw = queries_raw[:, :, :head_dim].astype(mx.float32)
        k_head0_raw = keys_raw[:, :, :head_dim].astype(mx.float32)
        v_head0_raw = values_raw[:, :, :head_dim].astype(mx.float32)
        mx.eval(q_head0_raw, k_head0_raw, v_head0_raw)

        q_norm_weight = attn.q_norm.weight.astype(mx.float32)
        k_norm_weight = attn.k_norm.weight.astype(mx.float32)
        mx.eval(q_norm_weight, k_norm_weight)
        q_normed_head0 = attn.q_norm(q_head0_raw)
        k_normed_head0 = attn.k_norm(k_head0_raw)
        mx.eval(q_normed_head0, k_normed_head0)
        q_rms_head0 = mx.sqrt(mx.mean(q_head0_raw ** 2, axis=-1))
        k_rms_head0 = mx.sqrt(mx.mean(k_head0_raw ** 2, axis=-1))
        mx.eval(q_rms_head0, k_rms_head0)

        q_norm_weight_preview = {
            "title": f"q_norm weight (real values, {_fmt_num(q_norm_weight.shape[0])} numbers - one shared row for ALL {_fmt_num(attn.n_heads)} query heads, not a token table)",
            "table": _vector_preview_table(q_norm_weight, "weight"),
        }
        k_norm_weight_preview = {
            "title": f"k_norm weight (real values, {_fmt_num(k_norm_weight.shape[0])} numbers - one shared row for ALL {_fmt_num(attn.n_kv_heads)} key heads, not a token table)",
            "table": _vector_preview_table(k_norm_weight, "weight"),
        }
        q_norm_breakdown = None
        q_norm_extra = None
        k_norm_breakdown = None
        k_norm_extra = None
        seen_rows_norm = set()
        for row, col in example_positions:
            if row in seen_rows_norm:
                continue
            seen_rows_norm.add(row)
            tok = repr(tokens_str[row])[1:-1]
            q_norm_breakdown, q_norm_extra = _head_norm_breakdown(
                tok, col, head_dim, q_head0_raw[0, row, :], q_rms_head0[0, row].item(),
                q_norm_weight, q_normed_head0[0, row, :], "q", attn.n_heads,
                f"{layer_num}a",
            )
            k_norm_breakdown, k_norm_extra = _head_norm_breakdown(
                tok, col, head_dim, k_head0_raw[0, row, :], k_rms_head0[0, row].item(),
                k_norm_weight, k_normed_head0[0, row, :], "k", attn.n_kv_heads,
                f"{layer_num}a",
            )

        queries, keys, values = queries_raw, keys_raw, values_raw
        queries = attn.q_norm(queries.reshape(B, L, attn.n_heads, -1)).transpose(0, 2, 1, 3)
        keys = attn.k_norm(keys.reshape(B, L, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        offset_before = cache_i.offset  # how many tokens were already cached, before this forward pass
        queries = attn.rope(queries, offset=cache_i.offset)
        keys = attn.rope(keys, offset=cache_i.offset)

        attn_head_shown = 0
        n_rep = attn.n_heads // attn.n_kv_heads
        kv_head_shown = attn_head_shown // n_rep
        queries_head0 = queries[:, attn_head_shown, :, :]
        # Captured BEFORE the cache concatenates past tokens in front, so this
        # still lines up row-for-row with next_forward_ids (same as every
        # other per-layer table) instead of including older cached positions.
        keys_head0_rope = keys[:, kv_head_shown, :, :]
        mx.eval(queries_head0, keys_head0_rope)

        rope_base = attn.rope.base
        q_rope_breakdown = None
        q_rope_extra = None
        k_rope_breakdown = None
        k_rope_extra = None
        seen_rows_rope = set()
        for row, _col in example_positions:
            if row in seen_rows_rope:
                continue
            seen_rows_rope.add(row)
            tok = repr(tokens_str[row])[1:-1]
            abs_pos = offset_before + row
            q_rope_breakdown, q_rope_extra = _head_rope_breakdown(
                tok, abs_pos, head_dim, q_normed_head0[0, row, :], queries_head0[0, row, :],
                rope_base, "q", attn.n_heads,
            )
            k_rope_breakdown, k_rope_extra = _head_rope_breakdown(
                tok, abs_pos, head_dim, k_normed_head0[0, row, :], keys_head0_rope[0, row, :],
                rope_base, "k", attn.n_kv_heads,
            )

        keys, values = cache_i.update_and_fetch(keys, values)
        mx.eval(queries, keys, values)

        # Manually redo the real query.key -> scale -> softmax -> blend-values
        # math for ONE head (head 0) and the example token only, purely to show
        # the real intermediate numbers (scaled_dot_product_attention above is
        # a fused kernel that never exposes them). Verified separately to match
        # attn_raw for this head/token within float rounding.

        attn_score_breakdown = None
        attn_score_extra = []
        seen_rows_attn = set()
        for row, _col in example_positions:
            if row in seen_rows_attn:
                continue
            seen_rows_attn.add(row)
            tok = repr(tokens_str[row])[1:-1]
            abs_pos = offset_before + row
            visible_cols = list(range(abs_pos + 1))  # causal mask: only itself and earlier positions

            def _col_tok(col):
                return repr(self.tokenizer.convert_ids_to_tokens([self.all_ids[col]])[0])[1:-1]

            q_vec = queries[0, attn_head_shown, row, :].astype(mx.float32)
            raw_dots = []
            for col in visible_cols:
                k_vec = keys[0, kv_head_shown, col, :].astype(mx.float32)
                raw_dots.append(mx.sum(q_vec * k_vec).item())

            scale = attn.scale
            scaled = [d * scale for d in raw_dots]
            max_s = max(scaled)
            exp_s = [math.exp(s - max_s) for s in scaled]
            sum_exp = sum(exp_s)
            softmax_pct = [e / sum_exp * 100 for e in exp_s]

            score_rows = [
                [tok, _fmt_num(col), _col_tok(col), _round(raw, 4), _round(sc, 4), f"{pct:.2f}%"]
                for col, raw, sc, pct in zip(visible_cols, raw_dots, scaled, softmax_pct)
            ]
            attn_score_breakdown = {
                "title": (
                    f"Worked example: attention score for \"{tok}\" (head {_fmt_num(attn_head_shown)} of "
                    f"{_fmt_num(attn.n_heads)}, query from table {_fmt_num(attn_head_shown)} of step {layer_num}j, "
                    f"key from table {_fmt_num(kv_head_shown)} of {_fmt_num(attn.n_kv_heads)} of step {layer_num}k)"
                ),
                "table": {
                    "headers": ["query token", "key position", "key token", "(query . key) raw", "scaled = (query . key) raw / sqrt(head_dim)", "softmax %"],
                    "rows": score_rows,
                },
                "note": (
                    f"Causal mask: \"{tok}\" only compares itself against tokens at or before its own "
                    f"position - {_fmt_num(len(visible_cols))} token(s) visible here. The softmax % column "
                    "always sums to 100% across every visible token."
                ),
                "note_parts": [
                    {
                        "text": (
                            f"This model has {_fmt_num(attn.n_heads)} query tables but only "
                            f"{_fmt_num(attn.n_kv_heads)} key/value tables, so every {_fmt_num(n_rep)} query "
                            f"tables share one key/value table: query tables 0-{_fmt_num(n_rep - 1)} all use "
                            f"key/value table 0, query tables {_fmt_num(n_rep)}-{_fmt_num(2 * n_rep - 1)} all "
                            f"use key/value table 1, and so on. Here query table {_fmt_num(attn_head_shown)} "
                            f"uses key/value table {_fmt_num(kv_head_shown)}."
                        ),
                        "highlight": "blue",
                    },
                    {"text": "\n"},
                    {
                        "text": (
                            "Everything computed here (query . key, scaled, softmax, and the blend below) is "
                            "a helper calculation shown purely to explain what attention does - none of it "
                            "updates any of the 48 activation tables. The real, actual recomputation of "
                            f"activation tables (merging all heads together) happens next, in step {layer_num}m."
                        ),
                        "highlight": "blue",
                    },
                ],
            }

            dot_example_col = row - 1 if row > 0 else 0
            dot_example_tok = _col_tok(dot_example_col)
            # Same cells the "Where query . key came from" breakdown below works out in
            # full - highlighted here too so the two tables visibly agree on the same numbers.
            attn_score_breakdown["table"]["highlight_cells"] = [[dot_example_col, 3], [dot_example_col, 4], [dot_example_col, 5]]
            preview_n = min(PREVIEW_N, 5)
            k_example_vec = keys[0, kv_head_shown, dot_example_col, :].astype(mx.float32)
            prods_vec = q_vec * k_example_vec

            def _preview_vals(vec):
                first = [_round(v, 4) for v in vec[:preview_n].tolist()]
                last = [_round(v, 4) for v in vec[-preview_n:].tolist()]
                return first, last

            q_first, q_last = _preview_vals(q_vec)
            k_first, k_last = _preview_vals(k_example_vec)
            p_first, p_last = _preview_vals(prods_vec)
            dot_total = _round(raw_dots[dot_example_col], 4)

            dot_headers = (
                ["token", "step"] + [f"value {_fmt_num(i)}" for i in range(preview_n)] + ["..."]
                + [f"value {_fmt_num(head_dim - preview_n + i)}" for i in range(preview_n)] + ["sum"]
            )
            dot_rows = [
                [tok, f"query[i] (step {layer_num}j)"] + q_first + ["..."] + q_last + [""],
                [dot_example_tok, f"key[i] (step {layer_num}k)"] + k_first + ["..."] + k_last + [""],
                ["", "query[i] x key[i]"] + p_first + ["..."] + p_last + [dot_total],
            ]
            sum_col = len(dot_headers) - 1

            scaled_total = _round(scaled[dot_example_col], 4)
            sqrt_head_dim = _round(math.sqrt(head_dim), 4)
            scale_general_formula = "General formula: scaled = (query . key) raw / sqrt(head_dim)"
            scale_our_numbers_prefix = (
                f"With our numbers: scaled = {dot_total} / sqrt({_fmt_num(head_dim)}) = "
                f"{dot_total} / {sqrt_head_dim} = "
            )
            attn_score_extra.append({
                "title": f"Where query . key = {dot_total} came from (query \"{tok}\" x key \"{dot_example_tok}\")",
                "table": {
                    "headers": dot_headers,
                    "rows": dot_rows,
                    "highlight_cells": [[2, sum_col]],
                    "label_cols": 1,
                },
                "note_parts": [
                    {"text": "How scaled (x 1/sqrt(head_dim)) was calculated", "highlight": "blue"},
                    {"text": "\n"},
                    {"text": scale_general_formula, "highlight": "orange"},
                    {"text": "\n"},
                    {"text": scale_our_numbers_prefix, "highlight": "orange"},
                    {"text": str(scaled_total), "highlight": True},
                    {"text": (
                        "\nThis is the \"scaled\" column right next to \"(query . key) raw\" in the table above - "
                        "dividing by sqrt(head_dim) keeps the number from growing huge just because a head has "
                        "128 numbers instead of, say, 8 - without this, softmax (next step) would end up far "
                        "too extreme."
                    )},
                ],
            })

            exp_scaled = [_round(e, 4) for e in exp_s]
            shifted_scaled = [_round(s - max_s, 4) for s in scaled]
            sum_exp_rounded = _round(sum_exp, 4)
            max_s_rounded = _round(max_s, 4)
            softmax_headers = [
                "key position", "key token", "scaled = (query . key) raw / sqrt(head_dim)", "scaled - max(scaled)",
                "exp(scaled - max(scaled))", "softmax %",
            ]
            softmax_rows = [
                [_fmt_num(col), _col_tok(col), _round(sc, 4), shifted, e, f"{pct:.2f}%"]
                for col, sc, shifted, e, pct in zip(visible_cols, scaled, shifted_scaled, exp_scaled, softmax_pct)
            ]
            softmax_rows.append(["", "sum", "", "", sum_exp_rounded, "100.00%"])
            softmax_sum_row = len(softmax_rows) - 1
            pct_example = next(p for c, p in zip(visible_cols, softmax_pct) if c == dot_example_col)
            exp_example = exp_scaled[visible_cols.index(dot_example_col)]
            softmax_general_formula = (
                "General formula: softmax % = exp(scaled - max of all visible scaled) / sum of exp(scaled - max)  x  100"
            )
            softmax_our_numbers_prefix = (
                f"With our numbers (key=\"{dot_example_tok}\", max scaled = {max_s_rounded} from \"Who\"): "
                f"softmax % = exp({scaled_total} - {max_s_rounded}) / {sum_exp_rounded} x 100 = "
                f"{exp_example} / {sum_exp_rounded} x 100 = "
            )
            attn_score_extra.append({
                "title": f"Where softmax % = {pct_example:.2f}% came from (key \"{dot_example_tok}\")",
                "table": {
                    "headers": softmax_headers,
                    "rows": softmax_rows,
                    "highlight_cells": [[visible_cols.index(dot_example_col), 5]],
                    "label_cols": 1,
                },
                "note_parts": [
                    {"text": "How softmax % was calculated", "highlight": "blue"},
                    {"text": "\n"},
                    {"text": softmax_general_formula, "highlight": "orange"},
                    {"text": "\n"},
                    {"text": softmax_our_numbers_prefix, "highlight": "orange"},
                    {"text": f"{pct_example:.2f}%", "highlight": True},
                    {"text": (
                        "\nSubtracting the max (here 7.025, from \"Who\") before exp() is just a numerical-"
                        "stability trick - it keeps the numbers small so they don't overflow, but changes "
                        "nothing about the final percentages: every exp value gets divided by the same shifted "
                        "sum, so the ratios between tokens stay identical. exp() still does its real job: a "
                        "small difference in \"scaled\" scores becomes a much bigger difference in the result "
                        "(e.g. a difference of ~1.9 in scaled becomes a ~6.6x difference between two tokens' "
                        "exp values) - dividing by the sum then makes every visible token's share add up to "
                        "exactly 100%, which is this head's attention weights for \"" + tok + "\"."
                    )},
                ],
            })

            value_rows = []
            value0_per_tok = []
            blended_full = mx.zeros((values.shape[-1],), dtype=mx.float32)
            for col, pct in zip(visible_cols, softmax_pct):
                v_vec = values[0, kv_head_shown, col, :].astype(mx.float32)
                blended_full = blended_full + (pct / 100.0) * v_vec
                preview_first = [_round(v, 4) for v in v_vec[:preview_n].tolist()]
                preview_last = [_round(v, 4) for v in v_vec[-preview_n:].tolist()]
                value0_per_tok.append(preview_first[0])
                value_rows.append(
                    [tok, _fmt_num(col), _col_tok(col), f"{pct:.2f}%"] + preview_first + ["..."] + preview_last
                )
            mx.eval(blended_full)
            blend_row = len(value_rows)
            blend_first = [_round(v, 4) for v in blended_full[:preview_n].tolist()]
            blend_last = [_round(v, 4) for v in blended_full[-preview_n:].tolist()]
            value_rows.append(
                [tok, "=", "weighted blend (this head's attention output)", "100.00%"]
                + blend_first + ["..."] + blend_last
            )

            blend0_total = _round(blended_full[0].item(), 4)
            blend_general_formula = (
                "General formula: weighted blend[0] = value_tok0[0] x softmax%_tok0 + value_tok1[0] x "
                "softmax%_tok1 + ... (one term per visible token)"
            )
            blend_terms = " + ".join(
                f"{v}x{p:.2f}%" for v, p in zip(value0_per_tok, softmax_pct)
            )
            blend_our_numbers_prefix = f"With our numbers (value[0] of every visible token): {blend_terms} = "
            attn_score_extra.append({
                "title": (
                    f"Where the blend comes from: value vectors (head {_fmt_num(attn_head_shown)}, from "
                    f"step {layer_num}g) x softmax %"
                ),
                "table": {
                    "headers": (
                        ["query token", "key position", "key token", "softmax %"]
                        + [f"value {_fmt_num(i)}" for i in range(preview_n)] + ["..."]
                        + [f"value {_fmt_num(head_dim - preview_n + i)}" for i in range(preview_n)]
                    ),
                    "rows": value_rows,
                    "highlight_cells": [[blend_row, 4]],
                    "label_cols": 1,
                },
                "note": (
                    f"Each visible token's VALUE vector (its real content, not its key, from step {layer_num}g) is "
                    "scaled by its softmax % and all of them are summed - that weighted sum is this head's "
                    f"real output for \"{tok}\" (head {_fmt_num(attn_head_shown)} of {_fmt_num(attn.n_heads)} "
                    "only; all heads get combined afterwards by o_proj)."
                ),
                "note_parts": [
                    {"text": "How weighted blend[0] was calculated", "highlight": "blue"},
                    {"text": "\n"},
                    {"text": blend_general_formula, "highlight": "orange"},
                    {"text": "\n"},
                    {"text": blend_our_numbers_prefix, "highlight": "orange"},
                    {"text": str(blend0_total), "highlight": True},
                    {"text": (
                        "\nThis is the value[0] cell in the \"weighted blend\" row above. The same recipe runs "
                        "independently for every one of the 128 values, not just value[0] - 127 more columns, "
                        "same math."
                    )},
                    {"text": "\n\n"},
                    {
                        "text": (
                            f"This \"weighted blend\" row only exists for query heads - {_fmt_num(attn.n_heads)} "
                            f"of them, 128 numbers each ({_fmt_num(attn.n_heads)} x 128 = "
                            f"{_fmt_num(attn.n_heads * 128)} numbers total). It does NOT exist for key/value "
                            f"heads - they only have their original, unchanged tables from {layer_num}k/{layer_num}g, "
                            "nothing is blended for them. And right now, none of these weighted-blend numbers are "
                            "stored in any table shown so far - they're purely helper numbers for the next step "
                            f"({layer_num}m), where all 32 of them get concatenated and combined."
                        ),
                        "highlight": "blue",
                    },
                    {"text": "\n\n"},
                    {
                        "text": (
                            f"The worked example above shows only ONE query token (\"{tok}\") out of all "
                            f"{_fmt_num(len(tokens_str))} tokens in this prompt. But the exact same query . "
                            "key -> scaled -> softmax -> weighted blend computation happens at the same "
                            f"time for EVERY token acting as query, and for every one of the "
                            f"{_fmt_num(attn.n_heads)} heads. So before step {layer_num}m, across the whole "
                            f"prompt, there are {_fmt_num(len(tokens_str))} x {_fmt_num(attn.n_heads * head_dim)} = "
                            f"{_fmt_num(len(tokens_str) * attn.n_heads * head_dim)} of these helper "
                            "\"weighted blend\" numbers (still per layer) - none of them stored in any "
                            f"table yet, all of them feeding into step {layer_num}m."
                        ),
                        "highlight": "blue",
                    },
                ],
            })

        attn_raw = scaled_dot_product_attention(queries, keys, values, cache=cache_i, scale=attn.scale, mask=mask)
        attn_concat = attn_raw.transpose(0, 2, 1, 3).reshape(B, L, -1)
        attn_out = attn.o_proj(attn_concat)

        a = h_in + attn_out
        normed_a = layer.post_attention_layernorm(a)
        gate = layer.mlp.gate_proj(normed_a)
        up = layer.mlp.up_proj(normed_a)
        hidden_mlp = swiglu(gate, up)
        mlp_out = layer.mlp.down_proj(hidden_mlp)
        h_out = a + mlp_out
        mx.eval(attn_out, attn_concat, a, hidden_mlp, mlp_out, h_out)

        o_proj_dequant = _dequantize_linear(attn.o_proj)
        down_proj_dequant = _dequantize_linear(layer.mlp.down_proj)
        gate_proj_dequant = _dequantize_linear(layer.mlp.gate_proj)
        up_proj_dequant = _dequantize_linear(layer.mlp.up_proj)
        mx.eval(o_proj_dequant, down_proj_dequant, gate_proj_dequant, up_proj_dequant)

        # The real weight matrices themselves, as they are right now (fixed,
        # the same for every token) - not indexed by token at all, unlike
        # every other table in this feature. Split into 3 groups (attention
        # adds / a_norm / MLP adds) matching the 3 separate steps that now
        # show them, instead of one combined list.
        attn_weight_previews = [
            {
                "title": f"o_proj weight matrix (real values, shape {list(o_proj_dequant.shape)})",
                "table": _matrix_preview_table(o_proj_dequant),
            },
        ]
        mlp_weight_previews = [
            {
                "title": f"down_proj weight matrix (real values, shape {list(down_proj_dequant.shape)})",
                "table": _matrix_preview_table(down_proj_dequant),
            },
        ]

        num_heads = self.lm.args.num_attention_heads
        attn_total_dim = attn_concat.shape[-1]
        head_dim = attn_total_dim // num_heads
        mlp_intermediate = hidden_mlp.shape[-1]

        breakdown_rows = []
        attn_contrib_rows = []
        mlp_contrib_rows = []
        for row, col in example_positions:
            tok = repr(tokens_str[row])[1:-1]
            emb_v = _round(h_in[0, row, col].item(), 4)
            attn_v = _round(attn_out[0, row, col].item(), 4)
            a_v = _round(a[0, row, col].item(), 4)
            mlp_v = _round(mlp_out[0, row, col].item(), 4)
            total_v = _round(h_out[0, row, col].item(), 4)
            breakdown_rows.append([tok, _fmt_num(col), emb_v, attn_v, a_v, mlp_v, total_v])

            picks, n_terms, _ = _top_contributors(attn_concat[0, row, :], o_proj_dequant[col, :])
            picks = sorted(picks, key=lambda p: p[0])  # display order: by position, not by contribution size
            attn_picks = picks
            for i, val, w, c in picks:
                attn_contrib_rows.append([tok, _fmt_num(col), _fmt_num(i), val, w, c])
            attn_contrib_rows.append([tok, _fmt_num(col), f"... ({_fmt_num(n_terms - TOP_CONTRIBUTORS)} more, each small)", "", "", ""])
            attn_contrib_rows.append([tok, _fmt_num(col), f"= sum of all {_fmt_num(n_terms)} (= attention adds, real value)", "", "", attn_v])

            picks, n_terms, _ = _top_contributors(hidden_mlp[0, row, :], down_proj_dequant[col, :])
            picks = sorted(picks, key=lambda p: p[0])  # display order: by position, not by contribution size
            mlp_picks = picks
            for i, val, w, c in picks:
                mlp_contrib_rows.append([tok, _fmt_num(col), _fmt_num(i), val, w, c])
            mlp_contrib_rows.append([tok, _fmt_num(col), f"... ({_fmt_num(n_terms - TOP_CONTRIBUTORS)} more, each small)", "", "", ""])
            mlp_contrib_rows.append([tok, _fmt_num(col), "= MLP adds (real value)", "", "", mlp_v])

        # summary_breakdown (step 1q) is built further below, once
        # a_sum_cols (the real tracked extra columns) is known - it uses
        # the exact same rows/columns as step 1n's "a" worked example.

        # Full blend-output preview (first 5 + last 5 of all 4 096), with the
        # same 3 positions used above inserted at their real ascending spot
        # (right after the first 5, before "..."), same idea as the o_proj
        # preview extension below.
        blend_extra_idx = [i for i, *_rest in attn_picks]
        blend_insert_at = 1 + PREVIEW_N
        blend_preview_headers = (
            [""] + [f"col {_fmt_num(i)}" for i in range(PREVIEW_N)] + ["..."]
            + [f"col {_fmt_num(attn_total_dim - PREVIEW_N + i)}" for i in range(PREVIEW_N)]
        )
        blend_preview_rows = [
            (
                ["value"]
                + [_round(attn_concat[0, row, i].item(), 4) for i in range(PREVIEW_N)]
                + ["..."]
                + [_round(attn_concat[0, row, attn_total_dim - PREVIEW_N + i].item(), 4) for i in range(PREVIEW_N)]
            ),
            (
                ["head number"]
                + [_fmt_num(i // head_dim) for i in range(PREVIEW_N)]
                + ["..."]
                + [_fmt_num((attn_total_dim - PREVIEW_N + i) // head_dim) for i in range(PREVIEW_N)]
            ),
            (
                ["position in head"]
                + [_fmt_num(i % head_dim) for i in range(PREVIEW_N)]
                + ["..."]
                + [_fmt_num((attn_total_dim - PREVIEW_N + i) % head_dim) for i in range(PREVIEW_N)]
            ),
        ]
        blend_preview_headers[blend_insert_at:blend_insert_at] = [f"col {_fmt_num(i)}" for i in blend_extra_idx]
        blend_preview_rows[0][blend_insert_at:blend_insert_at] = [
            _round(attn_concat[0, row, i].item(), 4) for i in blend_extra_idx
        ]
        blend_preview_rows[1][blend_insert_at:blend_insert_at] = [_fmt_num(i // head_dim) for i in blend_extra_idx]
        blend_preview_rows[2][blend_insert_at:blend_insert_at] = [_fmt_num(i % head_dim) for i in blend_extra_idx]
        attn_weight_previews.append({
            "title": (
                f"Step {layer_num}l's full blend output, before o_proj (preview, token \"{tok}\", real values, "
                f"{_fmt_num(attn_total_dim)} numbers total)"
            ),
            "table": {
                "headers": blend_preview_headers,
                "rows": blend_preview_rows,
                "label_cols": 1,
                "highlight_cells": [[0, blend_insert_at, "pink"]],
            },
            "note": (
                f"The very first and very last numbers of the full {_fmt_num(attn_total_dim)}-number "
                "blend output (32 heads x 128), plus the 3 positions used below (columns "
                + ", ".join(_fmt_num(i) for i in blend_extra_idx)
                + "), inserted in their real ascending position - with which head and which position "
                "in that head each column belongs to. Unlike o_proj/down_proj above, this is NOT a "
                "fixed weight - it changes per token.\n\n"
                "Head 0's columns here (position in head 0-127) are the same \"weighted blend\" row "
                f"shown in step {layer_num}l's \"Where the blend comes from\" table - but that one was recomputed "
                "by hand (in float32) just to explain the math, while this table comes straight from "
                "the real model (in bfloat16). That's why a few numbers can differ by ~0.0001: display "
                "rounding on top of two slightly different computation paths to the same real value."
            ),
        })

        # Same idea as the blend-output preview above, but for the MLP's
        # squiggled output (no heads here - it's one flat vector per token).
        mlp_extra_idx = sorted(i for i, *_rest in mlp_picks)
        mlp_insert_at = 1 + PREVIEW_N
        mlp_preview_headers = (
            [""] + [f"col {_fmt_num(i)}" for i in range(PREVIEW_N)] + ["..."]
            + [f"col {_fmt_num(mlp_intermediate - PREVIEW_N + i)}" for i in range(PREVIEW_N)]
        )
        mlp_preview_row = (
            ["value"]
            + [_round(hidden_mlp[0, row, i].item(), 4) for i in range(PREVIEW_N)]
            + ["..."]
            + [_round(hidden_mlp[0, row, mlp_intermediate - PREVIEW_N + i].item(), 4) for i in range(PREVIEW_N)]
        )
        mlp_preview_headers[mlp_insert_at:mlp_insert_at] = [f"col {_fmt_num(i)}" for i in mlp_extra_idx]
        mlp_preview_row[mlp_insert_at:mlp_insert_at] = [
            _round(hidden_mlp[0, row, i].item(), 4) for i in mlp_extra_idx
        ]
        mlp_weight_previews.append({
            "title": (
                "MLP's squiggled output (= \"hidden_mlp\" from table at the bottom), before down_proj "
                f"(preview, token \"{tok}\", real values, {_fmt_num(mlp_intermediate)} numbers total)"
            ),
            "table": {
                "headers": mlp_preview_headers,
                "rows": [mlp_preview_row],
                "label_cols": 1,
                "highlight_cells": [[0, mlp_insert_at, "blue"]],
            },
            "note_parts": [
                {
                    "text": (
                        f"The very first and very last numbers of the full {_fmt_num(mlp_intermediate)}-number "
                        "MLP squiggled output, plus the 3 positions used below (columns "
                        + ", ".join(_fmt_num(i) for i in mlp_extra_idx)
                        + "), inserted in their real ascending position. Like the blend output above (and "
                        "unlike o_proj/down_proj), this is NOT a fixed weight - it changes per token."
                    ),
                },
                {"text": "\n\n"},
                {"text": "Where these numbers come from", "highlight": "blue"},
                {"text": "\n"},
                {
                    "text": (
                        f"\"a\" ({_fmt_num(self.lm.args.hidden_size)} numbers, the token after attention) is "
                        "normalized (post_attention_layernorm), then sent through TWO separate weight "
                        f"matrices at once - gate_proj and up_proj - each stretching it from "
                        f"{_fmt_num(self.lm.args.hidden_size)} to {_fmt_num(mlp_intermediate)} numbers. "
                        "Those two results are combined with a non-linear function called SwiGLU (the "
                        "\"squiggle\") - the result of that combination is exactly this table."
                    ),
                    "highlight": "orange",
                },
            ],
        })

        attn_breakdowns_extra = [
            {
                "title": "Where \"attention adds\" comes from",
                "table": {
                    "headers": ["token", "column", f"Step {layer_num}l's full blend output' column / o_proj's column", f"value from Step {layer_num}l's full blend output", "value from o_proj", f"= value from Step {layer_num}l's full blend output x value from o_proj"],
                    "rows": attn_contrib_rows,
                    "highlight_cells": [[0, 3, "pink"], [0, 4, "pink"], [len(attn_contrib_rows) - 1, 5]],
                },
                "note": f"The real biggest terms out of {_fmt_num(attn_total_dim)} ({num_heads} heads x {head_dim}) that get multiplied and summed into this number.",
            },
        ]
        mlp_adds_breakdown = {
            "title": "Where \"MLP adds\" comes from",
            "table": {
                "headers": ["token", "column", "MLP's squiggled output's column / down_proj's column", "value from MLP's squiggled output", "value from down_proj", "= value from MLP's squiggled output x value from down_proj"],
                "rows": mlp_contrib_rows,
                "highlight_cells": [[0, 3, "blue"], [0, 4, "red"], [len(mlp_contrib_rows) - 1, 5]],
            },
            "note": f"The real biggest terms out of {_fmt_num(mlp_intermediate)} that get multiplied and summed into this number.",
        }
        mlp_breakdowns_extra = []

        # One step deeper: how ONE cell of "MLP's squiggled output" itself
        # came to be - same real inputs (normed_a) sent through TWO separate
        # weight matrices (gate_proj, up_proj), then combined with SwiGLU.
        # Uses the smallest of the 3 example positions already picked above
        # (mlp_extra_idx[0]) so it's the exact same real column shown there.
        swiglu_col = mlp_extra_idx[0]
        gate_val = _round(gate[0, row, swiglu_col].item(), 4)
        up_val = _round(up[0, row, swiglu_col].item(), 4)
        hidden_val = _round(hidden_mlp[0, row, swiglu_col].item(), 4)
        neg_gate_val = _round(-gate[0, row, swiglu_col].item(), 4)
        exp_neg_gate_val = _round(math.exp(-gate[0, row, swiglu_col].item()), 4)
        sigmoid_denom_val = _round(1 + math.exp(-gate[0, row, swiglu_col].item()), 4)
        sigmoid_gate_val = _round(1 / (1 + math.exp(-gate[0, row, swiglu_col].item())), 4)
        silu_gate = _round(gate[0, row, swiglu_col].item() / (1 + math.exp(-gate[0, row, swiglu_col].item())), 4)

        gate_picks, gate_n, _ = _top_contributors(normed_a[0, row, :], gate_proj_dequant[swiglu_col, :])
        gate_picks = sorted(gate_picks, key=lambda p: p[0])
        gate_rows = [[tok, _fmt_num(swiglu_col), _fmt_num(i), val, w, c] for i, val, w, c in gate_picks]
        gate_rows.append([tok, _fmt_num(swiglu_col), f"... ({_fmt_num(gate_n - TOP_CONTRIBUTORS)} more, each small)", "", "", ""])
        gate_rows.append([tok, _fmt_num(swiglu_col), f"= sum of all {_fmt_num(gate_n)} (= gate, real value)", "", "", gate_val])

        up_picks, up_n, _ = _top_contributors(normed_a[0, row, :], up_proj_dequant[swiglu_col, :])
        up_picks = sorted(up_picks, key=lambda p: p[0])
        up_rows = [[tok, _fmt_num(swiglu_col), _fmt_num(i), val, w, c] for i, val, w, c in up_picks]
        up_rows.append([tok, _fmt_num(swiglu_col), f"... ({_fmt_num(up_n - TOP_CONTRIBUTORS)} more, each small)", "", "", ""])
        up_rows.append([tok, _fmt_num(swiglu_col), f"= sum of all {_fmt_num(up_n)} (= up, real value)", "", "", up_val])

        mlp_breakdowns_extra += [
            {
                "title": f"Where \"gate\" comes from (column {_fmt_num(swiglu_col)} of MLP's squiggled output)",
                "table": {
                    "headers": ["token", "column", "normed_a's column / gate_proj's column", "value from normed_a", "value from gate_proj", "= value from normed_a x value from gate_proj"],
                    "rows": gate_rows,
                    "highlight_cells": [[0, 3, "orange"], [0, 4, "orange"], [len(gate_rows) - 1, 5, "green"]],
                },
                "note": f"normed_a (the token after attention, normalized) x gate_proj's row {_fmt_num(swiglu_col)} - the real biggest terms out of {_fmt_num(gate_n)}.",
            },
            {
                "title": f"Where \"up\" comes from (column {_fmt_num(swiglu_col)} of MLP's squiggled output)",
                "table": {
                    "headers": ["token", "column", "normed_a's column / up_proj's column", "value from normed_a", "value from up_proj", "= value from normed_a x value from up_proj"],
                    "rows": up_rows,
                    "highlight_cells": [[0, 3, "pink"], [0, 4, "pink"], [len(up_rows) - 1, 5, "green"]],
                },
                "note": f"normed_a (the same token, same column) x up_proj's row {_fmt_num(swiglu_col)} - the real biggest terms out of {_fmt_num(up_n)}.",
            },
            {
                "title": f"How \"gate\" and \"up\" combine into hidden_mlp (SwiGLU, column {_fmt_num(swiglu_col)})",
                "table": {
                    "headers": ["gate", "silu(gate) = gate x sigmoid(gate)", "up", "= hidden_mlp (silu(gate) x up)"],
                    "rows": [[gate_val, silu_gate, up_val, hidden_val]],
                    "highlight_cells": [[0, 0, "green"], [0, 1, "green"], [0, 2, "green"], [0, 3, "blue"]],
                },
                "note_parts": [
                    {"text": "\"silu(gate)\" = "},
                    {"text": f"{silu_gate}", "highlight": "green"},
                    {
                        "text": (
                            f" comes ONLY from this row's own \"gate\" number ({gate_val}) above - "
                            "not from \"up\", not from any other table. Just this one formula, run on "
                            "that one number:\n\n"
                            f"1. sigmoid(gate) = 1 / (1 + e^(-gate)) = 1 / (1 + e^{neg_gate_val}) = "
                            f"1 / (1 + {exp_neg_gate_val}) = 1 / {sigmoid_denom_val} = {sigmoid_gate_val}\n\n"
                            f"2. silu(gate) = gate x sigmoid(gate) = {gate_val} x {sigmoid_gate_val} = "
                        ),
                    },
                    {"text": f"{silu_gate}", "highlight": "green"},
                    {
                        "text": (
                            "\n\nsigmoid always squashes any number into the 0-1 range, so silu is "
                            "\"gate, softly gated by its own sign/size\". This exact number is the one "
                            "highlighted in \"MLP's squiggled output\" above."
                        ),
                    },
                ],
            },
            mlp_adds_breakdown,
        ]

        # Extend the o_proj weight preview (built above, before these 3
        # columns were known) with the exact 3 columns used by the biggest
        # contributors in "Where attention adds comes from", highlighted -
        # same real matrix, same real numbers, just adding the columns that
        # matter for THIS worked example on top of the standard first-5/
        # last-5 preview.
        o_proj_extra_idx = [i for i, _val, _w, _c in attn_picks]
        o_proj_rows_total = o_proj_dequant.shape[0]
        o_proj_table = attn_weight_previews[0]["table"]
        insert_at = 1 + PREVIEW_N  # right after "row #" + the first-5 columns, before "..."
        o_proj_table["headers"][insert_at:insert_at] = [f"col {_fmt_num(i)}" for i in o_proj_extra_idx]
        preview_row_order = (
            list(range(PREVIEW_N)) + [None] + list(range(o_proj_rows_total - PREVIEW_N, o_proj_rows_total))
        )
        for r_idx, actual_row in enumerate(preview_row_order):
            if actual_row is None:
                o_proj_table["rows"][r_idx][insert_at:insert_at] = ["..."] * len(o_proj_extra_idx)
            else:
                o_proj_table["rows"][r_idx][insert_at:insert_at] = [
                    _round(o_proj_dequant[actual_row, c].item(), 4) for c in o_proj_extra_idx
                ]
        o_proj_table.setdefault("highlight_cells", [])
        o_proj_table["highlight_cells"].append([0, insert_at, "pink"])  # lowest position (o_proj_extra_idx sorted ascending)

        # Same idea, same real matrix, for down_proj - the 3 columns used by
        # the biggest contributors in "Where MLP adds comes from".
        down_proj_extra_idx = mlp_extra_idx
        down_proj_rows_total = down_proj_dequant.shape[0]
        down_proj_table = mlp_weight_previews[0]["table"]
        down_proj_insert_at = 1 + PREVIEW_N
        down_proj_table["headers"][down_proj_insert_at:down_proj_insert_at] = [
            f"col {_fmt_num(i)}" for i in down_proj_extra_idx
        ]
        down_proj_preview_row_order = (
            list(range(PREVIEW_N)) + [None] + list(range(down_proj_rows_total - PREVIEW_N, down_proj_rows_total))
        )
        for r_idx, actual_row in enumerate(down_proj_preview_row_order):
            if actual_row is None:
                down_proj_table["rows"][r_idx][down_proj_insert_at:down_proj_insert_at] = ["..."] * len(down_proj_extra_idx)
            else:
                down_proj_table["rows"][r_idx][down_proj_insert_at:down_proj_insert_at] = [
                    _round(down_proj_dequant[actual_row, c].item(), 4) for c in down_proj_extra_idx
                ]
        down_proj_table.setdefault("highlight_cells", [])
        down_proj_table["highlight_cells"].append([0, down_proj_insert_at, "red"])  # lowest position (down_proj_extra_idx sorted ascending)

        # gate_proj/up_proj: same fixed-weight idea as o_proj/down_proj above.
        # Unlike those two, the real row used by "Where gate/up comes from"
        # (row swiglu_col, e.g. 1 222) is far outside the default
        # first-5/last-5 preview window, so - on top of inserting the 3
        # extra columns used there - that exact ROW is inserted too, right
        # after the first 5 rows.
        mlp_weight_previews.append({
            "title": f"gate_proj weight matrix (real values, shape {list(gate_proj_dequant.shape)})",
            "table": _matrix_preview_table(gate_proj_dequant),
        })
        mlp_weight_previews.append({
            "title": f"up_proj weight matrix (real values, shape {list(up_proj_dequant.shape)})",
            "table": _matrix_preview_table(up_proj_dequant),
        })
        gate_proj_idx_in_list = len(mlp_weight_previews) - 2
        up_proj_idx_in_list = len(mlp_weight_previews) - 1

        def _insert_example_row(table, matrix, extra_idx, example_row, color="orange"):
            cols_total = matrix.shape[1]
            insert_at = 1 + PREVIEW_N
            table["headers"][insert_at:insert_at] = [f"col {_fmt_num(i)}" for i in extra_idx]
            rows_total = matrix.shape[0]
            row_order = list(range(PREVIEW_N)) + [None] + list(range(rows_total - PREVIEW_N, rows_total))
            for r_idx, actual_row in enumerate(row_order):
                if actual_row is None:
                    table["rows"][r_idx][insert_at:insert_at] = ["..."] * len(extra_idx)
                else:
                    table["rows"][r_idx][insert_at:insert_at] = [
                        _round(matrix[actual_row, c].item(), 4) for c in extra_idx
                    ]
            new_row = (
                [_fmt_num(example_row)]
                + [_round(matrix[example_row, i].item(), 4) for i in range(PREVIEW_N)]
                + ["..."]
                + [_round(matrix[example_row, cols_total - PREVIEW_N + i].item(), 4) for i in range(PREVIEW_N)]
            )
            new_row[insert_at:insert_at] = [_round(matrix[example_row, i].item(), 4) for i in extra_idx]
            table["rows"].insert(PREVIEW_N, new_row)
            table.setdefault("highlight_cells", [])
            table["highlight_cells"].append([PREVIEW_N, insert_at, color])

        gate_extra_idx = [i for i, *_rest in gate_picks]
        up_extra_idx = [i for i, *_rest in up_picks]
        _insert_example_row(mlp_weight_previews[gate_proj_idx_in_list]["table"], gate_proj_dequant, gate_extra_idx, swiglu_col)
        _insert_example_row(mlp_weight_previews[up_proj_idx_in_list]["table"], up_proj_dequant, up_extra_idx, swiglu_col, color="pink")

        # normed_a: the real input to BOTH gate_proj and up_proj above - same
        # idea as the blend-output/MLP-squiggled-output previews, but this
        # one feeds two different downstream tables, so it shows all 6
        # positions used by either one (gate's 3 + up's 3), inserted in
        # their real ascending position.
        normed_a_extra_idx = sorted(set(gate_extra_idx) | set(up_extra_idx))

        # Worked example for "a" (how it's built from input value + attention
        # adds) - one row for the main example column, plus a row for each
        # of the real tracked columns used by the "a" full-vector preview
        # below, so the viewer sees more than a single cell get summed.
        a_sum_cols = [c for c in normed_a_extra_idx if c != col]
        a_sum_rows = [[tok, _fmt_num(col), emb_v, attn_v, a_v]]
        for extra_col in a_sum_cols:
            a_sum_rows.append([
                tok, _fmt_num(extra_col),
                _round(h_in[0, row, extra_col].item(), 4),
                _round(attn_out[0, row, extra_col].item(), 4),
                _round(a[0, row, extra_col].item(), 4),
            ])
        a_sum_breakdown = {
            "title": "Worked example: exactly how \"a\" is built",
            "table": {
                "headers": ["token", "column", "input value", "attention adds", "= a (after attention)"],
                "rows": a_sum_rows,
                "highlight_cells": [[0, 4]],
            },
            "note": (
                "input value + attention's contribution = \"a\", at several real columns (tiny gaps "
                "are display rounding, plus real bfloat16 rounding of the sum itself). \"= a (after "
                "attention)\" is the same real numbers shown in the full vector preview below, at "
                "these exact columns."
            ),
        }

        # Step 1q's summary table - same rows/columns as step 1n's "a"
        # worked example above (main example column + the same real tracked
        # extra columns), just carried all the way through to "MLP adds"
        # and "= output value" too.
        summary_rows = [breakdown_rows[0]]
        for extra_col in a_sum_cols:
            summary_rows.append([
                tok, _fmt_num(extra_col),
                _round(h_in[0, row, extra_col].item(), 4),
                _round(attn_out[0, row, extra_col].item(), 4),
                _round(a[0, row, extra_col].item(), 4),
                _round(mlp_out[0, row, extra_col].item(), 4),
                _round(h_out[0, row, extra_col].item(), 4),
            ])
        summary_breakdown = {
            "title": "Worked example: exactly how two numbers changed",
            "table": {
                "headers": ["token", "column", "input value", "attention adds", "a (after attention)", "MLP adds", "= output value"],
                "rows": summary_rows,
                "highlight_cells": [[0, 3], [0, 5], [0, 6]],
            },
            "note": (
                "input value + attention's contribution + MLP's contribution = output value (tiny gaps "
                "are display rounding). \"= output value\" is the real activation table at the END of "
                "this layer - the same table shown in the NEXT step (the layer's \"r\" step)."
            ),
        }

        # "a" itself, full vector (so the real number behind "a (after
        # attention)" is visible in context, not just that one cell) - same
        # 6 positions inserted as normed_a below, so the two tables can be
        # compared value-by-value at the exact same columns.
        a_total = a.shape[-1]
        a_insert_at = 1 + PREVIEW_N
        a_headers = (
            [""] + [f"col {_fmt_num(i)}" for i in range(PREVIEW_N)] + ["..."]
            + [f"col {_fmt_num(a_total - PREVIEW_N + i)}" for i in range(PREVIEW_N)]
        )
        a_row = (
            ["value"]
            + [_round(a[0, row, i].item(), 4) for i in range(PREVIEW_N)]
            + ["..."]
            + [_round(a[0, row, a_total - PREVIEW_N + i].item(), 4) for i in range(PREVIEW_N)]
        )
        a_headers[a_insert_at:a_insert_at] = [f"col {_fmt_num(i)}" for i in normed_a_extra_idx]
        a_row[a_insert_at:a_insert_at] = [_round(a[0, row, i].item(), 4) for i in normed_a_extra_idx]
        anorm_weight_previews = []
        anorm_weight_previews.append({
            "title": f"a (after attention), full vector (preview, token \"{tok}\", real values, {_fmt_num(a_total)} numbers total)",
            "table": {
                "headers": a_headers,
                "rows": [a_row],
                "label_cols": 1,
                "highlight_cells": [[0, 1]],
            },
            "note": (
                f"\"a (after attention)\" is column 0 of this real {_fmt_num(a_total)}-number vector - "
                "the exact same value shown in the Worked example table. This is the real input to "
                "post_attention_layernorm below (its output is normed_a)."
            ),
        })

        pa_ln_weight = layer.post_attention_layernorm.weight
        rms_a_per_token = mx.sqrt(mx.mean(a.astype(mx.float32) ** 2, axis=-1))
        mx.eval(pa_ln_weight, rms_a_per_token)
        pa_ln_weight_preview = {
            "title": f"post_attention_layernorm weight (real values, {_fmt_num(pa_ln_weight.shape[0])} numbers - one shared row, not a token table)",
            "table": _vector_preview_table(pa_ln_weight, "weight"),
        }
        pa_ln_table = pa_ln_weight_preview["table"]
        pa_ln_insert_at = 1 + PREVIEW_N
        pa_ln_table["headers"][pa_ln_insert_at:pa_ln_insert_at] = [f"pos {_fmt_num(i)}" for i in normed_a_extra_idx]
        pa_ln_table["rows"][0][pa_ln_insert_at:pa_ln_insert_at] = [
            _round(pa_ln_weight[i].item(), 4) for i in normed_a_extra_idx
        ]
        pa_norm_rows = []
        for ex_row, ex_col in example_positions:
            a_v_raw = a[0, ex_row, ex_col].item()
            a_v = _round(a_v_raw, 4)
            rms_v_raw = rms_a_per_token[0, ex_row].item()
            rms_v = _round(rms_v_raw, 4)
            w_v_raw = pa_ln_weight[ex_col].item()
            w_v = _round(w_v_raw, 4)
            normed_v = _round(normed_a[0, ex_row, ex_col].item(), 4)
            pa_norm_rows.append([tok, _fmt_num(ex_col), a_v, rms_v, w_v, normed_v])
        anorm_breakdown = {
            "title": "Worked example: a[i] / RMS x weight[i] = normed_a[i]",
            "table": {
                "headers": ["token", "column", "a[i]", "RMS (whole token, of a)", "weight[i] (post_attention_layernorm)", "= normed_a[i]"],
                "rows": pa_norm_rows,
                "highlight_cells": [[0, 2], [0, 3], [0, 4], [0, 5]],
            },
            "note_parts": [
                {
                    "text": (
                        f"Exactly the same RMSNorm formula as input_layernorm (step {layer_num}a) - just applied "
                        "to \"a\" (the token after attention) with this layer's OWN post_attention_layernorm "
                        "weight, instead of to the embedding with input_layernorm's weight.\n\n"
                        "How the last row's number came out - general formula, then with our real numbers:\n\n"
                        "normed_a[i] = a[i] / RMS x weight[i]\n\n"
                        f"normed_a[i] = {_fmt_formula_num(a_v_raw, a_v)} / {_fmt_formula_num(rms_v_raw, rms_v)} "
                        f"x {_fmt_formula_num(w_v_raw, w_v)} = "
                    ),
                },
                {"text": f"{normed_v}", "highlight": True},
                {"text": _formula_rounding_note(
                    ("a[i]", a_v_raw, a_v), ("RMS", rms_v_raw, rms_v), ("weight[i]", w_v_raw, w_v),
                )},
            ],
        }
        anorm_weight_previews.append(pa_ln_weight_preview)

        # Same "Where RMS came from" breakdown as this layer's own input_layernorm (rms_breakdowns_extra
        # above), just computed from "a" instead of the embedding.
        anorm_breakdowns_extra = []
        seen_rows_a = set()
        rms_preview_n_a = min(PREVIEW_N, 5)
        hidden_n_a = a.shape[-1]
        for ex_row, _ex_col in example_positions:
            if ex_row in seen_rows_a:
                continue
            seen_rows_a.add(ex_row)
            ex_tok = repr(tokens_str[ex_row])[1:-1]
            a_row_vec = a[0, ex_row, :].astype(mx.float32)
            sq_a = a_row_vec ** 2
            mx.eval(sq_a)
            sq_a_rows = [
                [ex_tok, _fmt_num(k), _round(a_row_vec[k].item(), 4), _round(sq_a[k].item(), 6)]
                for k in range(rms_preview_n_a)
            ]
            sq_a_rows.append([ex_tok, f"... ({_fmt_num(hidden_n_a - rms_preview_n_a)} more terms)", "", ""])
            sum_sq_a = _round(sq_a.sum().item(), 4)
            mean_sq_a = _round(sum_sq_a / hidden_n_a, 6)
            rms_v_a = _round(rms_a_per_token[0, ex_row].item(), 4)
            sq_a_rows.append([ex_tok, f"sum of all {_fmt_num(hidden_n_a)} squares", "", sum_sq_a])
            sq_a_rows.append([ex_tok, f"mean = sum / {_fmt_num(hidden_n_a)}", "", mean_sq_a])
            sq_a_rows.append([ex_tok, "RMS = sqrt(mean)", "", rms_v_a])
            anorm_breakdowns_extra.append({
                "title": f"Where RMS = {rms_v_a} came from (token \"{ex_tok}\")",
                "table": {
                    "headers": ["token", "position / step", "a[i]", "a[i]^2"],
                    "rows": sq_a_rows,
                    "highlight_cells": [[len(sq_a_rows) - 1, 3]],
                },
                "note": f"Same RMS (Root Mean Square) recipe as {layer_num}a, but computed from \"a\" (the token after attention), not the embedding.",
            })

        # normed_a's full per-prompt table (below) now carries these same
        # extra tracked columns (gate's 3 + up's 3) directly, via
        # _token_weights_table's extra_col - no separate single-token
        # preview needed here any more.

        q_proj_weight_preview = {
            "title": f"q_proj weight matrix (real values, shape {list(q_proj_dequant.shape)})",
            "table": _matrix_preview_table(q_proj_dequant, highlight_first_cell=True),
        }
        k_proj_weight_preview = {
            "title": f"k_proj weight matrix (real values, shape {list(k_proj_dequant.shape)})",
            "table": _matrix_preview_table(k_proj_dequant, highlight_first_cell=True),
        }
        v_proj_weight_preview = {
            "title": f"v_proj weight matrix (real values, shape {list(v_proj_dequant.shape)})",
            "table": _matrix_preview_table(v_proj_dequant, highlight_first_cell=True),
        }

        return (h_out, attn_out, mlp_out, normed_a,
                summary_breakdown, a_sum_breakdown,
                attn_weight_previews, attn_breakdowns_extra,
                anorm_weight_previews, anorm_breakdown, anorm_breakdowns_extra, normed_a_extra_idx,
                mlp_weight_previews, mlp_breakdowns_extra,
                num_heads, mlp_intermediate,
                x, norm_weight_preview, norm_breakdown, rms_breakdowns_extra,
                queries_head0, attn_score_breakdown, attn_score_extra,
                queries_raw, q_proj_weight_preview, qproj_terms_breakdown,
                keys_raw, k_proj_weight_preview, kproj_terms_breakdown,
                values_raw, v_proj_weight_preview, vproj_terms_breakdown,
                q_head0_raw, k_head0_raw, v_head0_raw,
                q_norm_weight_preview, q_norm_breakdown, q_norm_extra,
                k_norm_weight_preview, k_norm_breakdown, k_norm_extra,
                q_normed_head0, k_normed_head0,
                keys_head0_rope, q_rope_breakdown, q_rope_extra, k_rope_breakdown, k_rope_extra)

    def _compute_next_token_steps_qwen3(self) -> list[dict]:
        inputs = mx.array([self.next_forward_ids])
        h = self.lm.model.embed_tokens(inputs)
        mx.eval(h)
        step_num = self.generated_count + 1
        is_prefill_step = step_num == 1

        hidden_size = h.shape[-1]

        # Only one worked example (column 0), on purpose, so every breakdown
        # stays simple to follow. Picks the 3rd real PROMPT token rather than
        # the 1st: the 1st token can only ever attend to itself (nothing
        # precedes it under the causal mask), so its attention breakdown
        # would show no real mixing - falls back to the last real prompt
        # token if the prompt has fewer than 3 tokens. Every table in this
        # step (embedding, normalization, attention, layer output) highlights
        # this exact same token, so there's only ever ONE example to follow,
        # never two different ones.
        if is_prefill_step:
            example_positions = [(self.example_row, 0)]
            highlight_first_row, highlight_last_row = self.example_row, self.example_row
        else:
            example_positions = [(0, 0)]
            highlight_first_row, highlight_last_row = None, None

        embedding_step = {
            "phase": "embedding",
            "title": "Embedding",
            "shape": list(h.shape),
            "table": _token_weights_table(
                self.next_forward_ids, self.tokenizer, h,
                highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
            ),
            "formula": "embedding_vector = EmbeddingTable[token_id]  (a table lookup, no computation)",
            "explanation": (
                f"Each token's row is looked up from the embedding table ({_fmt_num(hidden_size)} numbers "
                "per token, learned once during training) - no math yet, just a copy."
            ),
        }

        embedding_h = h  # keep the pre-layer values so we can show a real before/after breakdown
        mask = create_attention_mask(h, self.cache[0])
        num_layers = len(self.lm.model.layers)

        # Fixed choices this model was built with (same for every layer) -
        # used to explain WHY q_proj/k_proj have the number of rows they do.
        num_q_heads = self.lm.args.num_attention_heads
        num_kv_heads = self.lm.args.num_key_value_heads
        head_dim = self.lm.args.head_dim
        q_dim = num_q_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        # Pre-formatted strings for the step text below - computed once from
        # THIS model's real config, so switching models changes every number
        # in every step's wording, not just the tables.
        hs_s = _fmt_num(hidden_size)
        q_dim_s = _fmt_num(q_dim)
        kv_dim_s = _fmt_num(kv_dim)
        head_dim_s = _fmt_num(head_dim)
        num_q_heads_s = _fmt_num(num_q_heads)
        num_kv_heads_s = _fmt_num(num_kv_heads)

        tokens_str = self.tokenizer.convert_ids_to_tokens(self.next_forward_ids)

        layer_formula = (
            "a = h + Attention(RMSNorm(h))   <- attention lets the token 'look at' earlier tokens\n"
            "h' = a + MLP(RMSNorm(a))        <- the MLP then processes that result further"
        )

        # Walk every layer one at a time (instead of jumping straight to the
        # last one) so the viewer can step through each as its own slide, with
        # a real worked-example breakdown after every one - plus a "skip to
        # last layer" shortcut past the repetitive middle.
        layer_steps = []
        h = embedding_h
        layer_last_out = None
        for i in range(num_layers):
            layer = self.lm.model.layers[i]
            cache_i = self.cache[i]
            is_last_layer = i == num_layers - 1
            layer_num = num_layers if is_last_layer else i + 1
            (h, attn_out, mlp_out, normed_a,
             summary_breakdown, a_sum_breakdown,
             attn_weight_previews, attn_breakdowns_extra,
             anorm_weight_previews, anorm_breakdown, anorm_breakdowns_extra, normed_a_extra_idx,
             mlp_weight_previews, mlp_breakdowns_extra,
             num_heads, mlp_intermediate,
             x_normed, norm_weight_preview, norm_breakdown, rms_breakdowns_extra,
             queries_head0, attn_score_breakdown, attn_score_extra,
             queries_raw, q_proj_weight_preview, qproj_terms_breakdown,
             keys_raw, k_proj_weight_preview, kproj_terms_breakdown,
             values_raw, v_proj_weight_preview, vproj_terms_breakdown,
             q_head0_raw, k_head0_raw, v_head0_raw,
             q_norm_weight_preview, q_norm_breakdown, q_norm_extra,
             k_norm_weight_preview, k_norm_breakdown, k_norm_extra,
             q_normed_head0, k_normed_head0,
             keys_head0_rope, q_rope_breakdown, q_rope_extra, k_rope_breakdown, k_rope_extra) = self._qwen3_layer_breakdown(
                layer, cache_i, h, mask, example_positions, tokens_str, layer_num
            )
            if is_last_layer:
                layer_last_out = h
                title = f"Layer {num_layers} of {num_layers} (last)"
            else:
                title = f"Layer {i + 1} of {num_layers}"
            # Each layer is broken into the same 6 slides every time - label
            # them "1a".."1f" (next layer: "2a".."2f", etc.) purely so it's
            # obvious they're all still sub-steps of ONE layer, not 6 separate
            # layers.
            layer_steps.append({
                "phase": "layer_norm",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}a) - activation table after normalization (input_layernorm)",
                "shape": list(x_normed.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, x_normed,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                ),
                "formula": (
                    f"normalized[i] = {'embedding[i]' if layer_num == 1 else f'h[i] from step {layer_num - 1}r'} "
                    "/ RMS(whole token) x weight[i]   (RMSNorm, before q_proj/k_proj/v_proj)"
                ),
                "explanation": (
                    "Before this layer's attention, every token's numbers are rescaled so they don't "
                    f"explode or vanish after passing through all {_fmt_num(num_layers)} stacked layers. RMS "
                    "stands for Root Mean Square: square every number, take the average of those squares, then "
                    "take the square root - that gives one number measuring roughly \"how big\" this token's "
                    "numbers are overall. It's a single number computed fresh per token (from that token's own "
                    "values), so it differs token to token and layer to layer. The weight vector below, however, "
                    "belongs to THIS LAYER only - it is the exact same row for every token that passes through "
                    "this layer."
                    + ("" if is_prefill_step else (
                        "\n\nOnly ONE row (the newly generated token) is shown here, and in every other table "
                        "through the rest of this layer and every following layer: thanks to the KV cache, the "
                        "model doesn't need to recompute the whole prompt again for each new token - only the "
                        "brand-new token gets a fresh forward pass through embedding and every layer, reusing "
                        "every earlier token's keys/values already stored from the previous steps."
                    ))
                ),
                "weight_previews": [norm_weight_preview],
                "breakdown": norm_breakdown,
                "breakdowns_extra": rms_breakdowns_extra,
            })
            layer_steps.append({
                "phase": "q_proj",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}b) - activation table changed according to q_proj table (parallel with k_proj/v_proj - same input as {layer_num}a)",
                "formula": (
                    f"For each of the {q_dim_s} output numbers: multiply the token's {hs_s} numbers one-by-one "
                    f"against one row of q_proj ({hs_s} weights), then add up all {hs_s} results into ONE "
                    "new number.\n"
                    "(written in math shorthand: query_raw = normalized @ q_proj_weight^T)"
                ),
                "explanation": (
                    "In plain words: the q_proj table of numbers already exists, fixed, before this "
                    f"token even shows up. For our token, take its {hs_s} numbers and line them up "
                    "against ONE row of that table at a time - multiply each one by its matching "
                    f"number in that row, then add up all {hs_s} results into ONE new number. Do that "
                    f"for all {q_dim_s} rows (one row at a time) and you get {q_dim_s} new numbers for this "
                    f"token - that's the FULL query, before it gets split into {num_q_heads_s} smaller pieces "
                    "(\"heads\"), tidied up (q_norm), and rotated (RoPE) in the next step.\n"
                    f"Why {q_dim_s} rows, not some other number? This model has {num_q_heads_s} "
                    f"query \"heads\" running in parallel, each needing its own {head_dim_s}-number "
                    f"slice - {num_q_heads_s} x {head_dim_s} = {q_dim_s}. "
                    "Fixed choices made when this model was built, not something computed per token."
                ),
                "weight_previews": [q_proj_weight_preview, qproj_terms_breakdown],
                "trailing_table": {
                    "title": "Activation table changed according to q_proj table (raw query numbers, before heads/RoPE) - the real result of summing every row above",
                    "shape": list(queries_raw.shape),
                    "table": _token_weights_table(
                        self.next_forward_ids, self.tokenizer, queries_raw,
                        highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                    ),
                },
            })
            layer_steps.append({
                "phase": "k_proj",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}c) - activation table changed according to k_proj table (parallel with q_proj/v_proj - same input as {layer_num}a)",
                "formula": (
                    f"For each of the {kv_dim_s} output numbers: multiply the SAME token's {hs_s} numbers "
                    f"(same ones q_proj just used) one-by-one against one row of k_proj ({hs_s} "
                    f"weights), then add up all {hs_s} results into ONE new number.\n"
                    "(written in math shorthand: key_raw = normalized @ k_proj_weight^T)"
                ),
                "explanation": (
                    "In plain words: this runs in parallel with q_proj, not after it - both start "
                    f"from the exact same {hs_s} normalized numbers for this token, just multiplied "
                    "against a DIFFERENT weight table (k_proj instead of q_proj). This is the FULL "
                    "key, before it gets split into heads, k_norm'd and rotated by RoPE.\n"
                    f"Why {kv_dim_s} rows here, but {q_dim_s} for q_proj? This model only has {num_kv_heads_s} "
                    f"key/value \"heads\" (not {num_q_heads_s} like query) - several query heads end up "
                    f"sharing the SAME key (a trick called grouped-query attention, used to save memory) "
                    f"- {num_kv_heads_s} x {head_dim_s} = {kv_dim_s}. "
                    f"Same head size ({head_dim_s}) either way, just fewer heads."
                ),
                "weight_previews": [k_proj_weight_preview, kproj_terms_breakdown],
                "trailing_table": {
                    "title": "Activation table changed according to k_proj table (raw key numbers, before heads/RoPE) - the real result of summing every row above",
                    "shape": list(keys_raw.shape),
                    "table": _token_weights_table(
                        self.next_forward_ids, self.tokenizer, keys_raw,
                        highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                    ),
                },
            })
            layer_steps.append({
                "phase": "v_proj",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}d) - activation table changed according to v_proj table (parallel with q_proj/k_proj - same input as {layer_num}a)",
                "formula": (
                    f"For each of the {kv_dim_s} output numbers: multiply the SAME token's {hs_s} numbers "
                    f"(same ones q_proj and k_proj just used) one-by-one against one row of v_proj "
                    f"({hs_s} weights), then add up all {hs_s} results into ONE new number.\n"
                    "(written in math shorthand: value_raw = normalized @ v_proj_weight^T)"
                ),
                "explanation": (
                    "In plain words: this runs in parallel with q_proj and k_proj too - all three "
                    f"start from the exact same {hs_s} normalized numbers for this token, just "
                    "multiplied against a DIFFERENT weight table (v_proj instead of q_proj/k_proj). "
                    "This is the token's real CONTENT - what actually gets passed on and blended "
                    "into other tokens' outputs, once attention decides how much of it to use.\n"
                    f"Why {kv_dim_s} rows, same as k_proj? Value uses the same {num_kv_heads_s} "
                    f"key/value \"heads\" as key does (grouped-query attention shares heads between "
                    f"key and value together) - {num_kv_heads_s} x {head_dim_s} = "
                    f"{kv_dim_s}. Unlike query/key, value never goes through "
                    "q_norm/k_norm or RoPE - it's used as-is."
                ),
                "weight_previews": [v_proj_weight_preview, vproj_terms_breakdown],
                "trailing_table": {
                    "title": "Activation table changed according to v_proj table (raw value numbers, before heads) - the real result of summing every row above",
                    "shape": list(values_raw.shape),
                    "table": _token_weights_table(
                        self.next_forward_ids, self.tokenizer, values_raw,
                        highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                    ),
                },
            })
            layer_steps.append({
                "phase": "q_split",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}e) - splitting the q_proj table ({layer_num}b) into {_fmt_num(num_q_heads)} heads - showing head 0 only",
                "shape": list(q_head0_raw.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, q_head0_raw,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                ),
                "formula": f"head 0 = query_raw[0 : {_fmt_num(head_dim)}]   (just a slice - no multiplying, no adding)",
                "explanation": (
                    f"No computation happens here at all - the big {_fmt_num(num_q_heads * head_dim)}-number "
                    f"query table from step {layer_num}b is simply cut into {_fmt_num(num_q_heads)} equal pieces of "
                    f"{_fmt_num(head_dim)} numbers each (\"heads\"). This table shows piece #0 (head 0) only - "
                    f"its \"value 0\" is EXACTLY the same number as \"value 0\" in the {layer_num}b table, nothing changed. "
                    f"Head 1 would be the next {_fmt_num(head_dim)} numbers, head 2 the next after that, and so on."
                ),
            })
            layer_steps.append({
                "phase": "k_split",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}f) - splitting the k_proj table ({layer_num}c) into {_fmt_num(num_kv_heads)} heads - showing head 0 only",
                "shape": list(k_head0_raw.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, k_head0_raw,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                ),
                "formula": f"head 0 = key_raw[0 : {_fmt_num(head_dim)}]   (just a slice - no multiplying, no adding)",
                "explanation": (
                    f"Same idea as the previous slide, now for key: the {_fmt_num(num_kv_heads * head_dim)}-number "
                    f"key table from step {layer_num}c is cut into {_fmt_num(num_kv_heads)} equal pieces of {_fmt_num(head_dim)} "
                    f"numbers each. This table shows piece #0 (head 0) only - again, \"value 0\" here is EXACTLY "
                    f"\"value 0\" from the {layer_num}c table, unchanged."
                ),
            })
            layer_steps.append({
                "phase": "v_split",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}g) - splitting the v_proj table ({layer_num}d) into {_fmt_num(num_kv_heads)} heads - showing head 0 only",
                "shape": list(v_head0_raw.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, v_head0_raw,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                ),
                "formula": f"head 0 = value_raw[0 : {_fmt_num(head_dim)}]   (just a slice - no multiplying, no adding)",
                "explanation": (
                    f"Same idea again, now for value: the {_fmt_num(num_kv_heads * head_dim)}-number value table "
                    f"from step {layer_num}d is cut into {_fmt_num(num_kv_heads)} equal pieces of {_fmt_num(head_dim)} numbers "
                    f"each. This table shows piece #0 (head 0) only - \"value 0\" here is EXACTLY \"value 0\" from "
                    f"the {layer_num}d table, unchanged. After this slide, all three (query/key/value heads) are ready for "
                    f"the next step - q_norm/k_norm, then RoPE."
                ),
            })
            layer_steps.append({
                "phase": "q_norm",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}h) - activation table after q_norm (applied to all {num_q_heads_s} tables from {layer_num}e - tracking table 0)",
                "shape": list(q_normed_head0.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, q_normed_head0,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                    extra_col=head_dim // 2,
                ),
                "formula": f"normalized_query[i] = head0_query[i] / RMS(this head's {head_dim_s} numbers) x q_norm_weight[i]   (same recipe as {layer_num}a)",
                "explanation": (
                    f"Same idea as step {layer_num}a (RMSNorm - RMS = Root Mean Square: square every number, average the "
                    "squares, take the square root), just applied again - this time only to the "
                    f"{head_dim_s} numbers of query head 0 (from step {layer_num}e), not the whole token. "
                    f"There is only ONE q_norm weight table in this whole layer ({head_dim_s} numbers) - and that "
                    f"exact same table gets reused, unchanged, for EVERY one of the {num_q_heads_s} "
                    f"query heads (head 0, head 1, ... head {_fmt_num(num_q_heads - 1)} all use it identically)."
                ),
                "weight_previews": [q_norm_weight_preview],
                "breakdown": q_norm_breakdown,
                "breakdowns_extra": [q_norm_extra] if q_norm_extra else [],
            })
            layer_steps.append({
                "phase": "k_norm",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}i) - activation table after k_norm (applied to all {num_kv_heads_s} tables from {layer_num}f - tracking table 0)",
                "shape": list(k_normed_head0.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, k_normed_head0,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                    extra_col=head_dim // 2,
                ),
                "formula": f"normalized_key[i] = head0_key[i] / RMS(this head's {head_dim_s} numbers) x k_norm_weight[i]   (same recipe as {layer_num}a)",
                "explanation": (
                    "Same idea as the previous slide (RMS = Root Mean Square), now for key - this time only the "
                    f"{head_dim_s} numbers of key head 0 (from step {layer_num}f), not the whole token. "
                    f"There is only ONE k_norm weight table in this whole layer ({head_dim_s} numbers) - and that "
                    f"exact same table gets reused, unchanged, for EVERY one of the {num_kv_heads_s} "
                    f"key heads. Value has no norm at all - it skips straight from {layer_num}g to the attention math."
                ),
                "weight_previews": [k_norm_weight_preview],
                "breakdown": k_norm_breakdown,
                "breakdowns_extra": [k_norm_extra] if k_norm_extra else [],
            })
            layer_steps.append({
                "phase": "q_rope",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}j) - activation table after RoPE (query, applied to all {num_q_heads_s} tables from {layer_num}h - tracking table 0)",
                "shape": list(queries_head0.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, queries_head0,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                    extra_col=head_dim // 2, highlight_extra_col=True,
                ),
                "formula": (
                    f"post_rope_query[i] = rotate(q_norm_query[i], q_norm_query[i+{_fmt_num(head_dim // 2)}], "
                    "position, base)   (no weight table - just this token's position + a fixed formula)"
                ),
                "explanation": (
                    "RoPE (Rotary Position Embedding) is the only step so far that is NOT a lookup against "
                    "a learned weight table - it only uses the token's own position in the sentence (1st "
                    "word, 2nd word, ...) and a fixed formula. It rotates numbers in PAIRS: position i is "
                    f"paired with position i+{_fmt_num(head_dim // 2)} (exactly half the head apart), and how much "
                    "they rotate depends only on the token's position - so the SAME word at a different "
                    f"position ends up with different numbers here. This applies to all {num_q_heads_s} query "
                    "tables (and, next slide, all key tables) - value is never touched by RoPE at all."
                ),
                "breakdown": q_rope_breakdown,
                "breakdowns_extra": [q_rope_extra] if q_rope_extra else [],
            })
            layer_steps.append({
                "phase": "k_rope",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}k) - activation table after RoPE (key, applied to all {num_kv_heads_s} tables from {layer_num}i - tracking table 0)",
                "shape": list(keys_head0_rope.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, keys_head0_rope,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                    extra_col=head_dim // 2, highlight_extra_col=True,
                ),
                "formula": (
                    f"post_rope_key[i] = rotate(k_norm_key[i], k_norm_key[i+{_fmt_num(head_dim // 2)}], "
                    "position, base)   (same formula as the previous slide, same position per token)"
                ),
                "explanation": (
                    "Same recipe as the previous slide, now for key - same position per token, same "
                    f"pairing rule, same fixed formula, no weight table. Applies to all {num_kv_heads_s} key "
                    "tables. After this slide, query and key are both position-aware and ready for the real "
                    f"attention math (next slide) - value still hasn't been touched since step {layer_num}g."
                ),
                "breakdown": k_rope_breakdown,
                "breakdowns_extra": [k_rope_extra] if k_rope_extra else [],
            })
            layer_steps.append({
                "phase": "attention_qkv",
                "is_last_layer": is_last_layer,
                "title": (
                    f"{title} ({layer_num}l) - no activation table changes here (the {num_q_heads_s} "
                    f"query tables from {layer_num}j, {num_kv_heads_s} key tables from {layer_num}k, {num_kv_heads_s} value "
                    f"tables from {layer_num}g are only READ, not modified) - worked-example attention computation below"
                ),
                "explanation": (
                    f"Every token has its own query (what it's searching for, finished in step {layer_num}j), key "
                    f"(how it advertises itself, finished in step {layer_num}k), and value (its real content, finished "
                    f"in step {layer_num}g). This step doesn't change any of them - it only reads them to work out how "
                    "much this token's query attends to every earlier token's key (query . key, scaled, "
                    "softmax), then blends their value vectors using those weights. See the worked examples "
                    "below."
                ),
                "note_parts": [
                    {
                        "text": (
                            "No activation table is shown here because none of the 48 tables (32 query from "
                            f"{layer_num}j, 8 key from {layer_num}k, 8 value from {layer_num}g) change in this step - this step only READS "
                            "them. The worked examples below are where attention actually runs: the FIRST "
                            f"point where tokens mix with each other. Every step before this one ({layer_num}a through "
                            f"{layer_num}k, every layer so far) processed each token completely independently - no token ever "
                            "looked at any other token's numbers. Attention is where that changes: each "
                            "token's output now depends on every earlier token too. The merged result (all "
                            f"heads combined) appears next, in step {layer_num}m."
                        ),
                        "highlight": "orange",
                    },
                ],
                "breakdown": attn_score_breakdown,
                "breakdowns_extra": attn_score_extra,
            })
            layer_steps.append({
                "phase": "attn_adds",
                "is_last_layer": is_last_layer,
                "title": (
                    f"{title} ({layer_num}m) - no new activation table here either (explains how "
                    "\"attention adds\" - attn_out = o_proj(attn_concat) - is computed)"
                ),
                "note_parts": [
                    {
                        "text": (
                            "No new activation table is computed in this step. This step only breaks "
                            f"down HOW attn_out (\"attention adds\") - o_proj applied to step {layer_num}l's full "
                            "blend output - gets its value: the o_proj weight matrix and the full blend "
                            "output (previews below), then, for one real cell, the real biggest "
                            "contributing terms."
                        ),
                        "highlight": "orange",
                    },
                ],
                "weight_previews": attn_weight_previews,
                "breakdowns_extra": attn_breakdowns_extra,
            })
            layer_steps.append({
                "phase": "a_sum",
                "is_last_layer": is_last_layer,
                "title": (
                    f"{title} ({layer_num}n) - no new per-token activation table here (worked example: "
                    "how \"a\" = input value + attention adds)"
                ),
                "note_parts": [
                    {
                        "text": (
                            "No full per-prompt activation table is computed in this step - just a real "
                            "worked example, at a few real columns, of how \"a\" (the token right after "
                            f"attention) gets its value: the token's value BEFORE this layer, plus "
                            f"attention's real contribution from {layer_num}m. The full 2 560-number "
                            "\"a\" vector for this token is previewed below, for context."
                        ),
                        "highlight": "orange",
                    },
                ],
                "weight_previews": anorm_weight_previews[:1],
                "breakdown": {
                    **a_sum_breakdown,
                    "note": (
                        a_sum_breakdown["note"]
                        + " \"input value\" is the token's value BEFORE this layer touched it - "
                        + (
                            "exactly the same number shown in the Embedding step (the very first step, "
                            "before any layer)."
                            if i == 0 else
                            f"exactly the same number shown as \"= output value\" in step {layer_num - 1}r "
                            "(the previous layer's final result)."
                        )
                        + f" \"attention adds\" is the real attn_out value computed and explained in "
                        f"{layer_num}m (o_proj applied to step {layer_num}l's blend output)."
                    ),
                },
            })
            layer_steps.append({
                "phase": "a_norm",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}o) - activation table after a_norm (post_attention_layernorm, applied to the whole token)",
                "shape": list(normed_a.shape),
                "table": {
                    **_token_weights_table(
                        self.next_forward_ids, self.tokenizer, normed_a,
                        highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                        extra_col=normed_a_extra_idx, highlight_extra_col=True,
                    ),
                    "highlight_cells": [
                        [highlight_first_row, 2],
                        [highlight_first_row, 2 + PREVIEW_N, "orange"],
                        [highlight_first_row, 3 + PREVIEW_N, "pink"],
                    ],
                },
                "formula": (
                    f"normed_a[i] = a[i] / RMS(whole token, of a) x weight[i]   (same recipe as {layer_num}a, "
                    "applied to \"a\" instead of the embedding)"
                ),
                "explanation": (
                    f"Same idea as step {layer_num}a (RMSNorm - RMS = Root Mean Square: square every number, "
                    "average the squares, take the square root), just run again on \"a\" (the token "
                    f"right after attention's contribution was added in, previous step) instead of the "
                    "embedding - with this layer's OWN post_attention_layernorm weight, not "
                    "input_layernorm's. This is the real input to gate_proj/up_proj in the next step "
                    "(MLP adds)."
                ),
                "weight_previews": anorm_weight_previews[1:],
                "breakdown": {
                    **anorm_breakdown,
                    "table": {
                        **anorm_breakdown["table"],
                        "headers": [
                            f"a[i] = a (after attention) from step {layer_num}n" if h == "a[i]" else h
                            for h in anorm_breakdown["table"]["headers"]
                        ],
                        "highlight_cells": [
                            cell for cell in anorm_breakdown["table"]["highlight_cells"] if cell[1] != 2
                        ],
                    },
                },
                "breakdowns_extra": anorm_breakdowns_extra,
            })
            layer_steps.append({
                "phase": "mlp_adds",
                "is_last_layer": is_last_layer,
                "title": (
                    f"{title} ({layer_num}p) - no new activation table here either (explains how "
                    "\"MLP adds\" - down_proj(SwiGLU(gate_proj(normed_a), up_proj(normed_a))) - is "
                    "computed)"
                ),
                "note_parts": [
                    {
                        "text": (
                            "No new activation table is computed in this step. This step only breaks "
                            f"down HOW mlp_out (\"MLP adds\") gets its value: gate_proj and up_proj "
                            f"applied to normed_a (from {layer_num}o), combined with SwiGLU, then "
                            "down_proj - weight matrices and intermediate values (previews below), then, "
                            "for one real cell, the real biggest contributing terms."
                        ),
                        "highlight": "orange",
                    },
                ],
                "weight_previews": mlp_weight_previews,
                "breakdowns_extra": mlp_breakdowns_extra,
            })
            layer_steps.append({
                "phase": "layer_summary",
                "is_last_layer": is_last_layer,
                "title": (
                    f"{title} ({layer_num}q) - no new activation table here either (summarizes "
                    f"input value + attention adds + MLP adds = output value)"
                ),
                "note_parts": [
                    {
                        "text": (
                            "No new activation table is computed in this step either - it just lines "
                            f"up, for one real cell, the numbers already computed in {layer_num}m/"
                            f"{layer_num}n/{layer_num}p/{layer_num}r: input value + attention's "
                            "contribution + MLP's contribution = output value."
                        ),
                        "highlight": "orange",
                    },
                    {
                        "text": (
                            "\n\n\"input value\" in the table below is the token's value BEFORE this "
                            "layer touched it at all - "
                            + (
                                "exactly the same number shown in the Embedding step (the very first "
                                "step, before any layer)."
                                if i == 0 else
                                f"exactly the same number shown as \"= output value\" in step {layer_num - 1}r "
                                f"(the previous layer's final result)."
                            )
                        ),
                        "highlight": "blue",
                    },
                ],
                "breakdown": summary_breakdown,
            })
            layer_steps.append({
                "phase": "layer_main",
                "is_last_layer": is_last_layer,
                "title": f"{title} ({layer_num}r) - final activation table after adding attention and adding MLP",
                "shape": list(h.shape),
                "table": _token_weights_table(
                    self.next_forward_ids, self.tokenizer, h,
                    highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
                    extra_col=[9, 10],
                ),
                "formula": layer_formula,
                "explanation": (
                    f"Attention: each token compares itself to every earlier token and blends their "
                    f"info using the match strength as weight - done {num_heads} times in parallel "
                    f"({num_heads} \"heads\"), then mixed together by one matrix (o_proj).\n"
                    f"MLP: for each token alone (no looking at other tokens), stretch {_fmt_num(hidden_size)} "
                    f"numbers out to {_fmt_num(mlp_intermediate)}, apply a non-linear \"squiggle\", then "
                    f"squeeze back down to {_fmt_num(hidden_size)} (down_proj). See the previous 5 "
                    f"slides for exactly how these numbers came out."
                ),
            })
        mx.eval(layer_last_out)

        h_normed = self.lm.model.norm(h)
        norm_weight = self.lm.model.norm.weight
        rms_final = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2, axis=-1))
        mx.eval(h_normed, norm_weight, rms_final)
        # _softmax_and_sample_steps mutates self.next_forward_ids (advances to
        # the newly generated token) - snapshot the CURRENT ids first so the
        # final_norm_step table below (built after that call) still shows
        # this step's own tokens, not next step's.
        current_forward_ids = list(self.next_forward_ids)

        final_row, final_col = example_positions[0]
        final_tok = repr(tokens_str[final_row])[1:-1]
        final_h_v_raw = h[0, final_row, final_col].item()
        final_h_v = _round(final_h_v_raw, 4)
        final_rms_v_raw = rms_final[0, final_row].item()
        final_rms_v = _round(final_rms_v_raw, 4)
        final_w_v_raw = norm_weight[final_col].item()
        final_w_v = _round(final_w_v_raw, 4)
        final_normed_v = _round(h_normed[0, final_row, final_col].item(), 4)

        final_norm_weight_preview = {
            "title": (
                f"model.norm weight (real values, {_fmt_num(norm_weight.shape[0])} numbers - one "
                "shared row, not a token table, outside any layer)"
            ),
            "table": _vector_preview_table(norm_weight, "weight"),
        }
        final_norm_breakdown = {
            "title": "Worked example: h[i] / RMS x weight[i] = h_normed[i]",
            "table": {
                "headers": ["token", "column", f"h[i] - value from step {num_layers}r", "RMS (whole token, of h)", "weight[i] (model.norm)", "h_normed[i] = h[i] / RMS x weight[i]"],
                "rows": [[final_tok, _fmt_num(final_col), final_h_v, final_rms_v, final_w_v, final_normed_v]],
                "highlight_cells": [[0, 2], [0, 3], [0, 4], [0, 5]],
            },
            "note_parts": [
                {
                    "text": (
                        f"\"h[i]\" is the same real number shown as \"= output value\" in step "
                        f"{num_layers}r (the last layer's final result) - this is the model's OWN "
                        "final RMSNorm, applied ONCE, outside every layer (not input_layernorm or "
                        "post_attention_layernorm of any layer - its own, separate weight). "
                        "\"h_normed[i]\" is the real input the next step (projection onto the "
                        "vocabulary) uses.\n\n"
                        "How this one number came out - general formula, then with our real numbers:\n\n"
                        "h_normed[i] = h[i] / RMS x weight[i]\n\n"
                        f"h_normed[i] = {_fmt_formula_num(final_h_v_raw, final_h_v)} / "
                        f"{_fmt_formula_num(final_rms_v_raw, final_rms_v)} x "
                        f"{_fmt_formula_num(final_w_v_raw, final_w_v)} = "
                    ),
                },
                {"text": f"{final_normed_v}", "highlight": True},
                {"text": _formula_rounding_note(
                    ("h[i]", final_h_v_raw, final_h_v), ("RMS", final_rms_v_raw, final_rms_v),
                    ("weight[i]", final_w_v_raw, final_w_v),
                )},
            ],
        }

        final_rms_preview_n = min(PREVIEW_N, 5)
        hidden_n_final = h.shape[-1]
        h_row_vec = h[0, final_row, :].astype(mx.float32)
        sq_final = h_row_vec ** 2
        mx.eval(sq_final)
        sq_final_rows = [
            [final_tok, _fmt_num(k), _round(h_row_vec[k].item(), 4), _round(sq_final[k].item(), 6)]
            for k in range(final_rms_preview_n)
        ]
        sq_final_rows.append([final_tok, f"... ({_fmt_num(hidden_n_final - final_rms_preview_n)} more terms)", "", ""])
        sum_sq_final = _round(sq_final.sum().item(), 4)
        mean_sq_final = _round(sum_sq_final / hidden_n_final, 6)
        sq_final_rows.append([final_tok, f"sum of all {_fmt_num(hidden_n_final)} squares", "", sum_sq_final])
        sq_final_rows.append([final_tok, f"mean = sum / {_fmt_num(hidden_n_final)}", "", mean_sq_final])
        sq_final_rows.append([final_tok, "RMS = sqrt(mean)", "", final_rms_v])
        final_rms_breakdown = {
            "title": f"Where RMS = {final_rms_v} came from (token \"{final_tok}\")",
            "table": {
                "headers": ["token", "position / step", "h[i]", "h[i]^2"],
                "rows": sq_final_rows,
                "highlight_cells": [[len(sq_final_rows) - 1, 3]],
            },
            "note": (
                "Same RMS (Root Mean Square) recipe as every layer's own RMSNorm (e.g. 1a/36o) - just computed from h "
                f"(the last layer's final output, step {num_layers}r), not an embedding or \"a\"."
            ),
        }

        softmax_step, sampled_step, h_extra_idx = self._softmax_and_sample_steps(h_normed)

        # Retrofit the same 3 real tracked columns into the Embedding step's
        # table too (it was built before these columns were known) - same
        # insert position _token_weights_table itself uses for extra_col.
        emb_table = embedding_step["table"]
        emb_insert_at = 2 + PREVIEW_N
        emb_table["headers"][emb_insert_at:emb_insert_at] = [f"value {_fmt_num(i)}" for i in h_extra_idx]
        for pos, emb_row in enumerate(emb_table["rows"]):
            emb_row[emb_insert_at:emb_insert_at] = [
                _round(embedding_h[0, pos, i].item(), 4) for i in h_extra_idx
            ]

        final_norm_table = _token_weights_table(
            current_forward_ids, self.tokenizer, h_normed,
            highlight_first_row=highlight_first_row, highlight_last_row=highlight_last_row,
            extra_col=h_extra_idx, highlight_extra_col=True,
        )
        final_norm_extra_col = 2 + PREVIEW_N  # first pinned extra column = h_extra_idx[0]
        final_norm_table["highlight_cells"] = [
            cell for cell in final_norm_table["highlight_cells"]
            if cell != [highlight_first_row, final_norm_extra_col]
        ]
        final_norm_table["highlight_cells"].append(
            [len(final_norm_table["rows"]) - 1, final_norm_extra_col, "blue"]
        )

        final_norm_step = {
            "phase": "final_norm",
            "title": "Final normalization (model.norm) - outside any layer",
            "shape": list(h_normed.shape),
            "table": final_norm_table,
            "formula": (
                "h_normed[i] = h[i] / RMS(whole token, of h) x weight[i]   (same recipe as every "
                "layer's own RMSNorm, but with the model's OWN final weight, run once after all "
                f"{_fmt_num(num_layers)} layers are done)"
            ),
            "explanation": (
                "Same RMSNorm recipe used before every layer's attention/MLP (RMS = Root Mean Square: "
                "square every number, average the squares, take the square root) - just run ONE more "
                f"time, after all {_fmt_num(num_layers)} layers are finished, with a separate, "
                "dedicated weight that belongs to no layer. This is the real input to the vocabulary "
                "projection in the next step (softmax)."
            ),
            "weight_previews": [final_norm_weight_preview],
            "breakdown": final_norm_breakdown,
            "breakdowns_extra": [final_rms_breakdown],
        }

        return [embedding_step] + layer_steps + [final_norm_step, softmax_step, sampled_step]

    def skip_to_last_layer(self) -> Optional[dict]:
        """Drop the queued per-layer slides (and the embedding slide) except
        the final layer's main table, so the viewer can jump straight to it
        instead of clicking through every middle layer (and its worked
        example) one by one. The last layer's own worked example is still
        reachable afterwards by clicking Next."""
        if not self._queue:
            if self.done:
                return None
            self._queue = self._compute_next_token_steps()
        while self._queue:
            step = self._queue[0]
            if step["phase"] == "layer_main" and step.get("is_last_layer"):
                break
            if step["phase"] in ("embedding", "layer_norm", "q_proj", "k_proj", "v_proj", "q_split", "k_split", "v_split", "q_norm", "k_norm", "q_rope", "k_rope", "attention_qkv", "layer_main", "attn_adds", "a_sum", "a_norm", "mlp_adds", "layer_summary"):
                self._queue.pop(0)
                continue
            break
        return self._queue.pop(0) if self._queue else None

    def finish_fast(self) -> str:
        """Stop the step-by-step breakdown and just generate the rest of the
        response normally (same math, no intermediate values captured). Uses
        the model's own top-level forward (not a manual per-layer loop) so
        this stays correct for any architecture's own masking rules."""
        while not self.done:
            inputs = mx.array([self.next_forward_ids])
            h_normed = self.lm.model(inputs, self.cache)
            if _is_tied(self.lm):
                logits = self.lm.model.embed_tokens.as_linear(h_normed)
            else:
                logits = self.lm.lm_head(h_normed)
            next_id = int(mx.argmax(logits[0, -1, :]).item())
            self.all_ids.append(next_id)
            self.next_forward_ids = [next_id]
            self.generated_count += 1
            eos_ids = self.tokenizer.eos_token_ids or set()
            if next_id in eos_ids or self.generated_count >= self.max_new_tokens:
                self.done = True
        return self.tokenizer.decode(self.all_ids[len(self.input_ids):])


def create_session(
    prompt: str,
    max_new_tokens: int = 300,
    temperature: Optional[float] = None,
    seed: Optional[int] = None,
    model_key: Optional[str] = None,
    system_prompt: Optional[str] = None,
    rag_context: Optional[str] = None,
) -> str:
    session_id = str(uuid.uuid4())
    _sessions[session_id] = DebugSession(
        prompt, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed, model_key=model_key,
        system_prompt=system_prompt, rag_context=rag_context,
    )
    return session_id


def get_session(session_id: str) -> Optional[DebugSession]:
    return _sessions.get(session_id)


def end_session(session_id: str) -> None:
    _sessions.pop(session_id, None)
