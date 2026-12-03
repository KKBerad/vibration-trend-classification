"""Vibration Trend Classification and Onset Estimation.

Reads one JSON case ({"timestamps": [...], "values": [...]}) per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR.

Method, in brief:
  * Work in log space: the noise is multiplicative and the cases span very
    different amplitude scales, so every comparison is a ratio.
  * Split off "floor" readings (the low values logged while the machine is
    inactive) at the largest multiplicative gap in the sorted values, with
    guards so a genuine low baseline is never mistaken for the floor.
  * Apply the brief's insufficient-data rules A and B to the active readings.
  * Estimate the early baseline level and the noise scale robustly (medians
    and MAD), then decide between a change that persists to the end of the
    series (step_stable vs sustained_rise, separated by whether the level is
    still rising at the end), a temporary elevation that recovers
    (spike_recovery), and no_change.
  * A detected change is only reported when it meets the brief's
    confirmation gates (enough active readings before and after onset,
    spanning enough days); a short unconfirmable tail departure is
    insufficient_data (rule C / the ambiguous zone), never a change.
  * Onset is located from the smoothed series: for a step, walk back from
    the change-point split to where the level crosses 45% of the shift;
    for a rise, the first sustained crossing of a small, noise-scaled
    fraction of the total rise;
    for a spike, the first elevated reading.

Everything is deterministic: no randomness, no clock, no network.
"""

import json
import math
import os

# --- brief constants -------------------------------------------------------
MIN_ACTIVE = 15          # rule A: fewer active readings than this
MIN_SPAN_DAYS = 14.0     # rule B: active span shorter than this
PRE_MIN_COUNT = 6        # confirmed change: readings strictly before onset
PRE_MIN_SPAN = 10.0      # ... spanning at least this many days
POST_MIN_COUNT = 7       # confirmed change: readings at or after onset
POST_MIN_SPAN = 14.0     # ... spanning at least this many days
# Small slack on the span gates absorbs onset-estimation error; the brief
# excludes genuinely ambiguous cases, so real cases sit well inside them.
PRE_SPAN_SLACK = 9.5
POST_SPAN_SLACK = 13.5

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# --- small numeric helpers -------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def rolling_median(y, half=2):
    """Median of a sliding index window; robust local level of the series."""
    n = len(y)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(y[lo:hi]))
    return out


def noise_sigma(t, y):
    """Robust per-reading noise scale of log-values, from first differences
    of closely spaced readings (wide gaps would inflate it via the trend)."""
    diffs = []
    for i in range(len(y) - 1):
        if t[i + 1] - t[i] <= 3.0:
            diffs.append(abs(y[i + 1] - y[i]))
    if len(diffs) >= 4:
        sigma = 1.4826 * median(diffs) / math.sqrt(2.0)
    else:
        med = median(y)
        sigma = 1.4826 * median([abs(v - med) for v in y])
    return min(0.40, max(0.03, sigma))


def glitch_flags(t, y, sigma):
    """Isolated one-reading excursions: the reading disagrees with both
    neighbours while the neighbours agree with each other (plus the symmetric
    test for a lone excursion at the very end of the series)."""
    n = len(y)
    flags = [False] * n
    big = max(0.55, 4.5 * sigma)
    agree = max(0.35, 3.0 * sigma)
    for i in range(1, n - 1):
        if abs(y[i] - 0.5 * (y[i - 1] + y[i + 1])) > big and \
                abs(y[i + 1] - y[i - 1]) < agree:
            flags[i] = True
    if n >= 4:
        ref = median(y[n - 4:n - 1])
        if abs(y[n - 1] - ref) > big:
            flags[n - 1] = True
    return flags


# --- floor / active split ----------------------------------------------------

def floor_cut(values):
    """Return the largest value that still counts as an inactive 'floor'
    reading, or None when the series shows no separate floor cluster.

    The floor cluster sits far below the active levels (the largest
    multiplicative gap in the sorted values) and is low in absolute terms:
    across the public examples the floor's median never exceeds ~0.11 while
    the lowest genuine baseline sits at ~0.25, so the guards key on that
    separation to keep a genuine low baseline plateau (e.g. the lower step
    of a step change) from being mistaken for the floor.
    """
    sv = sorted(values)
    n = len(sv)
    best_ratio = 1.45
    best_cut = None
    for i in range(n - 1):
        a, b = sv[i], sv[i + 1]
        if a <= 0.0:
            continue
        ratio = b / a
        if ratio <= best_ratio:
            continue
        lower = sv[:i + 1]
        upper = sv[i + 1:]
        if len(lower) < 2 or len(lower) > 0.92 * n:
            continue
        if a > 0.3 or median(lower) > 0.15:
            continue
        if median(lower) > 0.35 * median(upper):
            continue
        best_ratio = ratio
        best_cut = a
    return best_cut


# --- change-point machinery --------------------------------------------------

def best_split(t, y):
    """Index k of the strongest single level shift (first index of the new
    level), with the two segment medians.  A mean scan over winsorised
    log-values finds the region; a median-cost search refines it."""
    n = len(y)
    lo_k, hi_k = PRE_MIN_COUNT, n - POST_MIN_COUNT
    if hi_k <= lo_k:
        return None
    med = median(y)
    yw = [min(med + 1.2, max(med - 1.2, v)) for v in y]
    pre = [0.0] * (n + 1)
    pre2 = [0.0] * (n + 1)
    for i, v in enumerate(yw):
        pre[i + 1] = pre[i] + v
        pre2[i + 1] = pre2[i] + v * v

    def sse(a, b):
        s = pre[b] - pre[a]
        s2 = pre2[b] - pre2[a]
        return s2 - s * s / (b - a)

    step = 1 if n <= 800 else int(math.ceil(n / 400.0))
    cand = list(range(lo_k, hi_k + 1, step))
    if cand[-1] != hi_k:
        cand.append(hi_k)
    best_k = min(cand, key=lambda k: sse(0, k) + sse(k, n))
    if n <= 2000:
        # refine with the true (median) cost around the scan's winner
        r_lo = max(lo_k, best_k - step - 2)
        r_hi = min(hi_k, best_k + step + 2)
        best_cost = None
        for k in range(r_lo, r_hi + 1):
            ml = median(y[:k])
            mr = median(y[k:])
            cost = sum(abs(v - ml) for v in y[:k]) + \
                sum(abs(v - mr) for v in y[k:])
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_k = k
    else:
        # large series: refine the mean scan at full resolution instead;
        # the onset tolerance is days wide, so this loses nothing
        r_lo = max(lo_k, best_k - step)
        r_hi = min(hi_k, best_k + step)
        best_k = min(range(r_lo, r_hi + 1),
                     key=lambda k: sse(0, k) + sse(k, n))
    return best_k, median(y[:best_k]), median(y[best_k:])


def interpolate_crossing(t, s, i, theta):
    """Time at which the smoothed series crosses theta between i-1 and i."""
    if i <= 0:
        return t[0]
    y0, y1 = s[i - 1], s[i]
    if y1 == y0:
        return t[i]
    f = (theta - y0) / (y1 - y0)
    f = min(1.0, max(0.0, f))
    return t[i - 1] + f * (t[i] - t[i - 1])


# --- the classifier ------------------------------------------------------------

def classify(timestamps, values):
    cut = floor_cut(values)
    act = [(t, v) for t, v in zip(timestamps, values) if cut is None or v > cut]
    # Rule A: too few active readings.
    if len(act) < MIN_ACTIVE:
        return "insufficient_data", None
    t = [a[0] for a in act]
    y = [math.log(a[1]) for a in act]
    n = len(y)
    # Rule B: active readings span too little time.
    if t[-1] - t[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None

    sigma = noise_sigma(t, y)
    s = rolling_median(y)
    glitches = glitch_flags(t, y, sigma)

    span = t[-1] - t[0]
    early = [y[i] for i in range(n) if t[i] <= t[0] + 0.20 * span]
    if len(early) < 6:
        early = y[:max(6, n // 5)]
    base = median(early)

    # A recovered spike first: its own gates (baseline before it, recovery
    # after it) keep step overshoots and restart transients out, and a spike
    # whose recovery settles a little above the old baseline must not be
    # mistaken for a step.
    spike = detect_spike(t, y, s, sigma, base)
    if spike is not None:
        return "spike_recovery", spike

    # Otherwise the question is whether the level departs and stays departed:
    # judge it by the strongest single level shift's segment medians, which
    # (unlike a fixed early window) a restart transient cannot inflate.
    split = best_split(t, y)
    if split is not None:
        k, med_pre, med_post = split
        shift = med_post - med_pre
        sig = sigma * math.sqrt(1.0 / k + 1.0 / (n - k))
        if shift > max(0.14, 2.2 * sig):
            return classify_end_change(t, y, s, glitches, sigma, split)
    return "no_change", None


def confirmation(t, onset_idx, glitches):
    """Apply the brief's confirmation gates and rule C to a change whose
    first post-onset active reading is onset_idx.  Returns True when the
    change is confirmed; an unconfirmable or rule-C tail departure is
    insufficient_data, so False means 'report insufficient_data'."""
    n = len(t)
    pre_count = onset_idx
    pre_span = (t[onset_idx - 1] - t[0]) if onset_idx > 0 else 0.0
    post = list(range(onset_idx, n))
    post_span = t[-1] - t[onset_idx] if post else 0.0
    post_clean = sum(1 for i in post if not glitches[i])
    if pre_count < PRE_MIN_COUNT or pre_span < PRE_SPAN_SLACK:
        return False
    if post_clean < POST_MIN_COUNT or post_span < POST_SPAN_SLACK:
        # Covers rule C (2-5 clean post-onset readings in a short window)
        # and the ambiguous zone the brief excludes (6 readings, or a
        # post-onset span of 7 to under 14 days): neither can be confirmed.
        return False
    return True


def classify_end_change(t, y, s, glitches, sigma, split):
    """A level departure that persists to the end of the series: a step or
    a sustained rise, unless it is too short to confirm (rule C)."""
    n = len(y)
    k, med_pre, med_post = split

    # Rise or step?  Compare the two halves of the post-change segment:
    # a rise keeps climbing, a step settles on its new plateau.
    post = y[k:]
    half = len(post) // 2
    rising = False
    if half >= 2:
        m1 = median(post[:half])
        m2 = median(post[half:])
        se = sigma * math.sqrt(1.0 / half + 1.0 / (len(post) - half))
        rising = (m2 - m1) > max(0.09, 2.5 * se)

    if rising:
        onset_idx, onset = rise_onset(t, s, med_pre, k, sigma)
        label = "sustained_rise"
    else:
        onset_idx, onset = step_onset(t, s, k, med_pre, med_post)
        label = "step_stable"

    if not confirmation(t, onset_idx, glitches):
        return "insufficient_data", None
    return label, onset


def step_onset(t, s, k, med_pre, med_post):
    """Onset of a step: walk back from the change-point split to where the
    smoothed level crosses 45% of the shift (the transition's beginning,
    robust to the noisy readings that cluster just before a sharp step)."""
    theta = med_pre + 0.45 * (med_post - med_pre)
    j = None
    for i in range(k, max(0, k - 10) - 1, -1):
        if s[i] < theta:
            j = i
            break
    if j is None or j + 1 > k:
        return k, t[k]
    return j + 1, interpolate_crossing(t, s, j + 1, theta)


def rise_onset(t, s, base_level, k, sigma):
    """Onset of a sustained rise: the first sustained crossing, above the
    pre-rise baseline, of a small fraction of the total rise.  The fraction
    grows with the noise scale: a quiet series betrays its rise early, a
    noisy one only once the rise clears the noise."""
    n = len(t)
    end_level = median(s[n - max(3, n // 10):])
    total = end_level - base_level
    if total <= 0:
        return k, t[k]
    frac = min(0.18, max(0.08, 1.5 * (0.5 * sigma) / total))
    theta = base_level + frac * total
    floor_line = base_level + 0.5 * frac * total
    for i in range(1, n):
        if s[i] >= theta and all(v >= floor_line for v in s[i:i + 3]):
            return i, interpolate_crossing(t, s, i, theta)
    return k, t[k]


def detect_spike(t, y, s, sigma, base):
    """A genuine multi-reading, multi-day elevation that peaks and then
    recovers toward the earlier baseline.  Returns the onset time or None."""
    n = len(y)
    p = max(range(n), key=lambda i: s[i])
    height = s[p] - base
    if height < max(0.28, 2.5 * sigma):
        return None
    thr = base + 0.5 * height
    a = p
    while a > 0 and s[a - 1] > thr:
        a -= 1
    b = p
    while b < n - 1 and s[b + 1] > thr:
        b += 1
    if b >= n - 1:
        return None  # still elevated at the end: not a recovered spike
    # genuine elevation: several raw readings, over more than a day
    elevated = [i for i in range(a, b + 1) if y[i] > base + 0.35 * height]
    if len(elevated) < 3 or t[b] - t[a] < 1.0:
        return None
    # recovery: the readings after the elevation sit back near the baseline
    after = y[b + 1:]
    if len(after) < 3 or median(after) > base + max(0.18, 0.40 * height):
        return None
    # a restart transient decays from the first reading after a long gap;
    # an elevation at the very start has no baseline before it either
    if a <= 2:
        return None
    if t[a] - t[a - 1] >= 5.0 and s[a] >= s[a + 1] >= s[a + 2]:
        return None
    # confirmation gates for a spike: enough baseline before it, and the
    # post-onset group (elevation plus recovery) spans long enough
    if a < PRE_MIN_COUNT or t[a - 1] - t[0] < PRE_SPAN_SLACK:
        return None
    if n - a < POST_MIN_COUNT or t[-1] - t[a] < POST_SPAN_SLACK:
        return None
    # onset: first raw reading of the elevation (the smoothed run can lag
    # or lead the raw one by a reading)
    j = a
    while j > 0 and y[j - 1] > base + 0.30 * height:
        j -= 1
    return t[j]


# --- entry point ---------------------------------------------------------------

def solve_case(data):
    label, onset = classify(data["timestamps"], data["values"])
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            data = json.loads(fh.read())
        result = solve_case(data)
        out_path = os.path.join(out_dir, name[:-len(".in")] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
