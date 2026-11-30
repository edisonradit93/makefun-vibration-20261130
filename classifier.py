import math
import statistics


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n & 1:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _quantile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    pos = q * (len(sorted_xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def filter_inactive_floor(timestamps, values):
    """Identify and exclude low inactive floor readings, returning (active_t, active_v, had_inactive_before)."""
    n = len(values)
    if n < 4:
        return list(timestamps), list(values), [False] * n

    log_v = [math.log(v) for v in values]
    s_log = sorted(log_v)

    best_k = -1
    best_score = -1.0
    for k in range(n - 1):
        gap = s_log[k + 1] - s_log[k]
        if gap < 0.38:
            continue
        low_med = s_log[k // 2]
        high_med = s_log[k + 1 + (n - 1 - (k + 1)) // 2]
        diff = high_med - low_med
        if diff < 0.8:
            continue
        score = gap + 0.5 * diff
        if score > best_score:
            best_score = score
            best_k = k

    if best_k < 0:
        return list(timestamps), list(values), [False] * n

    thresh = 0.5 * (s_log[best_k] + s_log[best_k + 1])
    low_vals = [lv for lv in log_v if lv <= thresh]
    high_vals = [lv for lv in log_v if lv > thresh]
    if not low_vals or not high_vals:
        return list(timestamps), list(values), [False] * n

    low_med = _median(low_vals)
    high_med = _median(high_vals)
    ratio = math.exp(high_med - low_med)

    switches = 0
    prev_is_low = log_v[0] <= thresh
    for lv in log_v[1:]:
        cur_is_low = lv <= thresh
        if cur_is_low != prev_is_low:
            switches += 1
            prev_is_low = cur_is_low

    # An inactive floor must leave a non-trivial active set and not be a lone glitch or short spike
    is_inactive = False
    if len(high_vals) >= max(3, int(0.05 * n)):
        if ratio >= 4.5 and (switches >= 4 or len(low_vals) <= int(0.85 * n)):
            is_inactive = True
        elif switches >= 4 and ratio >= 2.2:
            is_inactive = True
    if not is_inactive:
        return list(timestamps), list(values), [False] * n

    active_t = []
    active_v = []
    had_inactive_before = []
    saw_inactive = False
    for t, v, lv in zip(timestamps, values, log_v):
        if lv <= thresh:
            saw_inactive = True
        else:
            active_t.append(t)
            active_v.append(v)
            had_inactive_before.append(saw_inactive)
            saw_inactive = False
    return active_t, active_v, had_inactive_before


def detect_glitches(active_v):
    """Return boolean mask where True indicates an isolated sensor glitch."""
    n = len(active_v)
    glitches = [False] * n
    if n < 5:
        return glitches

    log_v = [math.log(v) for v in active_v]
    for i in range(n):
        if 0 < i < n - 1:
            if abs(log_v[i] - log_v[i - 1]) <= 0.45 and abs(log_v[i] - log_v[i + 1]) <= 0.45:
                continue
        lo = max(0, i - 4)
        hi = min(n, i + 5)
        nbrs = [log_v[j] for j in range(lo, hi) if j != i]
        med = _median(nbrs)
        devs = [abs(x - med) for x in nbrs]
        mad = max(_median(devs) * 1.4826, 0.05)

        if 0 < i < n - 1:
            up_margin = log_v[i] - max(log_v[i - 1], log_v[i + 1])
            dn_margin = min(log_v[i - 1], log_v[i + 1]) - log_v[i]
            if up_margin > max(0.65, 4.0 * mad) and log_v[i] - med > max(0.65, 4.0 * mad):
                glitches[i] = True
            elif dn_margin > max(0.65, 4.0 * mad) and med - log_v[i] > max(0.65, 4.0 * mad):
                glitches[i] = True
        elif i == 0:
            if log_v[0] - log_v[1] > max(0.75, 4.5 * mad) and log_v[0] - med > max(0.75, 4.5 * mad):
                glitches[0] = True
        elif i == n - 1:
            if log_v[n - 1] - log_v[n - 2] > max(0.75, 4.5 * mad) and log_v[n - 1] - med > max(0.75, 4.5 * mad):
                glitches[n - 1] = True
    return glitches


def estimate_noise_sigma(log_v):
    """Estimate within-regime noise std in log space using MAD of first differences."""
    n = len(log_v)
    if n < 3:
        return 0.05
    diffs = [abs(log_v[i + 1] - log_v[i]) for i in range(n - 1)]
    mad_diff = _median(diffs) * 1.4826 / math.sqrt(2.0)
    return max(mad_diff, 0.03)


def _best_step_split(t, y, sigma):
    """Find best 2-segment mean-shift split satisfying pre/post confirmation constraints."""
    n = len(y)
    prefix = [0.0] * (n + 1)
    for i, val in enumerate(y):
        prefix[i + 1] = prefix[i] + val

    best_idx = -1
    best_gain = -1.0
    for i in range(6, n - 6):
        if t[i - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[i] < 14.0:
            continue
        mean_pre = prefix[i] / i
        mean_post = (prefix[n] - prefix[i]) / (n - i)
        diff = mean_post - mean_pre
        if diff <= 0.0:
            continue
        gain = (i * (n - i) / n) * (diff * diff)
        if gain > best_gain:
            best_gain = gain
            best_idx = i
    return best_idx, best_gain


def _best_hinge_split(t, y):
    """Find best continuous flat-then-linear split in O(N) using prefix sums."""
    n = len(y)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    for i in range(n):
        ti = t[i]
        yi = y[i]
        pt[i + 1] = pt[i] + ti
        pt2[i + 1] = pt2[i] + ti * ti
        py[i + 1] = py[i] + yi
        py2[i + 1] = py2[i] + yi * yi
        pty[i + 1] = pty[i] + ti * yi

    best_idx = -1
    best_sse = float("inf")
    for i in range(6, n - 6):
        if t[i - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[i] < 14.0:
            continue
        # Left segment [0, i): constant mean c
        sy_l = py[i]
        sy2_l = py2[i]
        c = sy_l / i
        sse_l = sy2_l - sy_l * c

        # Right segment [i, n): continuous line c + slope * (t - t[i])
        m = n - i
        ti = t[i]
        st = pt[n] - pt[i]
        st2 = pt2[n] - pt2[i]
        sy_r = py[n] - py[i]
        sy2_r = py2[n] - py2[i]
        sty_r = pty[n] - pty[i]

        sxx = st2 - 2.0 * ti * st + m * ti * ti
        sxy = sty_r - c * st - ti * sy_r + m * ti * c
        syy = sy2_r - 2.0 * c * sy_r + m * c * c
        if sxx <= 1e-12 or sxy <= 0.0:
            continue
        sse_r = max(0.0, syy - (sxy * sxy) / sxx)
        total_sse = sse_l + sse_r
        if total_sse < best_sse:
            best_sse = total_sse
            best_idx = i
    return best_idx


def _find_spike_interval(t, y, base, margin):
    """Use Kadane's algorithm to find the strongest elevated interval above base + margin."""
    best_sum = 0.0
    best_l = -1
    best_r = -1
    cur_sum = 0.0
    cur_l = 0
    for i, val in enumerate(y):
        w = val - (base + margin)
        if cur_sum <= 0.0:
            cur_sum = w
            cur_l = i
        else:
            cur_sum += w
        if cur_sum > best_sum:
            best_sum = cur_sum
            best_l = cur_l
            best_r = i
    return best_l, best_r, best_sum


def _ols_slope(t, y):
    n = len(t)
    if n < 2:
        return 0.0
    mt = sum(t) / n
    my = sum(y) / n
    num = sum((ti - mt) * (yi - my) for ti, yi in zip(t, y))
    den = sum((ti - mt) ** 2 for ti in t)
    if den <= 1e-12:
        return 0.0
    return num / den


def classify_series(timestamps, values):
    active_t, active_v, had_inactive = filter_inactive_floor(timestamps, values)

    # Rule A: fewer than 15 active readings (counting glitches during active periods)
    if len(active_t) < 15:
        return "insufficient_data", None

    # Rule B: active span < 14 days (keeping active glitches as timestamps)
    if active_t[-1] - active_t[0] < 14.0:
        return "insufficient_data", None

    glitch_mask = detect_glitches(active_v)
    clean_t = [t for t, g in zip(active_t, glitch_mask) if not g]
    clean_v = [v for v, g in zip(active_v, glitch_mask) if not g]
    clean_inact = [hi for hi, g in zip(had_inactive, glitch_mask) if not g]

    if len(clean_t) < 15 or clean_t[-1] - clean_t[0] < 14.0:
        return "insufficient_data", None

    y = [math.log(v) for v in clean_v]
    n = len(y)
    sigma = estimate_noise_sigma(y)

    # 1. Check for spike_recovery using Kadane's algorithm against early baseline
    early_end = 6
    while early_end < n - 7 and clean_t[early_end - 1] - clean_t[0] < 10.0:
        early_end += 1
    early_med = _median(y[:early_end])
    margin = max(0.18, 2.5 * sigma)

    sp_l, sp_r, sp_sum = _find_spike_interval(clean_t, y, early_med, margin)
    if sp_l >= 6 and sp_r >= sp_l + 1 and sp_r < n - 3:
        if clean_t[sp_l - 1] - clean_t[0] >= 10.0 and clean_t[-1] - clean_t[sp_l] >= 14.0:
            if clean_t[sp_r] - clean_t[sp_l] >= 0.5:
                pre_med = _median(y[:sp_l])
                peak_med = _median(y[sp_l : sp_r + 1])
                tail_y = y[sp_r + 1 :]
                tail_med = _median(tail_y)
                tail_end_med = _median(tail_y[max(0, len(tail_y) - max(3, len(tail_y) // 3)) :])
                elev = peak_med - pre_med
                rec_frac = (peak_med - tail_med) / elev if elev > 1e-9 else 0.0
                end_rec_frac = (peak_med - tail_end_med) / elev if elev > 1e-9 else 0.0
                if elev >= max(0.22, 3.0 * sigma) and rec_frac >= 0.50 and end_rec_frac >= 0.35:
                    onset_time = 0.5 * (clean_t[sp_l - 1] + clean_t[sp_l])
                    return "spike_recovery", onset_time

    # 2. Check for confirmed step_stable or sustained_rise
    split_idx, gain = _best_step_split(clean_t, y, sigma)
    if split_idx >= 6:
        pre_y = y[:split_idx]
        post_y = y[split_idx:]
        pre_t = clean_t[:split_idx]
        post_t = clean_t[split_idx:]

        pre_med = _median(pre_y)
        post_med = _median(post_y)
        pre_mad = max(_median([abs(x - pre_med) for x in pre_y]) * 1.4826, sigma)
        shift = post_med - pre_med

        if shift >= max(0.16, 2.5 * pre_mad):
            # Guard against recurring high operating regimes already visited in pre_y
            pre_q85 = _quantile(sorted(pre_y), 0.85)
            # Refine onset backward if there is a ramp before split_idx
            base_end = max(6, split_idx // 2)
            base_med = _median(y[:base_end])
            base_mad = max(_median([abs(x - base_med) for x in y[:base_end]]) * 1.4826, sigma)
            onset_idx = split_idx
            thresh_up = base_med + max(0.12, 2.0 * base_mad)
            while onset_idx > 6 and y[onset_idx - 1] > thresh_up and clean_t[onset_idx - 2] - clean_t[0] >= 10.0:
                onset_idx -= 1

            post_y = y[onset_idx:]
            post_t = clean_t[onset_idx:]
            m = len(post_y)

            # Check if post_y is actually a spike followed by recovery toward pre_med
            if m >= 5:
                pp = [0.0] * (m + 1)
                for j, val in enumerate(post_y):
                    pp[j + 1] = pp[j] + val
                best_r = -1
                best_drop = -1.0
                for r in range(2, m - 2):
                    m1 = pp[r] / r
                    m2 = (pp[m] - pp[r]) / (m - r)
                    if m1 > m2:
                        gain_r = (r * (m - r) / m) * (m1 - m2) ** 2
                        if gain_r > best_drop:
                            best_drop = gain_r
                            best_r = r
                if best_r >= 2 and post_t[best_r - 1] - post_t[0] >= 0.5:
                    peak_med = _median(post_y[:best_r])
                    tail_y = post_y[best_r:]
                    tail_med = _median(tail_y)
                    tail_end_med = _median(tail_y[max(0, len(tail_y) - max(3, len(tail_y) // 3)) :])
                    pre_onset_med = _median(y[:onset_idx])
                    elev = peak_med - pre_onset_med
                    rec_frac = (peak_med - tail_med) / elev if elev > 1e-9 else 0.0
                    end_rec_frac = (peak_med - tail_end_med) / elev if elev > 1e-9 else 0.0
                    if elev >= max(0.22, 3.0 * sigma) and rec_frac >= 0.50 and end_rec_frac >= 0.35:
                        onset_time = 0.5 * (clean_t[onset_idx - 1] + clean_t[onset_idx])
                        return "spike_recovery", onset_time

            half = m // 2
            first_half_med = _median(post_y[:half])
            second_half_med = _median(post_y[half:])
            last_q_med = _median(post_y[max(0, m - max(3, m // 4)) :])

            # Check if post-onset keeps rising (sustained_rise) vs stabilizes (step_stable)
            rise_in_post = second_half_med - first_half_med
            slope = _ols_slope(post_t, post_y)
            total_post_rise = slope * (post_t[-1] - post_t[0])

            if (rise_in_post > max(0.20, 2.5 * sigma) and last_q_med >= second_half_med - 0.10) or (
                total_post_rise > max(0.30, 3.5 * sigma) and last_q_med > first_half_med + 0.15
            ):
                hinge_idx = _best_hinge_split(clean_t, y)
                if hinge_idx >= 6:
                    onset_idx = hinge_idx
                # Advance onset_idx past any flat pre-rise plateau up to split_idx
                base_n = max(6, (onset_idx + split_idx) // 2)
                pre_rise_med = _median(y[:base_n])
                rise_thresh = pre_rise_med + max(0.14, 2.0 * sigma)
                last_flat = onset_idx - 1
                for j in range(onset_idx, min(split_idx, n - 7)):
                    if clean_t[j] - clean_t[0] >= 10.0 and clean_t[-1] - clean_t[j + 1] >= 14.0:
                        if y[j] <= rise_thresh:
                            last_flat = j
                onset_idx = max(onset_idx, last_flat + 1)
                onset_time = 0.5 * (clean_t[onset_idx - 1] + clean_t[onset_idx])
                return "sustained_rise", onset_time

            if post_med > pre_q85 + 0.06:
                onset_time = 0.5 * (clean_t[onset_idx - 1] + clean_t[onset_idx])
                return "step_stable", onset_time

    # 3. Rule C: clear upward departure only at the very end (2 to 5 elevated active readings)
    for k in range(5, 1, -1):
        if n - k < 6:
            continue
        if clean_inact[n - k] and clean_t[-1] - clean_t[n - k] < 3.0:
            continue
        pre_y = y[: n - k]
        tail_y = y[n - k :]
        pre_sorted = sorted(pre_y)
        pre_med = _median(pre_y)
        pre_q90 = _quantile(pre_sorted, 0.90)
        pre_mad = max(_median([abs(x - pre_med) for x in pre_y]) * 1.4826, sigma)
        req = max(pre_med + max(0.25, 3.5 * pre_mad), pre_q90 + 0.12)
        if all(val >= req for val in tail_y):
            t_last_pre = clean_t[n - k - 1]
            t_first_elev = clean_t[n - k]
            t_mid = 0.5 * (t_last_pre + t_first_elev)
            if active_t[-1] - t_mid < 7.0:
                return "insufficient_data", None

    return "no_change", None
