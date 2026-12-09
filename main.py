"""Exact 0/1 knapsack batch solver for the make.fun Knapsack Blitz bounty.

Reads the batch from the single file in /input and writes one maximum-value
line per case to the matching file in /output (stdin/stdout fallback when
/input does not exist, for local testing).

Method, per case:
  1. Drop unusable items (weight > W or value 0); if everything usable
     fits, the answer is the total value.
  2. If there are far more items than capacity, keep only the best
     floor(W / w) items of each weight w (packed-integer sort).
  3. Lagrangian core reduction: sort by value/weight, take the fractional
     knapsack bound and a greedy lower bound, and fix every item whose
     reduced profit exceeds the bound gap (provably in/out of some
     optimum). What remains is a small core.
  4. Solve the core with whichever exact method the shape favours:
     branch-and-bound with the fractional bound (node-capped, with
     fallback), meet-in-the-middle over Pareto frontiers, or a SWAR
     packed-field DP over capacities / over values using Python big ints
     (one big-int operation updates every DP cell at once).
"""

import os

_MASK_CACHE = {}


def _masks(bits, fields):
    """(ones, high_bits, limit, field_mask) for `fields` packed fields."""
    key = (bits, fields)
    got = _MASK_CACHE.get(key)
    if got is None:
        ones = ((1 << (fields * bits)) - 1) // ((1 << bits) - 1)
        got = (ones, ones << (bits - 1), (1 << (fields * bits)) - 1,
               (1 << bits) - 1)
        _MASK_CACHE[key] = got
    return got


def cap_dp(ws, vs, cap, upper):
    """DP over capacities, SWAR-packed: field c holds the best value
    achievable within capacity c. `upper` bounds the optimum."""
    bits = max(upper.bit_length() + 1, (upper + max(vs)).bit_length(), 2)
    ones, high, limit, field = _masks(bits, cap + 1)
    shift1 = bits - 1
    dp = 0
    for w, v in zip(ws, vs):
        # Candidate field c = dp[c-w] + v (0 where c < w). Adding v to
        # every field before shifting is safe: no field can carry into
        # its neighbour because dp[c] + v <= upper + max(v) < 2**bits.
        cand = ((dp + v * ones) << (w * bits)) & limit
        # Per-field max: sign bit of (dp | high) - cand is set exactly
        # where dp >= cand; expand it to a full field mask by multiply
        # (runs of set bits telescope into all-ones fields).
        mask = ((((dp | high) - cand) >> shift1) & ones) * field
        dp = cand ^ ((dp ^ cand) & mask)
    return (dp >> (cap * bits)) & field


def val_dp(ws, vs, cap, total_w):
    """DP over values, SWAR-packed: field t holds the minimum weight
    achieving total value exactly t (a large sentinel if unreachable)."""
    from array import array

    total_v = sum(vs)
    bits = 32 if total_w + max(ws) < (1 << 31) else 64
    ones, high, limit, field = _masks(bits, total_v + 1)
    shift1 = bits - 1
    inf = total_w + 1
    dp = inf * ones - inf  # field 0 = 0, every other field = inf
    low_masks = {}
    for w, v in zip(ws, vs):
        cand = ((dp + w * ones) << (v * bits)) & limit
        # Fields below v cannot take this item: force them to inf so
        # the per-field min keeps the old dp there.
        low = low_masks.get(v)
        if low is None:
            low = inf * (((1 << (v * bits)) - 1) // field)
            low_masks[v] = low
        cand |= low
        # Per-field min: sign bit of (cand | high) - dp is set exactly
        # where cand >= dp, i.e. where dp should be kept.
        mask = ((((cand | high) - dp) >> shift1) & ones) * field
        dp = cand ^ ((dp ^ cand) & mask)
    cells = array("I" if bits == 32 else "Q")
    cells.frombytes(dp.to_bytes((total_v + 1) * (bits // 8), "little"))
    for t in range(total_v, -1, -1):
        if cells[t] <= cap:
            return t
    return 0


def _frontier(keys, cap, vbits, vmask):
    """Pareto frontier of subset (weight, value) pairs, packed as
    weight << vbits | value, sorted by weight with values increasing.
    Recursive split-and-combine keeps the pair count near the frontier
    size instead of 2**(n/2) when most subsets are dominated."""
    if len(keys) <= 9:
        sums = [0]
        for k in keys:
            sums += [x + k for x in sums]
    else:
        half = len(keys) // 2
        left = _frontier(keys[:half], cap, vbits, vmask)
        right = _frontier(keys[half:], cap, vbits, vmask)
        from itertools import repeat
        from operator import add

        sums = []
        for x in left:
            sums += list(map(add, right, repeat(x)))
    sums.sort()
    front = []
    best = -1
    for x in sums:
        v = x & vmask
        if v > best:
            if x >> vbits > cap:
                break
            best = v
            front.append(x)
    return front


def mitm(ws, vs, cap):
    """Meet in the middle: frontier of each half, then a two-pointer
    join for the best complementary pair within capacity."""
    vbits = max(1, sum(vs).bit_length())
    vmask = (1 << vbits) - 1
    keys = [(w << vbits) | v for w, v in zip(ws, vs)]
    half = len(keys) // 2
    left = _frontier(keys[:half], cap, vbits, vmask)
    right = _frontier(keys[half:], cap, vbits, vmask)
    rweights = [x >> vbits for x in right]
    rvalues = [x & vmask for x in right]
    ans = 0
    j = -1
    top = len(rweights)
    for x in reversed(left):
        room = cap - (x >> vbits)
        while j + 1 < top and rweights[j + 1] <= room:
            j += 1
        total = (x & vmask) + rvalues[j]
        if total > ans:
            ans = total
    return ans


def branch_and_bound(ws, vs, cap, node_cap, presorted):
    """DFS branch-and-bound in efficiency order with the fractional
    knapsack bound from prefix sums. Returns None if the node cap is
    hit (caller falls back to another exact method)."""
    from bisect import bisect_right

    if presorted:
        sw, sv = ws, vs
    else:
        items = sorted((-v / w, w, v) for w, v in zip(ws, vs))
        sw = [w for _, w, v in items]
        sv = [v for _, w, v in items]
    n = len(sw)
    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for i in range(n):
        pref_w[i + 1] = pref_w[i] + sw[i]
        pref_v[i + 1] = pref_v[i] + sv[i]
    room = cap
    best = 0
    for w, v in zip(sw, sv):
        if w <= room:
            room -= w
            best += v
    nodes = 0
    stack = [(0, cap, 0)]
    while stack:
        i, room, value = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if value > best:
            best = value
        if i >= n:
            continue
        # Fractional bound: fill `room` with items i.. in order.
        j = bisect_right(pref_w, pref_w[i] + room, i, n + 1) - 1
        bound = value + (pref_v[j] - pref_v[i])
        if j < n:
            bound += sv[j] * (room - (pref_w[j] - pref_w[i])) / sw[j]
        if bound < best + 0.999999999:
            continue
        stack.append((i + 1, room, value))
        if sw[i] <= room:
            stack.append((i + 1, room - sw[i], value + sv[i]))
    return best


def core_reduce(ws, vs, cap):
    """Lagrangian core reduction. Returns (core_ws, core_vs, core_cap,
    base_value, core_upper_bound, efficiency_spread) with core items in
    efficiency order, or None when every item fits fractionally."""
    items = sorted((-v / w, w, v) for w, v in zip(ws, vs))
    room = cap
    upper = 0.0
    lam = 0.0
    break_i = len(items)
    greedy_room = cap
    lower = 0
    for i, (_, w, v) in enumerate(items):
        if w <= greedy_room:
            greedy_room -= w
            lower += v
        if break_i == len(items):
            if w <= room:
                room -= w
                upper += v
            else:
                lam = v / w
                upper += lam * room
                break_i = i
    if break_i == len(items):
        return None
    gap = upper - lower
    # Float safety margin: efficiency mis-ordering and rounding can only
    # move the bound by a relative ~1e-15; fix items only well past it.
    margin = upper * 1e-12 + 1e-9
    core_ws = []
    core_vs = []
    core_cap = cap
    base = 0
    for i, (_, w, v) in enumerate(items):
        reduced = v - lam * w
        if i < break_i and reduced > gap + margin:
            core_cap -= w
            base += v
        elif i > break_i and -reduced > gap + margin:
            pass  # provably excluded from every optimum
        else:
            core_ws.append(w)
            core_vs.append(v)
    core_upper = int(upper * (1.0 + 1e-12)) + 2 - base
    spread = items[0][0] / items[-1][0] if items[-1][0] else 1.0
    return core_ws, core_vs, core_cap, base, core_upper, spread


def compress_by_weight(ws, vs, cap):
    """Keep only the best floor(cap / w) items of each weight w: no
    feasible set uses more than that many items of weight w."""
    from heapq import nlargest

    buckets = [[] for _ in range(cap + 1)]
    for w, v in zip(ws, vs):
        buckets[w].append(v)
    kept_ws = []
    kept_vs = []
    for w in range(1, cap + 1):
        top = nlargest(cap // w, buckets[w])
        kept_ws += [w] * len(top)
        kept_vs += top
    return kept_ws, kept_vs


def _small_cap(ws, vs, cap):
    """Packed capacity DP with the filtering and totals folded into one
    pass; the hot path for batches of many tiny cases."""
    items = []
    total_w = 0
    total_v = 0
    max_v = 0
    for w, v in zip(ws, vs):
        if w <= cap and v > 0:
            items.append((w, v))
            total_w += w
            total_v += v
            if v > max_v:
                max_v = v
    if not items:
        return 0
    if total_w <= cap:
        return total_v
    bits = max(total_v.bit_length() + 1, (total_v + max_v).bit_length(), 2)
    ones, high, limit, field = _masks(bits, cap + 1)
    shift1 = bits - 1
    dp = 0
    for w, v in items:
        cand = ((dp + v * ones) << (w * bits)) & limit
        mask = ((((dp | high) - cand) >> shift1) & ones) * field
        dp = cand ^ ((dp ^ cand) & mask)
    return (dp >> (cap * bits)) & field


def solve_case(ws, vs, cap):
    if not ws or cap < 0:
        return 0
    if cap == 0:
        return sum(v for w, v in zip(ws, vs) if w == 0 and v > 0)
    if len(ws) <= 20 and cap <= 128:
        return _small_cap(ws, vs, cap)
    if max(ws) > cap or min(vs) <= 0:
        pairs = [(w, v) for w, v in zip(ws, vs) if w <= cap and v > 0]
        if not pairs:
            return 0
        ws = [w for w, _ in pairs]
        vs = [v for _, v in pairs]
    total_w = sum(ws)
    total_v = sum(vs)
    if total_w <= cap:
        return total_v
    if len(ws) <= 20 and cap <= 128:
        # Tiny capacity: the packed DP is always the cheapest method.
        return cap_dp(ws, vs, cap, total_v)
    if len(ws) > 6 * cap and cap <= 4096:
        ws, vs = compress_by_weight(ws, vs, cap)
        total_w = sum(ws)
        total_v = sum(vs)
        if total_w <= cap:
            return total_v
    base = 0
    upper = total_v
    spread = None
    presorted = False
    if len(ws) >= 24:
        reduced = core_reduce(ws, vs, cap)
        if reduced is not None:
            ws, vs, cap, base, upper, spread = reduced
            presorted = True
            if not ws:
                return base
            if max(ws) > cap:
                pairs = [(w, v) for w, v in zip(ws, vs) if w <= cap]
                if not pairs:
                    return base
                ws = [w for w, _ in pairs]
                vs = [v for _, v in pairs]
            total_w = sum(ws)
            total_v = sum(vs)
            if total_w <= cap:
                return base + total_v
            if upper > total_v:
                upper = total_v
    n = len(ws)
    # Rough cost model in nanoseconds, calibrated on local benchmarks:
    # a SWAR step costs ~fields*bits/3 ns, a MITM subset ~700 ns.
    cap_bits = max(upper.bit_length() + 1,
                   (upper + max(vs)).bit_length(), 2)
    cap_cost = n * (cap + 1) * cap_bits // 3
    val_bits = 32 if total_w + max(ws) < (1 << 31) else 64
    val_cost = n * (total_v + 1) * val_bits // 3
    mitm_cost = (1 << ((n + 1) // 2)) * 700 if n <= 36 else None
    best_cost = min(cap_cost, val_cost,
                    mitm_cost if mitm_cost is not None else 1 << 62)
    if best_cost > 400000:
        if spread is None:
            from itertools import repeat
            from operator import truediv

            eff = list(map(truediv, vs, ws))
            spread = max(eff) / min(eff)
        if spread >= 3.0:
            node_cap = best_cost // 1000
            if node_cap < 3000:
                node_cap = 3000
            elif node_cap > 40000:
                node_cap = 40000
            got = branch_and_bound(ws, vs, cap, node_cap, presorted)
            if got is not None:
                return base + got
    if mitm_cost is not None and mitm_cost <= cap_cost \
            and mitm_cost <= val_cost:
        return base + mitm(ws, vs, cap)
    if cap_cost <= val_cost:
        return base + cap_dp(ws, vs, cap, upper)
    return base + val_dp(ws, vs, cap, total_w)


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        fd = os.open("/input/" + name, os.O_RDONLY)
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        os.close(fd)
        data = b"".join(chunks)
    else:
        name = None
        chunks = []
        while True:
            chunk = os.read(0, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        data = b"".join(chunks)
    toks = data.split()
    if not toks:
        os._exit(0)
    cases = int(toks[0])
    pos = 1
    out = []
    if cases >= 50:
        # Many small cases: converting every token in one C pass beats
        # per-case token slicing plus conversion.
        ints = list(map(int, toks))
        for _ in range(cases):
            count = ints[pos]
            cap = ints[pos + 1]
            pos += 2
            end = pos + 2 * count
            if count == 0 or (cap == 0 and 0 not in ints[pos:end:2]):
                out.append("0")
            elif cap >= count * 1000000000000:
                out.append(str(sum(ints[pos + 1:end:2])))
            else:
                out.append(str(solve_case(ints[pos:end:2],
                                           ints[pos + 1:end:2], cap)))
            pos = end
    else:
        for _ in range(cases):
            count = int(toks[pos])
            cap = int(toks[pos + 1])
            pos += 2
            end = pos + 2 * count
            if count == 0:
                out.append("0")
            elif cap >= count * 1000000000000:
                # Every weight is at most 1e12, so all items fit.
                out.append(str(sum(map(int, toks[pos + 1:end:2]))))
            elif cap == 0 and b"0" not in toks[pos:end:2]:
                out.append("0")
            else:
                ws = list(map(int, toks[pos:end:2]))
                vs = list(map(int, toks[pos + 1:end:2]))
                out.append(str(solve_case(ws, vs, cap)))
            pos = end
    result = ("\n".join(out) + "\n").encode()
    if name is not None:
        stem = name.rsplit(".", 1)[0] if "." in name else name
        fd = os.open("/output/" + stem + ".out",
                     os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.write(fd, result)
        os.close(fd)
    else:
        os.write(1, result)
    os._exit(0)  # skip interpreter shutdown; output is already written


if __name__ == "__main__":
    main()
