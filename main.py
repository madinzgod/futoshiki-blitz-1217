import os
import sys

# Futoshiki solver: candidate bitmasks per cell, queue-driven propagation
# (singleton peer removal, inequality bounds carried through empty cells,
# hidden singles and naked pairs per row/column), initial bounds from
# inequality chains, then MRV search whose ties are broken by dynamic
# degree (unsolved peers right now), static inequality degree, and a
# failure weight (cells whose subtrees fail gain weight and are branched
# on earlier), with binary branching on the least-constraining value.

_CACHE = {}
# tables over every 8-bit candidate mask: population count, smallest and
# largest value present (bit i stands for value i + 1)
_POP = [bin(m).count("1") for m in range(256)]
_MINV = [(m & -m).bit_length() if m else 0 for m in range(256)]
_MAXV = [m.bit_length() for m in range(256)]


def _structure(n):
    got = _CACHE.get(n)
    if got is not None:
        return got
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(tuple(ps))
    units = []
    for r in range(n):
        units.append(tuple(r * n + c for c in range(n)))
    for c in range(n):
        units.append(tuple(r * n + c for r in range(n)))
    full = (1 << n) - 1
    keep_gt = [full ^ ((1 << v) - 1) for v in range(n + 1)]
    keep_lt = [(1 << (v - 1)) - 1 if v else 0 for v in range(n + 2)]
    # each cell's row-unit and column-unit indices, precomputed so the
    # propagation loop never divides or mods to find them
    cell_units = tuple((i // n, n + i % n) for i in range(n * n))
    got = (tuple(peers), tuple(units), full, keep_gt, keep_lt, cell_units)
    _CACHE[n] = got
    return got


def solve_one(n, givens, ineq):
    peers, units, full, keep_gt, keep_lt, cell_units = _structure(n)
    m_cells = n * n
    lt = [[] for _ in range(m_cells)]  # cells that must be greater than i
    gt = [[] for _ in range(m_cells)]  # cells that must be smaller than i
    deg = [0] * m_cells
    for a, b in ineq:
        lt[a].append(b)
        gt[b].append(a)
        deg[a] += 1
        deg[b] += 1
    weight = [0] * m_cells

    # Initial bounds from inequality chains: longest chain ending/starting
    # at each cell (the inequality graph of a solvable puzzle is a DAG).
    indeg = [len(gt[i]) for i in range(m_cells)]
    order = [i for i in range(m_cells) if indeg[i] == 0]
    lo = [1] * m_cells
    head = 0
    while head < len(order):
        i = order[head]
        head += 1
        li = lo[i] + 1
        for j in lt[i]:
            if lo[j] < li:
                lo[j] = li
            indeg[j] -= 1
            if indeg[j] == 0:
                order.append(j)
    hi = [n] * m_cells
    for i in reversed(order):
        hj = hi[i] - 1
        for j in gt[i]:
            if hi[j] > hj:
                hi[j] = hj
    masks = [((1 << hi[i]) - 1) ^ ((1 << (lo[i] - 1)) - 1)
             for i in range(m_cells)]
    given_cells = []
    for i, v in enumerate(givens):
        if v:
            masks[i] = 1 << (v - 1)
            given_cells.append(i)

    def propagate(masks, queue, unit_queue):
        # local aliases: this is the hot loop of the whole solver
        peers_l, units_l, lt_l, gt_l = peers, units, lt, gt
        keep_gt_l, keep_lt_l, pop = keep_gt, keep_lt, _POP
        minv, maxv, full_l, n_l = _MINV, _MAXV, full, n
        inq = bytearray(m_cells)
        for i in queue:
            inq[i] = 1
        uinq = bytearray(2 * n_l)
        for u in unit_queue:
            uinq[u] = 1
        q_append = queue.append
        uq_append = unit_queue.append
        while queue or unit_queue:
            while queue:
                i = queue.pop()
                inq[i] = 0
                # units of a shrunk cell are rescanned once the cell
                # queue drains, coalescing many shrinks into one scan
                u, u2 = cell_units[i]
                if not uinq[u]:
                    uinq[u] = 1
                    uq_append(u)
                if not uinq[u2]:
                    uinq[u2] = 1
                    uq_append(u2)
                m = masks[i]
                if not m:
                    return False
                if not m & (m - 1):
                    for p in peers_l[i]:
                        pm = masks[p]
                        if pm & m:
                            nm = pm ^ m
                            if not nm:
                                return False
                            masks[p] = nm
                            if not inq[p]:
                                inq[p] = 1
                                q_append(p)
                kg = keep_gt_l[minv[m]]
                for j in lt_l[i]:
                    jm = masks[j]
                    nm = jm & kg
                    if nm != jm:
                        if not nm:
                            return False
                        masks[j] = nm
                        if not inq[j]:
                            inq[j] = 1
                            q_append(j)
                kl = keep_lt_l[maxv[m]]
                for j in gt_l[i]:
                    jm = masks[j]
                    nm = jm & kl
                    if nm != jm:
                        if not nm:
                            return False
                        masks[j] = nm
                        if not inq[j]:
                            inq[j] = 1
                            q_append(j)
            if unit_queue:
                u = unit_queue.pop()
                uinq[u] = 0
                cells = units_l[u]
                once = 0
                twice = 0
                pairs = []
                for i in cells:
                    m = masks[i]
                    twice |= once & m
                    once |= m
                    if pop[m] == 2:
                        pairs.append(m)
                if once != full_l:
                    return False
                hidden = once & ~twice
                if hidden:
                    for i in cells:
                        m = masks[i]
                        h = m & hidden
                        if h and h != m:
                            masks[i] = h
                            if not inq[i]:
                                inq[i] = 1
                                q_append(i)
                # naked pairs: a 2-mask held by exactly two cells of the
                # unit removes those values from every other cell
                pair_count = {}
                if len(pairs) >= 2:
                    for pm in pairs:
                        pair_count[pm] = pair_count.get(pm, 0) + 1
                for pm, cnt in pair_count.items():
                    if cnt != 2:
                        continue
                    for i in cells:
                        m = masks[i]
                        if m != pm and m & pm:
                            nm = m & ~pm
                            if not nm:
                                return False
                            masks[i] = nm
                            if not inq[i]:
                                inq[i] = 1
                                q_append(i)
        return True

    def search(masks):
        best = -1
        best_score = 10 ** 9
        pop, deg_l, weight_l = _POP, deg, weight
        # MRV first: collect every cell tied at the smallest domain,
        # then break the tie by how constrained each candidate is in
        # the current state (dynamic degree), not just statically.
        cand = []
        minpop = 99
        for i in range(m_cells):
            m = masks[i]
            if m & (m - 1):
                p = pop[m]
                if p < minpop:
                    minpop = p
                    cand = [i]
                elif p == minpop:
                    cand.append(i)
        for i in cand:
            dyn = 0
            for p in peers[i]:
                pm = masks[p]
                if pm & (pm - 1):
                    dyn += 1
            score = -dyn - deg_l[i] - weight_l[i]
            if score < best_score:
                best = i
                best_score = score
        if best < 0:
            return masks
        m = masks[best]
        # least-constraining value first: the value fewest peers can take
        peer_count = [0] * (n + 1)
        maxv = _MAXV
        for p in peers[best]:
            pm = masks[p] & m
            while pm:
                bit = pm & -pm
                pm ^= bit
                peer_count[maxv[bit]] += 1
        bit = m & -m
        best_peer = peer_count[maxv[bit]]
        rest = m ^ bit
        while rest:
            b = rest & -rest
            rest ^= b
            score = peer_count[maxv[b]]
            if score < best_peer:
                best_peer = score
                bit = b
        child = masks[:]
        child[best] = bit
        if propagate(child, [best], []):
            got = search(child)
            if got is not None:
                return got
        child = masks[:]
        child[best] = m ^ bit
        if propagate(child, [best], []):
            got = search(child)
            if got is not None:
                return got
        weight[best] += 4
        return None

    if not propagate(masks, given_cells, list(range(2 * n))):
        return None
    return search(masks)


def main():
    data = None
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            with open("/input/" + name, "rb") as f:
                data = f.read()
            out_path = "/output/" + name[:-3] + ".out"
            break
    if data is None:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    pos = 1
    out = []
    for _ in range(nums[0]):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineq.append((r1 * n + c1, r2 * n + c2))
        masks = solve_one(n, givens, ineq)
        vals = [str(_MAXV[m]) for m in masks]
        for r in range(n):
            out.append(" ".join(vals[r * n:(r + 1) * n]))
    text = "\n".join(out) + "\n"
    if out_path:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


main()
