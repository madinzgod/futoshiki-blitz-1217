import os
import sys

# Futoshiki solver: candidate bitmasks per cell, queue-driven propagation
# (singleton peer removal, inequality bounds carried through empty cells,
# hidden singles and naked pairs per row/column), then MRV search.


def solve_one(n, givens, ineq):
    m_cells = n * n
    full = (1 << n) - 1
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
    unit_of = [(i // n, n + i % n) for i in range(m_cells)]
    lt = [[] for _ in range(m_cells)]  # cells that must be greater than i
    gt = [[] for _ in range(m_cells)]  # cells that must be smaller than i
    for a, b in ineq:
        lt[a].append(b)
        gt[b].append(a)
    deg = [len(lt[i]) + len(gt[i]) for i in range(m_cells)]
    # keep values > v  /  keep values < v, indexed by v
    keep_gt = [full ^ ((1 << v) - 1) for v in range(n + 1)]
    keep_lt = [(1 << (v - 1)) - 1 if v else 0 for v in range(n + 2)]

    # Initial bounds from inequality chains: longest chain ending/starting
    # at each cell (the inequality graph of a solvable puzzle is a DAG).
    indeg = [len(gt[i]) for i in range(m_cells)]
    order = [i for i in range(m_cells) if indeg[i] == 0]
    lo = [1] * m_cells
    head = 0
    while head < len(order):
        i = order[head]
        head += 1
        for j in lt[i]:
            if lo[j] < lo[i] + 1:
                lo[j] = lo[i] + 1
            indeg[j] -= 1
            if indeg[j] == 0:
                order.append(j)
    hi = [n] * m_cells
    for i in reversed(order):
        for j in gt[i]:
            if hi[j] > hi[i] - 1:
                hi[j] = hi[i] - 1
    masks = [((1 << hi[i]) - 1) ^ ((1 << (lo[i] - 1)) - 1)
             for i in range(m_cells)]
    for i, v in enumerate(givens):
        if v:
            masks[i] = 1 << (v - 1)

    def propagate(masks, queue, unit_queue):
        inq = bytearray(m_cells)
        for i in queue:
            inq[i] = 1
        uinq = bytearray(2 * n)
        for u in unit_queue:
            uinq[u] = 1

        def shrink(i, nm):
            if not nm:
                return False
            masks[i] = nm
            if not inq[i]:
                inq[i] = 1
                queue.append(i)
            u, w = unit_of[i]
            if not uinq[u]:
                uinq[u] = 1
                unit_queue.append(u)
            if not uinq[w]:
                uinq[w] = 1
                unit_queue.append(w)
            return True

        while queue or unit_queue:
            while queue:
                i = queue.pop()
                inq[i] = 0
                m = masks[i]
                if not m:
                    return False
                if not m & (m - 1):
                    for p in peers[i]:
                        pm = masks[p]
                        if pm & m and not shrink(p, pm ^ m):
                            return False
                mn = (m & -m).bit_length()
                mx = m.bit_length()
                kg = keep_gt[mn]
                for j in lt[i]:
                    jm = masks[j]
                    nm = jm & kg
                    if nm != jm and not shrink(j, nm):
                        return False
                kl = keep_lt[mx]
                for j in gt[i]:
                    jm = masks[j]
                    nm = jm & kl
                    if nm != jm and not shrink(j, nm):
                        return False
            if unit_queue:
                u = unit_queue.pop()
                uinq[u] = 0
                cells = units[u]
                once = 0
                twice = 0
                pairs = []
                for i in cells:
                    m = masks[i]
                    twice |= once & m
                    once |= m
                    rest = m & (m - 1)
                    if rest and not rest & (rest - 1):
                        pairs.append(m)
                if once != full:
                    return False
                hidden = once & ~twice
                if hidden:
                    for i in cells:
                        m = masks[i]
                        h = m & hidden
                        if h and h != m and not shrink(i, h):
                            return False
                # naked pairs: a 2-mask held by exactly two cells of the
                # unit removes those values from every other cell
                done = []
                for pm in pairs:
                    if pm in done or pairs.count(pm) != 2:
                        continue
                    done.append(pm)
                    for i in cells:
                        m = masks[i]
                        if m != pm and m & pm:
                            if not shrink(i, m & ~pm):
                                return False
        return True

    def search(masks):
        best = -1
        best_cnt = n + 1
        best_deg = -1
        for i, m in enumerate(masks):
            if m & (m - 1):
                cnt = m.bit_count()
                if cnt < best_cnt or (cnt == best_cnt and deg[i] > best_deg):
                    best = i
                    best_cnt = cnt
                    best_deg = deg[i]
        if best < 0:
            return masks
        m = masks[best]
        while m:
            bit = m & -m
            m ^= bit
            child = masks[:]
            child[best] = bit
            if propagate(child, [best], []):
                got = search(child)
                if got is not None:
                    return got
        return None

    if not propagate(masks, list(range(m_cells)), list(range(2 * n))):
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
        vals = [str(m.bit_length()) for m in masks]
        for r in range(n):
            out.append(" ".join(vals[r * n:(r + 1) * n]))
    text = "\n".join(out) + "\n"
    if out_path:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


main()
