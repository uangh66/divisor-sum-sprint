"""Divisor Sum Sprint: fastest Python.

The grader puts one case in /input/<id>.in (N, then N integers X with
2 <= X <= 2**62 - 1) and reads the answers from /output/<id>.out:
sigma(X), the sum of all positive divisors of X, one per line.  The
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables name those
directories when set.  With no .in file present it falls back to
stdin/stdout, which is only for local testing.

Method, per number:
  1. Trial-divide by the primes up to 100 (strips smooth factors).
  2. Perfect-square check via math.isqrt (prime squares would otherwise
     be the slowest Pollard-rho cases).
  3. Deterministic Miller-Rabin for 64-bit integers (the 7-base set
     2, 325, 9375, 28178, 450775, 9780504, 1795265022), so primes never
     reach Pollard rho.
  4. Remaining hard composites are factored with Brent's Pollard rho.
     Four numbers at a time are packed by CRT into one modulus
     M = n1*n2*n3*n4 and iterated together: Y -> Y*Y + C (mod M) advances
     every lane's rho walk at once, because arithmetic mod M reduces
     mod each ni.  The batch product Q of (X - Y) terms is accumulated
     mod M, and gcd(Q, M) reveals a factor of whichever lane collided.
     A solved lane is immediately replaced by the next queued number
     (states are recombined with CRT), so the packed loop stays full.
     When at most two hard numbers remain, they finish with ordinary
     single-number Brent walks, which avoids tail waste.
"""

from math import gcd, isqrt
from os import environ, listdir
from os.path import join
from sys import stdin, stdout

SMALL_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
    67, 71, 73, 79, 83, 89, 97,
)
MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
LANES = 4          # numbers packed into one CRT modulus
BATCH = 64         # rho steps between gcd checks in the packed loop
PLAIN_BATCH = 128  # rho steps between gcd checks in a single walk


def is_prime(n):
    """Deterministic Miller-Rabin for n < 2**64.

    Callers guarantee n is coprime to the primes up to 100, but the test
    itself is correct for every odd n > 2.
    """
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def brent_factor(n, y=2, c=1, x=None, r=1, countdown=None):
    """Return a nontrivial factor of composite n via Brent's rho.

    The walk state (y, c, snapshot x, block length r and the steps left
    in the block) may be passed in to continue a walk started elsewhere.
    """
    if countdown is None:
        countdown = r
    if x is None:
        x = y
    while True:
        # One Brent block: snapshot x is fixed, walk `countdown` steps.
        left = countdown
        degenerate = False
        while left:
            step = PLAIN_BATCH if left > PLAIN_BATCH else left
            q = 1
            ys = y
            for _ in range(step):
                y = (y * y + c) % n
                q = q * (x - y) % n
            g = gcd(q, n)
            if g == 1:
                left -= step
                continue
            if g < n:
                return g
            # g == n: replay this batch one step at a time to isolate
            # a proper factor.  If no step gives one (a step hit x
            # exactly mod n), this polynomial/seed pair is degenerate.
            y = ys
            for _ in range(step):
                y = (y * y + c) % n
                g = gcd(x - y, n)
                if 1 < g < n:
                    return g
            degenerate = True
            break
        if not degenerate:
            # Block finished with no collision: double and re-snapshot.
            r *= 2
            if r <= 1 << 22:
                x = y
                countdown = r
                continue
            # Far past the expected collision time: restart below.
        # Restart with the next polynomial and a shifted seed.
        c += 1
        y = 2 + c
        x = y
        r = 1
        countdown = 1


class Lane:
    """One hard composite inside the packed CRT walk."""

    __slots__ = ("idx", "n", "mult", "c", "x", "y", "r", "countdown")

    def __init__(self, idx, n, mult):
        self.idx = idx
        self.n = n
        self.mult = mult
        self.c = 1
        self.x = 2
        self.y = 2
        self.r = 1
        self.countdown = 1


def packed_factor(queue, emit):
    """Factor every (idx, n, mult) in queue, calling emit(idx, factor,
    mult) and emit(idx, cofactor, mult) as each number splits.

    `emit` classifies each split part; parts that are hard again are
    collected by the caller for a later batch, not added to `queue`.
    """
    lanes = []
    pos = 0  # next queue item to load into a lane

    while True:
        # Fill free lanes from the queue.
        while len(lanes) < LANES and pos < len(queue):
            idx, n, mult = queue[pos]
            pos += 1
            lanes.append(Lane(idx, n, mult))
        if not lanes:
            return
        if len(lanes) <= 2 and pos >= len(queue):
            # Tail: finish the last one or two walks singly.
            for lane in lanes:
                g = brent_factor(lane.n, lane.y, lane.c, lane.x,
                                 lane.r, lane.countdown)
                emit(lane.idx, g, lane.mult)
                emit(lane.idx, lane.n // g, lane.mult)
            lanes = []
            continue

        # CRT packing needs coprime lane moduli.  A shared factor is
        # itself a split for both lanes, so resolve it directly.
        conflict = False
        for i in range(len(lanes)):
            for j in range(i + 1, len(lanes)):
                a, b = lanes[i], lanes[j]
                g = gcd(a.n, b.n)
                if g == 1:
                    continue
                conflict = True
                if g < a.n and g < b.n:
                    lanes = [l for l in lanes if l is not a and l is not b]
                    emit(a.idx, g, a.mult)
                    emit(a.idx, a.n // g, a.mult)
                    emit(b.idx, g, b.mult)
                    emit(b.idx, b.n // g, b.mult)
                elif a.n == b.n:
                    lanes = [l for l in lanes if l is not a and l is not b]
                    f = brent_factor(a.n, a.y, a.c, a.x, a.r, a.countdown)
                    emit(a.idx, f, a.mult)
                    emit(a.idx, a.n // f, a.mult)
                    emit(b.idx, f, b.mult)
                    emit(b.idx, b.n // f, b.mult)
                elif g == a.n:  # a.n divides b.n
                    lanes = [l for l in lanes if l is not b]
                    emit(b.idx, a.n, b.mult)
                    emit(b.idx, b.n // a.n, b.mult)
                else:  # b.n divides a.n
                    lanes = [l for l in lanes if l is not a]
                    emit(a.idx, b.n, a.mult)
                    emit(a.idx, a.n // b.n, a.mult)
                break
            if conflict:
                break
        if conflict:
            continue

        # Snapshot any lane whose block ended in the previous batch.
        for lane in lanes:
            if lane.countdown == 0:
                lane.r *= 2
                if lane.r > 1 << 22:
                    lane.c += 1
                    lane.y = 2 + lane.c
                    lane.r = 1
                lane.x = lane.y
                lane.countdown = lane.r

        # Build the packed CRT state from the per-lane states.
        M = 1
        for lane in lanes:
            M *= lane.n
        coeffs = []
        for lane in lanes:
            mi = M // lane.n
            coeffs.append(mi * pow(mi, -1, lane.n))
        X = Y = C = 0
        for lane, coeff in zip(lanes, coeffs):
            X += lane.x * coeff
            Y += lane.y * coeff
            C += lane.c * coeff
        X %= M
        Y %= M
        C %= M

        # Walk until a lane splits or restarts; then rebuild the
        # packed state with the replacement lanes.  Snapshots update
        # the packed state in place and do not break this loop.
        while True:
            batch = BATCH
            for lane in lanes:
                if lane.countdown < batch:
                    batch = lane.countdown
            y_start = Y
            Q = 1
            for _ in range(batch):
                Y = (Y * Y + C) % M
                Q = Q * (X - Y) % M
            for lane in lanes:
                lane.countdown -= batch

            G = gcd(Q, M)
            changed = False
            if G > 1:
                survivors = []
                restarted = set()
                for lane in lanes:
                    g = gcd(G, lane.n)
                    if g == 1:
                        survivors.append(lane)
                    elif g < lane.n:
                        emit(lane.idx, g, lane.mult)
                        emit(lane.idx, lane.n // g, lane.mult)
                        changed = True
                    else:
                        # Both factors collided in one batch: replay
                        # this lane's batch step by step.
                        y = y_start % lane.n
                        x = X % lane.n
                        found = 0
                        for _ in range(batch):
                            y = (y * y + lane.c) % lane.n
                            g = gcd(x - y, lane.n)
                            if 1 < g < lane.n:
                                found = g
                                break
                        if found:
                            emit(lane.idx, found, lane.mult)
                            emit(lane.idx, lane.n // found, lane.mult)
                        else:
                            # Degenerate walk for this lane: restart it
                            # with the next polynomial.
                            lane.c += 1
                            lane.y = 2 + lane.c
                            lane.x = lane.y
                            lane.r = 1
                            lane.countdown = 1
                            restarted.add(id(lane))
                            survivors.append(lane)
                        changed = True
                if changed:
                    # Sync survivor states out of the packed walk
                    # (restarted lanes already hold their fresh state).
                    for lane in survivors:
                        if id(lane) not in restarted:
                            lane.y = Y % lane.n
                            lane.x = X % lane.n
                    lanes = survivors
                    break

            # Snapshot lanes whose Brent block just ended, updating the
            # packed state in place: coeff is 1 mod this lane's n and 0
            # mod every other lane's, so adding delta*coeff changes
            # only this lane's residue.  No CRT rebuild needed.
            for lane, coeff in zip(lanes, coeffs):
                if lane.countdown != 0:
                    continue
                lane.r *= 2
                if lane.r > 1 << 22:
                    # Far past the expected collision time: restart
                    # this lane with the next polynomial.
                    lane.c += 1
                    C = (C + coeff) % M
                    new_y = 2 + lane.c
                    Y = (Y + (new_y - Y % lane.n) * coeff) % M
                    X = (X + (new_y - X % lane.n) * coeff) % M
                    lane.y = lane.x = new_y
                    lane.r = 1
                else:
                    X = (X + ((Y - X) % lane.n) * coeff) % M
                    lane.y = Y % lane.n
                    lane.x = lane.y
                lane.countdown = lane.r


def sigma_all(xs):
    """Return [sigma(x) for x in xs]."""
    factors = [dict() for _ in xs]   # idx -> {prime: exponent}
    hard = []                        # (idx, n, mult) needing rho

    def emit(idx, n, mult):
        """Classify a cofactor: prime, square, or hard composite."""
        if n == 1:
            return
        root = isqrt(n)
        if root * root == n:
            emit(idx, root, mult * 2)
            return
        if is_prime(n):
            fac = factors[idx]
            fac[n] = fac.get(n, 0) + mult
            return
        hard.append((idx, n, mult))

    for idx, x in enumerate(xs):
        n = x
        fac = factors[idx]
        for p in SMALL_PRIMES:
            if p * p > n:
                break
            if n % p == 0:
                e = 0
                while n % p == 0:
                    n //= p
                    e += 1
                fac[p] = fac.get(p, 0) + e
        if n > 1:
            emit(idx, n, 1)

    while hard:
        # Factor each distinct hard number once per batch; identical
        # numbers share the split.  Cofactors that turn out hard again
        # are appended to `hard` by emit and handled in the next batch.
        batch, hard = hard, []
        groups = {}
        order = []
        for idx, n, mult in batch:
            if n in groups:
                groups[n].append((idx, mult))
            else:
                groups[n] = [(idx, mult)]
                order.append(n)
        unique = [(i, n, 1) for i, n in enumerate(order)]

        def emit_group(uidx, m, _mult, order=order, groups=groups):
            for idx, mult in groups[order[uidx]]:
                emit(idx, m, mult)

        packed_factor(unique, emit_group)

    out = []
    for fac in factors:
        sigma = 1
        for p, e in fac.items():
            # 1 + p + ... + p**e
            term = 1
            power = 1
            for _ in range(e):
                power *= p
                term += power
            sigma *= term
        out.append(sigma)
    return out


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    try:
        for entry in listdir(in_dir):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        pass
    if name is None:
        # Local testing only: the grader always provides a .in file.
        data = stdin.buffer.read().split()
        if not data:
            return
        n = int(data[0])
        xs = [int(tok) for tok in data[1:1 + n]]
        stdout.write("\n".join(map(str, sigma_all(xs))) + "\n")
        return
    with open(join(in_dir, name), "rb") as f:
        data = f.read().split()
    n = int(data[0])
    xs = [int(tok) for tok in data[1:1 + n]]
    with open(join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(map(str, sigma_all(xs))) + "\n")


if __name__ == "__main__":
    main()
