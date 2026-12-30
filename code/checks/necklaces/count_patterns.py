"""Count primitive binary necklaces by two independent enumerations."""

from fractions import Fraction


def lyndon_words(n):
    """Generate the least rotation of each primitive word of length n."""
    a = [0] * (n + 1)

    def extend(t, period):
        if t > n:
            if period == n:
                yield tuple(a[1:])
            return
        # Copy the current period, or increase the next bit to start a new one.
        a[t] = a[t - period]
        yield from extend(t + 1, period)
        if a[t - period] == 0:
            a[t] = 1
            yield from extend(t + 1, t)

    yield from extend(1, 1)


def omega(word):
    positions = [i for i, bit in enumerate(word) if bit]
    marks = [0] * len(word)
    if positions:
        positions.append(positions[0] + len(word))
        for i, j in zip(positions, positions[1:]):
            marks[i] = int((j - i - 1) % 2 == 0)
    return tuple(marks)


def count_lyndon(q):
    ell = g = f = 0
    for word in lyndon_words(q):
        ones = sum(word)
        ell += ones % 2
        if (q - ones) % 2 == 0:
            continue
        w = omega(word)
        nu = sum(w)
        if nu == 0 or (5 * nu <= 2 * q and any(
            not (w[i - 2] or w[i - 1] or w[i]) for i in range(q)
        )):
            g += 1
        f += 3 * nu < q
    return ell, g, f


def omega_string(s):
    # Look forward separately from each one, including across the boundary.
    doubled = s + s
    return ''.join('1' if bit == '1' and (doubled.index('1', i + 1) - i) % 2
                   else '0' for i, bit in enumerate(s))


def count_all_words(q):
    ell = g = f = 0
    for value in range(1 << q):
        s = format(value, f'0{q}b')
        # An interior occurrence is a nonidentity rotation fixing s.
        if s in (s + s)[1:-1]:
            continue
        ell += s.count('1') % 2
        if s.count('0') % 2:
            w = omega_string(s)
            k = w.count('1')
            g += k == 0 or (5 * k <= 2 * q and '000' in w + w[:2])
            f += 3 * k < q
    totals = (ell, g, f)
    assert all(t % q == 0 for t in totals), (q, totals)
    return tuple(t // q for t in totals)


def main():
    for s, expected in [('0001', '0000'), ('00011', '00010'),
                        ('011', '010'), ('0111', '0110'), ('001', '001')]:
        assert omega(tuple(map(int, s))) == tuple(map(int, expected))
        assert omega_string(s) == expected

    print(' q     ell       G       F   G/ell   F/ell')
    ratios = {'G/ell': {}, 'F/ell': {}}
    for q in range(2, 21):
        counts = count_lyndon(q)
        check = count_all_words(q)
        assert counts == check, (q, counts, check)
        ell, g, f = counts
        print(f'{q:2} {ell:7} {g:7} {f:7} {g/ell:7.4f} {f/ell:7.4f}')
        if q >= 8:
            ratios['G/ell'][q] = Fraction(g, ell)
            ratios['F/ell'][q] = Fraction(f, ell)

    print('8 <= q <= 20')
    for label, series in ratios.items():
        for op in (min, max):
            extreme = op(series.values())
            indices = [q for q, v in series.items() if v == extreme]
            print(f'{label} {op.__name__} = {float(extreme):.4f} at q = {indices}')
    values = list(ratios['G/ell'].values())
    monotone = values == sorted(values) or values == sorted(values, reverse=True)
    print('G/ell monotone:', monotone)
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
