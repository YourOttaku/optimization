import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fractions import Fraction as Fr

# рядок обмеження: (коефіцієнти, знак, права частина)
C1 = [9, 8]
R1 = [([1, 0], "<=", 6), ([0, 1], "<=", 6), ([1, 1], "<=", 11)]
C2 = [9, 1]
R2 = [([1, 1], ">=", 6), ([1, 0], "<=", 2), ([0, 1], "<=", 8)]


def fs(v):
    return str(v)


def print_table(T, basis, names, k, title):
    # друк однієї симплекс-таблиці
    print("  таблиця %d (%s)" % (k, title))
    print("  " + "%-5s" % "баз" + "".join("%8s" % n for n in names) + "%8s" % "b")
    for i, row in enumerate(T[:-1]):
        print("  " + "%-5s" % names[basis[i]] + "".join("%8s" % fs(v) for v in row))
    print("  " + "%-5s" % "Z" + "".join("%8s" % fs(v) for v in T[-1]))


def vertex_of(T, basis, n):
    # координати вершини за базисом
    x = [Fr(0)] * n
    for i, j in enumerate(basis):
        if j < n:
            x[j] = T[i][-1]
    return x


def pivot(T, r, c):
    # перерахунок Жордана-Гаусса за ведучим елементом
    p = T[r][c]
    T[r] = [v / p for v in T[r]]
    for i in range(len(T)):
        if i != r and T[i][c] != 0:
            f = T[i][c]
            T[i] = [a - f * b for a, b in zip(T[i], T[r])]


def run(T, basis, names, n, rule, title, verbose=True):
    # цикл симплекс-методу; повертає журнал таблиць і шлях
    k = 0
    path = []
    steps = []
    while True:
        x = vertex_of(T, basis, n)
        path.append((x, -T[-1][-1] if False else T[-1][-1]))
        if verbose:
            print_table(T, basis, names, k, title)
            print("    вершина (%s), значення Z-рядка %s" % ("; ".join(fs(v) for v in x), fs(T[-1][-1])))
        zrow = T[-1][:-1]
        neg = [j for j, v in enumerate(zrow) if v < 0]
        if not neg:
            return k, path, steps
        if rule == "bland":
            c = min(neg)
        else:
            c = min(neg, key=lambda j: (zrow[j], j))
        cand = [(T[i][-1] / T[i][c], basis[i], i) for i in range(len(T) - 1) if T[i][c] > 0]
        if not cand:
            raise ValueError("Z необмежена (у стовпці %s немає додатних елементів)" % names[c])
        if rule == "bland":
            _, _, r = min(cand, key=lambda t: (t[0], t[1]))
        else:
            _, _, r = min(cand, key=lambda t: (t[0], t[2]))
        if verbose:
            print("    ведучий стовпець %s, ведучий рядок %s, ведучий елемент %s" % (names[c], names[basis[r]], fs(T[r][c])))
        steps.append((names[c], names[basis[r]]))
        pivot(T, r, c)
        basis[r] = c
        k += 1


def lp(c, rows, mode="max", rule="dantzig", verbose=True, title="Z"):
    # загальний розв'язувач
    n = len(c)
    m = len(rows)
    ge = [i for i, r in enumerate(rows) if r[1] == ">="]
    na = len(ge)
    names = ["x%d" % (j + 1) for j in range(n)] + [("s%d" % (i + 1)) for i in range(m)] + ["a%d" % (i + 1) for i in range(na)]
    N = n + m + na
    T = []
    basis = []
    ai = 0
    for i, (a, s, b) in enumerate(rows):
        row = [Fr(v) for v in a] + [Fr(0)] * (m + na) + [Fr(b)]
        row[n + i] = Fr(1) if s == "<=" else Fr(-1)
        if s == ">=":
            row[n + m + ai] = Fr(1)
            basis.append(n + m + ai)
            ai += 1
        else:
            basis.append(n + i)
        T.append(row)
    cc = [Fr(v) for v in c]
    zr = [-v for v in cc] if mode == "max" else list(cc)
    info = {"names": names, "n": n, "m": m}
    if na:
        # фаза 1: максимізація -(a1+...), рядок W = -a
        w = [Fr(0)] * (N + 1)
        for j in range(n + m, N):
            w[j] = Fr(1)
        for i in range(m):
            if basis[i] >= n + m:
                w = [a - b for a, b in zip(w, T[i])]
        T.append(w)
        if verbose:
            print("  --- фаза 1 (мінімізуємо суму штучних змінних) ---")
        k1, p1, st1 = run(T, basis, names, n, rule, "фаза 1", verbose)
        if T[-1][-1] != 0:
            raise ValueError("область допустимих розв'язків порожня")
        if any(b >= n + m for b in basis):
            raise ValueError("штучна змінна лишилась у базисі")
        T.pop()
        T = [row[:n + m] + [row[-1]] for row in T]
        names = names[:n + m]
        zr = zr + [Fr(0)]
        zr = zr[:n] + [Fr(0)] * m + [Fr(0)]
        zr[:n] = [-v for v in cc] if mode == "max" else list(cc)
        for i in range(m):
            f = zr[basis[i]]
            if f != 0:
                zr = [a - f * b for a, b in zip(zr, T[i])]
        T.append(zr)
        if verbose:
            print("  --- фаза 2 (справжня цільова функція) ---")
        k2, p2, st2 = run(T, basis, names, n, rule, "фаза 2", verbose)
        info.update(k1=k1, k2=k2, path1=p1, path2=p2, steps=st1 + st2)
        path = p2
        k = k1 + k2
    else:
        T.append(zr + [Fr(0)] * (m + 1))
        k, path, st = run(T, basis, names, n, rule, title, verbose)
        info.update(steps=st)
    x = vertex_of(T, basis, n)
    val = T[-1][-1] if mode == "max" else -T[-1][-1]
    y = T[-1][n:n + m]
    info.update(x=x, val=val, y=y, k=k, path=path, T=T, basis=basis)
    return info


# геометрія: вершини, активні стінки, сусіди 
def walls(rows, n):
    w = []
    for i, (a, s, b) in enumerate(rows):
        w.append(("c%d" % (i + 1), [Fr(v) for v in a], Fr(b), s))
    for j in range(n):
        e = [Fr(0)] * n
        e[j] = Fr(1)
        w.append(("x%d=0" % (j + 1), e, Fr(0), ">="))
    return w


def feasible(p, W):
    for _, a, b, s in W:
        v = sum(ai * pi for ai, pi in zip(a, p))
        if s == "<=" and v > b:
            return False
        if s == ">=" and v < b:
            return False
    return True


def vertices(rows, c, n=2):
    W = walls(rows, n)
    pts = {}
    for (n1, a1, b1, _), (n2, a2, b2, _) in itertools.combinations(W, 2):
        d = a1[0] * a2[1] - a1[1] * a2[0]
        if d == 0:
            continue
        x = (b1 * a2[1] - b2 * a1[1]) / d
        y = (a1[0] * b2 - a2[0] * b1) / d
        p = (x, y)
        if feasible(p, W):
            pts.setdefault(p, set()).update([n1, n2])
    # всі стінки, що проходять через точку
    for p in pts:
        for nm, a, b, _ in W:
            if sum(ai * pi for ai, pi in zip(a, p)) == b:
                pts[p].add(nm)
    cx = sum(float(p[0]) for p in pts) / len(pts)
    cy = sum(float(p[1]) for p in pts) / len(pts)
    order = sorted(pts, key=lambda p: np.arctan2(float(p[1]) - cy, float(p[0]) - cx))
    res = []
    for i, p in enumerate(order):
        z = c[0] * p[0] + c[1] * p[1]
        res.append({"p": p, "walls": sorted(pts[p]), "z": z,
                    "nb": (order[i - 1], order[(i + 1) % len(order)])})
    return res


def print_vertices(vs, label):
    print("  вершини Ω (%s):" % label)
    print("  %-10s %-22s %8s   %s" % ("вершина", "активні стінки", label, "сусіди"))
    for v in vs:
        f = lambda p: "(%s;%s)" % (fs(p[0]), fs(p[1]))
        print("  %-10s %-22s %8s   %s, %s" % (f(v["p"]), ", ".join(v["walls"]), fs(v["z"]), f(v["nb"][0]), f(v["nb"][1])))


# двоїста задача та перевірка ККТ 
def dual_check(c, rows, res):
    n = len(c)
    m = len(rows)
    y = res["y"]
    # двоїста: min W = sum b_j y_j, A^T y >= c, y >= 0
    drows = []
    for j in range(n):
        drows.append(([rows[i][0][j] for i in range(m)], ">=", c[j]))
    d = lp([r[2] for r in rows], drows, "min", "dantzig", verbose=False)
    return d


# Розен: лінійна ЦФ з (0;0), множники u 
def rosen_linear(c, rows):
    n = len(c)
    W = [(nm, np.array([float(v) for v in a]), float(b)) for nm, a, b, s in walls(rows, n)]
    # усі стінки приводимо до виду a x <= b
    W2 = []
    for (nm, a, b), (_, _, _, s) in zip(W, walls(rows, n)):
        if s == ">=":
            W2.append((nm, -a, -b))
        else:
            W2.append((nm, a, b))
    x = np.zeros(n)
    cv = np.array([float(v) for v in c])
    path = [x.copy()]
    log = []
    active = [i for i, (nm, a, b) in enumerate(W2) if abs(a @ x - b) < 1e-9]
    for _ in range(20):
        if active:
            A = np.array([W2[i][1] for i in active])
            u = np.linalg.solve(A @ A.T, A @ cv)
            P = np.eye(n) - A.T @ np.linalg.solve(A @ A.T, A)
        else:
            u = np.array([])
            P = np.eye(n)
        d = P @ cv
        if np.linalg.norm(d) < 1e-9:
            if len(u) == 0 or u.min() >= -1e-9:
                log.append((x.copy(), [W2[i][0] for i in active], list(u)))
                return path, log
            q = int(np.argmin(u))
            log.append((x.copy(), [W2[i][0] for i in active], list(u)))
            active.pop(q)
            continue
        t = np.inf
        hit = None
        for i, (nm, a, b) in enumerate(W2):
            if i in active:
                continue
            ad = a @ d
            if ad > 1e-12:
                ti = (b - a @ x) / ad
                if ti < t:
                    t, hit = ti, i
        if hit is None:
            raise ValueError("Z необмежена")
        log.append((x.copy(), [W2[i][0] for i in active], list(u)))
        x = x + t * d
        path.append(x.copy())
        active.append(hit)
    return path, log


# графіки 
def draw_region(ax, vs, c, rows, title, label, opt=None, mode="max", paths=None):
    pts = np.array([[float(v["p"][0]), float(v["p"][1])] for v in vs])
    ax.fill(pts[:, 0], pts[:, 1], color="#cfe3f5", alpha=0.7, zorder=1)
    ax.plot(np.append(pts[:, 0], pts[0, 0]), np.append(pts[:, 1], pts[0, 1]), "-", color="#1f4e79", lw=2, zorder=2)
    zs = sorted(float(v["z"]) for v in vs)
    lo, hi = zs[0], zs[-1]
    xs = np.linspace(-1, pts[:, 0].max() + 2, 50)
    for z in np.linspace(lo, hi, 5):
        if c[1] != 0:
            ax.plot(xs, (z - c[0] * xs) / c[1], "--", color="gray", lw=0.8, zorder=1)
    for v in vs:
        ax.plot(float(v["p"][0]), float(v["p"][1]), "o", color="#1f4e79", zorder=3)
        ax.annotate("(%s;%s)\n%s=%s" % (fs(v["p"][0]), fs(v["p"][1]), label, fs(v["z"])),
                    (float(v["p"][0]), float(v["p"][1])), textcoords="offset points", xytext=(6, 6), fontsize=8)
    if opt is not None:
        ax.plot(float(opt[0]), float(opt[1]), "*", ms=18, color="#d62728", zorder=4, label="оптимум")
    ax.set_xlim(-1, pts[:, 0].max() + 2)
    ax.set_ylim(-1, pts[:, 1].max() + 2)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.set_aspect("equal")


def main():
    print("=" * 70)
    print("перевірка на прикладах")
    print("=" * 70)
    lec = [([1, 0], "<=", 4), ([0, 2], "<=", 12), ([3, 2], "<=", 18)]
    rd = lp([3, 5], lec, "max", "dantzig", verbose=True)
    rb = lp([3, 5], lec, "max", "bland", verbose=False)
    assert rd["x"] == [2, 6] and rd["val"] == 36 and rd["y"] == [0, Fr(3, 2), 1] and rd["k"] == 2
    assert rb["x"] == [2, 6] and rb["k"] == 3 and [p[1] for p in rb["path"]] == [0, 12, 27, 36]
    print(" Данциг 2 переходи, Бленд 3 переходи, x*=(2;6), Z*=36, y=(0;3/2;1) - збігається")
    tp = lp([2, 3], [([1, 1], ">=", 4), ([1, 0], "<=", 3), ([0, 1], "<=", 3)], "min", "dantzig", verbose=False)
    assert tp["x"] == [3, 1] and tp["val"] == 9 and tp["k1"] == 2 and tp["k2"] == 0
    print("  двофазний приклад: x*=(3;1), W*=9, фаза 1 - 2 переходи, фаза 2 - 0 - збігається")
    try:
        lp([1, 1], [([-1, 1], "<=", 1), ([1, -2], "<=", 2)], "max", "dantzig", verbose=False)
        raise SystemExit("помилка: необмеженість не виявлена")
    except ValueError as e:
        print("  необмежена задача: %s" % e)

    print()
    print("=" * 70)
    print("частина 1: Z = 9x1 + 8x2 -> max;  x1<=6, x2<=6, x1+x2<=11;  x>=0")
    print("=" * 70)
    print("  канонічна форма: x1 + s1 = 6;  x2 + s2 = 6;  x1 + x2 + s3 = 11;  всі змінні >= 0")
    vs = vertices(R1, C1)
    print_vertices(vs, "Z")
    print("\n  --- правило Данцига ---")
    r1 = lp(C1, R1, "max", "dantzig")
    print("  результат: x*=(%s), Z*=%s, переходів %d" % ("; ".join(fs(v) for v in r1["x"]), fs(r1["val"]), r1["k"]))
    print("  шлях: " + " -> ".join("(%s;%s)" % (fs(p[0][0]), fs(p[0][1])) for p in r1["path"]))
    print("  Z уздовж шляху: " + ", ".join(fs(p[1]) for p in r1["path"]))
    print("\n  --- правило Бленда ---")
    r2 = lp(C1, R1, "max", "bland")
    print("  результат: x*=(%s), Z*=%s, переходів %d" % ("; ".join(fs(v) for v in r2["x"]), fs(r2["val"]), r2["k"]))
    print("  шлях: " + " -> ".join("(%s;%s)" % (fs(p[0][0]), fs(p[0][1])) for p in r2["path"]))
    print("  Z уздовж шляху: " + ", ".join(fs(p[1]) for p in r2["path"]))
    print("\n  порівняння правил: Данциг %d перерахунків, Бленд %d перерахунків" % (r1["k"], r2["k"]))

    print("\n  --- тіньові ціни ---")
    y = r1["y"]
    for i, v in enumerate(y):
        print("  y%d = %s  (стінка c%d)" % (i + 1, fs(v), i + 1))
    zsum = sum(Fr(R1[i][2]) * y[i] for i in range(3))
    print("  перевірка: Z* = sum bj*yj = %s (Z* = %s)" % (fs(zsum), fs(r1["val"])))
    for j in range(2):
        s = sum(Fr(R1[i][0][j]) * y[i] for i in range(3))
        print("  ККТ, координата %d: sum yj*aj = %s, cj = %d" % (j + 1, fs(s), C1[j]))
    assert zsum == r1["val"] and all(sum(Fr(R1[i][0][j]) * y[i] for i in range(3)) == C1[j] for j in range(2))
    d = dual_check(C1, R1, r1)
    print("  двоїста задача: W = 6y1 + 6y2 + 11y3 -> min; y1+y3>=9, y2+y3>=8; y>=0")
    print("  розв'язок двоїстої: y*=(%s), W*=%s" % ("; ".join(fs(v) for v in d["x"]), fs(d["val"])))
    assert d["val"] == r1["val"]
    print("  W* = Z* - сильна двоїстість виконується")

    print("\n  --- додатково: метод Розена з (0;0) ---")
    pth, lg = rosen_linear(C1, R1)
    print("  шлях Розена: " + " -> ".join("(%.0f;%.0f)" % (p[0], p[1]) for p in pth))
    last = lg[-1]
    print("  в кінці активні стінки %s, множники u = %s" % (last[1], ", ".join("%.4g" % (v + 0.0) for v in last[2])))
    print("  множники Розена збігаються з тіньовими цінами y1=%s, y3=%s" % (fs(y[0]), fs(y[2])))

    print()
    print("=" * 70)
    print("частина 2: W = 9x1 + x2 -> min;  x1+x2>=6, x1<=2, x2<=8;  x>=0")
    print("=" * 70)
    print("  канонічна форма: x1 + x2 - s1 + a1 = 6;  x1 + s2 = 2;  x2 + s3 = 8")
    print("  min W = max(-W), тому Z-рядок = (+c); відповідь W = -Z")
    r3 = lp(C2, R2, "min", "dantzig", title="Z=-W")
    print("  результат: x*=(%s), W*=%s; переходів фази 1: %d, фази 2: %d" % ("; ".join(fs(v) for v in r3["x"]), fs(r3["val"]), r3["k1"], r3["k2"]))
    vs2 = vertices(R2, C2)
    print_vertices(vs2, "W")
    best = min(vs2, key=lambda v: v["z"])
    print("  перебір вершин: мінімум W=%s у (%s;%s)" % (fs(best["z"]), fs(best["p"][0]), fs(best["p"][1])))
    assert best["z"] == r3["val"] and list(best["p"]) == r3["x"]
    print("  симплекс і перебір вершин збігаються")

    # графіки 
    fig, ax = plt.subplots(figsize=(6.5, 6))
    draw_region(ax, vs, C1, R1, "1) область Ω, лінії рівня Z = 9·x1 + 8·x2", "Z", opt=r1["x"])
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig("region_part1.png", dpi=150)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax_, cc, rr, rs, ttl in ((a0, C1, R1, (r1, r2), "завдання"), (a1, [3, 5], lec, (rd, rb), "приклад")):
        v_ = vertices(rr, cc)
        draw_region(ax_, v_, cc, rr, ttl + ": шляхи Данцига та Бленда", "Z")
        for res, col, lab, off in ((rs[0], "#d62728", "Данциг, %d перех." % rs[0]["k"], 0.0), (rs[1], "#2ca02c", "Бленд, %d перех." % rs[1]["k"], 0.12)):
            px = [float(p[0][0]) + off for p in res["path"]]
            py = [float(p[0][1]) + off for p in res["path"]]
            ax_.plot(px, py, "-o", color=col, lw=2.5 if off == 0 else 1.8, ms=5, label=lab, zorder=5)
        ax_.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig("paths_two_rules.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    draw_region(ax, vs2, C2, R2, "2) область Ω, лінії рівня W = 9·x1 + x2", "W", opt=r3["x"])
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig("region_part2.png", dpi=150)
    plt.close("all")
    print("\nГрафіки збережено: region_part1.png, paths_two_rules.png, region_part2.png")


if __name__ == "__main__":
    main()