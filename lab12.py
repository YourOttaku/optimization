import numpy as np
import matplotlib.pyplot as plt

EPS = 0.01
SVENN_DELTA = 0.01
GOLDEN_EPS = 1e-6
TOL = 1e-9
MAX_STEPS = 500

H = np.array([[6.0, 1.0], [1.0, 2.0]])
BV = np.array([8.0, 5.0])
X0 = np.array([-5.0, 7.0])
X0_IN = np.array([-3.0, 9.0])       # другий старт: точка всередині Omega
X_CORNER = np.array([1.0, 0.0])     # старт у куті стін 2 і 3
R_CIRCLE = 5.0

A_ALL = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, -1.0]])
B_ALL = np.array([1.0, 1.0, 0.0])


# ф-ція
def F(x):
    return 3 * x[0] ** 2 + x[1] ** 2 + x[0] * x[1] - 8 * x[0] - 5 * x[1]


def grad_F(x):
    return np.array([6 * x[0] + x[1] - 8, 2 * x[1] + x[0] - 5])


# лінійний пошук
def golden(phi, a, b, eps=GOLDEN_EPS):
    r = (np.sqrt(5) - 1) / 2
    x1 = b - r * (b - a)
    x2 = a + r * (b - a)
    f1, f2 = phi(x1), phi(x2)
    while b - a > eps:
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - r * (b - a)
            f1 = phi(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + r * (b - a)
            f2 = phi(x2)
    return (a + b) / 2


def line_search(phi, hmax=np.inf, delta=SVENN_DELTA):
    # Свенн вперед від 0 (d - напрямок спуску); за парканом hmax крок обрізається
    f_prev_x, x_cur, f_cur = 0.0, 0.0, phi(0.0)
    k = 0
    while True:
        x_next = x_cur + delta * 2 ** k
        fenced = x_next >= hmax
        if fenced:
            x_next = hmax
        f_next = phi(x_next)
        if f_next >= f_cur:
            lo, hi = f_prev_x, x_next
            at_fence = False
            break
        if fenced:                       # на паркані функція ще спадає
            lo, hi = x_cur, x_next
            at_fence = True
            break
        f_prev_x, x_cur, f_cur = x_cur, x_next, f_next
        k += 1
    h = golden(phi, lo, hi)
    if at_fence and hi - h < 2e-6:       # мінімум на паркані
        return hi, True
    return h, False


# метод Розена
def projector(AI):
    if len(AI) == 0:
        return np.eye(2)
    return np.eye(2) - AI.T @ np.linalg.solve(AI @ AI.T, AI)


def rosen(Ff, gradFf, A, b, x, eps=EPS):
    # повертає словник: x*, u (множники активних стін), I, протокол, NF, NgradF
    cnt = {"F": 0, "grad": 0}

    def Fc(t):
        cnt["F"] += 1
        return Ff(t)

    x = np.array(x, float)
    rows = []
    g = A @ x - b
    if (g > TOL).any():                  # крок 0: старт недопустимий -> проєкція точки
        x0_old = x.copy()
        for _ in range(20):
            g = A @ x - b
            if not (g > TOL).any():
                break
            j = int(np.argmax(g))
            x = x - g[j] / (A[j] @ A[j]) * A[j]
        rows.append(dict(kind="project", x_old=x0_old, x=x.copy(), F=Ff(x)))
    I = [j for j in range(len(b)) if abs(A[j] @ x - b[j]) < TOL]
    k = 0
    steps = 0
    while True:
        if steps > MAX_STEPS:
            raise RuntimeError("перевищено ліміт кроків")
        cnt["grad"] += 1
        gr = gradFf(x)
        AI = A[I] if I else np.zeros((0, 2))
        d = -projector(AI) @ gr
        if np.linalg.norm(d) <= eps:
            if not I:
                rows.append(dict(kind="stop", k=k, x=x.copy(), I=list(I), d=d,
                                 u=np.array([]), F=Ff(x), NF=cnt["F"]))
                u = np.array([])
                break
            u = -np.linalg.solve(AI @ AI.T, AI @ gr)
            if (u >= -eps).all():             # u = 0 в межах точності eps - не від'ємний
                rows.append(dict(kind="stop", k=k, x=x.copy(), I=list(I), d=d, u=u,
                                 F=Ff(x), NF=cnt["F"]))
                break
            jrel = I[int(np.argmin(u))]  # відпускання стіни з найменшим u
            rows.append(dict(kind="release", k=k, x=x.copy(), I=list(I), d=d, u=u,
                             wall=jrel, F=Ff(x), NF=cnt["F"]))
            I.remove(jrel)
            continue
        hmax, jhit = np.inf, None        # паркан
        for j in range(len(b)):
            if j not in I and A[j] @ d > 1e-12:
                hj = (b[j] - A[j] @ x) / (A[j] @ d)
                if hj < hmax:
                    hmax, jhit = hj, j
        h, at_fence = line_search(lambda t: Fc(x + t * d), hmax)
        x_new = x + h * d
        hit = None
        if jhit is not None and at_fence:
            gj = A[jhit] @ x_new - b[jhit]            # точку записуємо на стіну явно
            x_new = x_new - gj / (A[jhit] @ A[jhit]) * A[jhit]
            I.append(jhit)
            hit = jhit
        rows.append(dict(kind="step", k=k, x=x.copy(), I=[j for j in I if j != hit],
                         d=d, hmax=hmax, h=h, x_new=x_new.copy(), F=Ff(x_new),
                         NF=cnt["F"], hit=hit))
        x = x_new
        k += 1
        steps += 1
    gr = gradFf(x)
    check = np.linalg.norm(gr + (A[I].T @ u if I else 0))
    viol = max(0.0, float((A @ x - b).max()))
    return dict(x=x, u=u, I=list(I), rows=rows, NF=cnt["F"], Ngrad=cnt["grad"],
                steps=steps, check=check, viol=viol, F=Ff(x))


# метод штрафів
def penalty(Ff, gradFf, A, b, x0, r0=1.0, c=10.0, eps=0.01, eps_in=0.01):
    # Phi_r = F + r*sum max(0, g_j)^2; внутрішня задача - Флетчер-Рівс (рестарт кожні 2 кроки)
    x = np.array(x0, float)
    r = r0
    cnt = {"phi": 0, "grad": 0}
    traj = [x.copy()]
    outer = 0
    while True:
        outer += 1

        def Phi(t, r=r):
            cnt["phi"] += 1
            s = np.maximum(0.0, A @ t - b)
            return Ff(t) + r * (s @ s)

        def gradPhi(t, r=r):
            cnt["grad"] += 1
            s = np.maximum(0.0, A @ t - b)
            return np.array(gradFf(t), float) + 2 * r * (A.T @ s)

        g = gradPhi(x)
        d = -g
        k = 0
        while np.linalg.norm(g) > eps_in:
            xk, dk = x, d
            h, _ = line_search(lambda t: Phi(xk + t * dk))
            x = x + h * d
            g_new = gradPhi(x)
            beta = (g_new @ g_new) / (g @ g)
            if (k + 1) % 2 == 0:
                beta = 0.0
            g, d = g_new, -g_new + beta * d
            k += 1
        traj.append(x.copy())
        s = np.maximum(0.0, A @ x - b)
        if r * (s @ s) <= eps or outer > 30:
            break
        r *= c
    return dict(x=x, outer=outer, NPhi=cnt["phi"], Ngrad=cnt["grad"], traj=np.array(traj),
                viol=float(s.max()), lam=2 * r * s, r=r)


# прінт
def fx(v):
    return f"({v[0]:.4f}; {v[1]:.4f})"


def fI(I):
    return "{" + ",".join(str(j + 1) for j in I) + "}" if I else "пусто"


def print_protocol(res):
    print(f"{'k':>2} {'x(k)':>20} {'I':>6} {'d = -P*gradF':>22} {'hmax':>8} {'h':>9} "
          f"{'x(k+1)':>20} {'F':>10} {'NF':>5}")
    for r in res["rows"]:
        if r["kind"] == "project":
            print(f"крок 0: старт {fx(r['x_old'])} недопустимий -> проєкція на стіну -> "
                  f"{fx(r['x'])}, F = {r['F']:.5f}")
        elif r["kind"] == "step":
            hm = "inf" if np.isinf(r["hmax"]) else f"{r['hmax']:.4f}"
            note = f"  <- паркан: стіна {r['hit'] + 1} стає активною" if r["hit"] is not None else ""
            print(f"{r['k']:>2} {fx(r['x']):>20} {fI(r['I']):>6} {fx(r['d']):>22} {hm:>8} "
                  f"{r['h']:>9.6f} {fx(r['x_new']):>20} {r['F']:>10.5f} {r['NF']:>5}{note}")
        elif r["kind"] == "release":
            us = ", ".join(f"u{j + 1} = {round(v, 4) + 0.0:.4f}" for j, v in zip(r["I"], r["u"]))
            print(f"{r['k']:>2} {fx(r['x']):>20} {fI(r['I']):>6} d = 0, {us}: "
                  f"u{r['wall'] + 1} < 0 -> відпускаємо стіну {r['wall'] + 1}")
        else:
            us = ", ".join(f"u{j + 1} = {round(v, 4) + 0.0:.4f}" for j, v in zip(r["I"], r["u"])) or "u порожнє"
            print(f"{r['k']:>2} {fx(r['x']):>20} {fI(r['I']):>6} ||d|| = {np.linalg.norm(r['d']):.2e} "
                  f"<= eps, {us}: усі u >= 0 -> стоп")


def print_result(res, label):
    u = ", ".join(f"u{j + 1} = {round(v, 4) + 0.0:.4f}" for j, v in zip(res["I"], res["u"])) or "активних стін немає"
    print(f"{label}: x* = {fx(res['x'])}, F = {res['F']:.5f}, {u}; кроків {res['steps']}, "
          f"NF = {res['NF']}, NgradF = {res['Ngrad']}, порушення = {res['viol']:.1e}, "
          f"перевірка ||gradF + A^T u|| = {res['check']:.2e}")


#  коло: проєкція точки
def circle_minima(R):
    # локальні мінімуми F на колі радіуса R 
    th = np.linspace(0, 2 * np.pi, 20001)[:-1]
    f = np.array([F(R * np.array([np.cos(t), np.sin(t)])) for t in th])
    res = []
    for i in range(len(th)):
        if f[i] < f[i - 1] and f[i] <= f[(i + 1) % len(th)]:
            a, b = th[i] - 2e-3, th[i] + 2e-3
            for _ in range(80):
                m1, m2 = a + (b - a) / 3, b - (b - a) / 3
                if F(R * np.array([np.cos(m1), np.sin(m1)])) < F(R * np.array([np.cos(m2), np.sin(m2)])):
                    b = m2
                else:
                    a = m1
            t = (a + b) / 2
            x = R * np.array([np.cos(t), np.sin(t)])
            res.append((x, F(x)))
    return res


def circle_projection(x, R, h=0.1, eps=EPS, max_iter=10000):
    # x(k+1) = Pi(x(k) - h*gradF(x(k))); Pi: y*R/||y||, якщо ||y|| < R, інакше y
    x = np.array(x, float)
    traj = [x.copy()]
    rows = []
    for k in range(1, max_iter + 1):
        y = x - h * grad_F(x)
        ny = np.linalg.norm(y)
        x_new = y * R / ny if ny < R else y
        step = np.linalg.norm(x_new - x)
        rows.append((k, y.copy(), ny, ny < R, x_new.copy(), F(x_new), step))
        x = x_new
        traj.append(x.copy())
        if step <= eps:
            return x, k, rows, np.array(traj)
    raise RuntimeError("не збіглось")


def main():
    xu = np.linalg.solve(H, BV)
    print(f"F(x(0)) = {F(X0):.4f}; безумовний мінімум xu = {fx(xu)}, F = {F(xu):.4f}")
    A1, b1 = A_ALL[:1], B_ALL[:1]
    A12, b12 = A_ALL[:2], B_ALL[:2]
    print("Стіни: 1: x2 >= -1 (a = (0; -1), b = 1); 2: x1 <= 1 (a = (1; 0), b = 1); "
          "3: x2 >= 0 (a = (0; -1), b = 0)")
    print(f"g1(xu) = {A_ALL[0] @ xu - B_ALL[0]:.3f} < 0 (стіна 1 неактивна), "
          f"g2(xu) = {A_ALL[1] @ xu - B_ALL[1]:.3f} = 0 (xu лежить рівно на стіні 2, "
          f"множник 0), g3(xu) = {A_ALL[2] @ xu - B_ALL[2]:.3f} < 0\n")

    print("=== прогін 1: стіна 1, старт x(0) ===")
    r1 = rosen(F, grad_F, A1, b1, X0)
    print_protocol(r1)
    print_result(r1, "прогін 1")

    print("\n=== прогін 2: стіни 1 + 2, старт x(0) ===")
    r2 = rosen(F, grad_F, A12, b12, X0)
    print_protocol(r2)
    print_result(r2, "прогін 2")
    hits = [r for r in r2["rows"] if r["kind"] == "step" and r["hit"] is not None]
    print("паркан спрацював: " + (", ".join(f"крок {r['k']}, стіна {r['hit'] + 1}" for r in hits)
                                  if hits else "жодного разу (стіни не заважали руху)"))

    print(f"\n=== другий старт: стіна 1, x(0)' = {fx(X0_IN)} усередині Omega ===")
    r1b = rosen(F, grad_F, A1, b1, X0_IN)
    print_protocol(r1b)
    print_result(r1b, "Другий старт")
    print(f"порівняння кроків: старт {fx(X0)} - {r1['steps']} кроків, NF = {r1['NF']}; "
          f"старт {fx(X0_IN)} - {r1b['steps']} кроків, NF = {r1b['NF']}")

    print(f"\n=== прогін 3: стіни 1 + 2 + 3, старт у куті {fx(X_CORNER)} (стіни 2 і 3) ===")
    r3 = rosen(F, grad_F, A_ALL, B_ALL, X_CORNER)
    print_protocol(r3)
    print_result(r3, "прогін 3")
    print(f"відповідь збігається з прогоном 1: ||x*(3) - x*(1)|| = "
          f"{np.linalg.norm(r3['x'] - r1['x']):.2e}")

    print("\n=== порівняння (метод штрафів, r0 = 1, c = 10, eps = 0.01) ===")
    p1 = penalty(F, grad_F, A1, b1, X0)
    p12 = penalty(F, grad_F, A12, b12, X0)
    print(f"{'метод':<30} {'ітер.':>6} {'NF':>6} {'NgradF':>7} {'відповідь':>20} "
          f"{'порушення':>10} {'lambda':>16}")
    rows = [
        ("штраф, стіна 1", p1["outer"], p1["NPhi"], p1["Ngrad"], p1["x"], p1["viol"],
         "(" + "; ".join(f"{v:.3f}" for v in p1["lam"]) + ")"),
        ("штраф ЛР 11, стіни 1 + 2", p12["outer"], p12["NPhi"], p12["Ngrad"], p12["x"],
         p12["viol"], "(" + "; ".join(f"{v:.3f}" for v in p12["lam"]) + ")"),
    ]
    for name, res in (("Розен, прогін 1, x(0)", r1), ("Розен, прогін 2, стіни 1 + 2", r2),
                      ("Розен, другий старт", r1b), ("Розен, прогін 3, з кута", r3)):
        u = ", ".join(f"{round(v, 3) + 0.0:.3f}" for v in res["u"]) if len(res["u"]) else "-"
        rows.append((name, res["steps"], res["NF"], res["Ngrad"], res["x"], res["viol"],
                     "(" + u + ")"))
    for name, it, nf, ng, x, v, lam in rows:
        print(f"{name:<30} {it:>6} {nf:>6} {ng:>7} {fx(x):>20} {v:>10.1e} {lam:>16}")
    print("(для штрафу: ітер. = зовнішні ітерації, NF = NPhi, NgradF = NgradPhi)")

    #  коло
    print(f"\n=== коло : x1^2 + x2^2 >= {R_CIRCLE ** 2:g}, проєкція точки, h = 0.1 ===")
    mins = circle_minima(R_CIRCLE)
    for x, Fv in mins:
        print(f"мінімум F на колі: x = {fx(x)}, F = {Fv:.5f}")
    circ = []
    for name, st in (("старт 1", X0), ("старт 2", -X0)):
        print(f"{name}: x(0) = {fx(st)}, ||x(0)|| = {np.linalg.norm(st):.3f} >= R")
        x, k, rws, traj = circle_projection(st, R_CIRCLE)
        print(f"{'k':>3} {'y = x - h*gradF':>22} {'||y||':>8} {'||y||<R':>8} {'x(k)':>20} "
              f"{'F':>10} {'крок':>9}")
        for kk, y, ny, inside, xn, Fv, stp in rws[:6] + ([] if len(rws) <= 6 else rws[-2:]):
            print(f"{kk:>3} {fx(y):>22} {ny:>8.4f} {'так' if inside else 'ні':>8} {fx(xn):>20} "
                  f"{Fv:>10.5f} {stp:>9.5f}")
        print(f"  зупинка: кроків {k}, NgradF = {k}, x = {fx(x)}, F = {F(x):.5f}, "
              f"||x|| = {np.linalg.norm(x):.5f}")
        circ.append((name, traj, x))
    best = min(mins, key=lambda t: t[1])
    print(f"глобальний мінімум на колі: {fx(best[0])}, F = {best[1]:.5f} "
          f"(Omega невипукла: порівнюйте F з двох стартів)")

    #  графіки
    plot_main(r1, r2, r1b, r3, p1)
    plot_circle(circ, mins)
    plt.show()


def plot_main(r1, r2, r1b, r3, p1):
    X, Y = np.meshgrid(np.linspace(-7, 5, 400), np.linspace(-3, 10, 400))
    Z = 3 * X ** 2 + Y ** 2 + X * Y - 8 * X - 5 * Y

    def path(res, start):
        pts = [np.array(start, float)]
        for r in res["rows"]:
            if r["kind"] == "project":
                pts = [r["x"]]
            if r["kind"] == "step":
                pts.append(r["x_new"])
        return np.array(pts)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.contour(X, Y, Z, levels=-9 + 0.5 * 2.0 ** np.arange(0, 12), colors="gray",
               linewidths=0.8, linestyles="solid")
    omega = (-Y <= 1) & (X <= 1)
    ax.contourf(X, Y, omega.astype(float), levels=[0.5, 1.5], colors=["tab:green"], alpha=0.15)
    ax.axhline(-1, color="darkgreen", lw=2, label="стіна 1: x2 = -1")
    ax.axvline(1, color="purple", lw=2, label="стіна 2: x1 = 1")
    ax.axhline(0, color="orange", lw=1.5, ls="--", label="стіна 3: x2 = 0")
    for res, start, color, lab, mk in ((r1, X0, "tab:blue", "Розен, старт x(0)", "o-"),
                                       (r1b, X0_IN, "tab:red", "Розен, старт x(0)' всередині", "s-"),
                                       (r3, X_CORNER, "tab:orange", "Розен, старт у куті", "^-")):
        p = path(res, start)
        ax.plot(p[:, 0], p[:, 1], mk, color=color, ms=4, label=lab)
    t = p1["traj"]
    ax.plot(t[:, 0], t[:, 1], "x--", color="black", ms=8, label="x(r) штрафу, ЛР 11")
    ax.plot(*X0, "ks")
    ax.plot(*X0_IN, "rs")
    ax.plot(*np.linalg.solve(H, BV), "X", color="gold", mec="k", ms=18, label="x*")
    ax.set_title("метод Розена: лінії рівня F, Omega (зелена), стіни, траєкторії")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_xlim(-7, 5)
    ax.set_ylim(-3, 10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("rosen_trajectories.png", dpi=130)


def plot_circle(circ, mins):
    X, Y = np.meshgrid(np.linspace(-8, 8, 400), np.linspace(-9, 9, 400))
    Z = 3 * X ** 2 + Y ** 2 + X * Y - 8 * X - 5 * Y
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.contour(X, Y, Z, levels=-9 + 0.5 * 2.0 ** np.arange(0, 12), colors="gray",
               linewidths=0.8, linestyles="solid")
    th = np.linspace(0, 2 * np.pi, 400)
    ax.fill(R_CIRCLE * np.cos(th), R_CIRCLE * np.sin(th), color="white", zorder=2)
    ax.plot(R_CIRCLE * np.cos(th), R_CIRCLE * np.sin(th), color="darkgreen", lw=2, zorder=3,
            label="межа: x1^2 + x2^2 = R^2")
    for (name, traj, x), color in zip(circ, ("tab:blue", "tab:red")):
        ax.plot(traj[:, 0], traj[:, 1], "o-", color=color, ms=3, zorder=4, label=name)
    for x, Fv in mins:
        ax.plot(*x, "X", color="gold", mec="k", ms=16, zorder=5)
    ax.set_title("коло: проєкція точки, h = 0.1, два старти")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("circle_trajectories.png", dpi=130)


if __name__ == "__main__":
    main()