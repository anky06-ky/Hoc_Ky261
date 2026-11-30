import numpy as np
import matplotlib.pyplot as plt
import time

# ==============================================================================
# 3.1. Chuẩn bị môi trường và hàm mục tiêu
# ==============================================================================
def rastrigin(x):
    x = np.asarray(x, dtype=float)
    n = x.size
    return 10 * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

print("=== 3.1. KIỂM TRA HÀM RASTRIGIN ===")
print("rastrigin([0, 0]) =", rastrigin([0, 0]))  # kỳ vọng 0
print("rastrigin([1, 1]) =", rastrigin([1, 1]))  # kỳ vọng 2

# Vẽ contour của Rastrigin trên miền [-5.12, 5.12]^2 và đánh dấu nghiệm tối ưu (0,0)
x_grid = np.linspace(-5.12, 5.12, 400)
y_grid = np.linspace(-5.12, 5.12, 400)
X, Y = np.meshgrid(x_grid, y_grid)
Z = 20 + (X**2 - 10 * np.cos(2 * np.pi * X)) + (Y**2 - 10 * np.cos(2 * np.pi * Y))

plt.figure(figsize=(7, 6))
cp = plt.contourf(X, Y, Z, levels=50, cmap='viridis')
plt.colorbar(cp, label='f(x,y)')
plt.scatter([0], [0], marker='*', s=120, label='Global optimum (0,0)')
plt.title('Rastrigin function: many local minima')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.tight_layout()


# ==============================================================================
# 3.2. Cài đặt Genetic Algorithm cơ bản
# ==============================================================================
def genetic_algorithm(f, bounds=(-5.12, 5.12), dim=2,
                      pop_size=40, generations=80,
                      p_mut=0.15, sigma=0.25, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = bounds
    pop = rng.uniform(lo, hi, size=(pop_size, dim))
    history = []
    n_eval = 0

    for gen in range(generations):
        fitness = np.array([f(ind) for ind in pop])
        n_eval += pop_size
        order = np.argsort(fitness)
        pop = pop[order]
        fitness = fitness[order]
        history.append(fitness[0])

        elite = pop[:4].copy()

        # Tournament selection
        parents = []
        for _ in range(pop_size - 4):
            ids = rng.integers(0, pop_size, size=3)
            winner = ids[np.argmin(fitness[ids])]
            parents.append(pop[winner])
        parents = np.array(parents)

        # Arithmetic crossover
        children = []
        for i in range(0, len(parents), 2):
            p1 = parents[i]
            p2 = parents[(i + 1) % len(parents)]
            alpha = rng.random(dim)
            children.append(alpha * p1 + (1 - alpha) * p2)
            children.append(alpha * p2 + (1 - alpha) * p1)
        children = np.array(children[:pop_size - 4])

        # Gaussian mutation
        mask = rng.random(children.shape) < p_mut
        children += mask * rng.normal(0, sigma, children.shape)
        children = np.clip(children, lo, hi)

        pop = np.vstack([elite, children])

    fitness = np.array([f(ind) for ind in pop])
    n_eval += pop_size
    j = np.argmin(fitness)
    history.append(fitness[j])
    return pop[j], fitness[j], np.array(history), n_eval

print("\n=== 3.2. KẾT QUẢ GENETIC ALGORITHM (SEED = 0, 1, 2) ===")
for s in [0, 1, 2]:
    x_best, f_best, _, n_eval = genetic_algorithm(rastrigin, seed=s)
    print(f"Seed {s}: x_best = [{x_best[0]:+.6f}, {x_best[1]:+.6f}] | "
          f"best_f = {f_best:.6e} | n_eval = {n_eval}")


# ==============================================================================
# 3.3. Cài đặt Particle Swarm Optimization
# ==============================================================================
def pso(f, bounds=(-5.12, 5.12), dim=2,
        swarm_size=40, iterations=80,
        w=0.72, c1=1.5, c2=1.5, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = bounds

    x = rng.uniform(lo, hi, size=(swarm_size, dim))
    v = rng.uniform(-1, 1, size=(swarm_size, dim))

    pbest = x.copy()
    pval = np.array([f(z) for z in x])
    n_eval = swarm_size

    j = np.argmin(pval)
    gbest = pbest[j].copy()
    gval = pval[j]
    history = [gval]

    for _ in range(iterations):
        r1 = rng.random((swarm_size, dim))
        r2 = rng.random((swarm_size, dim))

        v = (w * v
             + c1 * r1 * (pbest - x)
             + c2 * r2 * (gbest - x))
        x = np.clip(x + v, lo, hi)

        vals = np.array([f(z) for z in x])
        n_eval += swarm_size

        better = vals < pval
        pbest[better] = x[better]
        pval[better] = vals[better]

        j = np.argmin(pval)
        if pval[j] < gval:
            gval = pval[j]
            gbest = pbest[j].copy()

        history.append(gval)

    return gbest, gval, np.array(history), n_eval

print("\n=== 3.3. KẾT QUẢ PARTICLE SWARM OPTIMIZATION (SEED = 0, 1, 2) ===")
for s in [0, 1, 2]:
    x_best, f_best, _, n_eval = pso(rastrigin, seed=s)
    print(f"Seed {s}: x_best = [{x_best[0]:+.6f}, {x_best[1]:+.6f}] | "
          f"best_f = {f_best:.6e} | n_eval = {n_eval}")


# ==============================================================================
# 3.4. Vẽ đường hội tụ best-so-far
# ==============================================================================
x_ga, f_ga, hist_ga, eval_ga = genetic_algorithm(rastrigin, seed=7)
x_pso, f_pso, hist_pso, eval_pso = pso(rastrigin, seed=7)

plt.figure(figsize=(8, 5))
plt.semilogy(np.maximum(hist_ga, 1e-12), label='Genetic Algorithm')
plt.semilogy(np.maximum(hist_pso, 1e-12), label='Particle Swarm Optimization')
plt.title('Best-so-far convergence on Rastrigin (seed=7)')
plt.xlabel('Generation / iteration')
plt.ylabel('Best objective (log scale)')
plt.grid(True, which='both', alpha=0.5)
plt.legend()
plt.tight_layout()


# ==============================================================================
# 3.5. So sánh qua 10 random seed (seed = 0..9)
# ==============================================================================
records = []
for seed in range(10):
    t0 = time.perf_counter()
    x1, f1, h1, e1 = genetic_algorithm(rastrigin, seed=seed)
    t_ga = time.perf_counter() - t0

    t0 = time.perf_counter()
    x2, f2, h2, e2 = pso(rastrigin, seed=seed)
    t_pso = time.perf_counter() - t0

    records.append({
        'seed': seed,
        'GA_f': f1,
        'GA_dist': np.linalg.norm(x1),
        'GA_eval': e1,
        'GA_time': t_ga,
        'PSO_f': f2,
        'PSO_dist': np.linalg.norm(x2),
        'PSO_eval': e2,
        'PSO_time': t_pso
    })

print("\n=== 3.5. CHI TIẾT 10 RANDOM SEED (0 -> 9) ===")
print(f"{'Seed':<6} | {'GA_f':<12} | {'GA_dist':<10} | {'PSO_f':<12} | {'PSO_dist':<10}")
print("-" * 62)
for r in records:
    print(f"{r['seed']:<6} | {r['GA_f']:<12.4e} | {r['GA_dist']:<10.4f} | "
          f"{r['PSO_f']:<12.4e} | {r['PSO_dist']:<10.4f}")

ga_f_arr = np.array([r['GA_f'] for r in records])
ga_dist_arr = np.array([r['GA_dist'] for r in records])
ga_eval_arr = np.array([r['GA_eval'] for r in records])
ga_time_arr = np.array([r['GA_time'] for r in records])

pso_f_arr = np.array([r['PSO_f'] for r in records])
pso_dist_arr = np.array([r['PSO_dist'] for r in records])
pso_eval_arr = np.array([r['PSO_eval'] for r in records])
pso_time_arr = np.array([r['PSO_time'] for r in records])

print("\n=== BẢNG TỔNG HỢP 10 RANDOM SEED (MỤC 3.5) ===")
print(f"{'Thuật toán':<10} | {'Mean best f':<13} | {'Std best f':<13} | {'Median dist':<13} | {'Mean eval':<10} | {'Mean runtime (s)':<16}")
print("-" * 88)
print(f"{'GA':<10} | {np.mean(ga_f_arr):<13.4e} | {np.std(ga_f_arr):<13.4e} | {np.median(ga_dist_arr):<13.4e} | {np.mean(ga_eval_arr):<10.1f} | {np.mean(ga_time_arr):<16.6f}")
print(f"{'PSO':<10} | {np.mean(pso_f_arr):<13.4e} | {np.std(pso_f_arr):<13.4e} | {np.median(pso_dist_arr):<13.4e} | {np.mean(pso_eval_arr):<10.1f} | {np.mean(pso_time_arr):<16.6f}")

# Biểu đồ đánh giá độ ổn định qua 10 random seed (Hình 3)
plt.figure(figsize=(6, 5))
plt.boxplot([ga_f_arr, pso_f_arr], tick_labels=['GA', 'PSO'])
plt.yscale('symlog', linthresh=1e-5)
plt.title('Stability over 10 random seeds')
plt.ylabel('Best objective')
plt.grid(True, which='both', axis='y', alpha=0.4)
plt.tight_layout()


# ==============================================================================
# 3.6. Phân tích độ nhạy tham số (chạy 5 seed: 0..4)
# ==============================================================================
print("\n=== 3.6. PHÂN TÍCH ĐỘ NHẠY THAM SỐ (5 SEED: 0 -> 4) ===")
print(f"{'Thuật toán':<10} | {'Cấu hình':<15} | {'Mean best f':<13} | {'Std':<13} | {'Nhận xét'}")
print("-" * 105)

ga_notes = {
    0.02: "Exploration yếu: ít đột biến, dễ kẹt cực trị cục bộ quanh điểm hội tụ sớm",
    0.10: "Cân bằng tốt giữa exploration và exploitation, chất lượng nghiệm cải thiện",
    0.30: "Exploration mạnh: tạo đa dạng lớn nhưng nhiễu cao làm giảm độ tinh chỉnh cục bộ"
}
for p_mut in [0.02, 0.10, 0.30]:
    vals = [genetic_algorithm(rastrigin, p_mut=p_mut, seed=s)[1] for s in range(5)]
    print(f"{'GA':<10} | {f'p_mut = {p_mut:.2f}':<15} | {np.mean(vals):<13.4e} | {np.std(vals):<13.4e} | {ga_notes[p_mut]}")

pso_notes = {
    0.40: "Exploration yếu / Exploitation mạnh: giảm tốc nhanh nên hội tụ sát 0 nếu có hạt gần đáy, nhưng dễ kẹt local minimum nếu miền rộng",
    0.70: "Cân bằng tốt exploration & exploitation: vừa khám phá đủ rộng vừa hội tụ chính xác, ổn định",
    0.95: "Exploration quá mạnh: quán tính lớn làm hạt bay vọt qua đáy (overshoot), khó tinh chỉnh cục bộ"
}
for w in [0.40, 0.70, 0.95]:
    vals = [pso(rastrigin, w=w, c1=1.5, c2=1.5, seed=s)[1] for s in range(5)]
    print(f"{'PSO':<10} | {f'w = {w:.2f}':<15} | {np.mean(vals):<13.4e} | {np.std(vals):<13.4e} | {pso_notes[w]}")


# ==============================================================================
# 3.7. Câu hỏi phân tích
# ==============================================================================
cau_hoi_phan_tich = """
=== 3.7. TRẢ LỜI CÂU HỎI PHÂN TÍCH ===

Câu 3: GA và PSO có luôn tìm đúng (0,0) trong mọi seed không? Vì sao?
- Không. Cả GA và PSO đều là các thuật toán ngẫu nhiên (stochastic metaheuristics) không có
  đảm bảo hội tụ toàn cục tuyệt đối trong số bước lặp hữu hạn.
- Hàm Rastrigin có rất nhiều cực tiểu cục bộ (như các điểm nguyên (1,0), (0,1), (-1,0)... với f = 1).
  Tùy thuộc vào vị trí khởi tạo quần thể và các biến ngẫu nhiên (tournament, crossover, mutation,
  r1, r2), quần thể/đàn hạt có thể bị hút vào một hố cực tiểu cục bộ và không thoát ra kịp (hội tụ sớm),
  hoặc với số thế hệ giới hạn (80 vòng) chỉ tiến sát (0,0) với sai số nhỏ chứ chưa chạm đúng 0 tuyệt đối.

Câu 4: Nếu tăng population/swarm size, chất lượng nghiệm và số lần đánh giá hàm thay đổi thế nào?
- Chất lượng nghiệm: Thường tốt hơn và ổn định hơn qua các seed vì mật độ bao phủ không gian tìm kiếm
  ban đầu dày hơn, tăng khả năng có cá thể/hạt rơi gần vùng cực tiểu toàn cục (tăng khả năng exploration).
- Số lần đánh giá hàm (Function evaluations): Tăng tuyến tính theo kích thước quần thể theo công thức
  n_eval = pop_size * (generations + 1). Ví dụ tăng gấp đôi pop_size/swarm_size (giữ nguyên số vòng lặp)
  thì số lần gọi hàm mục tiêu và thời gian chạy (runtime) cũng tăng gấp đôi.

Câu 5: Mutation quá nhỏ có thể gây hiện tượng gì? Mutation quá lớn thì sao?
- Mutation quá nhỏ (p_mut rất thấp hoặc sigma quá bé): Khả năng khám phá (exploration) quá yếu, quần thể
  nhanh chóng mất tính đa dạng di truyền sau vài thế hệ chọn lọc/lai ghép, dẫn đến hội tụ sớm (premature
  convergence) vào cực tiểu cục bộ.
- Mutation quá lớn (p_mut hoặc sigma quá cao): Quá trình tìm kiếm bị nhiễu loạn mạnh, phá vỡ các cấu trúc
  gen tốt vừa tìm được (exploitation kém), khiến thuật toán biến chất thành tìm kiếm ngẫu nhiên (random walk)
  và khó hội tụ chính xác về đáy cực tiểu.

Câu 6: Trong PSO, w lớn ảnh hưởng đến exploration/exploitation như thế nào?
- Trọng số quán tính w (inertia weight) điều khiển mức độ giữ lại vận tốc cũ của hạt:
  + Khi w lớn (ví dụ w = 0.95): Hạt có đà lớn, khó đổi hướng đột ngột nên bay rộng khắp không gian
    -> tăng cường Exploration (khám phá toàn cục), nhưng gây hiện tượng bay vọt qua mục tiêu (overshooting)
    và không thể tinh chỉnh chính xác quanh đáy cực tiểu (Exploitation kém).
  + Ngược lại, khi w nhỏ (ví dụ w = 0.40): Vận tốc cũ suy giảm nhanh, hạt bị kéo mạnh về pbest/gbest
    -> thiên về Exploitation (khai thác cục bộ), nhưng dễ kẹt ở cực tiểu cục bộ nếu vùng đó chưa phải tốt nhất.

Câu 7: Nếu hàm mục tiêu không khả vi hoặc biến quyết định rời rạc, tại sao GA/PSO có lợi thế so với Gradient Descent?
- Gradient Descent (và Newton/BFGS) bắt buộc hàm mục tiêu phải liên tục, khả vi để tính đạo hàm (gradient)
  và bước cập nhật x_{k+1} = x_k - lr * grad(f) chỉ định nghĩa trên không gian liên tục.
- Ngược lại, GA và PSO là các phương pháp tối ưu hộp đen không dùng đạo hàm (derivative-free / zero-order
  optimization): chúng chỉ cần tính giá trị hàm mục tiêu f(x) tại các điểm mẫu để so sánh thứ hạng/fitness.
  Do đó, hàm có điểm gãy, bậc thang, nhiễu hay biến rời rạc/tổ hợp đều có thể áp dụng trực tiếp.

Câu 8: Từ kết quả 10 seed, thuật toán nào ổn định hơn trong cấu hình của nhóm? Không được kết luận chỉ dựa trên một seed.
- Từ thống kê 10 random seed (seed 0 -> 9), PSO ổn định hơn và đạt chất lượng nghiệm vượt trội so với GA
  trên bài toán Rastrigin 2D liên tục với cấu hình mặc định:
  + PSO có Mean best f nhỏ hơn rất nhiều và Std best f thấp hơn, với đa số các seed hội tụ sát về (0,0)
    (Median distance đến (0,0) rất nhỏ, cỡ 10^-5).
  + GA có độ lệch chuẩn (Std best f) và khoảng tứ phân vị (IQR trên boxplot) lớn hơn nhiều vì ở một số seed
    tốt thì tiến gần (0,0), nhưng ở một số seed khác bị kẹt ở cực tiểu cục bộ (f ≈ 1.0) hoặc hội tụ chậm.
- Không được kết luận chỉ từ 1 seed vì cả hai đều là thuật toán ngẫu nhiên: một seed may mắn có thể khởi tạo
  điểm ngay gần (0,0), hoặc một seed xui xẻo có thể rơi vào bẫy cực trị cục bộ, không phản ánh đúng phân phối
  hiệu năng thực tế của thuật toán.
"""
print(cau_hoi_phan_tich)

plt.show()
