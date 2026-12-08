from matplotlib.pylab import beta
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.signal import find_peaks
from pathlib import Path

"""
SETTING UP THE MODEL PAREMETERS AND DEFINING THE MODEL FUNCTION
"""

PARAMS = dict(v0=1, v1=7.3, VM2=65, VM3=500, k=10, kf=1, K2=1, KR = 2, KA=0.9, m=2, n=2, p=4, beta=0)

def hill(val, K, coeff):
    return val**coeff/ (K**coeff + val**coeff)

def calcium_model(t, state, params):
    Z, Y = np.asarray(state, dtype=float)
    v2 = params["VM2"] * hill(Z, params["K2"], params["n"])
    v3 = params["VM3"] * hill(Y, params["KR"], params["m"]) * hill(Z, params["KA"], params["p"])
    dZ_dt = params["v0"] + (params["v1"] * params["beta"]) - v2 + v3 + (params["kf"] * Y) - (params["k"] * Z)
    dY_dt = v2 - v3 - (params["kf"] * Y)
    return np.array([dZ_dt, dY_dt])

"""
INITIAL CONDITIONS AND SIMULATION OF THE MODEL FOR DIFFERENT BETA VALUES
"""

Z_rest = PARAMS["v0"] / PARAMS["k"]
Y_rest = brentq(lambda Y: calcium_model(0, [Z_rest, Y], PARAMS)[1], 0, PARAMS["v0"] / PARAMS["kf"])

initial_state = np.array([Z_rest, Y_rest])

print("Initial state:", initial_state)

def simulate_visible (model, initial_state, t_span, params, t_eval):
    result = solve_ivp(lambda t, y: model(t, y, params), t_span,
                       np.asarray(initial_state, dtype=float), t_eval=t_eval,
                       method="LSODA", rtol=1e-8, atol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    return result 

times = np.linspace(0, 10, 5000)
interesting_params = (0.2, 0.3, 0.75, 0.8)

simulations = {beta :simulate_visible(
    calcium_model, 
    initial_state, 
    (times[0], times[-1]), 
    {**PARAMS, "beta": beta}, 
    times
    )
    for beta in interesting_params
}

"""
PHOSPHORYLATION MODEL AND SIMULATION
"""

PHOSPHORYSATION_PARAMS = dict(
    vP=5.0, VMK=40.0, WT=1.0,
    Ka_kinase=2.5, K1_phos=0.1, K2_phos=0.1
)

def phosphorylation_model(t, state, params):
    Z, Y, W_star = np.asarray(state, dtype=float)
    dZ_dt, dY_dt = calcium_model(t, [Z, Y], params)

    vK = params["VMK"] * Z / (params["Ka_kinase"] + Z)
    unphosphorylated = 1.0 - W_star

    phosphorylation = vK * unphosphorylated / (params["K1_phos"] + unphosphorylated)
    dephosphorylation = params["vP"] * W_star / (params["K2_phos"] + W_star)

    dW_star_dt = (phosphorylation - dephosphorylation) / params["WT"]
    return np.array([dZ_dt, dY_dt, dW_star_dt])

phos_betas = (0.3, 0.75)
phos_initial_state = np.append(initial_state, 0.0)

phos_simulations = {beta: simulate_visible(
    phosphorylation_model,
    phos_initial_state,
    (times[0], times[-1]),
    {**PARAMS, **PHOSPHORYSATION_PARAMS, "beta": beta},
    times
) for beta in phos_betas
}

"""
PLOTTING THE RESULTS OF THE SIMULATIONS
"""

fig,axes= plt.subplots(len(simulations), 1, figsize=(8, 6), sharex=True)
for axis, (beta,solution) in zip(axes, simulations.items()):
    axis.plot(solution.t, solution.y[0], label=r"Z= Cytosolic Ca$^{2+}$", color="blue")
    axis.plot(solution.t, solution.y[1], label=r"Y= Intracellular Ca$^{2+}$", color="red")
    axis.set_title(rf"$\beta$ = {beta}")
    axis.set_xlim(0, 10)
    axis.set_ylim(bottom=0)

axes[-1].set_xlabel("Time (s)")
axes[0].legend()
fig.supylabel(r"Ca$^{2+}$ Concentration ($\mu$M)")
fig.suptitle(r"10-second simulations of the calcium concentrations for different $\beta$ values")
fig.tight_layout()

output_path = (
    Path(__file__).resolve().parent / "calcium_concentration.png"
)
fig.savefig(output_path)
plt.show()

"""
PHOSPHORYLATION PLOT
"""
fig_phos, axes_phos = plt.subplots(
    1, 2, figsize=(10, 4), sharex=True, sharey=True, layout="constrained",
)

for ax_z, beta in zip(axes_phos, phos_betas):
    sol = phos_simulations[beta]
    ax_w = ax_z.twinx()

    z_line, = ax_z.plot(
        sol.t, sol.y[0], color="blue",
        alpha=0.4, lw=1.5, label=r"$Z$",
    )
    w_line, = ax_w.plot(
        sol.t, sol.y[2], color="purple", lw=2, label=r"$W^*$",
    )

    ax_z.set_xlabel("Time (s)")
    ax_w.set_xlabel("Time (s)")
    ax_z.set(title=fr"$\beta = {beta:.2f}$",
             ylabel=r"Cytosolic Ca$^{2+}$, $Z$ ($\mu$M)")
    ax_w.set(ylabel=r"Phosphorylated fraction $W^*$", ylim=(0, 1))

    ax_z.tick_params(axis="y", labelleft=True, labelcolor="blue")
    ax_w.tick_params(axis="y", labelcolor="purple")
    ax_w.legend(handles=[z_line, w_line], loc="lower right", frameon=False)

axes_phos[0].set_ylim(0, 1.5)

fig_phos.suptitle(r"Fraction of phosphorylated protein substrate $W^*$ alongside cytosolic Ca$^{2+} concentration (Z)$")
output_path = Path(__file__).resolve().parent / "calcium_phosphorylation.png"
fig_phos.savefig(output_path)
plt.show()

"""
SETTING UP THE GRID FOR THE PHASE PORTRAIT AND DRAWING THE DIRECTION FIELD
"""

def state_grid_visible(z_bounds, y_bounds, nz=25, ny=21):
    Z = np.linspace(*z_bounds, nz); Y = np.linspace(*y_bounds, ny)
    return np.meshgrid(Z, Y)

def vector_field_visible(model, params, ZZ, YY):
    dZ = np.empty_like(ZZ); dY = np.empty_like(YY)
    for index in np.ndindex(ZZ.shape):
        dZ[index], dY[index] = model(0.0, [ZZ[index], YY[index]], params)
    return dZ, dY

def draw_direction_field(axis, ZZ, YY, dZ, dY, z_span, y_span, arrow_length=0.035, **style):
    dZ_display = dZ / z_span
    dY_display = dY / y_span
    norm = np.maximum(np.hypot(dZ_display, dY_display), 1e-12)
    axis.quiver(ZZ, YY,
                arrow_length * z_span * dZ_display / norm,
                arrow_length * y_span * dY_display / norm,
                angles="xy", scale_units="xy", scale=1, **style)

Z_bounds = (0, 1.5); Y_bounds = (0, 2.5)

ZZ, YY = state_grid_visible(Z_bounds, Y_bounds)

"""
NULLCLINES AND EQUILIBRIA
"""

def z_nullcline(Z, params):
    def rate(Y):
        return calcium_model(0, [Z, Y], params)[0]

    if rate(0) > 0:
        return np.nan

    y_upper = (params["VM2"] + params["k"] * Z) / params["kf"]
    return brentq(rate, 0, y_upper)

def y_nullcline(Z, params):
    def rate(Y):
        return calcium_model(0, [Z, Y], params)[1]
    
    y_upper = params["VM2"] / params["kf"]
    return brentq(rate, 0, y_upper)

def find_equilibria(params):
    Z_eq = (params["v0"] + params["v1"] * params["beta"]) / params["k"]
    Y_eq = y_nullcline(Z_eq, params)
    return [(Z_eq, Y_eq)]

"""
PLOTTING FULL PHASE PORTRAITS FOR DIFFERENT BETA VALUES
"""

Zline = np.linspace(*Z_bounds, 900)

fig,axes= plt.subplots(1, len(interesting_params), figsize=(12, 4), sharey=True, layout="constrained")
for axis, beta in zip(axes, interesting_params):
    params = {**PARAMS, "beta": beta}
    dZ, dY = vector_field_visible(calcium_model, params, ZZ, YY)
    draw_direction_field(axis, ZZ, YY, dZ, dY, np.ptp(Z_bounds), np.ptp(Y_bounds),
                         color="blue", alpha=.35)
    trajectory = simulations[beta]
    axis.plot(trajectory.y[0], trajectory.y[1], color="purple", lw=1.5, label="Trajectory")
    axis.plot(Zline, [z_nullcline(Z, params) for Z in Zline], 
              color="blue", lw=2, label=r"$\dot Z = 0$")
    axis.plot(Zline, [y_nullcline(Z, params) for Z in Zline],
              color="red", lw=2, label=r"$\dot Y = 0$")
    axis.contour(ZZ, YY, dZ, levels=[0], colors="blue",
                 linestyles="--", linewidths=1)
    axis.contour(ZZ, YY, dY, levels=[0], colors="red",
                 linestyles="--", linewidths=1)
    for Z_eq, Y_eq in find_equilibria(params):
        axis.plot(Z_eq, Y_eq, "o", color="green", ms=6, label="Equilibrium")
    axis.set(title=fr"$\beta={beta:g}$", xlabel=r"Z ($\mu$M)",
             xlim=Z_bounds, ylim=Y_bounds)

axes[0].set_ylabel(r"Y ($\mu$M)")
axes[-1].legend(frameon=False, fontsize=12, loc="upper right")
fig.suptitle("Phase portraits, nullclines, and equilibria", fontsize=16)

output_path = (
     Path(__file__).resolve().parent / "phase_portraits.png")
fig.savefig(output_path)
plt.show()

"""
ZOOMING IN ON THE PHASE PORTRAIT NEAR EQUILIBRIUM BETA = 0.8
"""

beta_zoom = 0.8
params_zoom = {**PARAMS, "beta": beta_zoom}
Z_eq, Y_eq = find_equilibria(params_zoom)[0]
trajectory = simulations[beta_zoom]

Z_zoom = (Z_eq - 0.05, Z_eq + 0.05)
Y_zoom = (Y_eq - 0.07, Y_eq + 0.07)

ZZ_zoom, YY_zoom = state_grid_visible(Z_zoom, Y_zoom, nz=17, ny=17)
dZ_zoom, dY_zoom = vector_field_visible(
    calcium_model, params_zoom, ZZ_zoom, YY_zoom
)
Zline_zoom = np.linspace(*Z_zoom, 400)

fig_zoom, axes_zoom = plt.subplots(figsize=(6, 5), layout="constrained")
draw_direction_field(
    axes_zoom, ZZ_zoom, YY_zoom, dZ_zoom, dY_zoom,
    np.ptp(Z_zoom), np.ptp(Y_zoom), color="blue", alpha=0.35,
)

axes_zoom.plot(trajectory.y[0], trajectory.y[1],
                color="purple", lw=1.5, label="Trajectory")
axes_zoom.plot(Zline_zoom, [z_nullcline(Z, params_zoom) for Z in Zline_zoom],
             color="blue", lw=2, label=r"$\dot Z = 0$")
axes_zoom.plot(Zline_zoom, [y_nullcline(Z, params_zoom) for Z in Zline_zoom],
             color="red", lw=2, label=r"$\dot Y = 0$")
axes_zoom.plot(Z_eq, Y_eq, "o", color="green", ms=6, zorder=5,
             label="Equilibrium")

axes_zoom.set(
    title=fr"Near the equilibrium at $\beta={beta_zoom:g}$",
    xlabel=r"Z ($\mu$M)",
    ylabel=r"Y ($\mu$M)",
    xlim=Z_zoom,
    ylim=Y_zoom,
)
axes_zoom.legend(frameon=False)

zoom_path = Path(__file__).resolve().parent / "phase_portrait_beta_08_zoom.png"
fig_zoom.savefig(zoom_path)

plt.show()

"""
FINDING CRITICAL BETA VALUES FOR STABILITY CHANGES
"""

def numerical_jacobian_visible(model, state, params, relative_step=1e-6):
    state = np.asarray(state, dtype=float)
    jac = np.empty((state.size, state.size), dtype=float)
    for column in range(state.size):
        h = relative_step * max(1.0, abs(state[column]))
        delta = np.zeros_like(state); delta[column] = h
        plus = model(0, state + delta, params)
        minus = model(0, state - delta, params)
        jac[:, column] = (plus - minus) / (2 * h)
    return jac

def equilibria(beta):
    params = {**PARAMS, "beta": beta}
    equilibrium = find_equilibria(params)[0]
    jac = numerical_jacobian_visible(calcium_model, equilibrium, params)
    return equilibrium[0], np.linalg.eigvals(jac).real.max()

beta_values = np.linspace(0, 1, 401)
Z_eq_values, max_real_eigenvalues = np.array([equilibria(beta) for beta in beta_values]).T
Y_eq_values = np.array([
    find_equilibria({**PARAMS, "beta": beta})[0][1]
    for beta in beta_values
])
stable_equilibria = max_real_eigenvalues < 0.0
stability_changes = np.flatnonzero(stable_equilibria[:-1] != stable_equilibria[1:])

beta_critical = [
    brentq(lambda beta: equilibria(beta)[1], 
           beta_values[i], beta_values[i + 1])
    for i in stability_changes
]
print("Critical beta values:", np.round(beta_critical, 3))

for beta in beta_critical:
    params = {**PARAMS, "beta": beta}
    equilibrium = find_equilibria(params)[0]
    jac = numerical_jacobian_visible(calcium_model, equilibrium, params)
    print(f"beta = {beta:.6f}, eigenvalues = {np.linalg.eigvals(jac)}")

"""
PLOTTING THE BIFURCATION DIAGRAM SHOWING EQUILIBRIA AND STABILITY CHANGES
"""

scan_betas = np.unique(np.round(np.concatenate([
    np.linspace(0.2, 0.9, 71),
    interesting_params,
    [0.2895, 0.295, 0.765, 0.772, 0.774, 0.775],
]), 6))
scan_times = np.linspace(0.0, 120.0, 40001)
late = scan_times >= 90.0

cycle_min = np.full((2, scan_betas.size), np.nan)
cycle_max = np.full_like(cycle_min, np.nan)


for i, beta in enumerate(scan_betas):
    params = {**PARAMS, "beta": beta}
    solution = simulate_visible(calcium_model, initial_state, 
                                (scan_times[0], scan_times[-1]), 
                                params, scan_times)

    late_state = solution.y[:, late]
    Z_late = solution.y[0][late]
    peaks, _ = find_peaks(Z_late, prominence=0.005)
    first_half, second_half = np.array_split(Z_late, 2)
    amplitude_steady = np.isclose(
        np.ptp(first_half), np.ptp(second_half), rtol=0.02, atol=0.0005,
    )

    if len(peaks) >= 3 and amplitude_steady:
        cycle_min[:, i] = late_state.min(axis=1)
        cycle_max[:, i] = late_state.max(axis=1)

fig,axes= plt.subplots(1, 2, figsize=(10, 4))

panels = [
    (Z_eq_values, "Z^*", "Cytosolic Ca$^{2+}$"),
    (Y_eq_values, "Y^*", "Store Ca$^{2+}$"),
]

for row, (ax, (eq_values, symbol, title)) in enumerate(zip(axes, panels)):
    ax.plot(beta_values, np.where(stable_equilibria, eq_values, np.nan), 
            "-", color="blue", label="Stable Equilibria")
    ax.plot(beta_values, np.where(~stable_equilibria, eq_values, np.nan),
            "--", color="blue", label="Unstable Equilibria")
    ax.plot(scan_betas, cycle_max[row], "o", color="red", ms=3, 
            label="Limit Cycle (minima and maxima)")
    ax.plot(scan_betas, cycle_min[row], "o", color="red", ms=3)

    for beta in beta_critical:
        ax.axvline(beta, color="grey", ls=":")

axes[0].set_xlabel(r"Receptor saturation $\beta$ (fraction)")
axes[1].set_xlabel(r"Receptor saturation $\beta$ (fraction)")
axes[0].set_ylabel(r"Cytosolic Ca$^{2+}$ concentration $Z^*$ ($\mu$M)")
axes[1].set_ylabel(r"Store Ca$^{2+}$ concentration $Y^*$ ($\mu$M)")
axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle(r"Calcium model bifurcation diagrams (Z* and Y*)")

output_path = (
    Path(__file__).resolve().parent / "bifurcation_diagrams.png"
)
fig.savefig(output_path)
plt.show()


def W_equilibrium(beta):
    params = {**PARAMS, **PHOSPHORYSATION_PARAMS, "beta": beta}
    Z_eq, Y_eq = find_equilibria(params)[0]

    return brentq(
        lambda W_star: phosphorylation_model(
            0.0, [Z_eq, Y_eq, W_star], params
        )[2],
        0.0, 1.0,
    )


W_eq_values = np.array([W_equilibrium(beta) for beta in beta_values])

for beta in interesting_params:
    Z_eq, Y_eq = find_equilibria({**PARAMS, "beta": beta})[0]
    print(f"beta = {beta:.2f}: equilibrium Z = {Z_eq:.4f} muM, "
          f"Y = {Y_eq:.4f} muM, W* = {W_equilibrium(beta):.4f}")

W_cycle_min = np.full(scan_betas.shape, np.nan)
W_cycle_max = np.full_like(W_cycle_min, np.nan)
late_times = scan_times[late]



for i, beta in enumerate(scan_betas):
    params = {**PARAMS, **PHOSPHORYSATION_PARAMS, "beta": beta}
    sol = simulate_visible(
        phosphorylation_model, phos_initial_state,
        (scan_times[0], scan_times[-1]), params, scan_times,
    )

    Z_late = sol.y[0, late]
    W_late = sol.y[2, late]

    peaks, _ = find_peaks(Z_late, prominence=0.005)
    first_half, second_half = np.array_split(Z_late, 2)
    amplitude_steady = np.isclose(
        np.ptp(first_half), np.ptp(second_half), rtol=0.02, atol=0.0005,
    )

    if len(peaks) >= 3 and amplitude_steady:
        cycle = slice(peaks[-2], peaks[-1] + 1)
        cycle_times = late_times[cycle]
        W_cycle = W_late[cycle]

        W_cycle_min[i] = W_cycle.min()
        W_cycle_max[i] = W_cycle.max()

        period = cycle_times[-1] - cycle_times[0]

        if beta in phos_betas:
            peak_times = late_times[peaks]
            spike_intervals = np.diff(peak_times)
            print(f"beta = {beta:.2f}: mean time between spikes = "
                  f"{spike_intervals.mean():.3f} s")
            state_cycle = sol.y[:, late][:, cycle]
            print(f"beta = {beta:.2f}: limit-cycle extrema")
            for name, trace, unit in zip(
                ("Z", "Y", "W*"), state_cycle, (" muM", "muM", "")
            ):
                print(f"  {name}: min = {trace.min():.4f}{unit}, "
                      f"max = {trace.max():.4f}{unit}")
            



fig_w, ax_w = plt.subplots(figsize=(7, 4.5), layout="constrained")

ax_w.plot(beta_values, np.where(stable_equilibria, W_eq_values, np.nan),
          "-", color="blue", label="Stable equilibrium")
ax_w.plot(beta_values, np.where(~stable_equilibria, W_eq_values, np.nan),
          "--", color="blue", label="Unstable equilibrium")

ax_w.plot(scan_betas, W_cycle_max, "o", color="red", ms=3,
          label=r"Cycle min. and max. of $W^*$")
ax_w.plot(scan_betas, W_cycle_min, "o", color="red", ms=3)


for beta in beta_critical:
    ax_w.axvline(beta, color="grey", ls=":")

ax_w.set(
    xlim=(0, 1), ylim=(0, 1),
    xlabel=r"Receptor saturation $\beta$ (fraction)",
    ylabel=r"Phosphorylated fraction $W^*$",
    title=r"Bifurcation diagram for $W^*$",
)
ax_w.legend(frameon=False, loc="lower right")

output_path = Path(__file__).resolve().parent / "bifurcation_diagram_W.png"
fig_w.savefig(output_path)
plt.show()
