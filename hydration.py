# author R.A.Patel 2021
# modified G.D. Miron
# developed version: bug fixes + DoH plots + saving results with time

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pylab as plt

# ---------------------------------------------------------------- parameters
# Parrot-Killoh parameters, source: Lothenbach et al. 2008
K1 = {"C3S": 1.5, "C2S": 0.5, "C3A": 1., "C4AF": 0.37}
N1 = {"C3S": 0.7, "C2S": 1.0, "C3A": 0.85, "C4AF": 0.7}
K2 = {"C3S": 0.05, "C2S": 0.02, "C3A": 0.04, "C4AF": 0.015}
K3 = {"C3S": 1.1, "C2S": 0.7, "C3A": 1.0, "C4AF": 0.4}
N3 = {"C3S": 3.3, "C2S": 5.0, "C3A": 3.2, "C4AF": 3.7}
H = {"C3S": 1.8, "C2S": 1.35, "C3A": 1.6, "C4AF": 1.45}
Ea = {"C3S": 41570, "C2S": 20785, "C3A": 54040, "C4AF": 34087}  # J/mol
T0 = 20            # reference temperature [C]
ref_fineness = 385  # reference Blaine fineness (same unit as input fineness!)

# output times [days]. Always 0 first (initial conditions)
output_times = [0., 0.1, 1, 3, 7, 28, 30, 60, 90, 365, 730, 1000, 2000]
PHASES = ["C3S", "C2S", "C3A", "C4AF"]


def bouges_composition(CaO, SiO2, Al2O3, Fe2O3, SO3):
    """clinker phases from oxides using Bogue's conversion"""
    clink = {}
    clink["C3S"] = C3S = 4.07*CaO - 7.6*SiO2 - 6.72*Al2O3 - 1.43*Fe2O3 - 2.85*SO3
    clink["C2S"] = 2.87*SiO2 - 0.75*C3S
    clink["C3A"] = 2.65*Al2O3 - 1.69*Fe2O3
    clink["C4AF"] = 3.04*Fe2O3
    return clink


# ---------------------------------------------------------------- rate model
def nuclandgrowth(alpha_t, K1, N1, fineness, ref_fineness):
    """nucleation and growth rate (fineness enters only here)"""
    return (K1/N1) * (1-alpha_t) * (-np.log(1-alpha_t))**(1-N1) * (fineness/ref_fineness)


def diffusion(alpha_t, K2):
    """diffusion rate: K2 (1-a)^(2/3) / a^(1/3)"""
    return K2 * (1-alpha_t)**(2/3) / alpha_t**(1/3)


def hydrationshell(alpha_t, K3, N3):
    """hydration-shell rate"""
    return K3 * (1-alpha_t)**N3


def f_wc_lothenbach(wc, H, alpha_t):
    """water/cement correction"""
    alpha_cr = H*wc
    if alpha_t > alpha_cr:
        return (1 + 3.333*(alpha_cr - alpha_t))**4
    return 1


def f_rh(RH):
    """relative humidity correction (FIXED: zero below RH = 0.55)"""
    if RH <= 0.55:
        return 0.0
    return ((RH - 0.55)/0.45)**4


def f_temp(T, T0, Ea):
    """Arrhenius temperature correction (FIXED: T0 is no longer overwritten)"""
    R = 8.314
    return np.exp((-Ea/R) * (1/(T + 273.15) - 1/(T0 + 273.15)))


def overall_rate(t, alpha_t, K1, N1, K2, K3, N3, H, wc, RH, fineness,
                 ref_fineness, T, T0, Ea):
    a = float(np.clip(alpha_t[0] if np.ndim(alpha_t) else alpha_t, 1e-15, 0.9999))
    r1 = nuclandgrowth(a, K1, N1, fineness, ref_fineness)
    r2 = diffusion(a, K2)
    r3 = hydrationshell(a, K3, N3)
    return min(r1, r2, r3) * f_wc_lothenbach(wc, H, a) * f_rh(RH) * f_temp(T, T0, Ea)


def parrot_killoh(wc, RH, T, fineness, times=None, rtol=1e-8, atol=1e-12):
    """degree of hydration DoH[phase][i] at each output time"""
    times = output_times if times is None else times
    DoH = {}
    for phase in PHASES:
        out = solve_ivp(overall_rate, [0, np.max(times)], [1e-15], t_eval=times,
                        rtol=rtol, atol=atol,
                        args=(K1[phase], N1[phase], K2[phase], K3[phase], N3[phase],
                              H[phase], wc, RH, fineness, ref_fineness, T, T0, Ea[phase]))
        DoH[phase] = np.squeeze(out.y[0])
    return DoH


# ---------------------------------------------------------------- new: DoH tools
def plot_doh(cases, phase="C3S", times=None):
    """
    compare DoH of one phase for several cases.
    cases = {"label": DoH_dict, ...}
    """
    times = output_times if times is None else times
    for label, doh in cases.items():
        plt.plot(times[1:], doh[phase][1:], marker="o", label=label)
    plt.xscale("log")
    plt.xlabel("Time [days]")
    plt.ylabel("Degree of hydration of %s [-]" % phase)
    plt.legend()
    return plt


def doh_table(DoH, times=None):
    """DoH as a pandas table with time as index"""
    import pandas as pd
    times = output_times if times is None else times
    df = pd.DataFrame(DoH)
    df.index = times
    df.index.name = "time_days"
    return df


# ---------------------------------------------------------------- GEMS part
def run_hydration(clink_phases, wc, CSH2, T, DoH, normalize=False,
                  input_file='gems_files/CemHyds-dat.lst'):
    """
    GEMS equilibrium at each output time with PK lower bounds.
    normalize=True rescales clinker + gypsum to 100 g, so water = wc*100 g
    really gives w/c = wc (the old code gave 50/91.3 = 0.548 in the example).
    """
    from run.GEMSCalc import GEMS   # imported here so the rate model works without GEMS
    gemsk = GEMS(input_file)
    clink = dict(clink_phases)
    gyp = CSH2
    if normalize:
        total = sum(clink.values()) + gyp
        clink = {k: v*100/total for k, v in clink.items()}
        gyp = gyp*100/total
    all_species = clink.copy()
    all_species["H2O@"] = wc * 100
    all_species["Gp"] = gyp
    for name in all_species:
        all_species[name] *= 1e-3
    gemsk.T = T + 273.15
    gemsk.add_multiple_species_amt(all_species, units="kg")
    gemsk.add_species_amt("O2", 1e-6)  # reduces redox stiffness
    vol, masses, density = {}, {}, []
    for i, t in enumerate(output_times):
        if i > 0:
            gemsk.warm_start()
        for phase in clink:
            gemsk.species_lower_bound(phase, clink[phase]*(1-DoH[phase][i])*1e-3, units="kg")
        print("Time-->", t, ":", gemsk.equilibrate())
        masses[t] = gemsk.phase_masses
        if t == 0:
            init_vol = gemsk.system_volume
            init_mass = gemsk.system_mass
        vol[t] = dict(gemsk.phase_volumes)
        for key in vol[t]:
            vol[t][key] /= init_vol
        density.append(gemsk.system_mass/gemsk.system_volume)
    return vol, masses, density


# ---------------------------------------------------------------- plotting / saving
def to_phase_first_dict(results):
    """time-first dict -> phase-first dict"""
    out = {}
    for t in results:
        for phase, val in results[t].items():
            out.setdefault(phase, []).append(val)
    return {p: np.array(v) for p, v in out.items()}


def phase_plot(results, datatype="vfrac", xmin=None):
    """stacked phase diagram. xmin default now shows the 0.1-day point."""
    unique = [p for p in results if np.count_nonzero(results[p]) > 0]
    colors = plt.get_cmap('tab20')(np.linspace(0., 1, len(unique)+1))
    prev = 0
    for phase, color in zip(unique, colors):
        plt.fill_between(output_times, results[phase]+prev, prev, color=color, label=phase)
        prev = prev + results[phase]
    plt.legend(ncol=3, bbox_to_anchor=(0, 1.5), loc='upper left')
    if datatype == "vfrac":
        plt.ylabel('Volume fraction [m$^3$/m$^3$ of initial volume]')
        plt.ylim(0, 1)
    else:
        plt.ylabel('mass [kg]')   # GEMS masses in kg, not normalised
    plt.xlabel("Time [days]")
    plt.xscale("log")
    plt.xlim(output_times[1]/2. if xmin is None else xmin, output_times[-1])
    return plt


def save_results(vol_frac_phase_first, filename='results_hydration.csv', percent=True):
    """save with time as index (old code lost the times)"""
    import pandas as pd
    df = pd.DataFrame(vol_frac_phase_first)
    if percent:
        df = df*100
    df.index = output_times
    df.index.name = "time_days"
    df.to_csv(filename)
    return df
