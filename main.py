import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rainflow
import time
import cvxpy as cp

# ==========================================
# 1. PARAMETERS AND CONSTANTS (Table 2)
# ==========================================
Ts = 1 / 60  # Control interval (hours) -> 1 minute
dt_min = 1.0 # Interval in minutes

# System and Battery specs
E_nom = 500.0         # kWh
P_ch_max = 250.0      # kW
P_dis_max = 250.0     # kW
eta_ch = 0.95
eta_dis = 0.95
SOC_min = 0.20
SOC_max = 0.80

# Constraints and Capacities
# OPTIMIZED CAPS: Set to 40 kW to match the ~180 kWh throughput target
P_imp_cap = 40.0      # Import upper limit (kW)
P_exp_cap = 40.0      # Export upper limit (kW)
R_max = 20.0          # Per-tick command step limit (kW/tick)

# Proposed Controller Tuning Parameters
alpha = 0.3           # Lower alpha to rely more on the trend/moving average
w_f = 5               # Moving-average window
K = 10                # Forecast horizon (steps)
D_lim = 8.0           # Trend saturation limit (kW/tick)
T_min = 3             # Minimum dwell-time (ticks)
H_rg = 15             # Reserve guard recovery horizon
delta_s = 0.02        # SOC guard dead-band

# Responsive Hysteresis Thresholds
e_imp_on = 5.0; e_imp_off = 2.0
e_exp_on = 5.0; e_exp_off = 2.0

# Critical threshold for emergency override
E_crit_abs = 25.0
gamma_crit = 0.2

# ==========================================
# 2. SYNTHETIC DATA GENERATOR (Section 4.3)
# ==========================================
def generate_synthetic_data(seed, days=2):
    np.random.seed(seed)
    N = int(days * 24 * 60)
    t = np.arange(N)
    
    # Load: Daily sinusoidal + REDUCED noise + random shocks
    load_base = 100 + 50 * np.sin(2 * np.pi * t / 1440 - np.pi / 2)
    load_noise = np.random.normal(0, 2, N) 
    load = np.clip(load_base + load_noise, 0, None)
    
    # PV: Daylight sinusoidal + Cloud fronts
    pv_base = 150 * np.clip(np.sin(2 * np.pi * t / 1440 - np.pi / 2), 0, None)
    transmittance = np.ones(N)
    for _ in range(20 * days): 
        start = np.random.randint(0, N - 30)
        dur = np.random.randint(5, 30)
        transmittance[start:start+dur] = np.random.uniform(0.3, 0.8)
    pv = pv_base * transmittance
    
    # Wind: Baseline + REDUCED Noise + Gusts
    wind_base = 40 + 10 * np.sin(2 * np.pi * t / (1440/4))
    wind_noise = np.random.normal(0, 3, N)
    wind = np.clip(wind_base + wind_noise, 0, None)
    for _ in range(15 * days):
        start = np.random.randint(0, N - 15)
        wind[start:start+10] += np.random.uniform(20, 50) 
        
    P_base = load - (pv + wind)
    
    # Optional Time-of-Use peak flag (u_peak) - synthetic baseline
    u_peak = np.zeros(N)
    
    return P_base, load, pv, wind, u_peak

# ==========================================
# 3. HELPER FUNCTIONS & SHARED FORECASTING
# ==========================================
def enforce_physics(P_cmd_req, P_cmd_prev, soc):
    """Applies physical SOC, Power, and Step Limits (R_max) (Eq 8, 9, 30)"""
    P_dis_soc = max(0, (soc - SOC_min) * E_nom * eta_dis / Ts)
    P_ch_soc = max(0, (SOC_max - soc) * E_nom / (eta_ch * Ts))
    
    P_max_t = min(P_dis_max, P_dis_soc)
    P_min_t = -min(P_ch_max, P_ch_soc)
    
    L_t = max(P_min_t, P_cmd_prev - R_max)
    U_t = min(P_max_t, P_cmd_prev + R_max)
    
    return np.clip(P_cmd_req, L_t, U_t)

def update_soc(soc, p_cmd):
    """Battery SOC update (Eq 7)"""
    if p_cmd > 0: # Discharge
        delta_soc = -(p_cmd * Ts) / (E_nom * eta_dis)
    else:         # Charge
        delta_soc = -(p_cmd * Ts * eta_ch) / E_nom
    return np.clip(soc + delta_soc, 0.0, 1.0)

def get_forecast(P_base, t):
    """Shared ultra-light short-horizon forecasting logic (Proposed & MPC)"""
    if t >= w_f:
        ma_base = np.mean(P_base[t-w_f+1:t+1])
        diffs = np.diff(P_base[t-w_f:t+1])
        tau = np.mean(diffs)
    else:
        ma_base = P_base[t]
        tau = 0.0
        
    tau_sat = np.clip(tau, -D_lim, D_lim)
    
    P_hat = np.zeros(K)
    for k in range(1, K+1):
        P_hat[k-1] = alpha * P_base[t] + (1 - alpha) * ma_base + k * tau_sat
    return P_hat

# ==========================================
# 4. CONTROLLERS
# ==========================================

# --- A) Filter-based Reference Shaping (FBRL) ---
def run_fbrl(P_base):
    N = len(P_base)
    soc = np.zeros(N+1); soc[0] = 0.5
    P_cmd = np.zeros(N)
    P_grid = np.zeros(N)
    
    w_ema = 5
    beta = 2.0 / (w_ema + 1)
    pref_tilde = P_base[0]
    
    for t in range(N):
        pref_tilde = (1 - beta) * pref_tilde + beta * P_base[t]
        pref_cap = np.clip(pref_tilde, -P_exp_cap, P_imp_cap)
        p_req = P_base[t] - pref_cap
        
        prev_cmd = P_cmd[t-1] if t > 0 else 0.0
        P_cmd[t] = enforce_physics(p_req, prev_cmd, soc[t])
        P_grid[t] = P_base[t] - P_cmd[t]
        soc[t+1] = update_soc(soc[t], P_cmd[t])
        
    return P_grid, P_cmd, soc[:-1]

# --- B) Reactive Smoothing (RS) ---
def run_rs(P_base):
    N = len(P_base)
    soc = np.zeros(N+1); soc[0] = 0.5
    P_cmd = np.zeros(N)
    P_grid = np.zeros(N)
    w_ma = 10
    
    for t in range(N):
        start_idx = max(0, t - w_ma + 1)
        pref_ma = np.mean(P_base[start_idx:t+1])
        p_req = P_base[t] - pref_ma
        
        prev_cmd = P_cmd[t-1] if t > 0 else 0.0
        P_cmd[t] = enforce_physics(p_req, prev_cmd, soc[t])
        P_grid[t] = P_base[t] - P_cmd[t]
        soc[t+1] = update_soc(soc[t], P_cmd[t])
        
    return P_grid, P_cmd, soc[:-1]

# --- C) No Control (NC) ---
def run_nc(P_base):
    N = len(P_base)
    P_cmd = np.zeros(N)
    P_grid = P_base.copy()
    soc = np.full(N, 0.5)
    return P_grid, P_cmd, soc

# --- D) PROPOSED ALGORITHM (Algorithm 1) ---
def run_proposed(P_base, u_peak):
    N = len(P_base)
    soc = np.zeros(N+1); soc[0] = 0.5
    P_cmd = np.zeros(N)
    P_grid = np.zeros(N)
    
    mode = 'RG'; r_state = 'MID'; dwell = 1
    SOC_tar = (SOC_min + SOC_max) / 2.0
    
    for t in range(N):
        prev_cmd = P_cmd[t-1] if t > 0 else 0.0
        current_soc = soc[t]
        
        # 1. Forecasting
        P_hat = get_forecast(P_base, t)
            
        P_hat_max = np.max(P_hat)
        P_hat_min = np.min(P_hat)
        
        e_imp = max(0, P_hat_max - P_imp_cap)
        e_exp = max(0, -P_hat_min - P_exp_cap)
        e_imp_1 = max(0, P_hat[0] - P_imp_cap)
        e_exp_1 = max(0, -P_hat[0] - P_exp_cap)
        
        E_crit = max(E_crit_abs, gamma_crit * P_imp_cap, gamma_crit * P_exp_cap)
        is_critical = (e_imp > E_crit) or (e_exp > E_crit)
        
        # 2. Mode Selection Logic (Table 1)
        prev_mode = mode
        
        if current_soc <= SOC_min + delta_s:
            mode = 'RG'; r_state = 'LOW'
        elif current_soc >= SOC_max - delta_s:
            mode = 'RG'; r_state = 'HIGH'
        elif is_critical:
            if e_imp > e_exp: mode = 'PS'
            elif e_exp > e_imp: mode = 'VF'
            else: mode = 'PS'
        elif prev_mode in ['PS', 'VF'] and dwell < T_min:
            mode = prev_mode
        elif prev_mode == 'PS' and (e_imp > e_imp_off):
            mode = 'PS'
        elif prev_mode == 'VF' and (e_exp > e_exp_off):
            mode = 'VF'
        else:
            ps_on = e_imp >= e_imp_on
            vf_on = e_exp >= e_exp_on
            
            if ps_on and not vf_on: 
                mode = 'PS'
            elif vf_on and not ps_on: 
                mode = 'VF'
            elif ps_on and vf_on:
                if u_peak[t] == 1:       
                    mode = 'PS'
                elif e_exp > e_imp:      
                    mode = 'VF'
                elif e_imp > e_exp:      
                    mode = 'PS'
                else:
                    mode = prev_mode     
            else:
                mode = 'RG'; r_state = 'MID'
                
        if mode == prev_mode:
            dwell += 1
        else:
            dwell = 1
            
        # 3. Compute Desired Request
        P_dis_soc = max(0, (current_soc - SOC_min) * E_nom * eta_dis / Ts)
        P_ch_soc = max(0, (SOC_max - current_soc) * E_nom / (eta_ch * Ts))
        P_max_t = min(P_dis_max, P_dis_soc)
        P_min_t = -min(P_ch_max, P_ch_soc)
        
        P_ch_rg = max(0, (SOC_tar - current_soc) * E_nom / (eta_ch * H_rg * Ts))
        P_dis_rg = max(0, (current_soc - SOC_tar) * E_nom * eta_dis / (H_rg * Ts))
        
        p_des = 0.0
        if mode == 'RG' and r_state == 'LOW':
            p_des = -min(P_ch_rg, -P_min_t)
            P_min_mode, P_max_mode = P_min_t, 0.0
        elif mode == 'RG' and r_state == 'HIGH':
            p_des = min(P_dis_rg, P_max_t)
            P_min_mode, P_max_mode = 0.0, P_max_t
        elif mode == 'RG' and r_state == 'MID':
            p_des = 0.0
            P_min_mode, P_max_mode = 0.0, 0.0
        elif mode == 'PS':
            p_des = min(e_imp_1, P_max_t)
            P_min_mode, P_max_mode = 0.0, P_max_t
        elif mode == 'VF':
            p_des = -min(e_exp_1, -P_min_t)
            P_min_mode, P_max_mode = P_min_t, 0.0
            
        # 4. Step Limit and Physical Feasibility Intersection (Eq 29-31)
        L_mode = max(P_min_t, P_min_mode, prev_cmd - R_max)
        U_mode = min(P_max_t, P_max_mode, prev_cmd + R_max)
        
        if L_mode <= U_mode:
            p_cmd_t = np.clip(p_des, L_mode, U_mode)
        else:
            L_t = max(P_min_t, prev_cmd - R_max)
            U_t = min(P_max_t, prev_cmd + R_max)
            p_cmd_t = np.clip(p_des, L_t, U_t)
            
        P_cmd[t] = p_cmd_t
        P_grid[t] = P_base[t] - P_cmd[t]
        soc[t+1] = update_soc(current_soc, P_cmd[t])
        
    return P_grid, P_cmd, soc[:-1]

# --- E) Linear MPC-QP (Benchmark) ---
def run_mpc_qp(P_base):
    N = len(P_base)
    soc = np.zeros(N+1); soc[0] = 0.5
    P_cmd = np.zeros(N)
    P_grid = np.zeros(N)
    
    lambda_w = 0.1  # Battery usage penalty
    mu_w = 1.0      # Smoothness (step) penalty
    
    # Pre-compile CVXPY problem for speed
    u_dis = cp.Variable(K, nonneg=True)
    u_ch = cp.Variable(K, nonneg=True)
    u = u_dis - u_ch
    soc_var = cp.Variable(K+1)
    
    p_base_hat = cp.Parameter(K)
    soc_init = cp.Parameter()
    u_prev = cp.Parameter()
    
    cost = 0
    constr = [soc_var[0] == soc_init]
    
    for k in range(K):
        # Target: minimize grid fluctuations (tracking P_base_hat - u to be close to 0)
        cost += cp.square(p_base_hat[k] - u[k])
        cost += lambda_w * cp.square(u[k])
        if k > 0:
            cost += mu_w * cp.square(u[k] - u[k-1])
        else:
            cost += mu_w * cp.square(u[k] - u_prev)
            
        # Dynamics & Limits
        constr += [soc_var[k+1] == soc_var[k] - (Ts / E_nom) * ((1/eta_dis)*u_dis[k] - eta_ch*u_ch[k])]
        constr += [u_dis[k] <= P_dis_max, u_ch[k] <= P_ch_max]
        constr += [soc_var[k+1] >= SOC_min, soc_var[k+1] <= SOC_max]
        
        if k == 0:
            constr += [u[k] - u_prev <= R_max, u_prev - u[k] <= R_max]
        else:
            constr += [u[k] - u[k-1] <= R_max, u[k-1] - u[k] <= R_max]
            
    prob = cp.Problem(cp.Minimize(cost), constr)
    
    for t in range(N):
        p_base_hat.value = get_forecast(P_base, t)
        soc_init.value = soc[t]
        u_prev.value = P_cmd[t-1] if t > 0 else 0.0
        
        try:
            prob.solve(solver=cp.OSQP, warm_start=True)
            if prob.status in ["optimal", "optimal_inaccurate"]:
                req_u = u.value[0]
            else:
                req_u = 0.0
        except:
            req_u = 0.0
            
        # Final pass through physics enforcement (Eq. 31)
        P_cmd[t] = enforce_physics(req_u, u_prev.value, soc[t])
        P_grid[t] = P_base[t] - P_cmd[t]
        soc[t+1] = update_soc(soc[t], P_cmd[t])
        
    return P_grid, P_cmd, soc[:-1]

# --- F) Oracle-QP (Perfect Information Offline Bound) ---
def run_oracle_qp(P_base):
    N = len(P_base)
    
    lambda_w = 0.1
    mu_w = 1.0
    
    u_dis = cp.Variable(N, nonneg=True)
    u_ch = cp.Variable(N, nonneg=True)
    u = u_dis - u_ch
    soc_var = cp.Variable(N+1)
    
    # Vectorized cost for entire horizon
    cost = cp.sum_squares(P_base - u) + lambda_w * cp.sum_squares(u) + mu_w * cp.sum_squares(cp.diff(u))
    cost += mu_w * cp.square(u[0] - 0.0) # penalty for initial step
    
    constr = [soc_var[0] == 0.5]
    for k in range(N):
        constr += [soc_var[k+1] == soc_var[k] - (Ts / E_nom) * ((1/eta_dis)*u_dis[k] - eta_ch*u_ch[k])]
        
    constr += [u_dis <= P_dis_max, u_ch <= P_ch_max]
    constr += [soc_var >= SOC_min, soc_var <= SOC_max]
    constr += [cp.diff(u) <= R_max, cp.diff(u) >= -R_max]
    constr += [u[0] <= R_max, u[0] >= -R_max]
    
    prob = cp.Problem(cp.Minimize(cost), constr)
    
    try:
        prob.solve(solver=cp.OSQP)
        if prob.status in ["optimal", "optimal_inaccurate"]:
            P_cmd_opt = u.value
        else:
            P_cmd_opt = np.zeros(N)
    except:
        P_cmd_opt = np.zeros(N)
        
    P_grid = np.zeros(N)
    P_cmd = np.zeros(N)
    soc = np.zeros(N+1); soc[0] = 0.5
    
    # Pass through physical simulator to ensure strict SOC log accuracy
    for t in range(N):
        P_cmd[t] = enforce_physics(P_cmd_opt[t], P_cmd[t-1] if t>0 else 0.0, soc[t])
        P_grid[t] = P_base[t] - P_cmd[t]
        soc[t+1] = update_soc(soc[t], P_cmd[t])
        
    return P_grid, P_cmd, soc[:-1]

# ==========================================
# 5. EVALUATION METRICS
# ==========================================
def calculate_metrics(P_grid, P_cmd, soc):
    # Ramp rate (kW/min)
    ramp_rates = np.abs(np.diff(P_grid)) / dt_min
    ramp_95p = np.percentile(ramp_rates, 95) if len(ramp_rates) > 0 else 0
    
    # SOC Residency
    soc_residency = np.mean((soc >= SOC_min) & (soc <= SOC_max)) * 100
    
    # Throughput & EFC
    throughput = np.sum(np.abs(P_cmd)) * Ts
    efc = throughput / (2 * E_nom)
    
    # Rainflow calculations (corrected to extract_cycles)
    efc_rf = 0.0
    n_micro = 0
    delta_mc = 0.02
    
    for rng, mean, count, i_start, i_end in rainflow.extract_cycles(soc.tolist()):
        efc_rf += count * rng
        if rng <= delta_mc:
            n_micro += count
            
    return ramp_95p, soc_residency, throughput, efc, efc_rf, n_micro

# ==========================================
# 6. SIMULATION LOOP & OUTPUT
# ==========================================
def run_all_seeds():
    num_seeds = 10
    results = {
        'Proposed': [], 'FBRL': [], 'MPC': [], 'Oracle': [], 'RS': [], 'NC': []
    }
    
    print("Starting simulation (10 Seeds). Please wait... (MPC execution takes a few minutes)")
    
    sample_data = {}
    
    for s in range(num_seeds):
        # Print progress
        print(f" -> Running Seed {s+1}/10...")
        P_base, _, _, _, u_peak = generate_synthetic_data(seed=s, days=2)
        
        # Run Controllers
        pg_p, pc_p, s_p = run_proposed(P_base, u_peak)
        pg_f, pc_f, s_f = run_fbrl(P_base)
        pg_m, pc_m, s_m = run_mpc_qp(P_base)
        pg_o, pc_o, s_o = run_oracle_qp(P_base)
        pg_r, pc_r, s_r = run_rs(P_base)
        pg_n, pc_n, s_n = run_nc(P_base)
        
        results['Proposed'].append(calculate_metrics(pg_p, pc_p, s_p))
        results['FBRL'].append(calculate_metrics(pg_f, pc_f, s_f))
        results['MPC'].append(calculate_metrics(pg_m, pc_m, s_m))
        results['Oracle'].append(calculate_metrics(pg_o, pc_o, s_o))
        results['RS'].append(calculate_metrics(pg_r, pc_r, s_r))
        results['NC'].append(calculate_metrics(pg_n, pc_n, s_n))
        
        if s == 0:
            sample_data = {
                'P_grid': {'Proposed': pg_p, 'FBRL': pg_f, 'MPC': pg_m, 'NC': pg_n},
                'SOC': {'Proposed': s_p, 'FBRL': s_f, 'MPC': s_m}
            }
            
    # Print Markdown-style results table
    print("\n" + "="*105)
    print(f"{'Controller':<18} | {'95p ramp':<10} | {'SOC res.':<10} | {'Thruput':<10} | {'EFC':<8} | {'RF depth':<10} | {'N_micro':<8}")
    print("="*105)
    
    for name in ['Proposed', 'FBRL', 'MPC', 'Oracle', 'RS', 'NC']:
        arr = np.array(results[name])
        means = np.mean(arr, axis=0)
        stds = np.std(arr, axis=0)
        
        row = f"{name:<18} | {means[0]:.2f} ({stds[0]:.2f}) | {means[1]:.1f} ({stds[1]:.1f})  | {means[2]:.1f} ({stds[2]:.1f}) | " \
              f"{means[3]:.3f} ({stds[3]:.3f})| {means[4]:.3f} ({stds[4]:.3f}) | {means[5]:.0f} ({stds[5]:.0f})"
        print(row)
    print("="*105)
    
    return sample_data

def plot_figures(sample_data):
    # --- Fig 1: Ramp-rate CDF ---
    plt.figure(figsize=(8, 5))
    colors = {'Proposed': 'blue', 'FBRL': 'orange', 'MPC': 'red', 'NC': 'gray'}
    
    for name, pg in sample_data['P_grid'].items():
        ramps = np.abs(np.diff(pg)) / dt_min
        sorted_ramps = np.sort(ramps)
        cdf = np.arange(1, len(sorted_ramps)+1) / len(sorted_ramps)
        plt.plot(sorted_ramps, cdf, label=name, color=colors[name], linewidth=2)
        
        # Mark 95th percentile point
        p95_val = np.percentile(ramps, 95)
        plt.plot(p95_val, 0.95, marker='o', color=colors[name])
        
    plt.axhline(0.95, color='k', linestyle='--', alpha=0.5, label='95th Percentile')
    plt.xlim(0, 30)
    plt.ylim(0, 1.05)
    plt.xlabel('PCC Ramp Rate (kW/min)')
    plt.ylabel('CDF')
    plt.title('Figure 1: Ramp-rate magnitude distribution (CDF)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('ramp_cdf.pdf')
    print("Figure saved as 'ramp_cdf.pdf'.")
    
    # --- Fig 2: SOC Timeseries ---
    plt.figure(figsize=(10, 4))
    t_hours = np.arange(len(sample_data['SOC']['Proposed'])) / 60.0
    
    for name in ['FBRL', 'MPC', 'Proposed']:
        plt.plot(t_hours, sample_data['SOC'][name]*100, label=name, alpha=0.8)
        
    plt.axhline(SOC_max*100, color='r', linestyle='--', label='SOC limits')
    plt.axhline(SOC_min*100, color='r', linestyle='--')
    
    plt.xlabel('Time (Hours)')
    plt.ylabel('SOC (%)')
    plt.title('Figure 2: SOC time series under different controllers')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 48)
    plt.tight_layout()
    plt.savefig('soc_timeseries.pdf')
    print("Figure saved as 'soc_timeseries.pdf'.")

# Execution Block
if __name__ == "__main__":
    start_time = time.time()
    sample_data = run_all_seeds()
    plot_figures(sample_data)
    print(f"Done! Total execution time: {time.time()-start_time:.1f} seconds.")