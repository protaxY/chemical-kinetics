"""
Dataset generation script for hydrogen combustion chemical kinetics.

Uses chemain.exe solver to simulate hydrogen combustion for varied initial
conditions (temperature and equivalence ratio), as described in:
  "Approximating Stiff Chemical Kinetics Using Physics-Informed Neural Networks
   With Bernstein Polynomial Basis" (Nair et al.)

Configuration is read from dataset_config.ini.

Usage:
    python generate_dataset.py
    python generate_dataset.py --config my_config.ini
    python generate_dataset.py --config dataset_config.ini --n_samples 50
"""

import os
import sys
import shutil
import subprocess
import argparse
import configparser
import time
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Generate chemical kinetics dataset using chemain.exe")
    parser.add_argument("--config", default="dataset_config.ini",
                        help="Path to configuration file (default: dataset_config.ini)")
    parser.add_argument("--n_samples", type=int, default=None,
                        help="Override N_SAMPLES from config")
    parser.add_argument("--output_dir", default=None,
                        help="Override OUTPUT_DIR from config")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override RANDOM_SEED from config")
    return parser.parse_args()


def load_config(config_path):
    cfg = configparser.ConfigParser()
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    cfg.read(config_path)
    return cfg


def phi_to_mole_fractions(phi):
    """
    Convert equivalence ratio phi to H2/O2/N2 mole fractions.

    Stoichiometry: H2 + 0.5 O2 -> H2O
    Air composition: 21% O2, 79% N2 (by mole)

    phi = (fuel/oxidizer) / (fuel/oxidizer)_stoich
        = (H2/O2) / 2

    So H2/O2 = 2*phi.

    With air dilution:
        H2   = x
        O2   = x / (2*phi)
        N2   = (0.79/0.21) * O2 = (0.79/0.21) * x/(2*phi)
        sum  = 1

    Solving:
        x * [1 + 1/(2*phi) + 0.79/(0.21*2*phi)] = 1
        x * [1 + (1 + 0.79/0.21) / (2*phi)]     = 1
        x * [1 + (0.21 + 0.79) / (0.21*2*phi)]  = 1
        x * [1 + 1/(0.42*phi)]                   = 1
    """
    O2_air_frac = 0.21   # O2 fraction in air
    N2_air_frac = 0.79   # N2 fraction in air

    # Stoichiometric O2 per unit H2: 0.5 mol O2 / mol H2
    # phi = (H2 / O2_actual) / (H2 / O2_stoich) = O2_stoich / O2_actual
    # => O2_actual = O2_stoich / phi = 0.5 * H2 / phi
    # Let H2 = x:
    #   O2 = x / (2*phi)
    #   N2 = (N2_air_frac / O2_air_frac) * O2 = (0.79/0.21) * x/(2*phi)
    #   x + x/(2*phi) + (0.79/0.21)*x/(2*phi) = 1
    #   x * [1 + (1 + 0.79/0.21)/(2*phi)] = 1
    #   x * [1 + 1/(0.42*phi)] = 1

    denom = 1.0 + 1.0 / (2.0 * phi * O2_air_frac)
    H2 = 1.0 / denom
    O2 = H2 / (2.0 * phi)
    N2 = (N2_air_frac / O2_air_frac) * O2

    # Normalise to ensure sum == 1 (floating-point safety)
    total = H2 + O2 + N2
    return H2 / total, O2 / total, N2 / total


def sample_initial_conditions(n_samples, T_min, T_max, phi_min, phi_max,
                               strategy, rng):
    """
    Sample (T, phi) pairs using the chosen strategy.

    Returns arrays of shape (n_samples,).
    """
    if strategy == "latin_hypercube":
        # Simple LHS: divide each dimension into n_samples equal intervals,
        # shuffle independently, then scale to the desired range.
        T_intervals = rng.permutation(n_samples)
        phi_intervals = rng.permutation(n_samples)

        T_vals = T_min + (T_intervals + rng.random(n_samples)) / n_samples * (T_max - T_min)
        phi_vals = phi_min + (phi_intervals + rng.random(n_samples)) / n_samples * (phi_max - phi_min)
    else:  # uniform
        T_vals = rng.uniform(T_min, T_max, n_samples)
        phi_vals = rng.uniform(phi_min, phi_max, n_samples)

    return T_vals, phi_vals


def write_init_file(path, T, P, H2, O2, N2,
                    t_start, t_end, n_steps,
                    mechanism_file, thermo_file, output_file):
    """Write a main.init file for chemain.exe.

    The format must match the original main.init exactly so that the Fortran
    solver's list-directed READ statements consume the correct number of tokens:

      Line 1: thermo file path  (.\\<file>, relative to solver dir)
      Line 2: mechanism file path  (.\\<file>, relative to solver dir)
      Line 3: flag (0 = non-equilibrium kinetics)
      Line 4: column headers - Cyrillic text with spaces produces exactly 10
              whitespace-separated tokens, matching the solver's READ(5,*) call
      Line 5: U  P  T  calc_type  output_file  n_steps  t_end  (triple-tab sep)
      Line 6: species names (triple-tab sep, trailing tab)
      Line 7: species initial mole fractions (triple-tab sep, trailing tab)
      Lines 8-10: blank (as in original)

    IMPORTANT: The Cyrillic header on line 4 contains spaces inside the column
    names ("Tip zadachi", "Imya fayla", "Chislo shagov"), which split into 10
    tokens when parsed by Fortran list-directed I/O.  Using a 7-token ASCII
    header causes the solver to consume 3 values from the data line while
    reading the header, shifting all subsequent reads and ultimately hitting EOF.
    """
    sep = "\t\t\t"
    # Cyrillic header - decoded from the original CP1251 main.init.
    # Tokens: U P T Tip zadachi Imya fayla Chislo shagov Vremya  (10 tokens)
    header = (
        "U" + sep + "P" + sep + "T" + sep
        + "\u0422\u0438\u043f \u0437\u0430\u0434\u0430\u0447\u0438" + sep   # Tip zadachi
        + "\u0418\u043c\u044f \u0444\u0430\u0439\u043b\u0430" + sep          # Imya fayla
        + "\u0427\u0438\u0441\u043b\u043e \u0448\u0430\u0433\u043e\u0432" + sep  # Chislo shagov
        + "         \u0412\u0440\u0435\u043c\u044f"                           # Vremya
    )
    # Species order expected by solver: O2, H2, OH, HO2, H2O, H2O2, N2, O, H
    # Only O2, H2, N2 are non-zero at t=0
    lines = [
        f".\\{thermo_file}",
        f".\\{mechanism_file}",
        "0",
        header,
        f"{t_start:.6f}{sep}{P:.6f}{sep}{T:.6f}{sep}3{sep}'{output_file}'{sep}{n_steps}{sep}{t_end:.9f}",
        f"O2{sep}H2{sep}OH{sep}HO2{sep}H2O{sep}H2O2{sep}N2{sep}O{sep}H{sep}",
        f"{O2:.8f}{sep}{H2:.8f}{sep}0{sep}0{sep}0{sep}0{sep}{N2:.8f}{sep}0{sep}0{sep}",
    ]
    with open(path, "w", encoding="cp1251", newline="\n") as f:
        f.write("\n".join(lines) + "\n\n\n\n")


def run_solver(solver_path, solver_dir, output_file, timeout=120):
    """
    Run chemain.exe in solver_dir and wait until the output file is written.

    chemain.exe is an interactive Fortran program: after completing the
    simulation it enters a loop printing "To close, press ENTER" and reading
    from stdin.  With stdin=DEVNULL the READ returns EOF immediately, so the
    loop spins forever.  We therefore use Popen, poll for the output file to
    appear and stabilise (same size for 3 consecutive 100 ms checks), then
    terminate the process.

    Returns (ran, elapsed_seconds, stdout, stderr).
    'ran' is True if the process started and did not time out.
    Success is determined by the caller via output-file existence.
    """
    t0 = time.time()
    output_path = os.path.join(solver_dir, output_file)

    # Remove any stale output file so we can detect the new one
    if os.path.exists(output_path):
        try:
            os.remove(output_path)
        except OSError:
            pass

    try:
        proc = subprocess.Popen(
            [os.path.abspath(solver_path)],
            cwd=solver_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
        )

        prev_size = -1
        stable_count = 0

        while time.time() - t0 < timeout:
            # Check if the process exited on its own (e.g. init-file error)
            if proc.poll() is not None:
                stdout, stderr = proc.communicate()
                elapsed = time.time() - t0
                return True, elapsed, \
                    stdout.decode("cp1251", errors="replace"), \
                    stderr.decode("cp1251", errors="replace")

            # Check whether the output file has appeared and stopped growing
            if os.path.exists(output_path):
                curr_size = os.path.getsize(output_path)
                if curr_size > 0 and curr_size == prev_size:
                    stable_count += 1
                    if stable_count >= 3:          # stable for ~0.3 s
                        proc.terminate()
                        try:
                            stdout, stderr = proc.communicate(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            stdout, stderr = proc.communicate()
                        elapsed = time.time() - t0
                        return True, elapsed, \
                            stdout.decode("cp1251", errors="replace"), \
                            stderr.decode("cp1251", errors="replace")
                else:
                    stable_count = 0
                prev_size = curr_size

            time.sleep(0.1)

        # Hard timeout
        proc.kill()
        proc.communicate()
        return False, timeout, "", "Timeout"
    except Exception as e:
        return False, time.time() - t0, "", str(e)


def read_solver_output(path):
    """
    Parse the solver output file.

    Actual format (space-separated, 23 columns per row):
        col  0 : time [s]
        col  1 : (unused scalar, always 1.0)
        col  2 : P [Pa]
        col  3 : T [K]
        cols 4-13 : thermodynamic properties (unused)
        cols 14-22: species concentrations in solver order:
                    O2, H2, OH, HO2, H2O, H2O2, N2, O, H

    Returns:
        t      : 1-D array, shape (n_rows,)
        T      : 1-D array, shape (n_rows,)
        species: 2-D array, shape (n_rows, 9)  [H2 O2 H2O H O OH HO2 H2O2 N2]
    """
    data = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = list(map(float, line.split()))
            data.append(vals)

    if not data:
        return None, None, None

    arr = np.array(data)          # shape (n_rows, 23)
    t = arr[:, 0]
    T = arr[:, 3]
    # Solver species order (cols 14-22): O2, H2, OH, HO2, H2O, H2O2, N2, O, H
    sp_raw = arr[:, 14:23]
    # Reorder to dataset order:  H2, O2, H2O,  H,  O, OH, HO2, H2O2, N2
    # Solver indices:              1,  0,   4,  8,  7,  2,   3,    5,  6
    species = sp_raw[:, [1, 0, 4, 8, 7, 2, 3, 5, 6]]
    return t, T, species


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ---- Load configuration ------------------------------------------------
    cfg = load_config(args.config)

    n_samples       = args.n_samples or cfg.getint("DATASET", "N_SAMPLES")
    seed            = args.seed      or cfg.getint("DATASET", "RANDOM_SEED")
    output_dir      = args.output_dir or cfg.get("DATASET", "OUTPUT_DIR")
    save_format     = cfg.get("DATASET", "SAVE_FORMAT").lower()

    T_min           = cfg.getfloat("INITIAL_CONDITIONS", "T_MIN")
    T_max           = cfg.getfloat("INITIAL_CONDITIONS", "T_MAX")
    P               = cfg.getfloat("INITIAL_CONDITIONS", "P")
    phi_min         = cfg.getfloat("INITIAL_CONDITIONS", "PHI_MIN")
    phi_max         = cfg.getfloat("INITIAL_CONDITIONS", "PHI_MAX")
    sampling        = cfg.get("INITIAL_CONDITIONS", "SAMPLING").lower()

    t_start         = cfg.getfloat("TIME", "T_START")
    t_end           = cfg.getfloat("TIME", "T_END")
    n_steps         = cfg.getint("TIME", "N_STEPS")

    solver_path     = cfg.get("SOLVER", "SOLVER_PATH")
    mechanism_file  = cfg.get("SOLVER", "MECHANISM_FILE")
    thermo_file     = cfg.get("SOLVER", "THERMO_FILE")
    init_file       = cfg.get("SOLVER", "INIT_FILE")
    temp_output     = cfg.get("SOLVER", "TEMP_OUTPUT")

    progress_interval = cfg.getint("LOGGING", "PROGRESS_INTERVAL")
    verbose         = cfg.getboolean("LOGGING", "VERBOSE")

    # ---- Resolve paths -----------------------------------------------------
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    solver_dir  = os.path.join(script_dir, os.path.dirname(solver_path))
    solver_exe  = os.path.join(script_dir, solver_path)
    init_path   = os.path.join(solver_dir, init_file)
    output_path = os.path.join(solver_dir, temp_output)

    if not os.path.isfile(solver_exe):
        print(f"ERROR: Solver not found at {solver_exe}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # ---- Backup original main.init -----------------------------------------
    init_backup = init_path + ".dataset_backup"
    if os.path.exists(init_path) and not os.path.exists(init_backup):
        shutil.copy(init_path, init_backup)
        if verbose:
            print(f"Backed up original {init_file} -> {os.path.basename(init_backup)}")

    # ---- Sample initial conditions -----------------------------------------
    rng = np.random.default_rng(seed)
    T_vals, phi_vals = sample_initial_conditions(
        n_samples, T_min, T_max, phi_min, phi_max, sampling, rng
    )

    # ---- Storage arrays ----------------------------------------------------
    # We'll collect results as lists and convert to arrays at the end.
    # Each simulation produces (n_steps+1) time points.
    all_T0    = []   # initial temperature
    all_phi   = []   # equivalence ratio
    all_H2_0  = []   # initial H2 mole fraction
    all_O2_0  = []   # initial O2 mole fraction
    all_N2_0  = []   # initial N2 mole fraction
    all_t     = []   # time arrays
    all_Tgas  = []   # gas temperature arrays
    all_sp    = []   # species arrays (n_steps+1, 9)
    failed    = []   # indices of failed runs

    # ---- Run simulations ---------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Dataset generation: {n_samples} samples")
    print(f"  T range   : [{T_min}, {T_max}] K")
    print(f"  phi range : [{phi_min}, {phi_max}]")
    print(f"  t_end     : {t_end:.2e} s  |  n_steps: {n_steps}")
    print(f"  Sampling  : {sampling}")
    print(f"  Solver    : {solver_exe}")
    print(f"  Output dir: {output_dir}")
    print(f"{'='*60}\n")

    t_total_start = time.time()

    for i in range(n_samples):
        T0  = T_vals[i]
        phi = phi_vals[i]
        H2, O2, N2 = phi_to_mole_fractions(phi)

        # Write init file
        write_init_file(
            path=init_path,
            T=T0, P=P, H2=H2, O2=O2, N2=N2,
            t_start=t_start, t_end=t_end, n_steps=n_steps,
            mechanism_file=mechanism_file,
            thermo_file=thermo_file,
            output_file=temp_output,
        )

        # Run solver
        success, elapsed, stdout, stderr = run_solver(solver_exe, solver_dir, temp_output)

        if not success:
            # Timed out or failed to launch
            if verbose:
                print(f"  [FAIL] Sample {i+1}/{n_samples}: T={T0:.1f} K, phi={phi:.3f} "
                      f"(solver error: {stderr.strip()[:80]})")
            failed.append(i)
            continue

        # Primary success criterion: output file must exist
        if not os.path.exists(output_path):
            if verbose:
                err_msg = stderr.strip()[:80] if stderr.strip() else "output file not found"
                print(f"  [FAIL] Sample {i+1}/{n_samples}: T={T0:.1f} K, phi={phi:.3f} "
                      f"(solver error: {err_msg})")
            failed.append(i)
            continue

        t_arr, Tgas_arr, sp_arr = read_solver_output(output_path)

        if t_arr is None or len(t_arr) == 0:
            if verbose:
                print(f"  [FAIL] Sample {i+1}/{n_samples}: empty output")
            failed.append(i)
            continue

        # Store results
        all_T0.append(T0)
        all_phi.append(phi)
        all_H2_0.append(H2)
        all_O2_0.append(O2)
        all_N2_0.append(N2)
        all_t.append(t_arr)
        all_Tgas.append(Tgas_arr)
        all_sp.append(sp_arr)

        if verbose and ((i + 1) % progress_interval == 0 or i == 0):
            elapsed_total = time.time() - t_total_start
            rate = (i + 1) / elapsed_total
            eta  = (n_samples - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1:4d}/{n_samples}] T={T0:.1f} K, phi={phi:.3f}, "
                  f"H2={H2:.4f}, O2={O2:.4f}, N2={N2:.4f}  "
                  f"({elapsed:.2f}s/run, ETA {eta:.0f}s)")

    # ---- Restore original main.init ----------------------------------------
    if os.path.exists(init_backup):
        shutil.copy(init_backup, init_path)
        os.remove(init_backup)
        if verbose:
            print(f"\nRestored original {init_file}")

    # ---- Convert to arrays -------------------------------------------------
    n_ok = len(all_T0)
    print(f"\nSuccessful: {n_ok}/{n_samples}  |  Failed: {len(failed)}")

    if n_ok == 0:
        print("No successful simulations. Exiting.")
        sys.exit(1)

    # Convert lists to numpy arrays
    T0_arr   = np.array(all_T0,   dtype=np.float64)   # (n_ok,)
    phi_arr  = np.array(all_phi,  dtype=np.float64)   # (n_ok,)
    H2_0_arr = np.array(all_H2_0, dtype=np.float64)   # (n_ok,)
    O2_0_arr = np.array(all_O2_0, dtype=np.float64)   # (n_ok,)
    N2_0_arr = np.array(all_N2_0, dtype=np.float64)   # (n_ok,)

    # Time and species arrays: pad/truncate to common length
    n_time = min(len(t) for t in all_t)
    t_mat  = np.array([t[:n_time]  for t  in all_t],   dtype=np.float64)  # (n_ok, n_time)
    T_mat  = np.array([T[:n_time]  for T  in all_Tgas], dtype=np.float64)  # (n_ok, n_time)
    sp_mat = np.array([s[:n_time]  for s  in all_sp],   dtype=np.float64)  # (n_ok, n_time, 9)

    # ---- Save dataset ------------------------------------------------------
    species_names = ["H2", "O2", "H2O", "H", "O", "OH", "HO2", "H2O2", "N2"]

    if save_format == "npz":
        out_path = os.path.join(output_dir, "hydrogen_dataset.npz")
        np.savez_compressed(
            out_path,
            # Initial conditions
            T0=T0_arr,
            phi=phi_arr,
            H2_0=H2_0_arr,
            O2_0=O2_0_arr,
            N2_0=N2_0_arr,
            # Time series
            t=t_mat,
            T=T_mat,
            species=sp_mat,
            # Metadata (stored as object arrays)
            species_names=np.array(species_names),
            config_T_range=np.array([T_min, T_max]),
            config_phi_range=np.array([phi_min, phi_max]),
            config_t_end=np.array([t_end]),
            config_n_steps=np.array([n_steps]),
        )
        print(f"Dataset saved to: {out_path}")
        print(f"  Shape: t={t_mat.shape}, T={T_mat.shape}, species={sp_mat.shape}")

    elif save_format == "csv":
        # Save one CSV per sample
        csv_dir = os.path.join(output_dir, "csv")
        os.makedirs(csv_dir, exist_ok=True)

        header = "time_s,T_K," + ",".join(species_names)
        for i in range(n_ok):
            rows = np.column_stack([t_mat[i], T_mat[i], sp_mat[i]])
            fname = os.path.join(csv_dir, f"sample_{i:04d}_T{T0_arr[i]:.0f}_phi{phi_arr[i]:.3f}.csv")
            np.savetxt(fname, rows, delimiter=",", header=header, comments="")

        # Save initial conditions summary
        ic_path = os.path.join(output_dir, "initial_conditions.csv")
        ic_header = "sample,T0_K,phi,H2_0,O2_0,N2_0"
        ic_data = np.column_stack([
            np.arange(n_ok), T0_arr, phi_arr, H2_0_arr, O2_0_arr, N2_0_arr
        ])
        np.savetxt(ic_path, ic_data, delimiter=",", header=ic_header, comments="",
                   fmt=["%d", "%.6f", "%.6f", "%.8f", "%.8f", "%.8f"])
        print(f"Dataset saved to: {csv_dir}  ({n_ok} CSV files)")
        print(f"Initial conditions: {ic_path}")

    else:
        print(f"Unknown save format '{save_format}'. Use 'npz' or 'csv'.")

    # ---- Summary -----------------------------------------------------------
    elapsed_total = time.time() - t_total_start
    print(f"\nTotal time: {elapsed_total:.1f}s  ({elapsed_total/n_ok:.2f}s per sample)")
    print("\nDataset arrays:")
    print(f"  T0      : {T0_arr.shape}  range [{T0_arr.min():.1f}, {T0_arr.max():.1f}] K")
    print(f"  phi     : {phi_arr.shape}  range [{phi_arr.min():.3f}, {phi_arr.max():.3f}]")
    print(f"  t       : {t_mat.shape}  [{t_mat[0,0]:.2e}, {t_mat[0,-1]:.2e}] s")
    print(f"  T(t)    : {T_mat.shape}")
    print(f"  species : {sp_mat.shape}  (columns: {', '.join(species_names)})")

    return {
        "T0": T0_arr, "phi": phi_arr,
        "H2_0": H2_0_arr, "O2_0": O2_0_arr, "N2_0": N2_0_arr,
        "t": t_mat, "T": T_mat, "species": sp_mat,
        "species_names": species_names,
    }


if __name__ == "__main__":
    main()