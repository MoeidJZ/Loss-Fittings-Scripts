import tkinter as tk
from tkinter import filedialog, messagebox, ttk, font
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.optimize import curve_fit
from scipy.special import digamma, kv, iv
import time
import os

# ───────── Constants ─────────

h    = 6.626e-34
hbar = h / (2 * np.pi)
kB   = 1.38e-23
T_REF = 0.05  # Reference temperature (K)

# ───────── BCS Gap Function ─────────

def delta_bcs(T, Tc):
    """
    Temperature-dependent superconducting gap using the BCS-type
    interpolation formula (Walter et al. Eq. 2):
        Δ(T) = Δ(0) * tanh(1.74 * sqrt(Tc/T - 1))
    
    At T=0:  Δ(0) = 1.764 * kB * Tc  (weak-coupling BCS)
    At T→Tc: Δ(T) → 0  (as expected)
    
    This replaces the fixed Δ ≈ 1.764·kB·Tc approximation, which is
    only valid at T << Tc.
    """
    Delta0 = 1.764 * kB * Tc
    T = np.maximum(T, 1e-6)  # Avoid division by zero

    ratio = Tc / T
    # For T >= Tc the gap is zero (normal state)
    safe_ratio = np.where(ratio > 1.0, ratio - 1.0, 0.0)
    gap = Delta0 * np.tanh(1.74 * np.sqrt(safe_ratio))
    # Zero out any point at or above Tc
    gap = np.where(T < Tc, gap, 0.0)
    return gap

# ───────── Physics Models ─────────

def tls_frequency_shift(T, F0, fr):
    """TLS frequency shift term (Eq 6 of Frasca et al.)."""
    T = np.maximum(T, 1e-4)
    xi = h * fr / (2 * np.pi * kB * T)
    return (F0 / np.pi) * (np.real(digamma(0.5 + 1j * xi)) - np.log(xi))


def dirty_limit_lk_ratio(T, Tc):
    """
    Dirty limit: ΔLk/Lk ∝ (kB*T / Δ(T))^4
    Now uses the full temperature-dependent gap Δ(T) instead of Δ(0).
    """
    Delta_T = delta_bcs(T, Tc)
    # Guard against Delta=0 near/above Tc
    Delta_T = np.where(Delta_T > 0, Delta_T, np.inf)
    return (kB * T / Delta_T) ** 4


def qp_shift_dirty(T, alpha, Tc):
    """Dirty limit QP shift: -(alpha/2) * (ΔLk/Lk) with T-dependent gap."""
    ratio = dirty_limit_lk_ratio(T, Tc)
    return -0.5 * alpha * ratio


def qp_shift_bcs(T, alpha, Tc, fr):
    """
    Full BCS conductivity shift using temperature-dependent gap Δ(T).
    Replaces the fixed Δ0 = 1.764*kB*Tc everywhere inside the BCS
    conductivity expressions.
    """
    omega = 2 * np.pi * fr
    T = np.maximum(T, 0.01)

    Delta_T = delta_bcs(T, Tc)
    # Avoid division by zero at or above Tc
    Delta_T = np.where(Delta_T > 0, Delta_T, np.inf)

    x = hbar * omega / (2 * kB * T)

    exp_term = np.exp(-Delta_T / (kB * T))

    # Real part of normalised conductivity σ1/σn
    s1 = (4 * Delta_T / (hbar * omega)) * exp_term * np.sinh(x) * kv(0, x)

    # Imaginary part of normalised conductivity σ2/σn
    s2 = (np.pi * Delta_T / (hbar * omega)) * (
        1 - np.sqrt(2 * np.pi * kB * T / Delta_T) * exp_term
    ) - 2 * np.exp(-Delta_T / (kB * T) - x) * iv(0, x)

    z = s1 + 1j * s2
    mags = np.abs(z)
    angle = np.angle(z)
    ratio_term = (mags / (np.pi * Delta_T / (hbar * omega))) ** (-0.5)
    phase_term = np.sin(angle / 2) + np.cos(angle / 2)
    return -1 * alpha * ((phase_term * ratio_term) - 1)


def calculate_model(T, model_type, params, fr_vals, good_T_data):
    F0     = params.get('F0', 1e-5)
    alpha  = params.get('alpha', 0.0)
    Tc     = params.get('Tc', 10.0)
    offset = params.get('offset', 0.0)

    fr_T   = np.interp(T, good_T_data, fr_vals)
    fr_ref = np.interp(T_REF, good_T_data, fr_vals)

    tls_curr = tls_frequency_shift(T, F0, fr_T)
    tls_ref  = tls_frequency_shift(T_REF, F0, fr_ref)
    shift_tls = tls_curr - tls_ref

    if model_type == "TLS Only":
        shift_qp = 0.0
    elif model_type == "TLS + Dirty Limit (Eq 6)":
        qp_curr  = qp_shift_dirty(T, alpha, Tc)
        qp_ref   = qp_shift_dirty(T_REF, alpha, Tc)
        shift_qp = qp_curr - qp_ref
    else:  # TLS + BCS QP
        qp_curr  = qp_shift_bcs(T, alpha, Tc, fr_T)
        qp_ref   = qp_shift_bcs(T_REF, alpha, Tc, fr_ref)
        shift_qp = qp_curr - qp_ref

    return shift_tls + shift_qp + offset

# ───────── GUI Application ─────────

class TLSFitApp(tk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.pack(fill="both", expand=True)
        self.master = master

        # Data & State
        self.good_T      = None
        self.fr_vals     = None
        self.meas_delta  = None
        self.sigma_delta = None
        self.removed_mask = None
        self.current_model = tk.StringVar(value="TLS + Dirty Limit (Eq 6)")
        self.is_auto_fit   = False

        # Variables
        self.vars = {
            'F0':     tk.DoubleVar(value=1.0e-5),
            'alpha':  tk.DoubleVar(value=0.1),
            'Tc':     tk.DoubleVar(value=9.0),
            'offset': tk.DoubleVar(value=0.0)
        }

        self.stat_chi2 = tk.StringVar(value="-")
        self.stat_r2   = tk.StringVar(value="-")
        self.stat_mse  = tk.StringVar(value="-")

        self.setup_styles()
        self.setup_ui()

    def setup_styles(self):
        default_font = font.nametofont("TkDefaultFont")
        default_font.configure(size=11, family="Segoe UI")

        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure("TLabelframe.Label", font=("Segoe UI", 12, "bold"), foreground="#333")
        self.style.configure("TRadiobutton", font=("Segoe UI", 11), indicatorsize=16)
        self.style.configure("TButton", font=("Segoe UI", 11, "bold"), padding=5)

    def setup_ui(self):
        self.columnconfigure(0, weight=0, minsize=400)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # ── LEFT: Control Panel ──
        control_panel = ttk.Frame(self, padding=15)
        control_panel.grid(row=0, column=0, sticky="nsew")

        # 1. File Loader
        lbl_frame_file = ttk.LabelFrame(control_panel, text=" 1. Data Source ")
        lbl_frame_file.pack(fill="x", pady=(0, 15))

        btn_load = ttk.Button(lbl_frame_file, text="Load CSV Data", command=self.load_csv)
        btn_load.pack(fill="x", padx=10, pady=(10, 5), ipady=8)

        self.lbl_filename = ttk.Label(lbl_frame_file, text="No file loaded",
                                      foreground="#666", font=("Segoe UI", 10, "italic"))
        self.lbl_filename.pack(padx=10, pady=(0, 10))

        # 2. Model Selection
        lbl_frame_model = ttk.LabelFrame(control_panel, text=" 2. Physics Model ")
        lbl_frame_model.pack(fill="x", pady=(0, 15))

        models = ["TLS Only", "TLS + Dirty Limit (Eq 6)", "TLS + BCS QP"]
        for m in models:
            rb = ttk.Radiobutton(lbl_frame_model, text=m, variable=self.current_model,
                                 value=m, command=self.on_manual_change)
            rb.pack(anchor="w", padx=10, pady=4)

        # Gap model info label
        info_text = ("ℹ  Gap uses Δ(T) = Δ₀·tanh(1.74·√(Tc/T−1))\n"
                     "    [BCS interpolation; replaces fixed Δ₀]")
        ttk.Label(lbl_frame_model, text=info_text,
                  font=("Segoe UI", 9, "italic"), foreground="#555",
                  justify="left", wraplength=360).pack(anchor="w", padx=10, pady=(0, 8))

        # 3. Manual Parameters
        lbl_frame_params = ttk.LabelFrame(control_panel, text=" 3. Manual Adjustment ")
        lbl_frame_params.pack(fill="x", pady=(0, 15))

        self.create_big_slider(lbl_frame_params, "F₀ (TLS Strength)",    'F0',    0,    10e-5, 1e-7,  True)
        self.create_big_slider(lbl_frame_params, "α (Kinetic Ind. %)",   'alpha', 0.0,  1.0,   0.001, False)
        self.create_big_slider(lbl_frame_params, "Tc (Critical Temp K)", 'Tc',    1.0,  16.0,  0.01,  False)
        self.create_big_slider(lbl_frame_params, "Frequency Offset",     'offset',-1e-4,1e-4,  1e-7,  True)

        # 4. Statistics
        lbl_frame_stats = ttk.LabelFrame(control_panel, text=" 4. Fit Statistics ")
        lbl_frame_stats.pack(fill="x", pady=(0, 15))

        stats_frame = ttk.Frame(lbl_frame_stats, padding=5)
        stats_frame.pack(fill="x")

        for i, (label, var, color) in enumerate([
            ("χ² (Chi-sq):", self.stat_chi2, "blue"),
            ("R² (Coeff):",  self.stat_r2,   "darkgreen"),
        ]):
            ttk.Label(stats_frame, text=label, font=("Segoe UI", 11)).grid(
                row=i, column=0, sticky="e", padx=5, pady=2)
            ttk.Label(stats_frame, textvariable=var,
                      font=("Segoe UI", 12, "bold"), foreground=color).grid(
                row=i, column=1, sticky="w", padx=5, pady=2)

        # 5. Actions
        btn_auto = ttk.Button(control_panel, text="Run Auto-Optimizer", command=self.run_auto_fit)
        btn_auto.pack(fill="x", pady=(0, 10), ipady=8)

        btn_save = ttk.Button(control_panel, text="Export Results & Plot", command=self.save_results)
        btn_save.pack(fill="x", pady=(0, 5), ipady=8)

        # ── RIGHT: Plot Area ──
        plot_frame = ttk.Frame(self, padding=5)
        plot_frame.grid(row=0, column=1, sticky="nsew")

        plt.rcParams.update({
            'font.size': 14, 'axes.labelsize': 14, 'axes.titlesize': 16,
            'xtick.labelsize': 12, 'ytick.labelsize': 12,
            'lines.linewidth': 2.5, 'lines.markersize': 8, 'legend.fontsize': 12
        })

        self.fig, self.ax = plt.subplots(figsize=(8, 6), dpi=100)
        self.fig.patch.set_facecolor('#F0F0F0')
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)

        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()

        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect('pick_event', self.on_pick)

    def create_big_slider(self, parent, label, var_key, vmin, vmax, step, scientific=False):
        f = ttk.Frame(parent)
        f.pack(fill="x", padx=10, pady=6)

        header = ttk.Frame(f)
        header.pack(fill="x", pady=(0, 2))
        ttk.Label(header, text=label, font=("Segoe UI", 10, "bold")).pack(side="left")
        val_lbl = ttk.Label(header, text="0.00", font=("Consolas", 10), foreground="#0055AA")
        val_lbl.pack(side="right")

        def update_val_label(val):
            v = float(val)
            txt = f"{v:.2e}" if scientific else f"{v:.4f}"
            val_lbl.config(text=txt)
            self.on_manual_change()

        scale = tk.Scale(f, variable=self.vars[var_key], from_=vmin, to=vmax,
                         resolution=step, orient="horizontal",
                         showvalue=0, width=20, sliderlength=30,
                         command=update_val_label,
                         highlightthickness=0, bd=0,
                         troughcolor="#E0E0E0", activebackground="#0078D7")
        scale.pack(fill="x")

        self.vars[var_key].label_widget = val_lbl
        self.vars[var_key].scientific   = scientific

    # ───────── Logic ─────────

    def load_csv(self):
        fn = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not fn:
            return
        try:
            df  = pd.read_csv(fn)
            req = ['good_temp', 'fr_list', 'delta_fr', 'fr_err_list']
            if not all(c in df.columns for c in req):
                raise ValueError(f"CSV missing columns. Required: {req}")

            self.good_T      = df['good_temp'].values
            self.fr_vals     = df['fr_list'].values
            self.meas_delta  = df['delta_fr'].values / self.fr_vals
            self.sigma_delta = df['fr_err_list'].values / self.fr_vals

            self.removed_mask = np.zeros(len(self.good_T), dtype=bool)
            self.lbl_filename.config(text=os.path.basename(fn))

            self.vars['offset'].set(0)
            self.update_plot()
            self.calculate_stats_manual()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def on_manual_change(self, event=None):
        if self.is_auto_fit:
            self.is_auto_fit = False
        self.update_plot()
        self.calculate_stats_manual()

    def get_current_params(self):
        return {k: v.get() for k, v in self.vars.items()}

    def calculate_stats_manual(self):
        if self.good_T is None:
            return

        mask = ~self.removed_mask
        if np.sum(mask) < 2:
            self.stat_chi2.set("N/A")
            return

        T_active = self.good_T[mask]
        y_obs    = self.meas_delta[mask]
        sigma    = self.sigma_delta[mask]

        params = self.get_current_params()
        y_pred = calculate_model(T_active, self.current_model.get(), params,
                                 self.fr_vals[mask], self.good_T)

        res    = y_obs - y_pred
        chi2   = np.sum((res / sigma) ** 2)
        ss_res = np.sum(res ** 2)
        ss_tot = np.sum((y_obs - np.mean(y_obs)) ** 2)
        r2     = 1 - (ss_res / ss_tot)

        self.stat_chi2.set(f"{chi2:.2f}")
        self.stat_r2.set(f"{r2:.4f}")

    def update_plot(self):
        if self.good_T is None:
            return

        self.ax.clear()

        mask = ~self.removed_mask
        self.ax.errorbar(self.good_T[mask], self.meas_delta[mask],
                         yerr=self.sigma_delta[mask],
                         fmt='o', color='#333333', ms=8, elinewidth=1.5,
                         capsize=4, alpha=0.8, label='Data',
                         picker=True, zorder=5)

        if np.any(self.removed_mask):
            self.ax.scatter(self.good_T[self.removed_mask],
                            self.meas_delta[self.removed_mask],
                            marker='x', s=80, color='red', alpha=0.5, label='Excluded')

        T_smooth = np.linspace(min(self.good_T.min(), 0.05), self.good_T.max(), 300)
        params   = self.get_current_params()

        y_smooth = calculate_model(T_smooth, self.current_model.get(), params,
                                   self.fr_vals, self.good_T)

        line_label = "Best Fit"  if self.is_auto_fit else "Manual Model"
        line_color = "#E63946"   if self.is_auto_fit else "#1D3557"

        self.ax.plot(T_smooth, y_smooth, color=line_color, linestyle="-",
                     linewidth=3, label=line_label, alpha=0.9, zorder=10)

        self.ax.set_xlabel("Temperature (K)", fontweight='bold')
        self.ax.set_ylabel(r"$\Delta f / f_r$", fontweight='bold')
        self.ax.grid(True, linestyle='--', alpha=0.5, color='gray')
        self.ax.legend(frameon=True, framealpha=0.9, shadow=True)
        self.ax.set_title(f"Model: {self.current_model.get()}  "
                          r"[$\Delta(T)$ = BCS interpolation]",
                          fontweight='bold', pad=15)

        self.fig.tight_layout()
        self.canvas.draw()

    def on_pick(self, event):
        ind = event.ind[0]
        self.removed_mask[ind] = not self.removed_mask[ind]
        self.on_manual_change()

    def run_auto_fit(self):
        if self.good_T is None:
            return

        mask      = ~self.removed_mask
        T_data    = self.good_T[mask]
        y_data    = self.meas_delta[mask]
        sigma_data = self.sigma_delta[mask]

        def fit_wrapper(t, f0, a, tc, off):
            p = {'F0': f0, 'alpha': a, 'Tc': tc, 'offset': off}
            return calculate_model(t, self.current_model.get(), p,
                                   self.fr_vals, self.good_T)

        p0     = [self.vars['F0'].get(), self.vars['alpha'].get(),
                  self.vars['Tc'].get(), self.vars['offset'].get()]
        bounds = ([0, 0.0, 0.1, -np.inf], [np.inf, 1.0, 20.0, np.inf])

        try:
            popt, pcov = curve_fit(fit_wrapper, T_data, y_data,
                                   p0=p0, sigma=sigma_data, bounds=bounds)

            self.vars['F0'].set(popt[0])
            self.vars['alpha'].set(popt[1])
            self.vars['Tc'].set(popt[2])
            self.vars['offset'].set(popt[3])

            for k, v in self.vars.items():
                if hasattr(v, 'label_widget'):
                    txt = f"{v.get():.2e}" if v.scientific else f"{v.get():.4f}"
                    v.label_widget.config(text=txt)

            self.is_auto_fit = True
            self.update_plot()
            self.calculate_stats_manual()
            messagebox.showinfo("Fit Converged", "Optimizer finished successfully.")

        except Exception as e:
            messagebox.showerror("Fit Failed", str(e))

    def save_results(self):
        if self.good_T is None:
            return
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        plot_fn = f"Fit_Plot_{timestamp}.png"
        self.fig.savefig(plot_fn, dpi=300)

        csv_fn = f"Fit_Results_{timestamp}.csv"
        with open(csv_fn, 'w', encoding='utf-8') as f:
            f.write("Parameter,Value\n")
            f.write(f"Model,{self.current_model.get()}\n")
            f.write("Gap_model,BCS interpolation Delta(T)=Delta0*tanh(1.74*sqrt(Tc/T-1))\n")
            for k, v in self.vars.items():
                f.write(f"{k},{v.get()}\n")
            f.write(f"Chi2,{self.stat_chi2.get()}\n")
            f.write(f"R2,{self.stat_r2.get()}\n")

        messagebox.showinfo("Saved", f"Saved Plot: {plot_fn}\nSaved Data: {csv_fn}")


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Superconducting Resonator Fit  [Δ(T) BCS interpolation]")

    if os.name == 'nt':
        root.state('zoomed')
    else:
        root.attributes('-zoomed', True)

    default_font = font.nametofont("TkDefaultFont")
    default_font.configure(size=11)
    root.option_add("*Font", default_font)

    app = TLSFitApp(root)
    root.mainloop()