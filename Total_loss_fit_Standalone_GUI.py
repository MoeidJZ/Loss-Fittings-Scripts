import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.special import kn
import time, os
import math
from itertools import cycle
import threading

# ──────────────────────────────────────────────────────────────────────────────
# Physical constants
h  = 6.626e-34
kB = 1.38e-23
# ──────────────────────────────────────────────────────────────────────────────

def eng_notation(value):
    if value == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(value))) // 3 * 3)
    return f"{value/10**exp:.3f}e{exp}"


def fit_function_total(T, F_delta_TLS0, D, beta1, beta2,
                        AQP, Tc, QHP, photon, freq):
    tanh = np.tanh(h*freq/(2*kB*T))
    delta_TLS = F_delta_TLS0 * (tanh / np.sqrt(
        1 + (photon**beta2)/(D*T**beta1)*tanh
    ))
    Δ0 = 1.764 * kB * Tc
    try:
        qp = AQP * (
            np.exp(Δ0/(kB*T)) /
            (np.sinh(h*freq/(2*kB*T)) * kn(0, h*freq/(2*kB*T)))
        )
        delta_qp = 1/qp
    except Exception:
        delta_qp = np.zeros_like(T)
    offset = 1/QHP
    return delta_TLS + delta_qp + offset

# ––––– fitting helpers –––––
def calculate_mse(params, delta_df, delta_err_df, freq_df,
                  photon_df, labels, T):
    F, D, b1, b2, AQP, Tc, QHP = params
    mse, wsum = 0.0, 0.0
    for lab in labels:
        δ = delta_df.loc[lab].values
        σ = delta_err_df.loc[lab].values
        f = freq_df.loc[lab].values
        p = photon_df.loc[lab].values
        fit = fit_function_total(T, F, D, b1, b2, AQP, Tc, QHP, p, f)
        w = 1/σ**2
        mse  += np.sum(w*(δ - fit)**2)
        wsum += np.sum(w)
    return mse/wsum if wsum>0 else np.inf


def perform_loss_fit(n_samples, param_ranges,
                     delta_df, delta_err_df,
                     freq_df, photon_df,
                     labels, T, progress_callback=None):
    names = ['F_delta_TLS0','D','beta1','beta2','AQP','Tc','QHP']
    best_params, best_mse = None, np.inf
    for i in range(n_samples):
        if progress_callback:
            progress_callback(i / n_samples * 100)
        trial = []
        for nm in names:
            lo, hi = param_ranges[nm]
            if nm in ['F_delta_TLS0','D','AQP','QHP']:
                trial.append(10**np.random.uniform(np.log10(lo), np.log10(hi)))
            else:
                trial.append(np.random.uniform(lo, hi))
        mse = calculate_mse(trial, delta_df, delta_err_df,
                            freq_df, photon_df, labels, T)
        if mse < best_mse:
            best_mse, best_params = mse, trial
    if progress_callback:
        progress_callback(100)
    return best_params, best_mse

# ──────────────────────────────────────────────────────────────────────────────
class LossFitFrame(tk.Frame):
    def __init__(self, master):
        super().__init__(master, bg='#f0f0f0')
        self.pack(fill="both", expand=True)

        # placeholders
        self.delta_df = self.delta_err_df = None
        self.freq_df  = self.photon_df    = None
        self.labels   = []
        self.T        = None

        # default ranges
        self.param_ranges = {
            'F_delta_TLS0': (1e-8, 1e-4),
            'D':            (1,     1e3),
            'beta1':        (0.01,  2.0),
            'beta2':        (0.1,   1.0),
            'AQP':          (1e-4,  1e-1),
            'Tc':           (4.0,   20.0),
            'QHP':          (1e4,   1e8)
        }
        self.best_params = None
        self.best_mse    = None
        self.Q_steps     = 200
        self.fitting_in_progress = False

        # Create notebook for organized tabs
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        # Setup tab
        self.setup_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.setup_tab, text="Setup & Data")
        self.create_setup_tab()

        # Fitting tab
        self.fitting_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.fitting_tab, text="Fitting & Results")
        self.create_fitting_tab()

    def create_setup_tab(self):
        # ─────────── file selectors ───────────
        f_frame = ttk.LabelFrame(self.setup_tab, text="CSV Files", padding=10)
        f_frame.pack(fill="x", padx=10, pady=10)
        
        self.file_vars = {}
        for i, label in enumerate(["Delta","Delta Err","Frequency","Photon"]):
            ttk.Label(f_frame, text=f"{label}:").grid(row=i, column=0, sticky="e", padx=(0,10), pady=5)
            var = tk.StringVar()
            self.file_vars[label] = var
            entry = ttk.Entry(f_frame, textvariable=var, width=60)
            entry.grid(row=i, column=1, padx=(0,10), pady=5)
            btn = ttk.Button(f_frame, text="Browse",
                           command=lambda l=label: self.browse_file(l))
            btn.grid(row=i, column=2, pady=5)

        # ─────────── ranges & attempts ───────────
        r_frame = ttk.LabelFrame(self.setup_tab, text="Parameter Ranges & Fitting Settings", padding=10)
        r_frame.pack(fill="x", padx=10, pady=10)
        
        # Header
        ttk.Label(r_frame, text="Parameter", font=('Arial', 10, 'bold')).grid(row=0, column=0, padx=5, pady=5)
        ttk.Label(r_frame, text="Min Value", font=('Arial', 10, 'bold')).grid(row=0, column=1, padx=5, pady=5)
        ttk.Label(r_frame, text="Max Value", font=('Arial', 10, 'bold')).grid(row=0, column=2, padx=5, pady=5)
        ttk.Label(r_frame, text="Parameter", font=('Arial', 10, 'bold')).grid(row=0, column=3, padx=15, pady=5)
        ttk.Label(r_frame, text="Min Value", font=('Arial', 10, 'bold')).grid(row=0, column=4, padx=5, pady=5)
        ttk.Label(r_frame, text="Max Value", font=('Arial', 10, 'bold')).grid(row=0, column=5, padx=5, pady=5)
        
        self.range_vars = {}
        names = list(self.param_ranges.keys())
        cols = 2
        per_col = math.ceil(len(names)/cols)
        
        for idx, nm in enumerate(names):
            col = idx // per_col
            row = idx % per_col + 1
            lo, hi = self.param_ranges[nm]
            
            ttk.Label(r_frame, text=nm).grid(row=row, column=col*3, sticky="e", padx=5, pady=3)
            vmin = tk.DoubleVar(value=lo)
            vmax = tk.DoubleVar(value=hi)
            self.range_vars[nm] = (vmin, vmax)
            
            # Add callbacks to update sliders when ranges change
            vmin.trace('w', self.update_slider_ranges)
            vmax.trace('w', self.update_slider_ranges)
            
            entry_min = ttk.Entry(r_frame, textvariable=vmin, width=12)
            entry_min.grid(row=row, column=col*3+1, padx=5, pady=3)
            entry_max = ttk.Entry(r_frame, textvariable=vmax, width=12)
            entry_max.grid(row=row, column=col*3+2, padx=5, pady=3)

        # Attempts setting
        attempts_frame = ttk.Frame(r_frame)
        attempts_frame.grid(row=per_col+1, column=0, columnspan=6, pady=10)
        ttk.Label(attempts_frame, text="Number of Attempts:", font=('Arial', 10, 'bold')).pack(side="left", padx=(0,10))
        self.n_var = tk.IntVar(value=1000)
        ttk.Entry(attempts_frame, textvariable=self.n_var, width=8).pack(side="left")

        # ─────────── action buttons ───────────
        button_frame = ttk.Frame(self.setup_tab)
        button_frame.pack(fill="x", padx=10, pady=10)
        
        style = ttk.Style()
        style.configure('Action.TButton', font=('Arial', 10, 'bold'))
        
        ttk.Button(button_frame, text="Load Data", command=self.load_data, 
                  style='Action.TButton').pack(side="left", padx=10)
        self.fit_button = ttk.Button(button_frame, text="Run Fit", command=self.run_fit, 
                                    style='Action.TButton')
        self.fit_button.pack(side="left", padx=10)
        ttk.Button(button_frame, text="Save Results", command=self.save_manual, 
                  style='Action.TButton').pack(side="left", padx=10)

        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(button_frame, variable=self.progress_var, 
                                           length=200, mode='determinate')
        self.progress_bar.pack(side="right", padx=10)
        self.progress_label = ttk.Label(button_frame, text="")
        self.progress_label.pack(side="right", padx=5)

    def create_fitting_tab(self):
        # ─────────── sliders ───────────
        slider_frame = ttk.LabelFrame(self.fitting_tab, text="Manual Parameter Adjustment", padding=10)
        slider_frame.pack(fill="x", padx=10, pady=10)
        
        self.slider_vars = {}
        self.slider_widgets = {}
        self.slider_labels = {}
        
        # Create sliders in a grid layout
        for i, (nm, (lo, hi)) in enumerate(self.param_ranges.items()):
            row = i // 2
            col = (i % 2) * 3
            
            # Parameter label
            label = ttk.Label(slider_frame, text=f"{nm}:", font=('Arial', 9, 'bold'))
            label.grid(row=row, column=col, sticky="e", padx=(10, 5), pady=5)
            
            # Value display
            value_label = ttk.Label(slider_frame, text="", font=('Arial', 9))
            value_label.grid(row=row, column=col+2, sticky="w", padx=(5, 10), pady=5)
            self.slider_labels[nm] = value_label
            
            # Slider
            dv = tk.DoubleVar()
            self.slider_vars[nm] = dv
            
            if nm in ['QHP', 'AQP', 'F_delta_TLS0', 'D']:
                # Logarithmic sliders
                log_lo, log_hi = np.log10(lo), np.log10(hi)
                slider = ttk.Scale(slider_frame, variable=dv, 
                                 from_=log_lo, to=log_hi,
                                 orient="horizontal", length=200,
                                 command=lambda val, name=nm: self.update_manual_with_label(name, val))
                # Set initial value to log of middle
                dv.set((log_lo + log_hi) / 2)
            else:
                # Linear sliders
                slider = ttk.Scale(slider_frame, variable=dv, 
                                 from_=lo, to=hi,
                                 orient="horizontal", length=200,
                                 command=lambda val, name=nm: self.update_manual_with_label(name, val))
                # Set initial value to middle
                dv.set((lo + hi) / 2)
            
            slider.grid(row=row, column=col+1, padx=5, pady=5)
            self.slider_widgets[nm] = slider

        # ─────────── dataset check-boxes ───────────
        self.ds_frame = ttk.LabelFrame(self.fitting_tab, text="Dataset Selection", padding=10)
        self.ds_frame.pack(fill="x", padx=10, pady=10)
        self.checkbox_vars = {}

        # ─────────── plotting area ───────────
        plot_frame = ttk.LabelFrame(self.fitting_tab, text="Fit Visualization", padding=5)
        plot_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.plot_container = ttk.Frame(plot_frame)
        self.plot_container.pack(fill="both", expand=True)
        
        self.fig = self.canvas = self.ax_main = None
        self.main_lines = {}

    def update_slider_ranges(self, *args):
        """Update slider ranges when parameter ranges change"""
        if not hasattr(self, 'slider_widgets'):
            return
            
        for nm, (vmin, vmax) in self.range_vars.items():
            if nm in self.slider_widgets:
                lo, hi = vmin.get(), vmax.get()
                slider = self.slider_widgets[nm]
                
                if nm in ['QHP', 'AQP', 'F_delta_TLS0', 'D']:
                    # Logarithmic sliders
                    if lo > 0 and hi > 0:
                        log_lo, log_hi = np.log10(lo), np.log10(hi)
                        slider.configure(from_=log_lo, to=log_hi)
                else:
                    # Linear sliders
                    slider.configure(from_=lo, to=hi)

    def update_manual_with_label(self, param_name, value):
        """Update parameter label and trigger manual update"""
        if param_name in ['QHP', 'AQP', 'F_delta_TLS0', 'D']:
            # Convert from log scale
            actual_value = 10**float(value)
            self.slider_labels[param_name].config(text=f"{eng_notation(actual_value)}")
        else:
            actual_value = float(value)
            self.slider_labels[param_name].config(text=f"{actual_value:.4f}")
        
        self.update_manual()

    def browse_file(self, label):
        fn = filedialog.askopenfilename(filetypes=[("CSV","*.csv")])
        if fn: 
            self.file_vars[label].set(fn)

    def load_data(self):
        try:
            self.delta_df     = pd.read_csv(self.file_vars["Delta"].get(),    index_col=0)
            self.delta_err_df = pd.read_csv(self.file_vars["Delta Err"].get(),index_col=0)
            self.freq_df      = pd.read_csv(self.file_vars["Frequency"].get(), index_col=0)
            self.photon_df    = pd.read_csv(self.file_vars["Photon"].get(),    index_col=0)
            for df in (self.delta_df, self.delta_err_df, self.freq_df, self.photon_df):
                df.columns = df.columns.astype(float)
            self.labels = list(self.delta_df.index)
            self.T      = np.sort(self.delta_df.columns.values)/1e3
            self._build_checkboxes()
            messagebox.showinfo("Success", "CSV data loaded successfully!")
            # Switch to fitting tab
            self.notebook.select(self.fitting_tab)
        except Exception as e:
            messagebox.showerror("Load Error", f"Error loading data:\n{str(e)}")

    def _build_checkboxes(self):
        for w in self.ds_frame.winfo_children(): 
            w.destroy()
        self.checkbox_vars.clear()
        
        # Create checkboxes in a more organized grid
        cols = 5
        for i, lab in enumerate(self.labels):
            var = tk.BooleanVar(value=True)
            self.checkbox_vars[lab] = var
            cb = ttk.Checkbutton(self.ds_frame, text=str(lab),
                               variable=var, command=self._toggle_dataset)
            cb.grid(row=i//cols, column=i%cols, sticky="w", padx=10, pady=3)

    def _selected_labels(self):
        return [lab for lab, v in self.checkbox_vars.items() if v.get()]

    def _toggle_dataset(self):
        if not hasattr(self, "main_lines"): 
            return
        for lab, line in self.main_lines.items():
            line.set_visible(self.checkbox_vars.get(lab, tk.BooleanVar()).get())
        self.update_manual()

    def update_progress(self, value):
        """Update progress bar during fitting"""
        self.progress_var.set(value)
        if value < 100:
            self.progress_label.config(text=f"Fitting... {value:.1f}%")
        else:
            self.progress_label.config(text="Fit Complete!")
        self.update_idletasks()

    def run_fit_thread(self):
        """Run fitting in separate thread"""
        try:
            selected = self._selected_labels()
            if not selected:
                messagebox.showwarning("None Selected", "Select at least one dataset.")
                return
                
            # Update parameter ranges from GUI
            for nm,(vmin,vmax) in self.range_vars.items():
                self.param_ranges[nm] = (vmin.get(), vmax.get())
            
            p, m = perform_loss_fit(self.n_var.get(), self.param_ranges,
                                    self.delta_df, self.delta_err_df,
                                    self.freq_df, self.photon_df,
                                    selected, self.T, self.update_progress)
            
            if p is None:
                p = [(lo+hi)/2 for lo,hi in self.param_ranges.values()]
                m = np.nan
                
            self.best_params, self.best_mse = p, m
            
            # Update sliders with fitted values
            for i, nm in enumerate(self.param_ranges):
                if nm in ['QHP', 'AQP', 'F_delta_TLS0', 'D']:
                    self.slider_vars[nm].set(np.log10(p[i]))
                else:
                    self.slider_vars[nm].set(p[i])
            
            self.init_manual_plot()
            
        except Exception as e:
            messagebox.showerror("Fit Error", f"Error during fitting:\n{str(e)}")
        finally:
            self.fitting_in_progress = False
            self.fit_button.config(text="Run Fit", state='normal')
            self.progress_var.set(0)
            self.progress_label.config(text="")

    def run_fit(self):
        if self.delta_df is None:
            messagebox.showwarning("No Data", "Load data first.")
            return
            
        if self.fitting_in_progress:
            return
            
        self.fitting_in_progress = True
        self.fit_button.config(text="Fitting...", state='disabled')
        
        # Start fitting in separate thread
        fit_thread = threading.Thread(target=self.run_fit_thread)
        fit_thread.daemon = True
        fit_thread.start()

    def init_manual_plot(self):
        for w in self.plot_container.winfo_children(): 
            w.destroy()
            
        self.fig, self.ax_main = plt.subplots(figsize=(10, 6))
        self.fig.patch.set_facecolor('white')
        
        # Set Y-Axis to Log Scale
        self.ax_main.set_yscale('log')

        color_cycle = cycle(plt.rcParams['axes.prop_cycle'].by_key()['color'])
        self.main_lines.clear()
        
        for lab in self.labels:
            col = next(color_cycle)
            δ = self.delta_df.loc[lab].values
            σ = self.delta_err_df.loc[lab].values
            self.ax_main.errorbar(self.T, δ, yerr=σ, fmt='o', ms=5,
                                  alpha=0.7, color=col, capsize=3)
            ln, = self.ax_main.plot([], [], lw=2.5, color=col, label=lab)
            self.main_lines[lab] = ln
            
        self.ax_main.set_xlabel("Temperature (K)", fontsize=12)
        self.ax_main.set_ylabel("Total Loss δ (Log Scale)", fontsize=12)
        self.ax_main.set_title(f"Manual Fit Overlay (MSE: {self.best_mse:.3e})", fontsize=14, pad=20)
        self.ax_main.grid(True, alpha=0.3, which="both") # which="both" for log grid
        self.ax_main.legend(fontsize=10, loc='upper right', bbox_to_anchor=(1.15, 1))
        
        self.fig.tight_layout(rect=[0, 0.03, 0.85, 0.97])
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_container)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        
        self.update_manual()

    def update_manual(self, _=None):
        if self.delta_df is None: 
            return
            
        params = []
        for nm in self.param_ranges:
            if nm in ['QHP', 'AQP', 'F_delta_TLS0', 'D']:
                val = 10**self.slider_vars[nm].get()
                params.append(val)
            else:
                params.append(self.slider_vars[nm].get())
                
        for lab, line in self.main_lines.items():
            if not self.checkbox_vars.get(lab, tk.BooleanVar()).get():
                line.set_data([], [])
                continue
            f = self.freq_df.loc[lab].values
            p = self.photon_df.loc[lab].values
            fit = fit_function_total(self.T, *params, p, f)
            line.set_data(self.T, fit)
            
        # Update MSE in title
        selected = self._selected_labels()
        if selected:
            mse = calculate_mse(params, self.delta_df, self.delta_err_df,
                                self.freq_df, self.photon_df, selected, self.T)
        else:
            mse = np.nan
            
        self.ax_main.set_title(f"Manual Fit Overlay (MSE: {mse:.3e})", fontsize=14, pad=20)
        self.ax_main.relim()
        self.ax_main.autoscale_view()
        
        if self.canvas: 
            self.canvas.draw_idle()

    def save_manual(self):
        if self.delta_df is None:
            messagebox.showwarning("No Data", "Load data first.")
            return
        selected = self._selected_labels()
        if not selected:
            messagebox.showwarning("None Selected", "Select at least one dataset.")
            return
            
        params = []
        names = list(self.param_ranges.keys())
        for nm in names:
            if nm in ['QHP', 'AQP', 'F_delta_TLS0', 'D']:
                val = 10**self.slider_vars[nm].get()
                params.append(val)
            else:
                params.append(self.slider_vars[nm].get())
                
        # breakdown for all datasets
        data = {}
        for lab in selected:
            f = self.freq_df.loc[lab].values
            p = self.photon_df.loc[lab].values
            tanh = np.tanh(h*f/(2*kB*self.T))
            tls = params[0] * (tanh/np.sqrt(1 + (p**params[3])/(params[1]*self.T**params[2]) * tanh))
            Δ0  = 1.764*kB*params[5]
            try:
                qp_v = params[4] * (
                    np.exp(Δ0/(kB*self.T)) /
                    (np.sinh(h*f/(2*kB*self.T)) * kn(0, h*f/(2*kB*self.T)))
                )
                qp_loss = 1/qp_v
            except:
                qp_loss = np.zeros_like(self.T)
            off = np.ones_like(self.T)/params[6]
            tot = tls + qp_loss + off
            data[f"{lab}_TLS"]    = tls
            data[f"{lab}_QP"]     = qp_loss
            data[f"{lab}_Offset"] = off
            data[f"{lab}_Total"]  = tot
            
        df_break = pd.DataFrame(data, index=self.T)
        df_break.insert(0, "Temperature_K", self.T)
        
        # save files
        ts = time.strftime("%Y%m%d_%H%M%S")
        fn_csv    = f"Manual_Loss_Breakdown_{ts}.csv"
        fn_params = f"Manual_Fit_Params_{ts}.csv"
        fn_png    = f"Manual_Total_Loss_{ts}.png"
        
        df_break.to_csv(fn_csv, index=False)
        
        params_df = pd.DataFrame({'Parameter': names + ['MSE'],
                                  'Value':     params + [self.best_mse if self.best_mse else 0]})
        params_df.to_csv(fn_params, index=False)
        
        if self.fig:
            self.fig.savefig(fn_png, dpi=300, bbox_inches='tight')
            
        messagebox.showinfo("Success", f"Files saved successfully:\n• {fn_csv}\n• {fn_params}\n• {fn_png}")

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Total Loss Fit GUI")
    root.geometry("1200x800")
    root.configure(bg='#f0f0f0')
    
    # Configure ttk styles for better appearance
    style = ttk.Style()
    style.theme_use('clam')
    
    LossFitFrame(root)
    root.mainloop()