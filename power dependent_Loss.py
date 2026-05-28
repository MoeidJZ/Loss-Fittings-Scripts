import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import time

h  = 6.626e-34
kB = 1.38e-23

def model_power(x, F0, nc, beta, Q_other, T):
    freq, photon = x
    tanh_term = np.tanh(h * freq / (2 * kB * T))
    denom = np.sqrt(1 + (photon**beta)/nc * tanh_term)
    return F0 * (tanh_term/denom) + 1.0/Q_other

class PowerLossGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Standalone Power-Dependent Loss Fit")
        self.geometry("1100x700")
        self.df = None
        self.setup_ui()

    def setup_ui(self):
        ctrl = ttk.Frame(self, padding=10)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)
        
        ttk.Button(ctrl, text="Load BaseTemp CSV", command=self.load_csv).pack(fill=tk.X, pady=5)
        
        ttk.Label(ctrl, text="Temperature (K):").pack(anchor=tk.W, pady=(10,0))
        self.ent_T = ttk.Entry(ctrl); self.ent_T.insert(0, "0.05"); self.ent_T.pack(fill=tk.X)
        
        ttk.Label(ctrl, text="F_delta_TLS0 bounds:").pack(anchor=tk.W, pady=(10,0))
        self.ent_f0 = ttk.Entry(ctrl); self.ent_f0.insert(0, "1e-7, 5e-5"); self.ent_f0.pack(fill=tk.X)
        
        ttk.Label(ctrl, text="nc bounds:").pack(anchor=tk.W)
        self.ent_nc = ttk.Entry(ctrl); self.ent_nc.insert(0, "0.1, 5000"); self.ent_nc.pack(fill=tk.X)
        
        ttk.Label(ctrl, text="beta bounds:").pack(anchor=tk.W)
        self.ent_beta = ttk.Entry(ctrl); self.ent_beta.insert(0, "0.1, 1.0"); self.ent_beta.pack(fill=tk.X)
        
        ttk.Label(ctrl, text="Q_other bounds:").pack(anchor=tk.W)
        self.ent_q = ttk.Entry(ctrl); self.ent_q.insert(0, "1e5, 1e8"); self.ent_q.pack(fill=tk.X)
        
        ttk.Button(ctrl, text="Run Fit", command=self.run_fit).pack(fill=tk.X, pady=20)
        ttk.Button(ctrl, text="Export CSV & Plot", command=self.export_data).pack(fill=tk.X)

        self.fig = plt.Figure(figsize=(7, 5))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas, self)

    def load_csv(self):
        fn = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not fn: return
        try:
            self.df = pd.read_csv(fn)
            req_cols = ['photon_number', 'fr_list', 'delta_list', 'delta_err_list']
            if not all(c in self.df.columns for c in req_cols):
                raise ValueError(f"Missing required columns. Expected: {req_cols}")
            messagebox.showinfo("Loaded", f"Loaded {len(self.df)} rows.")
            self.plot_raw()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def plot_raw(self):
        self.ax.clear()
        self.ax.errorbar(self.df['photon_number'], self.df['delta_list'], yerr=self.df['delta_err_list'], fmt='o', label="Data")
        self.ax.set_xscale('log'); self.ax.set_yscale('log')
        self.ax.set_xlabel("Photon Number"); self.ax.set_ylabel("Loss (δ)")
        self.ax.legend()
        self.canvas.draw()

    def run_fit(self):
        if self.df is None: return
        try:
            T = float(self.ent_T.get())
            f0_b = list(map(float, self.ent_f0.get().split(',')))
            nc_b = list(map(float, self.ent_nc.get().split(',')))
            beta_b = list(map(float, self.ent_beta.get().split(',')))
            q_b = list(map(float, self.ent_q.get().split(',')))
            
            bounds = ([f0_b[0], nc_b[0], beta_b[0], q_b[0]], [f0_b[1], nc_b[1], beta_b[1], q_b[1]])
            
            xdata = (self.df['fr_list'].values, self.df['photon_number'].values)
            ydata = self.df['delta_list'].values
            weights = 1.0 / np.maximum(self.df['delta_err_list'].values, 1e-10)
            
            popt, _ = curve_fit(lambda x, f, n, b, q: model_power(x, f, n, b, q, T), xdata, ydata, bounds=bounds, sigma=1/weights)
            self.popt = popt
            self.T = T
            
            self.plot_raw()
            x_fit = np.logspace(np.log10(xdata[1].min()), np.log10(xdata[1].max()), 200)
            y_fit = model_power((np.mean(xdata[0]), x_fit), *popt, T)
            self.ax.plot(x_fit, y_fit, 'r-', label="Fit")
            self.ax.set_title(f"F0: {popt[0]:.2e} | nc: {popt[1]:.1f} | β: {popt[2]:.2f} | Q_other: {popt[3]:.2e}")
            self.ax.legend()
            self.canvas.draw()
            messagebox.showinfo("Fit Complete", "Optimization successful.")
        except Exception as e:
            messagebox.showerror("Fit Error", str(e))

    def export_data(self):
        if not hasattr(self, 'popt'): return
        ts = time.strftime("%Y%m%d_%H%M%S")
        pd.DataFrame({'Parameter': ['F0', 'nc', 'beta', 'Q_other'], 'Value': self.popt}).to_csv(f"PowerFit_Params_{ts}.csv", index=False)
        self.fig.savefig(f"PowerFit_Plot_{ts}.png")
        messagebox.showinfo("Exported", "Saved parameters and plot.")

if __name__ == "__main__":
    app = PowerLossGUI()
    app.mainloop()