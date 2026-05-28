# Superconducting Resonator Analysis: Standalone Python Fitting GUIs

This repository contains a suite of standalone, open-source Python graphical user interfaces (GUIs) designed to fit extracted microwave resonator parameters (loss and resonance shift) across temperature and power. 

These tools allow researchers to extract critical Two-Level System (TLS) and Quasiparticle (QP) metrics—such as $F\delta_{TLS,0}$, critical photon number ($n_c$), TLS saturation exponents ($\beta$), and superconducting gap dynamics—without relying on commercial software like OriginPro.

## ⚙️ Requirements & Dependencies
To run these GUIs, you will need a standard Python 3 installation. The required scientific libraries can be installed via terminal by running the following command:

    pip install numpy pandas scipy matplotlib

*(Note: `tkinter` is used for the GUI framework and is included by default in almost all standard Python installations).*

---

## ⚠️ Important: CSV Data Formatting Constraints
Unlike automated data-pipelining tools, these standalone scripts rely strictly on Pandas to read raw CSV files. **Your input CSV files must exactly match the header names and structures outlined below.** A `Sample_data/` folder is included in this repository to provide exact templates for each script. 

---

## 🛠️ Script Workflow & Documentation

### 1. `power_dependent_Loss.py`
**Purpose:** Fits power-dependent loss ($\delta$) at a *single* base temperature to extract the intrinsic TLS loss ($F\delta_{TLS,0}$), critical photon number ($n_c$), saturation exponent ($\beta$), and power-independent background loss ($Q_{other}$).
* **Required Input:** A single CSV file.
* **Required Columns:** `photon_number`, `fr_list`, `delta_list`, `delta_err_list`.
* **Usage:** Load the CSV, input the fixed measurement temperature (in Kelvin), set your parameter bounds, and click "Run Fit". The tool will overlay the fit on the data and export a CSV of the extracted parameters alongside a `.png` of the plot.

### 2. `Temperature_dependent_ResonanceShift.py`
**Purpose:** Fits the fractional resonance frequency shift ($\Delta f_r / f_r$) against temperature. This script supports multiple models, allowing you to fit pure TLS shifts, or TLS + Quasiparticle shifts (using either clean BCS conductivity or the dirty-limit Mattis-Bardeen approximation).
* **Required Input:** A single CSV file representing data at a specific power.
* **Required Columns:** `good_temp` (Temperature in K), `fr_list` (Raw frequency), `delta_fr` (Frequency shift relative to base temperature), `fr_err_list` (Frequency error).
* **Usage:** Load the CSV, select your desired QP model from the dropdown, adjust $T_c$, $\alpha$, and TLS bounds, and run the optimizer.

### 3. `Total_loss_fit_Standalone_GUI.py`
**Purpose:** An advanced 2D fitting GUI that models total resonator loss simultaneously across *both* temperature and power sweeps (fitting 7 variables at once).
* **Required Input:** A **Folder** containing exactly 4 CSV files representing 2D matrices.
* **Matrix Structure Requirement:** * The files MUST be named: `photon_numbers.csv`, `freq_values.csv`, `delta.csv`, and `delta_error.csv`.
  * **Rows** represent different applied microwave powers.
  * **Columns** represent different temperatures. The very first row (header) must contain the temperature values (e.g., `50, 60, 70, 100...`).
* **Usage:** Click "Load Data Folder" and point it to the directory containing the 4 CSVs. The GUI allows you to trim the power/temp ranges, set bounds, and visualize the 3D loss surface dynamically.

---

## 📚 References & Physical Models
The physical models for TLS saturation, quasiparticle density shifts, and power-dependent loss utilized in these fitting scripts are heavily based on the following works. If you use this code in your research, please consider referencing them:

* **Example Data & Model Application:** [Jamalzadeh et al., Applied Physics Letters 127.9 (2025): 092601](https://pubs.aip.org/aip/apl/article/127/9/092601/3361167)
* **Kinetic Inductance & Loss Fitting:** [Applied Physics Letters 127.19 (2025): 192603](https://pubs.aip.org/aip/apl/article/127/19/192603/3372272)
* **TLS Dynamics in Superconducting Circuits:** [Burnett et al., Physical Review X 4 (2014): 041005](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.13.041005)