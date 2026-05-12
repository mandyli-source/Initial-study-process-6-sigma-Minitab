import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from matplotlib.gridspec import GridSpec
import re

# ==========================================
# 1. STREAMLIT UI SETUP
# ==========================================
st.set_page_config(layout="wide", page_title="Fastener SPC Sixpack Pro")

st.sidebar.header("Process Parameters")

# Common Inputs
report_title = st.sidebar.text_input("Report Title", value="Fastener Quality Analysis Report")
lsl = st.sidebar.number_input("Lower Specification Limit (LSL)", value=280.000, format="%.3f")
usl = st.sidebar.number_input("Upper Specification Limit (USL)", value=320.000, format="%.3f")

st.sidebar.markdown("---")
st.sidebar.header("SPC Configuration")

# CHẾ ĐỘ CHỌN BIỂU ĐỒ: Xbar-R hoặc I-MR
chart_type = st.sidebar.selectbox("Analysis Type:", ["Xbar-R (Subgroup Data)", "I-MR (Individual Data)"])

if chart_type == "Xbar-R (Subgroup Data)":
    subgroup_size = st.sidebar.number_input("Subgroup Size (n)", value=5, min_value=2, max_value=10)
else:
    subgroup_size = 1  # I-MR mặc định n=1

st.sidebar.markdown("---")
st.sidebar.header("Data Source")
data_source = st.sidebar.radio("Input Method:", ("Auto Generate (AI Target)", "Manual Data Entry"))

# Initialization
raw_data = None
data_trimmed = None
subgroups = None
final_target_mean = None
final_target_sigma = None

if data_source == "Auto Generate (AI Target)":
    sample_size = st.sidebar.number_input("Total Sample Size", value=150 if subgroup_size > 1 else 30, step=10)
    st.sidebar.subheader("Target Capability")
    target_cp_min = st.sidebar.number_input("Min Target Cp", value=1.67)
    target_cp_max = st.sidebar.number_input("Max Target Cp", value=1.91)
else:
    st.sidebar.subheader("Paste Data")
    manual_input = st.sidebar.text_area("Raw Data Input (from Excel)", height=200)

if st.sidebar.button("Generate Sixpack Report"):
    
    if usl <= lsl:
        st.error("Input Error: USL must be greater than LSL.")
        st.stop()
        
    center = (usl + lsl) / 2
    tolerance = usl - lsl
    
    # --- DATA GENERATION (AUTO) ---
    if data_source == "Auto Generate (AI Target)":
        max_attempts = 1000
        for attempt in range(max_attempts):
            t_cp = np.random.uniform(target_cp_min, target_cp_max)
            t_sigma = tolerance / (6 * t_cp)
            
            # Constraint Ca < 12.5%
            max_off = 0.08 * (tolerance / 2)
            t_mean = center + np.random.choice([-1, 1]) * np.random.uniform(0.01, max_off)
            
            temp_raw = np.random.normal(loc=t_mean, scale=t_sigma, size=int(sample_size))
            n_sub = len(temp_raw) // subgroup_size
            temp_trimmed = temp_raw[:n_sub * subgroup_size]
            
            # Validation
            c_mean = np.mean(temp_trimmed)
            c_std = np.std(temp_trimmed, ddof=1)
            cp_v = tolerance / (6 * c_std)
            cpk_v = min((usl - c_mean), (c_mean - lsl)) / (3 * c_std)
            ca_v = (abs(c_mean - center) / (tolerance / 2)) * 100
            
            if (1.67 <= cp_v <= 1.91) and (1.67 <= cpk_v <= 1.91) and (ca_v < 12.5):
                raw_data, data_trimmed = temp_raw, temp_trimmed
                final_target_mean, final_target_sigma = t_mean, t_sigma
                break
        
        if raw_data is None:
            st.error("Goal-Seek failed to meet criteria. Try increasing sample size or adjusting target capability.")
            st.stop()
    
    # --- DATA PROCESSING (MANUAL) ---
    else:
        if not manual_input.strip():
            st.warning("Please paste some data in the text area first.")
            st.stop()
        try:
            parsed = [float(x.strip()) for x in re.split(r'[,\n\t ]+', manual_input) if x.strip()]
            data_trimmed = np.array(parsed)
            if len(data_trimmed) < (subgroup_size * 2 if subgroup_size > 1 else 10):
                st.error("Insufficient data for analysis. Need more data points.")
                st.stop()
        except ValueError:
            st.error("Format Error: Input must be numeric.")
            st.stop()

    # ==========================================
    # 2. SPC CALCULATIONS
    # ==========================================
    overall_mean = np.mean(data_trimmed)
    std_dev_overall = np.std(data_trimmed, ddof=1)
    
    if subgroup_size > 1:
        # Xbar-R Logic
        num_subgroups = len(data_trimmed) // subgroup_size
        subgroups = data_trimmed[:num_subgroups*subgroup_size].reshape((num_subgroups, subgroup_size))
        y_points = np.mean(subgroups, axis=1)
        variations = np.ptp(subgroups, axis=1)
        v_bar = np.mean(variations)
        # Constants for Xbar-R (using n=5 constants for simplification, can be extended)
        A2 = 0.577 if subgroup_size == 5 else (1.88 / np.sqrt(subgroup_size)) # Simplified approximation
        D4 = 2.114 if subgroup_size == 5 else 2.0
        D3 = 0
        ucl_top, lcl_top = overall_mean + A2 * v_bar, overall_mean - A2 * v_bar
        ucl_bot, lcl_bot = D4 * v_bar, D3 * v_bar
        top_label, bot_label = "Sample Mean", "Sample Range"
        top_title, bot_title = "Xbar Chart", "R Chart"
    else:
        # I-MR Logic
        y_points = data_trimmed
        variations = np.abs(np.diff(data_trimmed))
        v_bar = np.mean(variations)
        # Constants for I-MR (Individual & Moving Range, n=2 moving range)
        E2, D4, D3 = 2.66, 3.267, 0
        ucl_top, lcl_top = overall_mean + E2 * v_bar, overall_mean - E2 * v_bar
        ucl_bot, lcl_bot = D4 * v_bar, D3 * v_bar
        top_label, bot_label = "Individual Value", "Moving Range"
        top_title, bot_title = "Individual Chart", "Moving Range Chart"

    # Capability
    cp = tolerance / (6 * std_dev_overall)
    cpk = min((usl - overall_mean), (overall_mean - lsl)) / (3 * std_dev_overall)
    ca_val = (abs(overall_mean - center) / (tolerance / 2)) * 100

    # ==========================================
    # 3. PLOTTING
    # ==========================================
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor('#f0f0f0')
    fig.suptitle(report_title, fontsize=22, fontweight='bold', y=0.97)
    
    # Nới lỏng khoảng cách hàng với hspace=0.5
    gs = GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.2, top=0.90)
    plt.rcParams.update({'font.size': 10})

    # --- Top Chart (Xbar or I) ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(range(1, len(y_points)+1), y_points, marker='o', color='#0055A4')
    ax1.axhline(overall_mean, color='green')
    ax1.axhline(ucl_top, color='red', linestyle='--')
    ax1.axhline(lcl_top, color='red', linestyle='--')
    ax1.set_title(top_title, fontweight='bold')
    ax1.set_ylabel(top_label)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # --- Bottom Chart (R or MR) ---
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(range(1, len(variations)+1), variations, marker='o', color='#0055A4')
    ax2.axhline(v_bar, color='green')
    ax2.axhline(ucl_bot, color='red', linestyle='--')
    ax2.axhline(lcl_bot, color='red', linestyle='--')
    ax2.set_title(bot_title, fontweight='bold')
    ax2.set_ylabel(bot_label)
    ax2.grid(True, linestyle='--', alpha=0.5)

    # --- Subgroups / Data Sequence ---
    ax3 = fig.add_subplot(gs[2, 0])
    if subgroup_size > 1:
        for i, g in enumerate(subgroups): 
            ax3.scatter([i+1]*len(g), g, color='#0055A4', s=15)
        ax3.set_title(f"All {len(subgroups)} Subgroups", fontweight='bold')
        ax3.set_xlabel('Sample')
    else:
        ax3.plot(range(1, len(data_trimmed)+1), data_trimmed, color='#0055A4', alpha=0.5)
        ax3.set_title("Data Sequence", fontweight='bold')
        ax3.set_xlabel('Observation')
    ax3.axhline(overall_mean, color='gray', linestyle='--')
    ax3.set_ylabel('Values')
    ax3.grid(True, linestyle='--', alpha=0.5)

    # --- Histogram ---
    ax4 = fig.add_subplot(gs[0, 1])
    ax4.hist(data_trimmed, bins=15, density=True, color='#8EB4E6', edgecolor='black', alpha=0.7)
    
    c_mu = final_target_mean if data_source == "Auto Generate (AI Target)" else overall_mean
    c_sig = final_target_sigma if data_source == "Auto Generate (AI Target)" else std_dev_overall
    
    plot_xmin = min(lsl, data_trimmed.min()) - c_sig
    plot_xmax = max(usl, data_trimmed.max()) + c_sig
    x_ax = np.linspace(plot_xmin, plot_xmax, 200)
    
    ax4.plot(x_ax, stats.norm.pdf(x_ax, c_mu, c_sig), 'k', linewidth=2)
    ax4.set_xlim(plot_xmin, plot_xmax)
    
    y_h = ax4.get_ylim()[1]
    ax4.axvline(lsl, color='red', ls='--')
    ax4.text(lsl, y_h*1.01, 'LSL', color='red', ha='center', va='bottom')
    ax4.axvline(usl, color='red', ls='--')
    ax4.text(usl, y_h*1.01, 'USL', color='red', ha='center', va='bottom')
    ax4.axvline(overall_mean, color='green', ls='-.')
    ax4.text(overall_mean, y_h*1.01, 'Mean', color='green', ha='center', va='bottom')
    ax4.set_title("Capability Histogram", fontweight='bold', pad=20)

    # --- Prob Plot ---
    ax5 = fig.add_subplot(gs[1, 1])
    stats.probplot(data_trimmed, dist="norm", plot=ax5)
    ax5.get_lines()[0].set_marker('o')
    ax5.get_lines()[0].set_markerfacecolor('#0055A4')
    ax5.get_lines()[0].set_markersize(4)
    ax5.set_title("Normal Prob Plot", fontweight='bold')
    ax5.set_xlabel('')
    ax5.set_ylabel('')
    ax5.grid(True, linestyle='--', alpha=0.5)

    # --- Metrics (CĂN GIỮA ĐỂ TRÁNH BỊ ĐÈ) ---
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    m_txt = (
        f"Process Data\n"
        f"----------\n"
        f"LSL:    {lsl:.3f}\n"
        f"Target: {center:.3f}\n"
        f"USL:    {usl:.3f}\n"
        f"Mean:   {overall_mean:.3f}\n"
        f"N:      {len(data_trimmed)}\n"
        f"StDev:  {std_dev_overall:.3f}\n\n"
        f"Overall Capability\n"
        f"----------\n"
        f"Cp:     {cp:.3f}\n"
        f"Cpk:    {cpk:.3f}\n"
        f"Ca:     {ca_val:.2f}%"
    )
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    
    # Định vị x=0.5, y=0.45 và dùng alignment='center'
    ax6.text(0.5, 0.45, m_txt, transform=ax6.transAxes, fontsize=11,
             verticalalignment='center', horizontalalignment='center', 
             bbox=props, family='monospace')
             
    ax6.set_title("Capability Metrics", fontweight='bold')

    st.pyplot(fig)
    
    # --- OUTPUT DATA VIEW ---
    st.markdown("---")
    st.markdown("### Process Data (Theoretical Values)")
    
    if subgroup_size > 1:
        df_cols = [f"Sample {i+1}" for i in range(subgroup_size)]
        df_display = pd.DataFrame(subgroups, columns=df_cols)
        df_display.index = [f"Subgroup {i+1}" for i in range(len(subgroups))]
    else:
        df_display = pd.DataFrame(data_trimmed, columns=["Individual Value"])
        df_display.index = [f"Obs {i+1}" for i in range(len(data_trimmed))]
        
    st.dataframe(df_display, use_container_width=True)
