"""
MEROLEMEZ azimuth / crosstalk analyzer -- Streamlit front-end.
DSP lives in azimuth_core.py.
"""

import gc
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import azimuth_core as core
import component_angles as ca
import guide
from azimuth_core import Params

st.set_page_config(page_title="MEROLEMEZ Azimuth Analyzer", page_icon="🎚️", layout="wide")

st.title("MEROLEMEZ Azimuth Crosstalk Analyzer")
st.caption("Upload a stereo recording of the MEROLEMEZ azimuth/crosstalk test record "
           "(22 × 1 kHz bands, IEC 98A Clause 5.7).")

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("Run")
    description = st.text_input("Description (shown on plot)", value="",
                                placeholder="cartridge / setup notes")
    st.header("Analysis parameters")
    with st.expander("Tone & FFT", expanded=False):
        tone = st.number_input("Tone frequency (Hz)", 100.0, 20000.0, 1000.0, 10.0)
        half_w = st.number_input("Peak search half-width (Hz)", 1.0, 200.0, 25.0, 1.0)
        zpad = st.select_slider("FFT zero-pad factor", [1, 2, 4, 8, 16, 32], value=8)
        win_s = st.number_input("Analysis window (s)", 0.5, 20.0, 4.0, 0.5)
    with st.expander("Burst detection", expanded=False):
        min_dur = st.number_input("Min burst duration (s)", 0.1, 20.0, 2.0, 0.5)
        env_win = st.number_input("Envelope window (s)", 0.005, 0.5, 0.05, 0.005, format="%.3f")
        thresh = st.number_input("Threshold (fraction of peak)", 0.001, 0.5, 0.05, 0.005, format="%.3f")
        trim = st.slider("Trim each end of burst", 0.0, 0.45, 0.20, 0.05)

params = Params(
    tone_freq_hz=tone, burst_min_duration_s=min_dur, envelope_win_s=env_win,
    envelope_thresh_frac=thresh, steady_state_trim_frac=trim,
    analysis_window_s=win_s, zero_pad_factor=zpad, search_half_width_hz=half_w,
)


@st.cache_data(show_spinner="Analysing…", max_entries=3)
def run(raw: bytes, p: Params):
    L, R, sr = core.read_stereo_wav(raw)
    out = core.analyze(L, R, sr, p)
    out["sr"] = sr
    out["duration_s"] = len(L) / sr
    del L, R
    gc.collect()
    return out


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
up = st.file_uploader("Stereo WAV file", type=["wav"])
if up is None:
    st.info("Upload a WAV to begin. Parameters in the sidebar match the constants "
            "at the top of the original script. The user guide is below.")
    guide.render()
    st.stop()

try:
    out = run(up.getvalue(), params)
except Exception as exc:  # unreadable/mono/no-signal files
    st.error(f"Could not analyse this file: {exc}")
    st.stop()

results = out["results"]
n_det = out["n_detected"]

c1, c2, c3 = st.columns(3)
c1.metric("Sample rate", f"{out['sr']/1000:g} kHz")
c2.metric("Duration", f"{out['duration_s']:.1f} s")
c3.metric("Bursts detected", f"{n_det} / {core.N_BANDS}")

if n_det != core.N_BANDS:
    st.warning("Burst count mismatch — adjust the threshold / min duration in the "
               "sidebar, or inspect the envelope below."
               + (f" Bands beyond {core.N_BANDS} were ignored." if n_det > core.N_BANDS else ""))

with st.expander("Burst detection envelope", expanded=(n_det != core.N_BANDS)):
    fig_env = core.make_envelope_figure(out["env"], out["bursts"], out["sr"])
    st.pyplot(fig_env)
    plt.close(fig_env)

if not results:
    st.stop()

tab1, tab2, tab3 = st.tabs(["Azimuth / crosstalk", "Component angles & axis cross", "User guide"])

with tab1:
    sym = core.symmetry_check(results)

    # Headline numbers
    if sym is not None:
        st.subheader("Bands 6 / 17 symmetry check")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Part 1 (L→R) minimum", f"{sym['az_min_1']:.2f}°", f"{sym['offset1']:+.2f}° from 90")
        m2.metric("Part 2 (R→L) minimum", f"{sym['az_min_2']:.2f}°", f"{sym['offset2']:+.2f}° from 90")
        m3.metric("Mean offset", f"{round(sym['mean_offset'], 2) + 0.0:+.2f}°")
        m4.metric("Sweep spread", f"{sym['spread']:.2f}°")
        (st.warning if sym["spread"] > 1.0 else st.success)(sym["verdict"])
    else:
        st.info("Bands 6 and 17 were not both found, so the symmetry check was skipped.")

    # Figure
    fig = core.make_figure(results, sym, title_name=up.name, description=description)
    st.pyplot(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    st.download_button("Download figure (PNG)", buf.getvalue(),
                       file_name="merolemez_azimuth_crosstalk_result.png", mime="image/png")

    # Table
    st.subheader("Per-band results")
    df = pd.DataFrame(results).rename(columns={
        "band": "Band", "direction": "Dir (deg)", "azimuth": "Azim (deg)",
        "crosstalk_db": "Xtalk (dB)", "phase_diff_deg": "Phase (deg)",
        "t_start": "Window start (s)", "t_end": "Window end (s)"})
    df.insert(3, "Path", df.pop("main") + "→" + df.pop("leak"))
    st.dataframe(df.round(2), hide_index=True, width="stretch")
    st.download_button("Download table (CSV)", df.round(4).to_csv(index=False),
                       file_name="merolemez_azimuth_results.csv", mime="text/csv")


# ----------------------------------------------------------------------
# Tab 2: component angles / axis cross (Hohmuth method applied to MEROLEMEZ Table 2)
# ----------------------------------------------------------------------
with tab2:
    st.caption("Uses the MEROLEMEZ Table 2 directions of modulation: Part 1 (bands 1–11, left channel) "
               "50°→40°, Part 2 (bands 12–22, right channel) 40°→50°. The direction of modulation is the "
               "record's component angle ε (45° = nominal). Calculation method after G. Hohmuth, "
               "*radio fernsehen elektronik* 1985.")
    refine = st.toggle("Refine the null between steps (sub-degree)", value=True,
                       help="Off = read the lowest band only, as the article does by counting steps.")
    comp = ca.analyze_components(results, refine=refine)
    if comp is None:
        st.info("Tab 2 needs all 22 bands (Part 1 = bands 1–11, Part 2 = bands 12–22).")
    else:
        for w in comp["warnings"]:
            st.warning(w)
        d = comp["derived"]

        m1, m2, m3, m4, m5 = st.columns([1.1, 1.8, 0.9, 1.1, 1.1])
        m1.metric("Axis-cross angle α_A", f"{d['alpha_A']:.2f}°", f"{d['alpha_dev']:+.2f}° from 90",
                  delta_color="off")
        m2.metric("Matching record angle α_P", f"{d['alpha_P']:.2f}°",
                  help="Mirror of α_A (α_P = 180° − α_A), not measured: the axis-cross angle a "
                       "hypothetical record would need to give this cartridge perfect separation.")
        m3.metric("Tilt δ_A", f"{d['tilt']:+.2f}°")
        m4.metric("ε_Ar (right transducer)", f"{d['eps_Ar']:.2f}°")
        m5.metric("ε_Al (left transducer)", f"{d['eps_Al']:.2f}°")
        st.caption("**Note – what α_P is:** it is not the angle of your record. It is the axis-cross angle "
                   "a hypothetical record would need to give this cartridge perfect separation, as in the "
                   "article (Fig. 6). It is the mirror of α_A (α_P = 180° − α_A) and is not measured.")
        st.markdown("> " + ca.LEAFLET_QUOTE + "\n>\n> — *MEROLEMEZ leaflet, “Application information "
                    "for crosstalk measurement”*")
        st.info(comp["tilt_hint"])

        st.subheader("Results summary")
        summ = pd.DataFrame(ca.summary_table(comp),
                            columns=["Quantity", "Refined", "Whole-step reading"])
        st.dataframe(summ, hide_index=True, width="stretch",
                     column_config={"Quantity": st.column_config.TextColumn(width="large")})

        fig5 = ca.make_bar_figure(comp, title_name=up.name, description=description)
        st.pyplot(fig5)
        buf5 = io.BytesIO()
        fig5.savefig(buf5, format="png", dpi=150, facecolor=fig5.get_facecolor())
        plt.close(fig5)
        st.download_button("Download crosstalk chart (PNG)", buf5.getvalue(),
                           file_name="merolemez_component_angles_chart.png", mime="image/png")

        st.subheader("Calculation")
        calc = pd.DataFrame(ca.calc_table(comp), columns=["Step", "Quantity", "Value"])
        st.dataframe(calc, hide_index=True, width="stretch")

        fig6 = ca.make_vector_figure(comp)
        st.pyplot(fig6)
        buf6 = io.BytesIO()
        fig6.savefig(buf6, format="png", dpi=150, facecolor=fig6.get_facecolor())
        plt.close(fig6)
        st.download_button("Download vector diagram (PNG)", buf6.getvalue(),
                           file_name="merolemez_axis_cross_diagram.png", mime="image/png")

        st.subheader("Per-band data")
        rows = []
        for tag, p, sym_name in (("a_r", comp["part1"], "ε_l"), ("a_l", comp["part2"], "ε_r")):
            for b, e, dl, db_ in zip(p["band"], p["eps"], p["delta"], p["db"]):
                rows.append({"Band": b, "Channel": tag, "ε (deg)": e, "Tilt step δ (deg)": dl,
                             "Crosstalk (dB)": db_, "Attenuation a (dB)": -db_})
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")

        st.markdown(
            "**Notes**  \n"
            "• α_A is measured at your playback conditions. The article shows it shifting by several "
            "degrees with tracking force (vertical tracking angle), so compare like with like.  \n"
            "• α_P = 180° − α_A is the record axis-cross angle that would give this cartridge "
            "perfect separation (article, Fig. 6). MEROLEMEZ itself is nominally 90°.  \n"
            "• Tilt and axis cross are separate: a tilt moves both minima the **same** way along the "
            "band order of the level chart; an axis-cross error moves them **symmetrically** "
            "(equal distance from the first and last bands).  \n"
            "• Electrical or mechanical crosstalk outside the cartridge limits null depth and can bias "
            "the result slightly.")

with tab3:
    guide.render()

gc.collect()
