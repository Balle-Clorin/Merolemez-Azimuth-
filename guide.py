"""
guide.py -- "User guide" tab of the MEROLEMEZ azimuth analyzer.

Reference material (leaflet photos, translated article) is read from the
`docs/` folder next to this file.  Every item is optional: if a file is
missing the guide says so instead of failing.
"""

from __future__ import annotations

import io
from pathlib import Path

import streamlit as st

DOCS = Path(__file__).resolve().parent / "docs"

LEAFLET = [
    ("merolemez-leaflet-text.jpg",
     "Leaflet: test signals for crosstalk measurement, and application information "
     "(bands 1–11 = Part 1 in the left channel, bands 12–22 = Part 2 in the right channel; "
     "bands 6 and 17 should give minimum crosstalk; how to read the chart)."),
    ("merolemez-table2.jpg",
     "Leaflet Table 2: direction of modulation for each band, in degrees relative to the record "
     "surface. Part 1: 50° → 40°, Part 2: 40° → 50°."),
    ("merolemez-fig1-fig2.jpg",
     "Leaflet Figs. 1 and 2: example level-recorder charts of two different pickups."),
]
WORKED = ("worked-example-annotated.jpg",
          "Worked example from the article (its Figs. 5 and 6) with the calculation chain marked: "
          "minimum a_r at ε_l,opt = 51° → ε_Ar = 90° − 51° = 39°; minimum a_l at ε_r,opt = 47° → "
          "ε_Al = 90° − 47° = 43°; α_A = 98°. This is the calculation tab 2 performs for the "
          "MEROLEMEZ bands.")
ARTICLE_PDF = "hohmuth-component-angles-EN.pdf"


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _show_image(name: str, caption: str):
    p = DOCS / name
    if p.exists():
        st.image(str(p), caption=caption)
    else:
        st.info(f"Image not found: docs/{name}. Upload it to the repository's docs folder to show it here.")


@st.cache_data(show_spinner="Rendering article pages…")
def _article_pages(pdf_bytes: bytes, dpi: int = 110):
    """Render the PDF to JPEG page images with empty space at the bottom trimmed."""
    try:
        import pymupdf as fitz       # PyMuPDF >= 1.24.3
    except ImportError:
        import fitz
    import numpy as np
    from PIL import Image

    pages = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            a = np.asarray(im.convert("L"))
            rows = np.where((a < 245).any(axis=1))[0]
            if len(rows):
                # keep the header margin, trim blank space (and the page-number footer)
                body = rows[rows < a.shape[0] * 0.95]
                bottom = min(a.shape[0], (body.max() if len(body) else rows.max()) + 20)
                im = im.crop((0, 0, im.width, bottom))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=78, optimize=True)
            pages.append(buf.getvalue())
    return pages


# ----------------------------------------------------------------------
# guide
# ----------------------------------------------------------------------

def render():
    st.header("User guide")
    st.markdown(
        """
This app analyses a stereo recording of the **MEROLEMEZ azimuth/crosstalk test record**:
22 bands of 1 kHz tone, each cut with a different direction of modulation (record leaflet,
Table 2). It has two result tabs that look at the same measurement in two ways:

* **Azimuth / crosstalk** – crosstalk and channel phase plotted against azimuth, plus the
  bands 6 / 17 symmetry check.
* **Component angles & axis cross** – the measurement read like the level-recorder charts in the
  leaflet, and turned into the cartridge's component angles, axis-cross angle and tilt
  (method of G. Hohmuth, see the translated article below).
"""
    )

    with st.expander("1. Making and uploading the recording", expanded=True):
        st.markdown(
            """
1. Play the azimuth/crosstalk bands **1 to 22** in order and record the phono output as a
   **stereo WAV** (left = left channel, right = right channel; do not swap them).
2. Keep the recording to the 22 tone bursts and the silences between them. The app finds the
   bursts automatically from the signal envelope, so start/stop times do not matter.
3. Any sample rate is fine; 16- or 24-bit integer or float WAV.
4. Upload the file at the top of the page. The header shows the sample rate, duration and
   **bursts detected: 22 / 22**. If the number is not 22, open *Burst detection envelope* and
   adjust *Threshold* or *Min burst duration* in the sidebar until each band is one burst.
5. Use the *Description* box in the sidebar for cartridge / setup notes. It is printed on the
   figures. Editing only the description does not repeat the analysis.

**Why 1 kHz bursts and the middle of each burst?** The app ignores the first and last 20 % of
each burst and analyses up to 4 s from the middle with a windowed, zero-padded FFT around 1 kHz,
which is robust against wow/flutter. Crosstalk is the ratio of the leaking channel to the driven
channel in the same time window.
"""
        )

    with st.expander("2. Tab “Azimuth / crosstalk”", expanded=False):
        st.markdown(
            """
* **Top plot** – crosstalk (dB) against the plotted azimuth, with the L→R sweep (Part 1) and
  R→L sweep (Part 2) overlaid. Plotted azimuth = direction of modulation + 45°, so the band
  directions 40°–50° map to 85°–95° and **90° is the nominal 45/45 position**.
* **Bottom plot** – phase of the leaking channel relative to the driven channel. The phase
  swings through roughly 180° as a sweep passes through its crosstalk null.
* **Symmetry check** – the lowest band of each part is refined to a sub-degree azimuth with a
  quadratic fit through the three bands around it (in dB). The offsets of the two minima from
  90° are reported together with their mean and their spread.
* **Table / CSV** – every band with direction, azimuth, driven→leaking path, crosstalk and
  phase.

**Relation to tab 2.** The two tabs use the same bands but group the numbers differently. With
ε_l,opt and ε_r,opt the directions of the two minima: on this tab the offsets are
ε_l,opt − 45° and ε_r,opt − 45°, so *mean offset* = (α_A − 90°) / 2 and *spread* = 2 × |tilt|,
where α_A and tilt are the quantities of tab 2. Tab 2 follows the leaflet and the article in
calling the shift of both minima *in the same direction along the band order* a **tilt** of the
pickup and a *symmetrical* shift an **axis-cross** deviation; compare both tabs when adjusting.
"""
        )

    with st.expander("3. Tab “Component angles & axis cross”", expanded=False):
        st.markdown(
            """
**Idea.** A stereo groove has two walls. The cartridge's left transducer should move only for
the left wall and the right transducer only for the right wall. If the cartridge's transducer
axes (component angles) match the record's, the *other* channel's output nulls. The MEROLEMEZ
bands rotate the direction of modulation in 1° steps, so the band with the deepest null shows
at which record angle each transducer is exactly at right angles to the opposite wall.

**Bands and symbols**

| Part | Bands | Wall | Record angle ε (Table 2) | Crosstalk appears in | Called |
|---|---|---|---|---|---|
| 1 | 1–11 | left | ε_l = 50° → 40° | right channel | a_r |
| 2 | 12–22 | right | ε_r = 40° → 50° | left channel | a_l |

* ε = component angle, measured from the record surface (45° = nominal).
* Tilt step δ of the record: δ = ε_l − 45° (Part 1) and δ = 45° − ε_r (Part 2). Both parts run
  from +5° (first band) to −5° (last band).
* Bar chart: 0 dB at the top, bar height = crosstalk level, so the **shortest bar is the null**.
  Yellow = lowest band, dashed line = refined null position.

**Calculation** (the same steps as the article's worked example, shown as a table in the app)
"""
        )
        st.latex(r"\varepsilon_{Ar} = 90^\circ - \varepsilon_{l,opt},\qquad "
                 r"\varepsilon_{Al} = 90^\circ - \varepsilon_{r,opt}")
        st.latex(r"\alpha_A = 180^\circ - (\varepsilon_{Al}+\varepsilon_{Ar}) = \varepsilon_{l,opt}+\varepsilon_{r,opt}")
        st.latex(r"\alpha_P = 180^\circ - \alpha_A,\qquad "
                 r"\delta_A = \tfrac12(\varepsilon_{Al}-\varepsilon_{Ar}) = \tfrac12(\varepsilon_{l,opt}-\varepsilon_{r,opt})")
        st.markdown(
            """
| Result | Meaning |
|---|---|
| **ε_Ar, ε_Al** | component angles of the cartridge's right and left transducers |
| **α_A** | cartridge axis-cross angle (nominal 90°) |
| **α_P** (matching record angle) | mirror of α_A (α_P = 180° − α_A), **not measured**: the axis-cross angle a hypothetical record would need to give this cartridge perfect separation. The real record has one fixed axis cross |
| **δ_A** | tilt of the cartridge's axis cross (its bisector against the perpendicular to the record) |

**Reading the result**

* **Tilt (azimuth)**: both minima move the **same way** along the band order of the chart. The
  leaflet (*Application information for crosstalk measurement*) says:

  > In general, with the particular pickup properly aligned, the traces indicating minimum
  > crosstalk are located symmetrically, i.e., at the same distance from the first and last
  > traces, respectively (Fig. 2). If both minima are shifted left relative to their symmetrical
  > position, the pickup is to be tilted right when viewed from the front (and vice versa).

  The app shows this quotation together with where your two minima lie relative to band 6
  and band 17.
* **Axis-cross deviation**: the minima move **symmetrically** – equal distance from the first
  and last band. Then α_A differs from 90° while the tilt is about zero.
* Bands **6 and 17** (45°) should be the minima when the pickup is ideal.

**Refine the null between steps.** On: a parabola is fitted to the crosstalk *power* of the
bands around the lowest one (this follows the physics of a null and tolerates a residual
crosstalk floor). Off: only the lowest band is used, as when counting steps on a paper chart.
The *Results summary* always shows both.

**Warnings you may see**

* *Minimum at the edge of the measured range* – the true null lies outside ±5°; treat the angles
  as a bound.
* *No clear null* – the deepest band is shallower than −20 dB (wrong file, wrong bands, or a very
  mis-adjusted pickup).
* *Channels may be swapped* – Part 1 should drive the left channel and Part 2 the right.

**Limits.** The null depth (often around −35 to −45 dB) is set by the whole chain: cartridge,
cable, phono stage, recording. The refined null is good to a few tenths of a degree on a clean
recording. α_A depends on the playback conditions; the article shows it changing by several
degrees between 10 and 35 mN tracking force (through the vertical tracking angle), so always
compare measurements made under the same conditions.
"""
        )

    st.subheader("Reference material")
    st.caption("Supplied for reference. The leaflet belongs to the record's publisher and the article "
               "to its authors and publisher; neither is part of this app's own licence.")

    with st.expander("MEROLEMEZ record leaflet (photos)", expanded=False):
        for name, cap in LEAFLET:
            _show_image(name, cap)

    with st.expander("Worked example with the calculation marked", expanded=False):
        _show_image(*WORKED)

    with st.expander("Translated article: Determining the Component Angles of Phono Cartridges",
                     expanded=False):
        st.markdown("Ing. Gerhard Hohmuth, *radio fernsehen elektronik* 34 (1985) 2, pp. 112–114 – "
                    "English translation of the German original. The article uses the LB 209 test "
                    "record; the MEROLEMEZ bands follow the same principle, covering ±5° in 1° steps.")
        pdf = DOCS / ARTICLE_PDF
        if not pdf.exists():
            st.info(f"PDF not found: docs/{ARTICLE_PDF}. Upload it to the repository's docs folder "
                    "to show the article here.")
        else:
            data = pdf.read_bytes()
            st.download_button("Download the article (PDF)", data, file_name=ARTICLE_PDF,
                               mime="application/pdf")
            try:
                for i, png in enumerate(_article_pages(data), start=1):
                    st.image(png, caption=f"Page {i}")
            except Exception as exc:       # PyMuPDF missing etc.: the download still works
                st.warning(f"Could not show the pages inline ({exc}). Use the download button.")
