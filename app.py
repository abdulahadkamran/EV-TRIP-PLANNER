"""BYD Atto 2 / Atto 3 motorway energy analysis. Run: streamlit run app.py"""
from itertools import product
from pathlib import Path
from base64 import b64encode
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit import config as st_config
import streamlit.components.v1 as components

G, RHO, ETA = 9.81, 1.2, 0.95
px.defaults.color_discrete_sequence = ["#00704a", "#1f6feb", "#e07a00"]
# 3D models by Ddiaz Design on Sketchfab, licensed CC BY-NC-SA:
# https://sketchfab.com/3d-models/2024-byd-atto-2-2e04b67017ed49e982a1f0737eb7f0ae
# https://sketchfab.com/3d-models/2024-byd-atto-3-f7ef899186d445d48e4781ddfc84fddc
MODELS_3D = {"BYD Atto 2": "2e04b67017ed49e982a1f0737eb7f0ae",
             "BYD Atto 3": "f7ef899186d445d48e4781ddfc84fddc"}
MODES = {"Eco": 60, "Normal": 80, "Sport": 100}
DEFAULTS = dict(model="BYD Atto 2", mode="Normal", distance=200.0, load=150.0, max_time=3.0,
                limit=120, soc=90, wind=-3.0, soc_min=10, heating=False)

# Force the light theme, whatever the computer or run command uses
LIGHT = {"base": "light", "primaryColor": "#00704a", "backgroundColor": "#f4f6f8",
         "secondaryBackgroundColor": "#ffffff", "textColor": "#14212b"}
if st_config.get_option("theme.base") != "light":
    for key, value in LIGHT.items():
        st_config.set_option("theme." + key, value)
    st.rerun()

st.set_page_config(page_title="BYD motorway energy planner", layout="wide")
cars = pd.read_csv(Path(__file__).with_name("vehicles.csv")).set_index("model")


def calc(model, speed, wind, load, soc, distance, heating, soc_min, max_time, limit, **_):
    """Equations 1-11 of the assignment for one constant-speed trip."""
    c = cars.loc[model]
    v = speed / 3.6
    rolling = c.rolling_coeff * (c.curb_mass_kg + load) * G
    air = v - wind                      # tailwind positive, headwind negative
    aero = 0.5 * RHO * c.cd * c.frontal_area_m2 * air * abs(air)
    power = (rolling + aero) * v / ETA + (1000 if heating else 210)
    time = distance / speed
    energy = power * time / 1000
    e100 = energy / distance * 100
    final = soc - energy / c.battery_kwh * 100
    failed = []
    if final < soc_min: failed.append("arrival SOC too low")
    if time > max_time: failed.append("journey too long")
    if speed > limit: failed.append("above speed limit")
    return {"Rolling (N)": rolling, "Aero (N)": aero, "Power (kW)": power / 1000,
            "kWh/100 km": e100, "Trip energy (kWh)": energy,
            "Range (km)": c.battery_kwh * soc / 100 / e100 * 100,
            "Usable range (km)": c.battery_kwh * max(soc - soc_min, 0) / 100 / e100 * 100,
            "Time (h)": time, "Arrival SOC (%)": final,
            "Feasible": not failed, "Reason": ", ".join(failed) or "meets all constraints"}


def reset():
    st.session_state.update(DEFAULTS)
    st.session_state.pop("run", None)


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

# Section A: inputs
with st.sidebar:
    st.header("A. Vehicle and operating inputs")
    model = st.selectbox("Manufacturer and model", cars.index, key="model")
    st.radio("Driving mode", list(MODES), key="mode", format_func=lambda m: f"{m} ({MODES[m]} km/h)")
    st.number_input("Journey distance (km)", 1.0, 1000.0, step=10.0, key="distance")
    load = st.number_input("Passenger and luggage mass (kg)", 0.0, 500.0, step=25.0, key="load")
    st.number_input("Maximum journey time (hours)", 0.1, 24.0, step=0.25, key="max_time")
    st.number_input("Permitted speed (km/h)", 40, 160, step=10, key="limit")
    st.slider("Initial battery SOC (%)", 5, 100, key="soc")
    st.slider("Wind speed (m/s), negative = headwind", -15.0, 15.0, step=0.5, key="wind")
    st.slider("Minimum arrival SOC (%)", 0, 50, key="soc_min")
    st.checkbox("Heating on (auxiliary 1000 W instead of 210 W)", key="heating")
    car = cars.loc[model]
    st.subheader("Selected vehicle")
    st.table(pd.DataFrame({"Value": [f"{car.battery_kwh} kWh", f"{car.curb_mass_kg:.0f} kg",
                                     f"{car.curb_mass_kg + load:.0f} kg", f"{car.cd}",
                                     f"{car.frontal_area_m2} m²"]},
                          index=["Battery capacity", "Kerb mass", "Total mass",
                                 "Drag coefficient", "Frontal area"]))
    left, right = st.columns(2)
    if left.button("Calculate", type="primary"):
        st.session_state.run = {k: st.session_state[k] for k in DEFAULTS}
    right.button("Reset", on_click=reset)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;600;700&display=swap');
.stApp{background:#f4f6f8;color:#14212b}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,[data-testid="stMetricValue"]{font-family:Barlow,sans-serif}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #dde3e8}
[data-testid="stMetric"]{background:#fff;border:1px solid #dde3e8;border-top:4px solid #00704a;border-radius:8px;padding:12px 16px}
.sign{background:#00704a;border:3px solid #fff;outline:3px solid #00704a;border-radius:12px;padding:14px 24px;margin:6px 0 18px}
.sign h1,.sign p{color:#fff!important;margin:0;padding:0}
iframe{border-radius:12px}
.bar{position:relative;height:24px;background:#e3e8ec;border-radius:6px;overflow:hidden;margin-bottom:18px}
.bar i{position:absolute;top:0;bottom:0;left:0}
.bar u{position:absolute;top:0;bottom:0;width:3px;background:#c62828}
.uni{display:flex;align-items:center;justify-content:space-between;gap:16px;background:#fff;border:1px solid #dde3e8;border-radius:12px;padding:14px 20px;margin-bottom:14px;text-align:center}
.uni img{width:clamp(56px,10vw,115px);height:auto}
.uni h2{font-size:1.45rem;margin:0;padding:0}
.uni p{margin:6px 0 0}
</style>""", unsafe_allow_html=True)
def logo(name):
    path = Path(__file__).with_name(name)
    if not path.exists():
        return f"<small>Add {name} to the app folder</small>"
    return f'<img src="data:image/png;base64,{b64encode(path.read_bytes()).decode()}" alt="{name}">'


st.markdown(f'<div class="uni">{logo("uet_logo.png")}<div>'
            '<h2>University of Engineering and Technology, Lahore</h2>'
            '<p>Automotive Engineering Centre</p>'
            '<p><b>Abdul Ahad Kamran</b>, 2025-AU-25<br><b>Muhammad Bilal Rizwan</b>, 2025-AU-33</p>'
            f'</div>{logo("aec_logo.png")}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sign"><h1>Motorway energy planner</h1><p>{model}</p></div>', unsafe_allow_html=True)

uid = MODELS_3D[model]
glb = Path(__file__).with_name("atto2.glb" if model == "BYD Atto 2" else "atto3.glb")
if glb.exists():  # own viewer: no label over the car
    view = ('<script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>'
            f'<model-viewer src="data:model/gltf-binary;base64,{b64encode(glb.read_bytes()).decode()}" '
            'camera-controls auto-rotate shadow-intensity="1" environment-image="neutral" '
            'style="width:100%;height:440px;background:#fff;border-radius:12px"></model-viewer>')
    if hasattr(st, "iframe"):
        st.iframe(view, height=460)
    else:
        components.html(view, height=460)
else:  # online Sketchfab viewer until the .glb files are added
    url = f"https://sketchfab.com/models/{uid}/embed?autostart=1&autospin=0.2"
    if hasattr(st, "iframe"):
        st.iframe(url, height=460)
    else:
        components.iframe(url, height=460)
if "run" not in st.session_state:
    st.info("Set your trip in the sidebar, then press Calculate.")
    st.stop()

p = st.session_state.run
r = calc(speed=MODES[p["mode"]], **p)
modes = {m: calc(speed=s, **p) for m, s in MODES.items()}

end = max(r["Arrival SOC (%)"], 0)
colour = "#00704a" if r["Arrival SOC (%)"] >= p["soc_min"] else "#c62828"
st.markdown(f'<p><b>{p["model"]}, {p["mode"]} mode, {p["distance"]:.0f} km:</b> battery starts at {p["soc"]} % '
            f'and arrives at {end:.1f} %. The red line is your {p["soc_min"]} % minimum.</p>'
            f'<div class="bar"><i style="width:{p["soc"]}%;background:#b9dccd"></i>'
            f'<i style="width:{end}%;background:{colour}"></i><u style="left:{p["soc_min"]}%"></u></div>',
            unsafe_allow_html=True)
tabs = st.tabs(["Results", "Graphs", "Recommendation and scenarios"])
with tabs[0]:
    st.header("B. Energy calculation results")
    st.caption(f"{p['model']}, {p['mode']} mode, {p['distance']:.0f} km. Results update when you press Calculate.")
    if r["Feasible"]:
        st.success("Feasible: journey-time, speed and minimum-SOC constraints are satisfied.")
    else:
        st.error(f"Not Feasible: {r['Reason']}.")
    if r["Arrival SOC (%)"] < 0:
        st.warning(f"Insufficient charge: the battery runs out after about {r['Range (km)']:.0f} km.")
    soc_text = "Insufficient" if r["Arrival SOC (%)"] < 0 else f"{r['Arrival SOC (%)']:.1f} %"
    shown = [(k, f"{r[k]:.1f}") for k in ["Rolling (N)", "Aero (N)", "Power (kW)", "kWh/100 km",
             "Trip energy (kWh)", "Range (km)", "Usable range (km)"]]
    shown += [("Time (h)", f"{r['Time (h)']:.2f}"), ("Remaining SOC", soc_text)]
    for i, (label, value) in enumerate(shown):
        if i % 3 == 0:
            cols = st.columns(3)
        cols[i % 3].metric(label, value)

with tabs[1]:
    st.header("C. Interactive visualizations")
    sweep = pd.DataFrame([{"Vehicle": m, "Speed (km/h)": s, **calc(speed=s, **{**p, "model": m})}
                          for m in cars.index for s in range(30, 141, 5)])
    for column, title in [("kWh/100 km", "Energy consumption vs speed"), ("Range (km)", "Driving range vs speed")]:
        fig = px.line(sweep, x="Speed (km/h)", y=column, color="Vehicle", title=title)
        for m, s in MODES.items():
            fig.add_vline(x=s, line_dash="dot", annotation_text=m)
        st.plotly_chart(fig)

    distance = np.linspace(0, p["distance"], 100)
    trace = pd.DataFrame([{"Distance (km)": d, "Mode": m,
                           "SOC (%)": max(p["soc"] - x["kWh/100 km"] * d / cars.loc[p["model"]].battery_kwh, 0)}
                          for m, x in modes.items() for d in distance])
    fig = px.line(trace, x="Distance (km)", y="SOC (%)", color="Mode", title=f"Battery SOC vs distance, {p['model']}")
    fig.add_hline(y=p["soc_min"], line_dash="dash", line_color="red", annotation_text="Minimum arrival SOC")
    st.plotly_chart(fig)

    both = pd.DataFrame([{"Vehicle": v, "Mode": m, **calc(speed=s, **{**p, "model": v})}
                         for v in cars.index for m, s in MODES.items()])
    long = both.melt(["Vehicle", "Mode"], ["Trip energy (kWh)", "Time (h)", "Arrival SOC (%)"])
    fig = px.bar(long, x="Vehicle", y="value", color="Mode", barmode="group", facet_col="variable",
                 facet_col_spacing=0.08, title="Driving mode comparison (negative SOC means the trip cannot be completed)")
    fig.update_yaxes(matches=None, showticklabels=True, title="")
    st.plotly_chart(fig)

    selected = both[both["Mode"] == p["mode"]]
    st.subheader(f"Vehicle comparison in {p['mode']} mode")
    for col, y in zip(st.columns(2), ["kWh/100 km", "Range (km)"]):
        col.plotly_chart(px.bar(selected, x="Vehicle", y=y, color="Vehicle", title=y))

with tabs[2]:
    st.header("D. Engineering recommendation")
    st.dataframe(both[both["Vehicle"] == p["model"]].round(2), hide_index=True)
    good = {m: x for m, x in modes.items() if x["Feasible"]}
    if good:
        best = min(good, key=lambda m: good[m]["kWh/100 km"])
        b = good[best]
        st.success(f"Recommended: {best} mode ({MODES[best]} km/h). It has the lowest energy use among feasible modes: "
                   f"{b['Trip energy (kWh)']:.1f} kWh, {b['Time (h)']:.2f} h, arrival SOC {b['Arrival SOC (%)']:.1f} %.")
    else:
        st.error("No driving mode satisfies all constraints.")
        for m, x in modes.items():
            need = p["soc"] + p["soc_min"] - x["Arrival SOC (%)"]
            advice = f"needs at least {need:.1f} % initial SOC" if need <= 100 else "needs a charging stop"
            if x["Arrival SOC (%)"] >= p["soc_min"]:
                advice = "battery charge is sufficient"
            st.write(f"{m}: {x['Reason']}; {advice}.")
    for m, x in modes.items():
        if good and not x["Feasible"]:
            st.write(f"{m} is rejected: {x['Reason']}.")

    options = [(s, calc(speed=s, **p)) for s in range(30, p["limit"] + 1)]
    options = [(s, x) for s, x in options if x["Feasible"]]
    if options:
        s, x = min(options, key=lambda o: o[1]["kWh/100 km"])
        st.info(f"Optimum constant speed (not limited to the three modes): {s} km/h, "
                f"{x['Trip energy (kWh)']:.1f} kWh, {x['Time (h)']:.2f} h, arrival SOC {x['Arrival SOC (%)']:.1f} %.")

    st.subheader("Mandatory scenario analysis")
    head = -abs(p["wind"]) or -3.0
    socs = [p["soc"], 60 if p["soc"] != 60 else 90]
    rows = []
    for v, m, w, (people, kg), soc in product(cars.index, MODES, [0.0, head], [(2, 150), (3, 225), (4, 300)], socs):
        x = calc(speed=MODES[m], **{**p, "model": v, "wind": w, "load": kg, "soc": soc})
        rows.append({"Vehicle": v, "Mode": m, "Wind (m/s)": w, "Passengers": people, "Load (kg)": kg,
                     "Initial SOC (%)": soc, **x})
    table = pd.DataFrame(rows).round(2)
    sub = table[(table["Passengers"] == 2) & (table["Initial SOC (%)"] == p["soc"])].astype({"Wind (m/s)": str})
    fig = px.bar(sub, x="Mode", y="kWh/100 km", color="Wind (m/s)", facet_col="Vehicle",
                 barmode="group", title="No wind vs headwind (2 passengers)")
    st.plotly_chart(fig)
    if st.checkbox("Show only feasible scenarios"):
        table = table[table["Feasible"]]
    st.dataframe(table, hide_index=True)
    st.download_button("Download scenarios (CSV)", table.to_csv(index=False), "scenarios.csv", "text/csv")
