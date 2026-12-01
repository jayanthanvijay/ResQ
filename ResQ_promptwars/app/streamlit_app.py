"""ResQ Command Dashboard (Streamlit + Folium)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from resq.alloc.approval import apply_approvals_to_allocations, record_approval
from resq.alloc.assign import build_resources_from_config, compute_what_if
from resq.config import load_config, resolve_path
from resq.orchestrator import rerun_planning_from_cache, run_assessment
from resq.schemas import AssessmentState, Resource

st.set_page_config(page_title="ResQ Disaster Decision Support", layout="wide", page_icon="🛟")

PROVENANCE_COLORS = {
    "model_inference": "#2563eb",
    "geometric_calc": "#0f766e",
    "external_dataset": "#475569",
    "simulated_demo": "#b91c1c",
}


def prov_badge(prov: str, extra: str = "") -> str:
    col = PROVENANCE_COLORS.get(prov, "#334155")
    txt = f"{prov}" + (f" | {extra}" if extra else "")
    return (
        f'<span style="background:{col};color:#fff;padding:2px 8px;border-radius:10px;'
        f'font-size:11px;font-weight:600;display:inline-block;">{txt}</span>'
    )


def load_latest_state(cfg: dict) -> tuple[AssessmentState | None, Path | None]:
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    latest_txt = runs_dir / "latest_run.txt"
    if latest_txt.exists():
        rdir = Path(latest_txt.read_text(encoding="utf-8").strip())
        sp = rdir / "state.json"
        if sp.exists():
            return AssessmentState.model_validate_json(sp.read_text(encoding="utf-8")), rdir
    if runs_dir.exists():
        cands = sorted([p for p in runs_dir.iterdir() if p.is_dir() and (p / "state.json").exists()], reverse=True)
        if cands:
            return AssessmentState.model_validate_json((cands[0] / "state.json").read_text(encoding="utf-8")), cands[0]
    return None, None


def build_operational_map(state: AssessmentState, show_pre_flood: bool = False) -> folium.Map:
    bbox = state.aoi_bbox or [85.85, 26.11, 85.94, 26.20]
    clat = (bbox[1] + bbox[3]) / 2.0
    clon = (bbox[0] + bbox[2]) / 2.0
    m = folium.Map(location=[clat, clon], zoom_start=13, tiles="OpenStreetMap")

    # AOI box
    folium.Rectangle(
        bounds=[[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
        color="#334155",
        weight=1.5,
        fill=False,
        tooltip=f"AOI: {state.aoi_name}",
    ).add_to(m)

    # Pre-event water vs Post-event flood layer
    fe = state.flood_extent
    if fe and show_pre_flood and fe.pre_polygon_gpkg_path and Path(fe.pre_polygon_gpkg_path).exists():
        pre_gdf = gpd.read_file(fe.pre_polygon_gpkg_path)
        if not pre_gdf.empty:
            fg_pre = folium.FeatureGroup(name="Pre-Event Surface Water")
            folium.GeoJson(
                pre_gdf.__geo_interface__,
                style_function=lambda _: {"color": "#0284c7", "fillColor": "#38bdf8", "weight": 1, "fillOpacity": 0.45},
            ).add_to(fg_pre)
            fg_pre.add_to(m)

    if fe and fe.polygon_gpkg_path and Path(fe.polygon_gpkg_path).exists():
        post_gdf = gpd.read_file(fe.polygon_gpkg_path)
        if not post_gdf.empty:
            fg_post = folium.FeatureGroup(name=f"Post-Event Flood ({fe.method_label})")
            folium.GeoJson(
                post_gdf.__geo_interface__,
                style_function=lambda _: {"color": "#1d4ed8", "fillColor": "#3b82f6", "weight": 1.2, "fillOpacity": 0.45},
            ).add_to(fg_post)
            fg_post.add_to(m)

    # Priority zones
    if state.zones:
        fg_z = folium.FeatureGroup(name="Priority Zones (Rank 1 = Red)")
        for z in state.zones:
            col = "#dc2626" if z.rank <= 2 else ("#ea580c" if z.rank <= 4 else "#ca8a04")
            folium.GeoJson(
                {"type": "Feature", "geometry": z.geometry_geojson, "properties": {"zone": z.zone_id}},
                style_function=lambda _, c=col: {"color": c, "fillColor": c, "weight": 2.2, "fillOpacity": 0.18},
                tooltip=(
                    f"<b>#{z.rank} {z.zone_id}</b> (S={z.priority_score:.3f})<br>"
                    f"Flood: {z.flooded_area_km2:.2f} km2 ({z.flooded_pct:.1f}%)<br>"
                    f"Exposed Pop: {z.population_exposed_low:,.0f}-{z.population_exposed_high:,.0f}<br>"
                    f"Exposed Bldgs: {z.exposed_buildings}/{z.total_buildings}"
                ),
            ).add_to(fg_z)
        fg_z.add_to(m)

    # UAV frame footprints & detections
    if state.frame_poses:
        fg_fp = folium.FeatureGroup(name="UAV Frame Footprints", show=False)
        for p in state.frame_poses:
            if p.footprint_geojson:
                folium.GeoJson(
                    {"type": "Feature", "geometry": p.footprint_geojson},
                    style_function=lambda _: {"color": "#9333ea", "weight": 1.2, "fillOpacity": 0.05},
                    tooltip=f"Frame {p.frame_idx} ({p.georef_status})",
                ).add_to(fg_fp)
        fg_fp.add_to(m)

    geo_dets = [d for d in state.detections if d.lat is not None and d.lon is not None]
    if geo_dets:
        fg_det = folium.FeatureGroup(name=f"UAV Detections ({len(geo_dets)})")
        for d in geo_dets[:300]:
            col = "#f97316" if d.normalized_class == "person" else "#16a34a"
            folium.CircleMarker(
                location=[d.lat, d.lon],
                radius=4,
                color=col,
                fill=True,
                fill_opacity=0.85,
                tooltip=f"{d.class_name} #{d.track_id} ({d.confidence:.2f}) [{d.coord_provenance}]",
            ).add_to(fg_det)
        fg_det.add_to(m)

    # Facilities & bridges
    if state.facilities:
        fg_fac = folium.FeatureGroup(name="Hospitals, Shelters & Bridges")
        for f in state.facilities[:200]:
            if f.facility_type == "hospital":
                icon_col = "red" if f.potentially_inaccessible else "green"
                icon_name = "plus-sign"
            elif f.facility_type == "shelter":
                icon_col = "orange" if f.potentially_inaccessible else "blue"
                icon_name = "home"
            else:
                if not f.affected_by_flood:
                    continue
                icon_col = "darkred"
                icon_name = "road"
            folium.Marker(
                location=[f.lat, f.lon],
                icon=folium.Icon(color=icon_col, icon=icon_name),
                tooltip=f"{f.facility_type.title()}: {f.name} — {f.status_note} [{f.provenance}]",
            ).add_to(fg_fac)
        fg_fac.add_to(m)

    # Recommended routes
    if state.allocations:
        fg_rt = folium.FeatureGroup(name="Recommended Response Routes")
        for a in state.allocations:
            if a.route and a.route.geometry_geojson and a.route.reachable:
                coords_latlon = [[c[1], c[0]] for c in a.route.geometry_geojson["coordinates"]]
                col = "#7c3aed" if a.route.used_fallback_detour else "#059669"
                folium.PolyLine(
                    locations=coords_latlon,
                    color=col,
                    weight=4,
                    opacity=0.85,
                    dash_array="6,4" if a.route.used_fallback_detour else None,
                    tooltip=f"{a.resource_name} -> {a.zone_id}: {a.route.distance_km:.2f} km, ETA {a.route.eta_min:.1f} min ({a.route.status})",
                ).add_to(fg_rt)
        fg_rt.add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


def main() -> None:
    cfg = load_config()
    inputs_dir = resolve_path(cfg["paths"]["inputs_dir"])
    inputs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    approval_db = runs_dir / "approvals.db"

    st.title("ResQ — Agentic Disaster Assessment & Response Decision Support")
    st.warning("DECISION SUPPORT ONLY — Human approval is required before any deployment.")

    if "state" not in st.session_state or st.session_state["state"] is None:
        loaded_state, loaded_dir = load_latest_state(cfg)
        st.session_state["state"] = loaded_state
        st.session_state["run_dir"] = loaded_dir

    with st.sidebar:
        st.header("Mission Control")
        st.caption(f"AOI: **{cfg['aoi']['name']}**")
        st.caption(f"Event date: `{cfg['aoi']['event_date']}`")

        st.subheader("Upload Optional Field Inputs")
        up_vid = st.file_uploader("UAV Video (.mp4)", type=["mp4", "mov", "avi"])
        up_tel = st.file_uploader("Telemetry (.csv or .srt)", type=["csv", "srt"])
        up_cam = st.file_uploader("Camera Intrinsics (camera.yaml)", type=["yaml", "yml"])
        if up_vid is not None:
            (inputs_dir / "video.mp4").write_bytes(up_vid.getvalue())
            st.success("Saved inputs/video.mp4")
        if up_tel is not None:
            fname = "telemetry.csv" if up_tel.name.lower().endswith(".csv") else "telemetry.srt"
            (inputs_dir / fname).write_bytes(up_tel.getvalue())
            st.success(f"Saved inputs/{fname}")
        if up_cam is not None:
            (inputs_dir / "camera.yaml").write_bytes(up_cam.getvalue())
            st.success("Saved inputs/camera.yaml")

        force_classical = st.checkbox("Force classical NDWI flood mask", value=False)
        if st.button("Run assessment", type="primary", use_container_width=True):
            with st.spinner("Running 6-agent ResQ pipeline (YOLO + ByteTrack + GIS + Routing + Allocation)..."):
                st_state, _ = run_assessment(force_classical_flood=force_classical)
                st.session_state["state"] = st_state
                st.session_state["run_dir"] = runs_dir / st_state.run_id
                st.session_state.pop("whatif_diff", None)
                st.rerun()

        if st.button("Clear uploaded inputs (reset to Demo)", use_container_width=True):
            for fn in ["video.mp4", "telemetry.csv", "telemetry.srt", "camera.yaml"]:
                fp = inputs_dir / fn
                if fp.exists():
                    fp.unlink()
            st.info("Cleared inputs/. Click 'Run assessment' to re-run DEMO MODE.")

    state: AssessmentState | None = st.session_state.get("state")
    run_dir: Path | None = st.session_state.get("run_dir")

    if state is None or run_dir is None:
        st.info("No assessment run loaded yet. Click **Run assessment** in the sidebar to run the full end-to-end demo.")
        return

    # Refresh approvals from SQLite
    state.allocations = apply_approvals_to_allocations(approval_db, state.run_id, state.allocations)

    if state.georef_mode_label == "simulated_demo":
        st.error(
            "SIMULATED GEOLOCATION (DEMO MODE) — No real UAV telemetry provided. "
            "Detections are real YOLO inferences, while drone flight coordinates are synthetic (`simulated_demo`)."
        )
    elif state.georef_mode_label == "unavailable":
        st.error("GEOREFERENCING UNAVAILABLE — Missing telemetry; detections are pixel-only.")

    # Top KPI Strip
    imp = state.impact_summary
    fe = state.flood_extent
    rain = state.rainfall
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Flooded Area", f"{fe.flooded_area_km2 if fe else 0:.2f} km2", f"{fe.flooded_pct if fe else 0:.1f}% of AOI")
        st.markdown(prov_badge(fe.provenance if fe else "geometric_calc", fe.method_label if fe else ""), unsafe_allow_html=True)
    with c2:
        st.metric(
            "Exposed Buildings",
            f"{imp.exposed_buildings_count if imp else 0:,} / {imp.total_buildings if imp else 0:,}",
            f"{imp.exposed_buildings_pct if imp else 0:.1f}%",
        )
        st.markdown(prov_badge("geometric_calc"), unsafe_allow_html=True)
    with c3:
        st.metric(
            "Est. People Potentially Exposed",
            f"{imp.population_exposed_low if imp else 0:,.0f} - {imp.population_exposed_high if imp else 0:,.0f}",
            f"of {imp.population_total if imp else 0:,.0f} AOI pop",
        )
        st.markdown(prov_badge("external_dataset", "WorldPop 100m"), unsafe_allow_html=True)
    with c4:
        st.metric(
            "Blocked Roads",
            f"{imp.blocked_road_km if imp else 0:.2f} km",
            f"of {imp.total_road_km if imp else 0:.1f} km total",
        )
        st.markdown(prov_badge("geometric_calc", "OSM Graph"), unsafe_allow_html=True)
    with c5:
        st.metric(
            "Hospitals / Bridges Flagged",
            f"{imp.hospitals_potentially_inaccessible if imp else 0}/{imp.hospitals_total if imp else 0} hosp",
            f"{imp.bridges_potentially_affected if imp else 0}/{imp.bridges_total if imp else 0} bridges",
        )
        st.markdown(prov_badge("geometric_calc", f"Conf: {state.overall_confidence}"), unsafe_allow_html=True)

    tabs = st.tabs(
        [
            "Post-Mission Map & Overview",
            "AI Analysis & Detections",
            "Priority Ranking",
            "Resources, Routes & Approvals",
            "What-If Simulator",
            "Verification, Trace & Report",
            "Georef Eval & Checkpoints",
        ]
    )

    with tabs[0]:
        col_map, col_vid = st.columns([3, 2])
        with col_map:
            show_pre = st.checkbox("Overlay pre-event baseline water mask (before/after comparison)", value=True)
            fmap = build_operational_map(state, show_pre_flood=show_pre)
            st_folium(fmap, height=520, use_container_width=True, returned_objects=[])
        with col_vid:
            st.subheader("Annotated UAV Video")
            if state.annotated_video_path and Path(state.annotated_video_path).exists():
                st.video(state.annotated_video_path)
            else:
                st.info("No annotated video available.")
            if rain:
                st.subheader("Rainfall Context")
                st.write(
                    f"- **Prev 24 h**: {rain.prev_24h_mm:.1f} mm | **Prev 72 h**: {rain.prev_72h_mm:.1f} mm | "
                    f"**Next 72 h forecast**: {rain.next_72h_forecast_mm:.1f} mm"
                )
                st.caption(f"{rain.attribution} — Model grid is coarse relative to 500 m zones (not gauge data).")
            if imp and imp.affected_road_km_by_class:
                st.subheader("Blocked Road Length by Class (km)")
                st.dataframe(
                    pd.DataFrame(
                        [{"road_class": k, "blocked_km": v} for k, v in sorted(imp.affected_road_km_by_class.items(), key=lambda x: -x[1])]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

    with tabs[1]:
        st.subheader(f"UAV Detection & ByteTrack Results ({state.uav_detector_used}, {state.uav_fps_measured or 0.0:.2f} FPS)")
        st.caption("Caveat: aerial pedestrian/people recall is low at high altitude; vehicle detections are more reliable.")
        if state.detections:
            df_det = pd.DataFrame(
                [
                    {
                        "id": d.detection_id,
                        "frame": d.frame_idx,
                        "time_s": d.timestamp_s,
                        "class": d.class_name,
                        "type": d.normalized_class,
                        "conf": d.confidence,
                        "track_id": d.track_id,
                        "lat": d.lat,
                        "lon": d.lon,
                        "georef": d.georef_status,
                        "provenance": d.provenance,
                    }
                    for d in state.detections
                ]
            )
            st.dataframe(df_det, use_container_width=True, height=340)
            dl1, dl2 = st.columns(2)
            with dl1:
                if state.detections_geojson_path and Path(state.detections_geojson_path).exists():
                    st.download_button(
                        "Download detections.geojson",
                        Path(state.detections_geojson_path).read_bytes(),
                        file_name="detections.geojson",
                        mime="application/geo+json",
                    )
            with dl2:
                if state.detections_csv_path and Path(state.detections_csv_path).exists():
                    st.download_button(
                        "Download detections.csv",
                        Path(state.detections_csv_path).read_bytes(),
                        file_name="detections.csv",
                        mime="text/csv",
                    )
        else:
            st.info("No detections recorded.")

        st.subheader("Before / After Satellite Comparison")
        if fe:
            c_pre, c_post, c_gr = st.columns(3)
            c_pre.metric("Pre-event Water", f"{fe.pre_water_km2:.2f} km2", fe.pre_date or "N/A")
            c_post.metric("Post-event Flood", f"{fe.flooded_area_km2:.2f} km2", fe.post_date or "N/A")
            c_gr.metric("Water Expansion", f"{fe.flood_growth_pct:+.1f}%", f"Cloud={fe.cloud_cover_pct or 0:.1f}%")

    with tabs[2]:
        st.subheader("Priority Zone Ranking & Weight Controls")
        with st.expander("Adjust Priority Weights (P, D, C, U, A) & Re-rank", expanded=False):
            wc1, wc2, wc3, wc4, wc5 = st.columns(5)
            wP = wc1.slider("Exposure (P)", 0.0, 1.0, 0.30, 0.05)
            wD = wc2.slider("Damage (D)", 0.0, 1.0, 0.25, 0.05)
            wC = wc3.slider("Critical Infra (C)", 0.0, 1.0, 0.20, 0.05)
            wU = wc4.slider("Urgency (U)", 0.0, 1.0, 0.15, 0.05)
            wA = wc5.slider("Access Diff. (A)", 0.0, 1.0, 0.10, 0.05)
            if st.button("Apply Weights & Re-solve Plan"):
                new_state = rerun_planning_from_cache(
                    state,
                    run_dir,
                    cfg,
                    weights_override={"P": wP, "D": wD, "C": wC, "U": wU, "A": wA},
                )
                st.session_state["state"] = new_state
                st.rerun()

        if state.zones:
            df_z = pd.DataFrame(
                [
                    {
                        "Rank": z.rank,
                        "Zone": z.zone_id,
                        "Score S": z.priority_score,
                        "Flood km2": z.flooded_area_km2,
                        "Flood %": z.flooded_pct,
                        "Exposed Bldgs": f"{z.exposed_buildings}/{z.total_buildings}",
                        "Pop Exposed Range": f"{z.population_exposed_low:,.0f}-{z.population_exposed_high:,.0f}",
                        "Blocked Road km": z.blocked_road_km,
                        "P": z.feature_P,
                        "D": z.feature_D,
                        "C": z.feature_C,
                        "U": z.feature_U,
                        "A": z.feature_A,
                        "Top-3 Stability": z.rank_top3_stability,
                    }
                    for z in state.zones
                ]
            )
            st.dataframe(df_z, hide_index=True, use_container_width=True)
            bd = pd.DataFrame(
                [{"Zone": z.zone_id, **z.score_breakdown} for z in state.zones]
            ).set_index("Zone")
            st.bar_chart(bd)

    with tabs[3]:
        st.subheader("Resource Inventory (simulated_demo / DEMO ASSUMPTION)")
        res_df = pd.DataFrame([r.model_dump() for r in state.resources])
        edited_df = st.data_editor(
            res_df[["resource_id", "name", "resource_type", "depot_id", "capacity", "available"]],
            disabled=["resource_id", "name", "resource_type", "depot_id"],
            hide_index=True,
            use_container_width=True,
            key="res_editor",
        )
        if st.button("Recompute Allocations with Edited Inventory"):
            updated_res = [
                Resource(
                    resource_id=row["resource_id"],
                    name=row["name"],
                    resource_type=row["resource_type"],
                    depot_id=row["depot_id"],
                    capacity=float(row["capacity"]),
                    available=bool(row["available"]),
                    provenance="simulated_demo",
                )
                for _, row in edited_df.iterrows()
            ]
            new_state = rerun_planning_from_cache(state, run_dir, cfg, resources_override=updated_res)
            st.session_state["state"] = new_state
            st.rerun()

        st.subheader("Recommended Allocations, Routes & Human Approval")
        op_name = st.text_input("Operator / Approver Name", value="Duty Officer")
        for a in state.allocations:
            with st.container(border=True):
                ac1, ac2, ac3 = st.columns([3, 1, 1])
                with ac1:
                    rtxt = (
                        f"{a.route.distance_km:.2f} km | ETA {a.route.eta_min:.1f} min | `{a.route.status}`"
                        if a.route
                        else "No route"
                    )
                    st.markdown(
                        f"**{a.resource_name}** (`{a.resource_type}`) -> **{a.zone_id}** "
                        f"| Value=`{a.value:.3f}` | Status=**{a.status}**"
                        + (f" by *{a.approver}*" if a.approver else "")
                    )
                    st.caption(f"Route: {rtxt}")
                    for rsn in a.reasons:
                        st.write(f"- {rsn}")
                with ac2:
                    if st.button("Approve", key=f"app_{a.allocation_id}", use_container_width=True):
                        record_approval(approval_db, state.run_id, a.allocation_id, "APPROVED", op_name)
                        st.rerun()
                with ac3:
                    if st.button("Reject", key=f"rej_{a.allocation_id}", use_container_width=True):
                        record_approval(approval_db, state.run_id, a.allocation_id, "REJECTED", op_name)
                        st.rerun()

        if state.routes_geojson_path and Path(state.routes_geojson_path).exists():
            st.download_button(
                "Download routes.geojson",
                Path(state.routes_geojson_path).read_bytes(),
                file_name="routes.geojson",
                mime="application/geo+json",
            )

        st.subheader("Shortage & Underserved Priority Zone Alerts")
        if state.shortages:
            st.dataframe(
                pd.DataFrame([s.model_dump() for s in state.shortages]),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.success("No resource shortages detected under configured capacities.")

    with tabs[4]:
        st.subheader("What-If Deployment Simulator")
        st.caption("Tests resource outages against cached S1-S4 spatial data in <1 second and displays plan diffs.")
        import pickle

        cache_pkl = run_dir / "cache_artifacts" / "graphs.pkl"
        if not cache_pkl.exists():
            st.warning("Cached graph artifact not found; run assessment first.")
        else:
            c_btn, c_sel = st.columns([1, 2])
            run_med1 = c_btn.button("Scenario: Medical Team 1 unavailable", type="primary")
            disabled_ids = c_sel.multiselect(
                "Or toggle any unavailable resources:",
                options=[r.resource_id for r in state.resources],
                default=["medical_1"] if run_med1 else [],
            )
            if run_med1 or st.button("Simulate Custom What-If"):
                target_disabled = {"medical_1"} if run_med1 else set(disabled_ids)
                scen_res = [
                    r.model_copy(update={"available": (r.resource_id not in target_disabled)})
                    for r in state.resources
                ]
                with cache_pkl.open("rb") as f:
                    gcache = pickle.load(f)
                scen_allocs, scen_short, _, diff = compute_what_if(
                    state.zones, state.allocations, scen_res, cfg, gcache["G_full"], gcache["G_passable"]
                )
                st.session_state["whatif_diff"] = (diff, scen_allocs, sorted(target_disabled))

            if "whatif_diff" in st.session_state:
                diff, scen_allocs, dis_list = st.session_state["whatif_diff"]
                st.markdown(f"**Simulated Outage:** `{', '.join(dis_list) or 'None'}`")
                m1, m2, m3 = st.columns(3)
                m1.metric("Baseline Value", f"{diff.baseline_total_value:.3f}")
                m2.metric("Scenario Value", f"{diff.scenario_total_value:.3f}", f"{diff.value_delta:+.3f}")
                m3.metric("Changed Assignments", len(diff.changed_assignments))
                st.write("**Summary:**", " | ".join(diff.summary_lines))
                if diff.changed_assignments:
                    st.write("**Assignment & Route Diff**")
                    st.dataframe(pd.DataFrame(diff.changed_assignments), hide_index=True, use_container_width=True)
                    st.dataframe(pd.DataFrame(diff.changed_routes), hide_index=True, use_container_width=True)
                if diff.new_shortages:
                    st.write("**Scenario Shortages**")
                    st.dataframe(pd.DataFrame([s.model_dump() for s in diff.new_shortages]), hide_index=True, use_container_width=True)

    with tabs[5]:
        st.subheader("Confidence & Rule-Based Verification")
        st.dataframe(
            pd.DataFrame([v.model_dump() for v in state.verification_findings]),
            hide_index=True,
            use_container_width=True,
        )
        st.subheader("Agent Trace (Typed Inter-Agent Messages)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": m.message_id,
                        "sender": m.sender,
                        "recipient": m.recipient,
                        "type": m.msg_type,
                        "reason": m.reason,
                        "timestamp": m.timestamp,
                    }
                    for m in state.messages
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.subheader("Download Situation Report (SitRep)")
        r1, r2 = st.columns(2)
        if state.report_html_path and Path(state.report_html_path).exists():
            r1.download_button(
                "Download HTML Report",
                Path(state.report_html_path).read_bytes(),
                file_name=f"ResQ_SitRep_{state.run_id}.html",
                mime="text/html",
            )
        if state.report_pdf_path and Path(state.report_pdf_path).exists():
            r2.download_button(
                "Download PDF Report",
                Path(state.report_pdf_path).read_bytes(),
                file_name=f"ResQ_SitRep_{state.run_id}.pdf",
                mime="application/pdf",
            )

    with tabs[6]:
        st.subheader("Georeferencing Accuracy Evaluation")
        for g in state.georef_eval:
            st.markdown(f"**{g.mode.upper()}**: `{g.label}` " + prov_badge(g.provenance), unsafe_allow_html=True)
            gc1, gc2, gc3, gc4, gc5 = st.columns(5)
            gc1.metric("N points", g.n_points)
            gc2.metric("Mean Error", f"{g.mean_error_m:.2f} m", f"Target <= {g.target_m} m")
            gc3.metric("Median", f"{g.median_error_m:.2f} m")
            gc4.metric("RMSE", f"{g.rmse_m:.2f} m")
            gc5.metric("Max Error", f"{g.max_error_m:.2f} m")
            if g.breakdown:
                st.dataframe(pd.DataFrame(g.breakdown), hide_index=True, use_container_width=True)

        st.subheader("Interactive Checkpoint Collector (Export inputs/checkpoints.csv)")
        st.caption("Click a known ground feature on the map, enter its UAV frame & pixel coordinates, and save to inputs/checkpoints.csv.")
        if "ckpts" not in st.session_state:
            st.session_state["ckpts"] = []
        bbox = state.aoi_bbox or [85.85, 26.11, 85.94, 26.20]
        cm = folium.Map(location=[(bbox[1] + bbox[3]) / 2.0, (bbox[0] + bbox[2]) / 2.0], zoom_start=14)
        click_out = st_folium(cm, height=320, use_container_width=True, key="ckpt_map")
        last_clicked = (click_out or {}).get("last_clicked") or {}
        lat_val = float(last_clicked.get("lat", (bbox[1] + bbox[3]) / 2.0))
        lon_val = float(last_clicked.get("lng", (bbox[0] + bbox[2]) / 2.0))
        ck1, ck2, ck3, ck4, ck5 = st.columns(5)
        ck_id = ck1.text_input("ID", value=f"cp_{len(st.session_state['ckpts']) + 1}")
        ck_fr = ck2.number_input("Frame", min_value=0, value=0, step=1)
        ck_u = ck3.number_input("Pixel U", min_value=0.0, value=640.0)
        ck_v = ck4.number_input("Pixel V", min_value=0.0, value=360.0)
        ck5.write(f"Clicked: `{lat_val:.6f}, {lon_val:.6f}`")
        if st.button("Add Checkpoint"):
            st.session_state["ckpts"].append(
                {"id": ck_id, "frame": int(ck_fr), "pixel_u": ck_u, "pixel_v": ck_v, "true_lat": lat_val, "true_lon": lon_val}
            )
        if st.session_state["ckpts"]:
            df_ck = pd.DataFrame(st.session_state["ckpts"])
            st.dataframe(df_ck, hide_index=True, use_container_width=True)
            csv_bytes = df_ck.to_csv(index=False).encode("utf-8")
            b1, b2 = st.columns(2)
            b1.download_button("Download checkpoints.csv", csv_bytes, file_name="checkpoints.csv", mime="text/csv")
            if b2.button("Save to inputs/checkpoints.csv"):
                (inputs_dir / "checkpoints.csv").write_bytes(csv_bytes)
                st.success("Saved inputs/checkpoints.csv — re-run assessment to compute real error vs 10 m target.")


if __name__ == "__main__":
    main()
