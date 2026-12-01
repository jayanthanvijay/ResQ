# ResQ 5-Minute Live Demo Script

## Preparation (Before Presenting)
Ensure AOI & model caches are ready and run the baseline demo once:
```bash
.venv/bin/python scripts/run_demo.py
.venv/bin/streamlit run app/streamlit_app.py
```

## 5-Minute Walkthrough
1. **0:00 – 0:45 | Problem & Command Banner**:
   - Open the Streamlit dashboard. Point out the amber **Decision support only — human approval required** banner and the red **SIMULATED GEOLOCATION (DEMO MODE)** banner (explaining that YOLO detections are real model inference while the drone coordinates are synthetic because no field UAV telemetry was uploaded).
   - Highlight the top KPI strip with provenance badges: flooded km² & %, flood-exposed buildings, *estimated people potentially exposed* range (never casualties), blocked road km, and potentially inaccessible hospitals/affected bridges.
2. **0:45 – 1:45 | Post-Mission Map & Annotated UAV Video (`Post-Mission Map & Overview`)**:
   - Toggle the pre-event baseline water mask vs post-event flood extent (`Darbhanga, Bihar 2024`).
   - Show priority-ranked zones (`Z1`..`Z8`), blocked road segments, hospitals, candidate/demo shelters, and depot-to-zone response routes.
   - Play the annotated H.264 UAV video beside the map; switch to `AI Analysis & Detections` to show ByteTrack IDs, CSV/GeoJSON downloads, and the people-vs-vehicle recall caveat.
3. **1:45 – 2:45 | Explainable Prioritisation (`Priority Ranking`)**:
   - Inspect the `P, D, C, U, A` score breakdown chart and 200-run rank stability scores.
   - Optionally adjust a weight slider and click **Apply Weights & Re-solve Plan** to demonstrate sub-second recomputation.
4. **2:45 – 3:45 | Resource Planning, Routes & Shortages (`Resources, Routes & Approvals`)**:
   - Show each recommended deployment with its plain-English `reasons[]`, non-flooded detour route distance/ETA, and shortage/underserved zone alerts.
5. **3:45 – 5:00 | What-If Simulation & Human Approval (`What-If Simulator` -> `Resources, Routes & Approvals`)**:
   - Open **What-If Simulator** and click **Scenario: Medical Team 1 unavailable**.
   - Walk through the diff: total plan value delta, reassigned units, changed route ETAs, and new medical coverage shortages.
   - Return to **Resources, Routes & Approvals**, enter an operator name, click **Approve** on top priority allocations and **Reject** on one unit to demonstrate persistent SQLite audit logging, then export the **HTML/PDF SitRep** and inspect the **Agent Trace** & **Georef Eval** tabs.
