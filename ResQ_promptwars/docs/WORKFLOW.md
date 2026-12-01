# ResQ End-to-End Runtime Workflow

One command (`python scripts/run_demo.py`) and one dashboard button (`Run assessment`) invoke `resq.orchestrator.run_assessment`, which runs the deterministic 6-agent pipeline below and saves state under `runs/<run_id>/`.

```mermaid
flowchart LR
    INIT["INIT (config + inputs/ or DEMO MODE)"] --> S1["S1 Ingest (S2, WorldPop, Open-Meteo, OSM, Video)"]
    S1 --> S2["S2 ImageInterpretation (YOLO + ByteTrack + Georef + FloodSource)"]
    S2 --> V2{"V2 Gate (cloud/mask check)"}
    V2 -- "cloud > max (max 1 retry)" --> S2
    V2 --> S4["S4 SpatialReasoning (roads, facilities, bridges, WorldPop range, rainfall)"]
    S4 --> S3["S3 DamageAnalysis (geometric building exposure)"]
    S3 --> S5["S5 Prioritisation (500m cells -> 6-10 zones, S score)"]
    S5 --> S6["S6 ResponsePlanning (detour routes + linear_sum_assignment + shortages)"]
    S6 --> S7["S7 Verification (sanity checks + 200-run rank stability)"]
    S7 --> S8["S8 Dashboard / Report / SQLite Approvals"]
    S8 -- "What-if / Weight Edit (cached S1-S4)" --> S5
    INIT --> S9["S9 Eval Georef (Monte Carlo sim + optional checkpoints.csv)"]
```

## Stage Mapping to Code
- **INIT & Orchestration**: [`src/resq/orchestrator.py`](../src/resq/orchestrator.py)
- **ImageInterpretation**: [`src/resq/agents/image_interpretation.py`](../src/resq/agents/image_interpretation.py)
- **SpatialReasoning**: [`src/resq/agents/spatial_reasoning.py`](../src/resq/agents/spatial_reasoning.py)
- **DamageAnalysis**: [`src/resq/agents/damage_analysis.py`](../src/resq/agents/damage_analysis.py)
- **Prioritisation**: [`src/resq/agents/prioritisation.py`](../src/resq/agents/prioritisation.py)
- **ResponsePlanning**: [`src/resq/agents/response_planning.py`](../src/resq/agents/response_planning.py)
- **Verification**: [`src/resq/agents/verification.py`](../src/resq/agents/verification.py)
- **S8 Present / Approve / What-If**: [`app/streamlit_app.py`](../app/streamlit_app.py) & [`src/resq/report/generator.py`](../src/resq/report/generator.py)
- **S9 Evaluate Georef**: [`src/resq/geo/eval_georef.py`](../src/resq/geo/eval_georef.py)
