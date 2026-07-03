# Interactive EV Assistance Travel Planner

## Start

```powershell
cd "C:\Users\evang\Downloads\Project\Route_Analysis_Optimization"
python -m pip install -r requirements.txt
streamlit run app.py
```

Enter city names, then select **Analyze Routes**. The dashboard geocodes both cities with OpenStreetMap Nominatim and requests up to three road-route alternatives from OSRM. If OSRM returns too few alternatives, it requests additional valid road routes through nearby midpoint detours.

Each route becomes a temporary GPX file and is passed unchanged through the existing Phase 1 to Phase 4 modules. The dashboard only orchestrates those modules; it does not duplicate their weather, solar, EV, or route scoring calculations.

## EV Travel Assistant

The app includes an agentic travel-planner layer in `ev_travel_advisor.py`.

It reads the route comparison and per-route simulation outputs, then generates:

- a driver-friendly recommendation summary
- battery reserve assessment
- solar support assessment
- weather-risk assessment
- trip alerts
- energy-saving driving strategy
- offline Q&A for common trip questions

This advisor layer is deterministic and works without an external AI API, which makes it reliable for academic and engineering demonstrations. It can later be connected to an LLM API if deeper natural-language reasoning is required.

## Current date and time

**Use Current Date & Time** is enabled by default. It uses the computer's local date and time at analysis, displays both values, and sends the selected departure time to the route optimizer. Disabling it exposes custom date/time inputs. Any input change, including departure time, automatically re-runs an existing analysis on the next Streamlit interaction.

## External services and fallbacks

City geocoding, road alternatives, and missing elevation use public OpenStreetMap, OSRM, and Open-Elevation services, so internet access is required for a new city pair.

Elevation API failures safely fall back to a flat/interpolated profile with a visible module warning. Existing weather-model failures use the established route-optimizer fallback and flag that status in `best_route.json`.

## Outputs

Each dashboard run creates a cached subfolder under `dashboard_runs/` containing temporary GPX routes, per-route results, route comparison CSV, recommendation JSON, advisor JSON, advisor Markdown report, route summary, charts, and optional `route_summary.pdf`.

Export buttons are available in the dashboard for:

- route comparison CSV
- best-route JSON
- PDF report, if `reportlab` is installed
- EV Travel Advisor Markdown report
