# Project rules

- This is a solo 24-hour hackathon build. Prioritize a working end-to-end demo over completeness or production hardening.
- Stack: Python 3.12 (on system), LightGBM, pandas, SHAP, Streamlit for the dashboard, Gemini API (google-generativeai SDK) for the LLM extraction component.
- Keep everything in a single repo, single Streamlit app. No auth, no database — use local CSV/parquet/JSON files for all persistence.
- After finishing each phase: run the relevant script end-to-end yourself, fix errors before reporting done, and show me actual output (a metric, a screenshot, or sample rows) rather than just "implemented X."
- For any UI/dashboard work, test it in the browser after building and show me a screenshot before marking the task complete.
- Do not add components not explicitly requested in the current phase prompt (no auth, no cloud deployment, no extra ML models) — flag them as "future work" in code comments instead of building them.
- Commit to git after each phase completes successfully.
