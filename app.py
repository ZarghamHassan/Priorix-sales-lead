"""AI Sales Command Center — Streamlit entry point.

Run with: LLM_MODE=mock streamlit run app.py
CRM bootstrap happens inside the dashboard if the database is missing.
"""

from dashboard.ui import main

if __name__ == "__main__":
    main()
