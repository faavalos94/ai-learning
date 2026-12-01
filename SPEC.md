# Spec: days_between tool

## Goal
Let the agent count the days between two dates exactly, instead of estimating.

## Requirements
- Add a function `days_between(start_date, end_date)` to tools_chat.py. Dates are strings in YYYY-MM-DD format.
- Return the number of days from start to end as an integer. Negative if end is before start.
- If either date isn't a valid YYYY-MM-DD date, return a string starting with "Error:" instead of crashing.
- Register it in TOOLS with a clear description, and handle it in run_tool.
- In agent.py, add one sentence to SYSTEM_PROMPT telling the agent to use days_between for any date differences.

## Tests
- Add pytest tests to test_tools.py:
  - same date → 0
  - 2026-03-01 to 2026-11-30 → 274
  - leap year: 2024-02-28 to 2024-03-01 → 2
  - end before start → negative number
  - invalid date like "2026-13-45" → string starting with "Error:"
- Add a case to TEST_CASES in eval_agent.py:
  - question: "How many days are there between March 1, 2026 and November 30, 2026?"
  - reference: "274 days."
  - must_use: ["days_between"], must_not_use: []

## Out of scope
- Don't change any other tools, the handbook, or the RAG code.
- Don't add new packages.

## Done when
- `python -m pytest -v` passes.
- The new case passes in `python eval_agent.py`.
