# After downloading the Kaggle `out` folder (run with ..\data_local\venv\Scripts\python.exe)
1. Copy each `out\results.json` to `report\results\` as `results_run1.json`, `results_run2.json`.
2. Copy board `result_*.json` files to `report\boards\`; agent `pareto*.png` and `workflow.png` to `report\agent_out\`.
3. Fill `team.json`, then `python build_report.py` (check the page count it prints).
4. `python package.py --team NAME --kaggle <first out> --kaggle <seeds out> --annotations <test\_annotations.coco.json>`
