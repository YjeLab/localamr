"""Locked task set after the 2026-12-12 DRIAMS coverage audit."""
from __future__ import annotations

# 8 core tasks: every one has >=100 samples and 5-95% resistance at
# A2017/A2018/B2018/C2018.
CORE_TASKS = [
    ("Escherichia coli", "Ciprofloxacin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Escherichia coli", "Cefepime"),
    ("Escherichia coli", "Ceftazidime"),
    ("Klebsiella pneumoniae", "Ciprofloxacin"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftazidime"),
    ("Staphylococcus aureus", "Oxacillin"),
]

# Supplementary: the only S. aureus task with DRIAMS-D 2018 data.
EXTRA_TASKS = [
    ("Staphylococcus aureus", "Clindamycin"),
]

ALL_TASKS = CORE_TASKS + EXTRA_TASKS
SHORT = {
    ("Escherichia coli", "Ciprofloxacin"): "EC-CIP",
    ("Escherichia coli", "Ceftriaxone"): "EC-CRO",
    ("Escherichia coli", "Cefepime"): "EC-FEP",
    ("Escherichia coli", "Ceftazidime"): "EC-CAZ",
    ("Klebsiella pneumoniae", "Ciprofloxacin"): "KP-CIP",
    ("Klebsiella pneumoniae", "Ceftriaxone"): "KP-CRO",
    ("Klebsiella pneumoniae", "Ceftazidime"): "KP-CAZ",
    ("Staphylococcus aureus", "Oxacillin"): "SA-OXA",
    ("Staphylococcus aureus", "Clindamycin"): "SA-CLI",
}