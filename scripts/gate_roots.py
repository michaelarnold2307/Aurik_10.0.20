"""scripts/gate_roots.py

Kanonische Produktions-Wurzelliste für ALLE Gates (D-K4-13).
§G9 (copilot-instructions.md): EINE Quelle für Gate-Abdeckung.
Jedes Gate MUSS diese Wurzeln abdecken; der Meta-Test
`tests/unit/test_gate_root_coverage.py` verifiziert das fail-closed.
"""

# Kanonische Produktions-Wurzeln (relativ zum Repo-Root)
PRODUCTION_ROOTS: tuple[str, ...] = (
    "backend/core/",
    "backend/api/",
    "backend/ml/",
    "backend/semantic/",
    "denker/",
    "forensics/",
    "plugins/",
    "Aurik10/",
    "cli/",
)

# Nicht-Produktions-Wurzeln (Tests/Tools — nicht in Produktions-Gates, aber in CI)
NON_PRODUCTION_ROOTS: tuple[str, ...] = (
    "tests/",
    "scripts/",
)

# Alle Wurzeln die mindestens ein Gate abdecken sollte
ALL_ROOTS: tuple[str, ...] = PRODUCTION_ROOTS + NON_PRODUCTION_ROOTS
