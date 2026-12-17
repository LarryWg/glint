_SPECS = (
    ("interval-coverage", "Given labeled half-open integer intervals, normalize each label, merge overlaps, "
     "build a coverage histogram across labels, and detect gaps inside bounds. Specify ties, empty inputs, "
     "validation and error reports. Implement pure helpers, a typed result record and deterministic examples."),
    ("inventory", "Implement an in-memory inventory ledger with idempotent event application, validation, "
     "event reversal, deterministic snapshots by date, reconciliation, and a stable sorted report. No I/O."),
    ("schedule", "Build a deterministic scheduler for weighted independent jobs with deadlines and forbidden "
     "slots, with validation, tie breaking, explainable rejections and a pure comparison to a greedy baseline."),
    ("tree-rollup", "Implement pure utilities that validate a small tree represented as parent/child records, "
     "reject cycles or duplicate parents, calculate per-node aggregate and count reports, and compare snapshots."),
    ("ledger", "Process batches of synthetic account credits and debits in memory; validate precise decimal "
     "inputs, maintain immutable histories, reverse a batch, reconcile totals, and emit stable audit summaries."),
    ("tokenized-table", "Implement a custom in-memory parser and formatter for a delimited table with quoted "
     "values, typed column schema, validation and round-trip conversion; include compact deterministic tests."),
    ("events", "Process an in-memory stream of timestamped sensor readings with windowed median and quantile "
     "summaries, out-of-order input, duplicate suppression, explicit timezone policy and deterministic reports."),
    ("path-report", "Implement path finding for an undirected positive-weight graph with edge provenance, "
     "stable tie breaking, path explanation, disconnected components, route comparison and in-memory tests."),
    ("document-index", "Implement a pure Python index over fictional article records: normalize fields, "
     "group facets, score keyword matches, show relevance explanations, validate inputs and test ties."),
    ("budget-plan", "Implement deterministic allocation of fictitious staff hours to work items with role "
     "constraints, dependency order, capacity caps, stable reports and an explanation of unmet decisions."),
    ("matrix", "Implement a sparse integer matrix with deterministic COO parsing and validation, addition, "
     "multiplication, transpose, export, nonzero summaries, and compact tests for edge cases. No dependencies."),
    ("routing", "Implement offline dispatch of fictional packages to depot bins with capacity checks, "
     "priorities, duplicate handling, deterministic tie breaking, detailed rejection reasons and audit reports."),
    ("config", "Write a typed immutable configuration merger for nested Python values with explicit null, "
     "missing, removal, list-merging and conflict semantics; include trace reports and deterministic examples."),
    ("calendar", "Implement in-memory recurrence expansion for fictional workshops, weekly and monthly modes, "
     "exceptions and exclusions, a stable conflict report, explicit date validation and deterministic tests."),
    ("tournament", "Write a deterministic round-robin standings and scheduling library with round validation, "
     "duplicate protection, several clear tie-break rules, and stable human-readable offline summaries."),
    ("cache", "Implement an in-memory cache simulator and an event parser, compare FIFO and LRU policies "
     "against synthetic traces, emit per-window metrics and sorted eviction explanations, with tests."),
)


def authored() -> list[tuple[str, str]]:
    return [
        (
            f"GlintLongV2/{name}",
            "Produce a complete standalone Python module, 100-160 useful lines. Use no Markdown or external "
            "packages, network, subprocesses or filesystem. Include type hints, separate helpers, and several "
            f"self-contained examples. Do not add padding. {task}",
        )
        for name, task in _SPECS
    ]
