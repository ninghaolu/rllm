"""Conservative wording equivalences for candidates selected by similarity search."""

import re


def scope(s):
    s = re.sub(r"^what (?:is|was) (?:the )?(?:net |signed )?change (?:in|of) ", "change ", s)
    s = re.sub(r"^what (?:is|was) (?:the )?(?:spread|difference) between ", "difference between ", s)
    s = re.sub(r"^what (?:is |was )?(?:the )?year over year (?:growth rate|percentage change) (?:in|of) ", "growth ", s)
    s = re.sub(r"^what (?:is |was )?(?:the )?(?:share|percentage|proportion|fraction) of ", "share ", s)
    s = re.sub(r"\bin the period YEAR\b", "in YEAR", s)
    s = re.sub(r"\bfinished products\b", "finished goods", s)
    s = re.sub(r"\b(?:the|a|an)\b", " ", s)
    s = " ".join(s.split())
    for a, b in [
        ("u s", "united states"),
        ("non vested", "nonvested"),
        ("restricted stock units rsus", "restricted stock units"),
        ("outstanding stock options", "stock options outstanding"),
        ("outstanding restricted stock units", "restricted stock units outstanding"),
        ("future maturities of long term debt", "future long term debt maturities"),
        ("deferred tax assets liabilities net", "net deferred tax assets liabilities"),
        ("due in YEAR YEAR", "due in YEAR to YEAR"),
        ("between YEAR and YEAR", "from YEAR to YEAR"),
    ]:
        s = re.sub(r"\b" + a + r"\b", b, s)
    if s.startswith("growth income before income tax "):
        s = re.sub(r" from YEAR to YEAR for (.*)$", r" for \1 from YEAR to YEAR", s)
        s = s.replace(" from foreign operations ", " for foreign operations ")
    plurals = {
        "liabilities": "liability",
        "assets": "asset",
        "expenses": "expense",
        "benefits": "benefit",
        "obligations": "obligation",
        "costs": "cost",
        "payments": "payment",
        "leases": "lease",
        "taxes": "tax",
        "revenues": "revenue",
        "options": "option",
        "inventories": "inventory",
        "operations": "operation",
    }
    return " ".join(plurals.get(w, w) for w in s.split())


# Reviewed scope pairs, anchored by source row IDs.
# Only cross-company candidates with the same signed expression shape and unit qualify.
MERGE = {
    (3368, 3968): "Cumulative change in operating cash flows for operating leases.",
    (1236, 3759): "US federal current tax share of the income tax provision.",
    (691, 3759): "US federal current tax share of the income tax provision.",
    (691, 1236): "US federal current tax share of the income tax provision.",
    (402, 2104): "Current federal tax share of income tax provision.",
    (1035, 1861): "Current-year tax position increases divided by ending unrecognized tax benefits.",
    (973, 3214): "North America revenue growth.",
    (778, 1362): "Change in combined cash and cash equivalents including restricted amounts.",
    (690, 1072): "Growth in other accrued liabilities.",
    (84, 1344): "Domestic share of pretax income.",
    (670, 694): "Change in state income tax contribution net of the federal benefit.",
    (2554, 3396): "Cumulative change in net lease cost.",
    (2655, 3484): "Cumulative change in per-share grant-date fair value of options.",
    (1905, 2849): "US region pretax income growth.",
    (971, 2694): "Operating lease cost growth. The (1) suffix is a row marker.",
    (3730, 3885): "Annual growth in net lease cost.",
    (3455, 3483): "Change in outstanding shares underlying stock options.",
    (1528, 2359): "US geographic revenue growth.",
    (1049, 2143): "Change in accumulated other comprehensive loss net of tax.",
}
DISTINCT = {
    (821, 1891): "Opposite subtraction order.",
    (1005, 2633): "Opposite subtraction order.",
    (1715, 2561): "Different number of benefit streams in the reference.",
    (2157, 2289): "Sum of maturities versus reported total.",
    (948, 2591): "Total versus individual operating lease expense. Preserve the stated scope.",
    (530, 1896): "Other accrued liabilities versus all accrued liabilities.",
    (247, 1540): "Other intangible assets versus all intangible assets.",
    (2177, 3750): "Preserve used-for versus from wording because of sign conventions.",
    (5, 3254): "Total versus individual operating lease cost. Preserve the stated scope.",
    (1413, 3070): "Explicitly new lease liabilities versus unspecified.",
    (2419, 2867): "Declared dividends versus unspecified basis.",
    (1215, 2260): "Other intangible assets versus all intangible assets.",
    (264, 1517): "Explicit estimated fair value versus unspecified basis.",
    (960, 1293): "Non-US versus US.",
}
