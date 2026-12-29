"""Local analytics code and independent, standard-library answer calculations."""

import json
import math
import statistics as stats
from dataclasses import dataclass
from textwrap import indent


@dataclass(frozen=True)
class Example:
    topic: str
    prompt: str
    code: str
    expected: object
    output: str = "json"
    family: str = ""
    # A caller for a function-only example. Never included in the training text.
    driver: str = ""
    stdin: str | None = None


# Reserve whole operations, including both the script and function forms.
HELD_OUT = {
    "weighted_mean",
    "positive_runs",
    "group_range",
    "latest_valid",
    "max_abs_scale",
    "ridge",
    "balanced_accuracy",
    "month_net",
    "repeat_keys",
    "prior_period",
    "missing_rate",
}


# Task ideas adapted from BigCode Self-OSS-Instruct (ODC-By). The input
# contracts, code and independent checks are local, not downloaded answers.
IDEAS = {
    "group_profile": 382569,
    "key_average": 380609,
    "key_peak": 428691,
    "sum_by": 537737,
    "columns": 484945,
    "count_days": 337314,
    "month_net": 67879,
    "group_pair": 305707,
    "rolling_three": 292494,
    "key_report": 352618,
    "top_two": 377530,
    "missing_rate": 188620,
    "key_history": 485290,
    "daily_change": 424574,
    "category_counts": 465956,
}


@dataclass(frozen=True)
class Records:
    domain: str
    key: str
    field: str
    script: bool
    cleaned: bool = False

    def inputs(self):
        # Include missing fields, invalid measurements, equal values, repeated
        # keys on the same day, two calendar years and a wholly empty batch.
        for batch in [
            [("B", 4), ("A", 8), (" A ", -2), ("B", 4), ("D", 0), ("B", 7), ("D", 3)],
            [
                ("01", None),
                ("NA", " 3 "),
                ("Z", -2.5),
                ("NA", True),
                ("", "9"),
                ("Z", "inf"),
                ("X", "?"),
                ("Z", 0),
            ],
            [("A", "0"), ("B", 0), ("A", 0), ("  ", 3)],
            [("single", 4.5)],
            [],
        ]:
            days = [
                "2025-01-01",
                "2024-01-01",
                "2024-02-29",
                "2025-01-01",
                "2024-12-31",
                "2025-02-14",
                "2024-12-31",
                "2024-01-01",
            ]
            rows = []
            valid = []
            for i, (group, value) in enumerate(batch):
                row = {self.key: group, "date": days[i]}
                if value is not None:
                    row[self.field] = value
                rows.append(row)
                if (
                    group.strip()
                    and value not in (None, "?", "inf")
                    and type(value) is not bool
                ):
                    valid.append((group.strip(), float(value), days[i]))
            if self.cleaned:
                rows = [{self.key: g, self.field: x, "date": d} for g, x, d in valid]
            yield json.dumps(rows), (valid, rows)

    def recipes(self, case):
        valid, rows = case
        k, v = self.key, self.field
        keys = sorted({g for g, _, _ in valid})
        by = {g: [x for h, x, _ in valid if h == g] for g in keys}
        totals = {g: sum(xs) for g, xs in by.items()}
        values = [x for _, x, _ in valid]
        dates = sorted({d for _, _, d in valid})
        months = sorted({d[:7] for d in dates})
        base = (
            f"Records have a string {k}, a date (YYYY-MM-DD) and {v}. "
            f"Trim {k} and skip blank groups. Convert {v} to a float; skip missing, boolean, invalid and nonfinite values. "
        )
        clean = (
            f'for row in rows:\n    key = row["{k}"].strip()\n    raw = row.get("{v}")\n'
            "    if not key or isinstance(raw, bool):\n        continue\n"
            "    try:\n        value = float(raw)\n    except (TypeError, ValueError):\n        continue\n"
            "    if not math.isfinite(value):\n        continue\n"
        )
        if self.cleaned:
            base = f"Each row contains {k} (text), {v} (number) and date (YYYY-MM-DD). "
            clean = f'for row in rows:\n    key = row["{k}"]\n    value = row["{v}"]\n'
        grouped = (
            "groups = {}\n" + clean + "    groups.setdefault(key, []).append(value)\n"
        )
        series = "values = []\n" + clean + "    values.append(value)\n"

        def task(op, request, body, expected, *, imports="", contract=base):
            name = f"{op}_{v}"
            title = (
                f"For the {self.domain} report, "
                if self.script
                else f"Implement {name}(rows) for {self.domain}. "
            )
            io = (
                "read a JSON list of records from stdin. Use only the Python standard library. "
                if self.script
                else "The input is a list of dictionaries. "
            )
            end = " Print the result as JSON." if self.script else " Return the result."
            prompt = title + io + contract + request + end
            code = ("import math\n" if "math." in body else "") + imports
            if code:
                code += "\n"
            code += f"def {name}(rows):\n" + indent(body, "    ") + "\n"
            driver = f'\nif __name__ == "__main__":\n    import json\n    import sys\n    print(json.dumps({name}(json.load(sys.stdin)), allow_nan=False))\n'
            return Example(
                "records",
                prompt,
                code + driver if self.script else code,
                expected,
                family=op,
                driver="" if self.script else driver,
            )

        yield task(
            "sum_by",
            f"What is the total {v} by {k} as a dictionary?",
            "totals = {}\n"
            + clean
            + "    totals[key] = totals.get(key, 0) + value\nreturn totals",
            totals,
        )
        yield task(
            "key_average",
            f"Find mean {v} per {k} as a dictionary.",
            grouped + "return {k: sum(xs) / len(xs) for k, xs in groups.items()}",
            {g: stats.mean(xs) for g, xs in by.items()},
        )
        yield task(
            "key_peak",
            f"Find the highest {v} for each {k} as a dictionary.",
            "peak = {}\n"
            + clean
            + "    if key not in peak or value > peak[key]:\n        peak[key] = value\nreturn peak",
            {g: max(xs) for g, xs in by.items()},
        )
        yield task(
            "category_counts",
            f"How many valid observations are there for each {k}? Give a dictionary.",
            "counts = Counter()\n"
            + clean
            + "    counts[key] += 1\nreturn dict(counts)",
            {g: len(xs) for g, xs in by.items()},
            imports="from collections import Counter\n",
        )
        yield task(
            "group_profile",
            f"For each {k} report count, mean, min and max of {v} as nested dictionaries using those names.",
            grouped
            + 'result = {}\nfor key, xs in groups.items():\n    result[key] = {"count": len(xs), "mean": mean(xs), "min": min(xs), "max": max(xs)}\nreturn result',
            {
                g: dict(count=len(xs), mean=sum(xs) / len(xs), min=min(xs), max=max(xs))
                for g, xs in by.items()
            },
            imports="from statistics import mean\n",
        )
        yield task(
            "top_two",
            f"List up to two {k} names by descending total {v}. Break ties alphabetically.",
            grouped + "return sorted(groups, key=lambda k: (-sum(groups[k]), k))[:2]",
            sorted(keys, key=lambda g: -totals[g])[:2],
        )
        yield task(
            "key_report",
            f'Give a list of lines formatted as "group: total" for {v}, two decimal places, alphabetically by {k}.',
            grouped + 'return [f"{k}: {sum(groups[k]):.2f}" for k in sorted(groups)]',
            [f"{g}: {totals[g]:.2f}" for g in keys],
        )
        yield task(
            "repeat_keys",
            f"List the {k} names with multiple distinct {v} amounts, sorted alphabetically.",
            grouped
            + "return sorted(k for k, xs in groups.items() if len(set(xs)) > 1)",
            [g for g in keys if max(by[g]) != min(by[g])],
        )
        yield task(
            "columns",
            f"Produce a dictionary mapping {k} and {v} to parallel lists of the cleaned fields in input order.",
            "keys, values = [], []\n"
            + clean
            + f'    keys.append(key)\n    values.append(value)\nreturn {{"{k}": keys, "{v}": values}}',
            {k: [g for g, _, _ in valid], v: values},
        )
        yield task(
            "key_history",
            f"Group by {k}. Give each group a list of {v} sorted by ascending date, preserving ties in input order.",
            "groups = {}\n"
            + clean
            + '    groups.setdefault(key, []).append((row["date"], value))\nreturn {k: [v for d, v in sorted(pairs, key=lambda p: p[0])] for k, pairs in groups.items()}',
            {
                g: [x for d in dates for h, x, t in valid if h == g and t == d]
                for g in keys
            },
        )
        yield task(
            "count_days",
            "Count the number of unique groups per date as a dictionary.",
            "seen = {}\n"
            + clean
            + '    seen.setdefault(row["date"], set()).add(key)\nreturn {d: len(keys) for d, keys in seen.items()}',
            {d: len({g for g, x, t in valid if t == d}) for d in dates},
        )
        yield task(
            "month_net",
            f"Total signed {v} by calendar month, using YYYY-MM as dictionary keys.",
            "totals = {}\n"
            + clean
            + '    month = row["date"][:7]\n    totals[month] = totals.get(month, 0) + value\nreturn totals',
            {m: sum(x for _, x, t in valid if t.startswith(m)) for m in months},
        )
        yield task(
            "group_pair",
            f"Build a dictionary by {k}, then by calendar year (YYYY), of lists of {v} in input order.",
            "result = {}\n"
            + clean
            + '    year = row["date"][:4]\n    result.setdefault(key, {}).setdefault(year, []).append(value)\nreturn result',
            {
                g: {
                    yr: [x for h, x, t in valid if h == g and t.startswith(yr)]
                    for yr in {t[:4] for h, x, t in valid if h == g}
                }
                for g in keys
            },
        )
        yield task(
            "rolling_three",
            f"In input order, calculate a list of sliding averages over three valid {v} observations. Omit incomplete windows.",
            series
            + "return [sum(values[i-3:i]) / 3 for i in range(3, len(values) + 1)]",
            [stats.mean(values[i : i + 3]) for i in range(len(values) - 2)],
        )
        yield task(
            "prior_period",
            f"Give a list of percentage changes from the previous valid {v}, in input order. Skip the first; use null after a zero base.",
            series
            + "return [100 * (b - a) / a if a else None for a, b in zip(values, values[1:])]",
            [
                100 * (x / values[i] - 1) if values[i] else None
                for i, x in enumerate(values[1:])
            ],
        )
        yield task(
            "daily_change",
            f"Compute an exponentially smoothed list of {v} in input order. Start at the first valid value and use alpha 0.5.",
            series
            + "trend = []\nfor x in values:\n    trend.append((trend[-1] + x) / 2 if trend else x)\nreturn trend",
            [
                values[0] / 2**i
                + sum(values[j] / 2 ** (i - j + 1) for j in range(1, i + 1))
                for i in range(len(values))
            ],
        )
        yield task(
            "missing_rate",
            f"What fraction of records lack {v} or have null for it? Use zero for no records.",
            f'missing = sum(row.get("{v}") is None for row in rows)\nreturn missing / len(rows) if rows else 0',
            1 - len([r for r in rows if v in r and r[v] is not None]) / len(rows)
            if rows
            else 0,
            contract="",
        )


@dataclass(frozen=True)
class Analytics:
    domain: str
    key: str
    x: str
    y: str
    script: bool

    def inputs(self):
        # Mixed signs, duplicates, constant columns, different group sizes and
        # missing measurements. Weights are positive, including on empty rows.
        for groups, xs, ys in [
            ("BAABAC", [4, None, -2, 0, 4, 9], [1, 3, 3, 2, 5, 1]),
            ("XAAX", [1.5, 2, 2, -5], [2, 2, 1, 4]),
            ("BBB", [3, 3, 3], [5, 2, 1]),
            ("ABBA", [None, 0, 0, None], [1, 1, 2, 3]),
        ]:
            rows = [
                dict(zip((self.key, self.x, self.y), row, strict=True))
                for row in zip(groups, xs, ys, strict=True)
            ]
            yield json.dumps(rows), rows

    def task(self, library, operation, request, body, expected):
        k, x, y = self.key, self.x, self.y
        name = f"{operation}_{x}"
        if library == "pandas":
            imports = "import pandas as pd"
            args = "df"
            source = "pd.DataFrame(json.load(sys.stdin))"
            inputs = f"a pandas DataFrame with group {k}, nullable numeric {x} and positive {y}"
        else:
            imports = "import numpy as np"
            args = f"{x}, {y}" if operation in ("weighted_mean", "dot_product") else x
            source = ", ".join(
                f'[r["{col}"] for r in rows]' for col in args.split(", ")
            )
            inputs = f"a list of numbers {x} with possible None entries"
            if args != x:
                inputs += f" and equal-length positive weights {y}"
        code = f"{imports}\n\ndef {name}({args}):\n" + indent(body, "    ") + "\n"
        driver = '\nif __name__ == "__main__":\n    import json\n    import sys\n'
        if library == "numpy":
            driver += "    rows = json.load(sys.stdin)\n"
        driver += f"    print(json.dumps({name}({source}), allow_nan=False))\n"
        if self.script:
            cols = f"{k}, {x} and {y}" if library == "pandas" else args
            prompt = (
                f"Write a {library} script for {self.domain}. Read a JSON list of records "
                f"with columns {cols} from stdin. {request} Print the result as JSON."
            )
        else:
            prompt = (
                f"For {self.domain}, implement {name}({args}) using {library}. "
                f"The input is {inputs}. {request} Return the result."
            )
        return Example(
            library,
            prompt,
            code + driver if self.script else code,
            expected,
            family=operation,
            driver="" if self.script else driver,
        )

    def recipes(self, rows):
        k, x, y = self.key, self.x, self.y
        valid = [r for r in rows if r[x] is not None]
        xs = [r[x] for r in valid]
        mean, sd = stats.mean(xs), stats.pstdev(xs)
        start = f"a = np.asarray({x}, dtype=float)\na = a[np.isfinite(a)]\n"
        for operation, request, expr, want in [
            ("median", "Find the median", "float(np.median(a))", stats.median(xs)),
            (
                "rms",
                "Calculate the root mean square",
                "float(np.sqrt(np.mean(a ** 2)))",
                math.sqrt(stats.mean(v * v for v in xs)),
            ),
            (
                "iqr",
                "Find the interquartile range using linear interpolation",
                "float(np.ptp(np.percentile(a, [25, 75])))",
                stats.quantiles(xs, method="inclusive")[2]
                - stats.quantiles(xs, method="inclusive")[0],
            ),
            (
                "differences",
                "Get consecutive differences in input order as a list",
                "np.diff(a).tolist()",
                [b - a for a, b in zip(xs[:-1], xs[1:], strict=True)],
            ),
            (
                "cumulative",
                "Calculate the running sum as a list",
                "np.cumsum(a).tolist()",
                [sum(xs[: i + 1]) for i in range(len(xs))],
            ),
            (
                "clip",
                "Cap values to within one population standard deviation of the mean as a list",
                "np.clip(a, a.mean() - a.std(), a.mean() + a.std()).tolist()",
                [min(max(v, mean - sd), mean + sd) for v in xs],
            ),
            (
                "standardize",
                "Compute population z-scores as a list, using zeros for a constant input",
                "((a - a.mean()) / a.std() if a.std() else np.zeros_like(a)).tolist()",
                [(v - mean) / sd if sd else 0 for v in xs],
            ),
            (
                "positive_runs",
                "Count starts of runs of strictly positive values",
                "int(np.count_nonzero(np.diff((a > 0).astype(int), prepend=0) == 1))",
                sum(v > 0 and (i == 0 or xs[i - 1] <= 0) for i, v in enumerate(xs)),
            ),
        ]:
            yield self.task(
                "numpy",
                operation,
                f"{request} of {x}, dropping missing values first. At least two values are valid.",
                start + "return " + expr,
                want,
            )
        weighted = f"a = np.asarray({x}, dtype=float)\nw = np.asarray({y}, dtype=float)\nvalid = np.isfinite(a)\n"
        total = sum(r[x] * r[y] for r in valid)
        for operation, request, expr, want in [
            ("dot_product", "sum of products", "np.dot(a[valid], w[valid])", total),
            (
                "weighted_mean",
                "weighted mean",
                "np.average(a[valid], weights=w[valid])",
                total / sum(r[y] for r in valid),
            ),
        ]:
            yield self.task(
                "numpy",
                operation,
                f"Find the {request} of {x} with positive weights {y}. Drop pairs with missing {x}; at least one remains.",
                weighted + f"return float({expr})",
                want,
            )

        groups = {
            label: [r[x] for r in valid if r[k] == label]
            for label in sorted({r[k] for r in valid})
        }
        group = (
            f'data = df.dropna(subset=["{x}"])\ngrouped = data.groupby("{k}")["{x}"]\n'
        )
        for operation, request, expr, want in [
            (
                "group_range",
                "the range (max minus min) as a dictionary",
                "(grouped.max() - grouped.min()).to_dict()",
                {g: max(v) - min(v) for g, v in groups.items()},
            ),
            (
                "latest_valid",
                "the last valid value per group as a dictionary",
                "grouped.last().to_dict()",
                {g: v[-1] for g, v in groups.items()},
            ),
            (
                "running_max",
                "the running maximum within each group as a list in row order",
                "grouped.cummax().tolist()",
                [
                    max(s[x] for s in valid[: i + 1] if s[k] == r[k])
                    for i, r in enumerate(valid)
                ],
            ),
            (
                "group_rank",
                "dense rank within each group, largest first, as a list in row order",
                'grouped.rank(method="dense", ascending=False).tolist()',
                [
                    sorted(set(groups[r[k]]), reverse=True).index(r[x]) + 1
                    for r in valid
                ],
            ),
            (
                "prior_value",
                "the previous observation in the same group, using zero for the first, as a list in row order",
                "grouped.shift(fill_value=0).tolist()",
                [
                    next((s[x] for s in reversed(valid[:i]) if s[k] == r[k]), 0)
                    for i, r in enumerate(valid)
                ],
            ),
            (
                "group_median",
                "the group median for each row as a list in row order",
                'grouped.transform("median").tolist()',
                [stats.median(groups[r[k]]) for r in valid],
            ),
            (
                "share",
                "each row divided by its group total, zero for zero totals, as a list in row order",
                f'(data["{x}"] / grouped.transform("sum").replace(0, float("nan"))).fillna(0).tolist()',
                [r[x] / sum(groups[r[k]]) if sum(groups[r[k]]) else 0 for r in valid],
            ),
        ]:
            yield self.task(
                "pandas",
                operation,
                f"Drop missing {x}. Group {x} by {k} and compute {request}.",
                group + "return " + expr,
                want,
            )
        yield self.task(
            "pandas",
            "fill_group",
            f"Fill missing {x} with the median for its {k}, then zero for all-missing groups. Give a list in row order.",
            f'medians = df.groupby("{k}")["{x}"].transform("median")\nreturn df["{x}"].fillna(medians).fillna(0).tolist()',
            [
                r[x] if r[x] is not None else stats.median(groups.get(r[k], [0]))
                for r in rows
            ],
        )
        yield self.task(
            "pandas",
            "weighted_totals",
            f"Total {x} times {y} by {k} as a dictionary. Omit missing {x} before grouping.",
            f'data = df.dropna(subset=["{x}"])\nproducts = data["{x}"] * data["{y}"]\nreturn products.groupby(data["{k}"]).sum().to_dict()',
            {g: sum(r[x] * r[y] for r in valid if r[k] == g) for g in groups},
        )
        yield self.task(
            "pandas",
            "rolling_sum",
            f"Compute a trailing two-row sum of {x}, including partial windows. Treat missing entries as zero. Give a list.",
            f'return df["{x}"].fillna(0).rolling(2, min_periods=1).sum().tolist()',
            [
                sum(r[x] or 0 for r in rows[max(0, i - 1) : i + 1])
                for i in range(len(rows))
            ],
        )


@dataclass(frozen=True)
class Learning:
    domain: str
    feature: str
    target: str
    script: bool

    def inputs(self):
        # Train and query distributions intentionally differ. Refitting on the
        # query batch or computing imputation statistics on all rows must fail.
        for train, labels, query, actual, predicted in [
            ([0, 1, 3, 7], [0, 1, 0, 1], [-9, 11, 1], [1, 1, 0, 1], [1, 0, 0, 1]),
            ([-2, 1, 5], [1, 1, 0], [45, -6], [0, 0, 1], [0, 0, 0]),
            ([3, 3, 3], [0, 0, 1], [3, 9], [1, 0, 1, 0], [0, 1, 1, 1]),
            ([1, 3, 4, 8], [1, 0, 1, 1], [1, 8, 18], [0, 1], [0, 1]),
        ]:
            case = train, labels, query, actual, predicted
            yield json.dumps(case), case

    def recipes(self, case):
        train, labels, query, actual, predicted = case
        x, y = self.feature, self.target
        mean, sd = stats.mean(train), stats.pstdev(train)

        def task(op, request, imports, args, body, inputs, expected):
            name = f"{op}_{x}"
            signature = f"{name}({args})"
            prompt = f"For {self.domain}, use scikit-learn to implement {signature}. Inputs are lists. {request}"
            code = imports + f"\n\ndef {signature}:\n" + indent(body, "    ") + "\n"
            driver = f'\nif __name__ == "__main__":\n    import json\n    print(json.dumps({name}(*json.loads(input())), allow_nan=False))\n'
            if self.script:
                prompt += f" Write a script that reads one JSON array [{args}] from stdin and prints the result as JSON."
            # The argument arrays are for the local verifier, not model inputs.
            return Example(
                "sklearn",
                prompt,
                code + driver if self.script else code,
                expected,
                family=op,
                driver="" if self.script else driver,
                stdin=json.dumps(inputs),
            )

        setup = f"train = np.asarray({x}, dtype=float).reshape(-1, 1)\ntest = np.asarray(new_{x}, dtype=float).reshape(-1, 1)\n"
        scale_args = f"{x}, new_{x}"
        for op, cls, method, offset, factor in [
            (
                "zscore",
                "StandardScaler",
                "standardize to zero mean and unit variance",
                mean,
                sd,
            ),
            (
                "minmax",
                "MinMaxScaler",
                "scale to the training range [0, 1] without clipping",
                min(train),
                max(train) - min(train),
            ),
            (
                "max_abs_scale",
                "MaxAbsScaler",
                "scale by the maximum absolute value",
                0,
                max(map(abs, train)),
            ),
        ]:
            yield task(
                op,
                f"Fit {cls} only on {x} to {method}. Return transformed new_{x} as a flat list.",
                f"import numpy as np\nfrom sklearn.preprocessing import {cls}",
                scale_args,
                setup
                + f"scaler = {cls}().fit(train)\nreturn scaler.transform(test).ravel().tolist()",
                [train, query],
                [(v - offset) / (factor or 1) for v in query],
            )
        missing = [None, *train[1:]]
        impute = stats.median(train[1:])
        filled = [impute, *train[1:]]
        new = [*query, None]
        body = (
            setup
            + 'model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())\nmodel.fit(train)\nreturn model.transform(test).ravel().tolist()'
        )
        yield task(
            "impute_scale",
            f"Build a pipeline that fills missing values (None) with the training median then standardizes. Fit on {x} only. Transform new_{x} and return a flat list.",
            "import numpy as np\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler",
            scale_args,
            body,
            [missing, new],
            [
                (v - stats.mean(filled)) / (stats.pstdev(filled) or 1)
                for v in [*query, impute]
            ],
        )
        yield task(
            "one_hot",
            f"Fit a OneHotEncoder to {x} and return dense encoded rows for new_{x} as nested lists. Leave unknown categories all zero.",
            "import numpy as np\nfrom sklearn.preprocessing import OneHotEncoder",
            scale_args,
            'encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)\n'
            + f"encoder.fit(np.asarray({x}).reshape(-1, 1))\nreturn encoder.transform(np.asarray(new_{x}).reshape(-1, 1)).tolist()",
            [train, query],
            [[int(v == c) for c in sorted(set(train))] for v in query],
        )
        args = f"{x}, {y}, new_{x}"
        target = [2 * a + b - 1 for a, b in zip(train, labels, strict=True)]
        for op, cls, penalty in [
            ("linear", "LinearRegression", 0),
            ("ridge", "Ridge", 1),
        ]:
            denom = sum((a - mean) ** 2 for a in train) + penalty
            slope = (
                sum(
                    (a - mean) * (b - stats.mean(target))
                    for a, b in zip(train, target, strict=True)
                )
                / denom
                if denom
                else 0
            )
            yield task(
                op,
                f"Fit {cls} with defaults on one feature {x} and numeric response {y}. Predict new_{x} as a flat list.",
                f"import numpy as np\nfrom sklearn.linear_model import {cls}",
                args,
                setup
                + f"model = {cls}().fit(train, {y})\nreturn model.predict(test).tolist()",
                [train, target, query],
                [stats.mean(target) + slope * (v - mean) for v in query],
            )
        yield task(
            "classify",
            f"Use a decision tree classifier (random_state=0) to learn binary labels {y} from feature {x}. Return predictions on new_{x} as a list.",
            "import numpy as np\nfrom sklearn.tree import DecisionTreeClassifier",
            args,
            setup
            + f"model = DecisionTreeClassifier(random_state=0).fit(train, {y})\nreturn model.predict(test).tolist()",
            [train, [int(a > mean) for a in train], query],
            [
                int(
                    v
                    > (
                        max(a for a in train if a <= mean)
                        + min(a for a in train if a > mean)
                    )
                    / 2
                )
                if sd
                else 0
                for v in query
            ],
        )

        pairs = list(zip(actual, predicted, strict=True))
        tp = pairs.count((1, 1))
        tn = pairs.count((0, 0))
        metrics = [
            ("accuracy", "accuracy_score", (tp + tn) / len(actual)),
            (
                "precision",
                "precision_score",
                tp / sum(predicted) if sum(predicted) else 0,
            ),
            ("recall", "recall_score", tp / sum(actual)),
            ("f1", "f1_score", 2 * tp / (sum(actual) + sum(predicted))),
            (
                "balanced_accuracy",
                "balanced_accuracy_score",
                (tp / sum(actual) + tn / actual.count(0)) / 2,
            ),
        ]
        for op, metric, expected in metrics:
            options = ", zero_division=0" if op in ("precision", "recall", "f1") else ""
            request = f"Return binary {op.replace('_', ' ')} as a number given true and predicted {x} labels (0 or 1)."
            if options:
                request += " Use 1 as positive; return zero if undefined."
            yield task(
                op,
                request,
                f"from sklearn.metrics import {metric}",
                f"{x}, predicted",
                f"return float({metric}({x}, predicted{options}))",
                [actual, predicted],
                expected,
            )
