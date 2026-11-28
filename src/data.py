"""Days-of-the-week prompt sets. Every prompt ends with the day name, so the last token is the day token."""

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# TIMES and the template "It's {time} on {day}" are taken from goodfire-ai/sae-manifold, data.py::build_days
# (MIT licence, see THIRD_PARTY.md).
# Copyright (c) 2026 Usha Bhalla and the authors of "Do Sparse Autoencoders Capture Concept Manifolds?"
# Permission is hereby granted, free of charge, under the MIT License; this notice must be retained.
TIMES = ["the crack of dawn", "early morning", "late morning", "noon",
         "afternoon", "evening", "night", "midnight"]

# Our own carrier sentences: 6 with a time slot (x 8 times = 48 contexts) + 12 without = 60 contexts per day.
TIME_TEMPLATES = [
    "It's {time} on {day}",
    "It was {time} on {day}",
    "By {time} on {day}",
    "She left before {time} on {day}",
    "Nothing happened until {time} on {day}",
    "Everything changed after {time} on {day}",
]
PLAIN_TEMPLATES = [
    "Today is {day}",
    "The meeting is on {day}",
    "See you next {day}",
    "The store is closed every {day}",
    "My favorite day of the week is {day}",
    "The package will arrive on {day}",
    "We always go swimming on {day}",
    "The deadline was moved to {day}",
    "I was born on a {day}",
    "The concert takes place this {day}",
    "Classes start again on {day}",
    "He called me last {day}",
]


def _cross(contexts):
    prompts, labels = [], []
    for di, day in enumerate(DAYS):
        for ci, ctx in enumerate(contexts):
            prompts.append(ctx.format(day=day))
            labels.append(dict(day=day, day_idx=di, context_idx=ci, context=ctx))
    return prompts, labels


def build_days_grid():
    """7 days x 8 times of day = 56 prompts, the sae-manifold 'days' set."""
    return _cross([TIME_TEMPLATES[0].replace("{time}", t) for t in TIMES])


def build_days_ext():
    """7 days x 60 contexts = 420 prompts (the project spec lists n ~ 420 for days of the week)."""
    contexts = [tpl.replace("{time}", t) for tpl in TIME_TEMPLATES for t in TIMES] + PLAIN_TEMPLATES
    return _cross(contexts)


DATASETS = dict(grid56=build_days_grid, ext420=build_days_ext)


# ----------------------------------------------------------------------------------------------- months (2026-11-14)
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
# Same layout as the days: 6 carrier sentences with a "time within the month" slot (x 8 = 48 contexts) + 12 without
# = 60 contexts per month (720 prompts), so the template split of steering.split_by_template applies unchanged.
MONTH_TIMES = ["the first day", "the first week", "the start", "the middle", "the second half", "the last week",
               "the last day", "the end"]
MONTH_TIME_TEMPLATES = [
    "It's {time} of {day}",
    "It was {time} of {day}",
    "By {time} of {day}",
    "She left before {time} of {day}",
    "Nothing happened until {time} of {day}",
    "Everything changed after {time} of {day}",
]
MONTH_PLAIN_TEMPLATES = [
    "This month is {day}",
    "The meeting is in {day}",
    "See you next {day}",
    "The store is closed every {day}",
    "My favorite month of the year is {day}",
    "The package will arrive in {day}",
    "We always go swimming in {day}",
    "The deadline was moved to {day}",
    "I was born in {day}",
    "The concert takes place this {day}",
    "Classes start again in {day}",
    "He called me last {day}",
]


def _cross_names(names, contexts):
    """Like _cross for any cyclic concept; labels keep the key 'day_idx' (= class index) for compatibility."""
    prompts, labels = [], []
    for di, name in enumerate(names):
        for ci, ctx in enumerate(contexts):
            prompts.append(ctx.format(day=name))
            labels.append(dict(day=name, day_idx=di, context_idx=ci, context=ctx))
    return prompts, labels


def build_months_ext():
    """12 months x 60 contexts = 720 prompts (layout of build_days_ext)."""
    contexts = [tpl.replace("{time}", t) for tpl in MONTH_TIME_TEMPLATES for t in MONTH_TIMES] + MONTH_PLAIN_TEMPLATES
    return _cross_names(MONTHS, contexts)


DATASETS["months720"] = build_months_ext

# One entry per cyclic concept: class names (in cyclic order), the full prompt set, the readout probes tried, and the
# number of time-slot templates / slot values (for the template split).
CONCEPTS = dict(
    days=dict(names=DAYS, build=build_days_ext, dataset="ext420", n_time_templates=len(TIME_TEMPLATES),
              n_times=len(TIMES),
              probes=[". So today is", ". The day mentioned is", ". In other words, the day is", ". That day was a",
                      ". The day of the week in that sentence is"]),
    months=dict(names=MONTHS, build=build_months_ext, dataset="months720", n_time_templates=len(MONTH_TIME_TEMPLATES),
                n_times=len(MONTH_TIMES),
                probes=[". The month mentioned is", ". So the month is", ". In other words, the month is",
                        ". That month was", ". The month of the year in that sentence is"]),
)
