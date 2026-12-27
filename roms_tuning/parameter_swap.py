"""Build new ROMS parameter files by swapping values between two parent runs.

Used by notebooks/tuning/D13xC6CHLTrials.ipynb. The notebook holds the trial
design; this file holds the steps that read and edit the ROMS text files.

Values are copied as text, exactly as they appear in the parent file. This keeps
full precision and keeps parameters that have several numbers on one line, such
as "bfs == 0.35d0 0.65d0 0.0d0", together.
"""

import re


def read_settings(text):
    """Read every active "NAME == value" setting in a ROMS input file.

    Comments (after "!") are ignored. Settings that continue over several lines
    with "\\" are joined. Returns {name: value text}.
    """
    settings = {}
    name = None  # the setting being continued from the line above, if any
    for line in text.splitlines():
        line = line.split("!")[0].strip()
        if not line:
            continue
        if name is None:
            match = re.match(r"(\w+)\s*==?\s*(.*)", line)
            if not match:
                continue
            name, value = match.groups()
            settings[name] = ""
        else:
            value = line
        settings[name] += " " + value.rstrip("\\").strip()
        if not value.endswith("\\"):
            name = None
    return {name: " ".join(value.split()) for name, value in settings.items()}


def replace_value(text, name, new_value):
    """Replace the value of one single-line setting, keeping its comment."""
    pattern = rf"^(\s*{re.escape(name)}\s*==\s*)([^!\n]*?)(\s*(?:!.*)?)$"
    new_text, count = re.subn(
        pattern, lambda match: match[1] + new_value + match[3], text, flags=re.MULTILINE
    )
    if count != 1:
        raise ValueError(f"Expected one active line for {name}, found {count}")
    return new_text


def find_different_settings(text_a, text_b):
    """Return {name: (value in a, value in b)} for settings that differ.

    Numbers are compared as numbers, so 0.1d0 and 0.10d0 count as the same.
    """
    a, b = read_settings(text_a), read_settings(text_b)
    different = {}
    for name in [*a, *(name for name in b if name not in a)]:
        value_a, value_b = a.get(name, "missing"), b.get(name, "missing")
        if as_numbers(value_a) != as_numbers(value_b):
            different[name] = (value_a, value_b)
    return different


def as_numbers(value):
    """Turn "0.05d0 0.0044d0" into (0.05, 0.0044). Non-numeric text is returned as is."""
    try:
        return tuple(float(word.lower().replace("d", "e")) for word in value.split())
    except ValueError:
        return value


def build_trial(template, donor, names_from_donor):
    """Start from the template file and copy the named settings from the donor file.

    Names that are not in this file are skipped, because the biology file and the
    sediment file each hold only some of the parameters.
    """
    donor_settings = read_settings(donor)
    template_settings = read_settings(template)
    text = template
    for name in names_from_donor:
        if name in template_settings:
            text = replace_value(text, name, donor_settings[name])
    return text
