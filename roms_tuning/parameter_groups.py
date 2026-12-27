"""Biology parameters sorted by the process they control.

Used to measure how different two parameter sets are (MOBIOContinuations.ipynb)
and to swap whole processes between two runs (D13xC6CHLTrials.ipynb).

Edit the lists here if you would sort a parameter differently. Each parameter
should appear in one group only.
"""

PARAMETER_GROUPS = {
    # Chlorophyll carried per unit carbon. Affects chlorophyll, Secchi, and light.
    "chlorophyll": ["Chl2cs1_m", "Chl2cs2_m"],

    # Phytoplankton growth, respiration, light response, and nutrient uptake.
    "growth": [
        "gmaxs1", "gmaxs2", "rrb1", "rrb2", "rrg1", "rrg2", "amaxs2", "pis2",
        "akno3s1", "akno3s2", "aknh4s1", "aksio4s2",
    ],

    # Zooplankton grazing and excretion, plankton death, and aggregation.
    "grazing": [
        "beta1", "beta2", "akz1", "akz2", "reg1", "reg2",
        "bgamma0", "bgamma3", "bgamma4", "bgamma6",
    ],

    # Sinking and decay of detritus, and the fate of organic matter in sediment.
    "detritus": ["wsp", "wsd", "wsdsi", "bgamma5", "bgamma5s", "bUmax", "bfs"],

    # Nitrification and denitrification in the water (bgamma7) and sediment.
    "nitrogen": ["bgamma7", "bnit", "bdenit", "bao2"],
}
